from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import dataretrieval.nwis as nwis
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FeatureStats:
    mean: torch.Tensor
    std: torch.Tensor


@dataclass
class UsgsAlignmentSummary:
    rows_raw: int
    rows_aligned: int
    start: str
    end: str
    per_site_coverage: Dict[str, float]
    dropped_rows_after_alignment: int


ILLINOIS_GOLD_CLUSTER: Dict[str, str] = {
    "Kankakee": "05527500",
    "DesPlaines": "05537980",
    "Marseilles": "05543500",
}


# ==========================================
# 1. Thermodynamic Efficiency Module
# ==========================================
class PowerPlantThermodynamics:
    def __init__(
        self,
        design_temp: float = 20.0,
        base_efficiency: float = 0.40,
        quadratic_coeff: float = 0.0005,
        trip_temp: float = 40.0,
        pressure_ref_inhg: float = 1.0,
        pressure_slope_inhg_per_c: float = 0.075,
    ):
        """
        Models cooling-pond effects on Rankine-cycle efficiency.

        Parameters
        ----------
        design_temp:
            Reference intake-water temperature (degC).
        base_efficiency:
            Thermal efficiency at/under design conditions.
        quadratic_coeff:
            Quadratic efficiency penalty coefficient above design_temp.
        trip_temp:
            Safety trip threshold (degC). Efficiency set to 0 above this value.
        pressure_ref_inhg:
            Reference condenser pressure value in inHg-equivalent.
        pressure_slope_inhg_per_c:
            Pressure increase per degC above design_temp.
        """
        self.T_design = design_temp
        self.eta_base = base_efficiency
        self.alpha = quadratic_coeff
        self.trip_temp = trip_temp
        self.pressure_ref_inhg = pressure_ref_inhg
        self.pressure_slope_inhg_per_c = pressure_slope_inhg_per_c

    @staticmethod
    def estimate_wet_bulb_c(dry_bulb_c: torch.Tensor, rh_pct: torch.Tensor) -> torch.Tensor:
        """
        Stull (2011) wet-bulb approximation in degC.
        Valid for common atmospheric ranges and avoids iterative psychrometrics.
        """
        rh = torch.clamp(rh_pct, min=1.0, max=100.0)
        t = dry_bulb_c
        return (
            t * torch.atan(0.151977 * torch.sqrt(rh + 8.313659))
            + torch.atan(t + rh)
            - torch.atan(rh - 1.676331)
            + 0.00391838 * torch.pow(rh, 1.5) * torch.atan(0.023101 * rh)
            - 4.686035
        )

    def condenser_pressure_inhg(self, water_temp: torch.Tensor) -> torch.Tensor:
        delta_t = torch.clamp(water_temp - self.T_design, min=0.0)
        return self.pressure_ref_inhg + self.pressure_slope_inhg_per_c * delta_t

    def pressure_penalty_percent(self, pressure_inhg: torch.Tensor) -> torch.Tensor:
        """
        Approximate output loss from condenser pressure.
        Anchored so ~1.0->2.5 inHg maps to roughly 1-3% output loss.
        """
        base = torch.tensor(1.0, dtype=pressure_inhg.dtype, device=pressure_inhg.device)
        slope = torch.tensor(2.0 / 1.5, dtype=pressure_inhg.dtype, device=pressure_inhg.device)
        return torch.clamp(base + slope * (pressure_inhg - 1.0), min=0.0)

    def get_efficiency(
        self,
        water_temp: torch.Tensor,
        wet_bulb_temp: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Calculates plant thermal efficiency from cooling-water conditions.
        If wet-bulb is provided, it acts as the evaporative cooling floor.
        """
        if wet_bulb_temp is not None:
            sink_temp = torch.maximum(water_temp, wet_bulb_temp)
        else:
            sink_temp = water_temp

        delta_t = torch.clamp(sink_temp - self.T_design, min=0.0)
        penalty = self.alpha * (delta_t**2)
        current_eta = self.eta_base * (1.0 - penalty)
        current_eta = torch.clamp(current_eta, min=0.0)

        trip_mask = sink_temp >= self.trip_temp
        return torch.where(trip_mask, torch.zeros_like(current_eta), current_eta)

    def coupled_pond_step(
        self,
        pond_temp_t: torch.Tensor,
        target_mw: float,
        ambient_air_temp_t: torch.Tensor,
        wet_bulb_temp_t: Optional[torch.Tensor] = None,
        thermal_inertia: float = 0.92,
        recirculation_factor: float = 0.15,
        reject_heat_scale: float = 0.004,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One explicit feedback step for:
        pond_temp -> efficiency -> required heat rejection -> next pond_temp.
        """
        eta_t = self.get_efficiency(pond_temp_t, wet_bulb_temp=wet_bulb_temp_t)
        eta_safe = torch.clamp(eta_t, min=1e-4)

        electrical = torch.tensor(target_mw, dtype=pond_temp_t.dtype, device=pond_temp_t.device)
        thermal_input = electrical / eta_safe
        rejected_heat = thermal_input - electrical

        ambient_pull = (1.0 - thermal_inertia) * (ambient_air_temp_t - pond_temp_t)
        recirc_heating = recirculation_factor * reject_heat_scale * rejected_heat
        pond_temp_next = pond_temp_t + ambient_pull + recirc_heating

        return pond_temp_next, eta_t, rejected_heat


def fetch_usgs_timeseries(
    site_id: str,
    start_date: str,
    end_date: str,
    include_air_temp: bool = True,
    require_temp: bool = True,
) -> pd.DataFrame:
    """
    Fetches single-site USGS NWIS time series and returns cleaned hourly data.
    """
    param_codes = ["00060", "00010"]
    if include_air_temp:
        param_codes.append("00020")

    df = nwis.get_record(
        sites=site_id,
        service="iv",
        start=start_date,
        end=end_date,
        parameterCd=param_codes,
    )
    if df.empty:
        raise ValueError("USGS returned no data for provided site/date range.")

    rename_map: Dict[str, str] = {}
    for col in df.columns:
        if "00010" in col and "cd" not in col:
            rename_map[col] = "Temp_C"
        elif "00060" in col and "cd" not in col:
            rename_map[col] = "Discharge_cfs"
        elif "00020" in col and "cd" not in col:
            rename_map[col] = "AirTemp_C"

    df = df.rename(columns=rename_map)
    keep_cols = [c for c in ["Temp_C", "Discharge_cfs", "AirTemp_C"] if c in df.columns]
    if require_temp and "Temp_C" not in keep_cols:
        raise ValueError("USGS data does not contain water temperature (00010).")

    df = df[keep_cols].dropna()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    return df.resample("1h").mean().interpolate(limit_direction="both")


def build_illinois_cluster_dataframe(
    start_date: str,
    end_date: str,
    resample_rule: str = "1h",
    max_interp_gap_hours: int = 6,
    min_site_coverage: float = 0.75,
) -> Tuple[pd.DataFrame, UsgsAlignmentSummary]:
    """
    Build aligned 3-site hourly dataframe for Illinois cluster.
    """
    site_frames: Dict[str, pd.DataFrame] = {}
    for site_name, site_id in ILLINOIS_GOLD_CLUSTER.items():
        try:
            site_df = fetch_usgs_timeseries(site_id, start_date, end_date, include_air_temp=False)
        except Exception as exc:
            raise ValueError(f"Failed Illinois site {site_name} ({site_id}): {exc}") from exc
        required = [c for c in ["Temp_C", "Discharge_cfs"] if c in site_df.columns]
        if len(required) < 2:
            raise ValueError(f"{site_name} ({site_id}) missing required fields Temp_C/Discharge_cfs.")
        renamed = site_df[required].rename(
            columns={
                "Temp_C": f"{site_name}_Temp_C",
                "Discharge_cfs": f"{site_name}_Discharge_cfs",
            }
        )
        site_frames[site_name] = renamed

    merged = pd.concat(site_frames.values(), axis=1).sort_index()
    raw_rows = len(merged)
    merged = merged.resample(resample_rule).mean()

    coverage_raw: Dict[str, float] = {}
    for site_name in ILLINOIS_GOLD_CLUSTER:
        cols = [f"{site_name}_Temp_C", f"{site_name}_Discharge_cfs"]
        coverage_raw[site_name] = float(merged[cols].notna().all(axis=1).mean())

    # Bounded interpolation: do not bridge long outages.
    merged = merged.interpolate(method="time", limit=max_interp_gap_hours, limit_direction="both")
    aligned = merged.dropna()
    aligned_rows = len(aligned)
    if aligned_rows == 0:
        raise ValueError("Illinois cluster alignment produced zero rows after bounded interpolation.")

    coverage_final: Dict[str, float] = {}
    for site_name in ILLINOIS_GOLD_CLUSTER:
        cols = [f"{site_name}_Temp_C", f"{site_name}_Discharge_cfs"]
        coverage_final[site_name] = float(aligned[cols].notna().all(axis=1).mean())
        if coverage_raw[site_name] < min_site_coverage:
            raise ValueError(
                f"Site {site_name} coverage {coverage_raw[site_name]:.2f} below threshold {min_site_coverage:.2f}."
            )

    summary = UsgsAlignmentSummary(
        rows_raw=raw_rows,
        rows_aligned=aligned_rows,
        start=str(aligned.index.min()),
        end=str(aligned.index.max()),
        per_site_coverage=coverage_final,
        dropped_rows_after_alignment=max(raw_rows - aligned_rows, 0),
    )
    return aligned, summary


def prepare_usgs_sequence_tensors(
    df: pd.DataFrame,
    window: int = 48,
    horizon: int = 1,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, FeatureStats]:
    """
    Builds autoregressive sequence pairs for FNO1d.

    X shape: (N, C, window)
    Y shape: (N, 1, window) where target is next-step water temperature trajectory.
    """
    if feature_cols is None:
        feature_cols = [c for c in ["Temp_C", "Discharge_cfs", "AirTemp_C"] if c in df.columns]
    if "Temp_C" not in feature_cols:
        raise ValueError("Temp_C must be included in feature_cols.")

    arr = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    feat_mean = arr.mean(dim=0)
    feat_std = arr.std(dim=0).clamp_min(1e-6)
    arr_norm = (arr - feat_mean) / feat_std

    temp_idx = feature_cols.index("Temp_C")
    temp_norm = arr_norm[:, temp_idx]

    x_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    max_start = arr_norm.shape[0] - window - horizon
    if max_start <= 0:
        raise ValueError("Not enough data points for the selected window/horizon.")

    for i in range(max_start):
        x_window = arr_norm[i : i + window].T  # (C, window)
        y_window = temp_norm[i + horizon : i + horizon + window].unsqueeze(0)  # (1, window)
        x_list.append(x_window)
        y_list.append(y_window)

    x = torch.stack(x_list)
    y = torch.stack(y_list)
    stats = FeatureStats(mean=feat_mean, std=feat_std)
    return x, y, stats


def prepare_illinois_sequence_tensors(
    df: pd.DataFrame,
    window: int = 48,
    horizon: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, FeatureStats]:
    """
    Builds sequences:
      Inputs: Kankakee + DesPlaines + Marseilles discharge
      Target: Marseilles water temperature
    """
    feature_cols = [
        "Kankakee_Temp_C",
        "Kankakee_Discharge_cfs",
        "DesPlaines_Temp_C",
        "DesPlaines_Discharge_cfs",
        "Marseilles_Discharge_cfs",
    ]
    target_col = "Marseilles_Temp_C"
    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Illinois columns: {missing}")

    feature_arr = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    target_arr = torch.tensor(df[target_col].to_numpy(dtype=np.float32))
    feat_mean = feature_arr.mean(dim=0)
    feat_std = feature_arr.std(dim=0).clamp_min(1e-6)
    feature_norm = (feature_arr - feat_mean) / feat_std

    target_mean = target_arr.mean()
    target_std = target_arr.std().clamp_min(1e-6)
    target_norm = (target_arr - target_mean) / target_std

    x_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    max_start = feature_norm.shape[0] - window - horizon
    if max_start <= 0:
        raise ValueError("Not enough aligned Illinois rows for selected window/horizon.")

    for i in range(max_start):
        x_window = feature_norm[i : i + window].T  # (C, window)
        y_window = target_norm[i + horizon : i + horizon + window].unsqueeze(0)
        x_list.append(x_window)
        y_list.append(y_window)

    x = torch.stack(x_list)
    y = torch.stack(y_list)
    # Place target stats first to simplify inverse scaling for predictions.
    stats = FeatureStats(
        mean=torch.cat([target_mean.view(1), feat_mean]),
        std=torch.cat([target_std.view(1), feat_std]),
    )
    return x, y, stats


def deterministic_time_block_split(
    x: torch.Tensor,
    y: torch.Tensor,
    train_frac: float = 0.8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be between 0 and 1.")
    split = max(1, int(train_frac * x.shape[0]))
    split = min(split, x.shape[0] - 1)
    return x[:split], y[:split], x[split:], y[split:]

# ==========================================
# 2. Resolution-Invariant FNO (Reused Core)
# ==========================================
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.scale = (1 / (in_channels * out_channels))
        self.weights = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        batchsize = x.shape[0]
        # FFT works regardless of grid size (resolution invariant)
        x_ft = torch.fft.rfft(x)
        
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1)//2 + 1, device=x.device, dtype=torch.cfloat)
        
        # Adaptive Mode Selection:
        # If input grid is coarser than training, we just use available modes
        # If input grid is finer, we pad with zeros (not needed here for downscaling)
        modes_to_use = min(self.modes, x_ft.size(-1))
        
        out_ft[:, :, :modes_to_use] = torch.einsum("bix,iox->box", 
                                                   x_ft[:, :, :modes_to_use], 
                                                   self.weights[:, :, :modes_to_use])
        
        return torch.fft.irfft(out_ft, n=x.size(-1))

class FNO1d(nn.Module):
    def __init__(self, in_channels=1, modes=12, width=32):
        super().__init__()
        self.fc0 = nn.Conv1d(in_channels, width, 1)
        self.conv0 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Conv1d(width, 128, 1)
        self.fc2 = nn.Conv1d(128, 1, 1)

    def forward(self, x):
        x = F.gelu(self.fc0(x))
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = self.fc1(x)
        return self.fc2(x)

def _build_synthetic_sequences(window: int, samples: int = 120) -> Tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(0, 1, window)
    train_x: List[torch.Tensor] = []
    train_y: List[torch.Tensor] = []
    for _ in range(samples):
        u0 = torch.sin(2 * np.pi * x) + 0.1 * torch.sin(10 * np.pi * x)
        u1 = 0.92 * torch.roll(u0, 3)
        train_x.append(u0.unsqueeze(0))
        train_y.append(u1.unsqueeze(0))
    return torch.stack(train_x), torch.stack(train_y)


def run_multiresolution_analysis(
    site_id: str = "01463500",
    start_date: str = "2020-01-01",
    end_date: str = "2023-12-31",
    window: int = 64,
    epochs: int = 40,
    use_usgs: bool = True,
    use_illinois_cluster: bool = True,
    plot: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Train-high / run-low experiment prioritizing USGS time series.
    Falls back to synthetic sequences only when USGS retrieval is unavailable.
    """
    thermo = PowerPlantThermodynamics()

    alignment_summary: Optional[UsgsAlignmentSummary] = None
    if use_usgs:
        try:
            if use_illinois_cluster:
                usgs_df, alignment_summary = build_illinois_cluster_dataframe(
                    start_date=start_date,
                    end_date=end_date,
                    resample_rule="1h",
                    max_interp_gap_hours=6,
                    min_site_coverage=0.75,
                )
                train_x, train_y, stats = prepare_illinois_sequence_tensors(usgs_df, window=window, horizon=1)
            else:
                usgs_df = fetch_usgs_timeseries(site_id, start_date, end_date, include_air_temp=True)
                train_x, train_y, stats = prepare_usgs_sequence_tensors(usgs_df, window=window, horizon=1)
            is_usgs = True
        except Exception as exc:
            print(f"USGS fetch/prep failed ({exc}). Falling back to synthetic data.")
            train_x, train_y = _build_synthetic_sequences(window=window)
            stats = None
            usgs_df = None
            is_usgs = False
    else:
        train_x, train_y = _build_synthetic_sequences(window=window)
        stats = None
        usgs_df = None
        is_usgs = False

    x_tr, y_tr, x_val, y_val = deterministic_time_block_split(train_x, train_y, train_frac=0.8)

    model = FNO1d(in_channels=x_tr.shape[1], modes=16, width=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(x_tr)
        loss = F.mse_loss(out, y_tr)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        val_pred = model(x_val)
        val_loss = F.mse_loss(val_pred, y_val).item()

    sample_high = x_val[-1:, :, :]
    sample_low = sample_high[:, :, ::4]  # emulate coarser downstream patch
    x_coarse = torch.linspace(0, 1, sample_low.shape[-1])

    with torch.no_grad():
        pred_coarse = model(sample_low)

    temp_pred_c = pred_coarse.squeeze(0).squeeze(0)

    if is_usgs and stats is not None:
        if use_illinois_cluster:
            # Illinois stats pack target scale at position 0.
            temp_mean = stats.mean[0]
            temp_std = stats.std[0]
        else:
            temp_mean = stats.mean[0]
            temp_std = stats.std[0]
        temp_pred_c = temp_pred_c * temp_std + temp_mean

    pressure = thermo.condenser_pressure_inhg(temp_pred_c)
    efficiency = thermo.get_efficiency(temp_pred_c)
    output_penalty_pct = thermo.pressure_penalty_percent(pressure)

    if plot:
        fig, ax1 = plt.subplots(figsize=(11, 5))
        ax1.plot(x_coarse, temp_pred_c.cpu(), color="tab:red", marker="o", label="Pred intake water temp")
        ax1.set_xlabel("Coarse patch coordinate")
        ax1.set_ylabel("Water temperature (degC)", color="tab:red")
        ax1.tick_params(axis="y", labelcolor="tab:red")
        ax1.grid(True, alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(x_coarse, efficiency.cpu(), color="tab:green", linestyle="--", label="Efficiency")
        ax2.set_ylabel("Thermal efficiency", color="tab:green")
        ax2.tick_params(axis="y", labelcolor="tab:green")

        plt.title(
            "Illinois-cluster train-high/run-low: temperature -> condenser pressure -> efficiency"
            if (is_usgs and use_illinois_cluster)
            else "USGS-driven train-high/run-low: temperature -> condenser pressure -> efficiency"
            if is_usgs
            else "Synthetic fallback: temperature -> condenser pressure -> efficiency"
        )
        plt.tight_layout()
        plt.show()

    return {
        "model": model,
        "x_train": x_tr,
        "y_train": y_tr,
        "x_val": x_val,
        "y_val": y_val,
        "val_loss": torch.tensor(val_loss),
        "coarse_coord": x_coarse,
        "temp_pred_c": temp_pred_c,
        "pressure_inhg": pressure,
        "efficiency": efficiency,
        "output_penalty_pct": output_penalty_pct,
        "used_usgs": torch.tensor(1 if is_usgs else 0),
        "used_illinois_cluster": torch.tensor(1 if (is_usgs and use_illinois_cluster) else 0),
        "train_rows": torch.tensor(train_x.shape[0]),
        "train_split_rows": torch.tensor(x_tr.shape[0]),
        "val_split_rows": torch.tensor(x_val.shape[0]),
        "alignment_rows": torch.tensor(alignment_summary.rows_aligned if alignment_summary else 0),
        "alignment_dropped_rows": torch.tensor(
            alignment_summary.dropped_rows_after_alignment if alignment_summary else 0
        ),
    }

if __name__ == "__main__":
    run_multiresolution_analysis()