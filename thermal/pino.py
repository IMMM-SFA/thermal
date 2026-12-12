from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import dataretrieval.nwis as nwis
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal.river_data import (
    build_illinois_cascade_dataset,
    deduplicate_usgs_columns,
)
from thermal.thermodynamics import PowerPlantThermodynamics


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


# Repaired Illinois Gold Cluster:
# Marseilles (05543500) publishes discharge only; Seneca (05543010) provides the
# downstream Illinois River water temperature immediately below Dresden Station.
ILLINOIS_GOLD_CLUSTER: Dict[str, str] = {
    "Kankakee": "05527500",
    "DesPlaines": "05537980",
    "Seneca": "05543010",
    "Marseilles": "05543500",
}


def fetch_usgs_timeseries(
    site_id: str,
    start_date: str,
    end_date: str,
    include_air_temp: bool = True,
    require_temp: bool = True,
    max_interp_gap_hours: Optional[int] = 6,
) -> pd.DataFrame:
    """
    Fetches single-site USGS NWIS time series, deduplicates multi-sensor columns,
    and returns hourly resampled data with bounded interpolation (no multi-month bridging).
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

    df = deduplicate_usgs_columns(df)
    if require_temp and "Temp_C" not in df.columns:
        raise ValueError(f"USGS site {site_id} does not contain water temperature (00010).")

    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    hourly = df.resample("1h").mean()
    if max_interp_gap_hours is not None and max_interp_gap_hours > 0:
        hourly = hourly.interpolate(method="time", limit=max_interp_gap_hours, limit_area="inside")
    return hourly


def build_illinois_cluster_dataframe(
    start_date: str,
    end_date: str,
    resample_rule: str = "1h",
    max_interp_gap_hours: int = 6,
    min_site_coverage: float = 0.70,
) -> Tuple[pd.DataFrame, UsgsAlignmentSummary]:
    """
    Build aligned Illinois cluster dataframe using verified sensors:
      - Kankakee (05527500): Temp + Discharge
      - DesPlaines (05537980): Temp + Discharge
      - Seneca (05543010): Downstream Illinois River Temp (below Dresden)
      - Marseilles (05543500): Downstream Illinois River Discharge
    """
    service = "dv" if resample_rule.lower() in ("1d", "d") else "iv"
    df, rep = build_illinois_cascade_dataset(
        start_date=start_date,
        end_date=end_date,
        service=service,
        include_downstream_cascade=False,
        include_meteorology=True,
        max_interp_gap=max_interp_gap_hours,
        min_column_coverage=min_site_coverage,
    )
    # Keep backward-compatible alias column Marseilles_Temp_C pointing to Seneca_Temp_C
    # while exposing canonical Seneca_Temp_C explicitly.
    out = df.copy()
    out["Marseilles_Temp_C"] = out["Seneca_Temp_C"]

    summary = UsgsAlignmentSummary(
        rows_raw=rep.rows_raw,
        rows_aligned=rep.rows_aligned,
        start=rep.start,
        end=rep.end,
        per_site_coverage=rep.per_column_final_coverage,
        dropped_rows_after_alignment=rep.dropped_rows,
    )
    return out, summary


def prepare_usgs_sequence_tensors(
    df: pd.DataFrame,
    window: int = 48,
    horizon: int = 1,
    feature_cols: Optional[List[str]] = None,
    train_end_row: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, FeatureStats]:
    """
    Builds strictly CAUSAL autoregressive sequence pairs for 1D forecasting:
      X[i]: features over [i .. i + window - 1]  (shape: N, C, window)
      Y[i]: future Temp_C over [i + window .. i + window + horizon - 1] (shape: N, 1, horizon)

    Fixes the previous acausal FFT leakage bug where Y overlapped X on steps 1..window-1,
    and computes normalization strictly from `[:train_end_row]` when provided.
    """
    if feature_cols is None:
        feature_cols = [c for c in ["Temp_C", "Discharge_cfs", "AirTemp_C"] if c in df.columns]
    if "Temp_C" not in feature_cols:
        raise ValueError("Temp_C must be included in feature_cols.")

    arr = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    fit_end = int(train_end_row) if train_end_row is not None else max(1, int(0.8 * len(arr)))
    feat_mean = arr[:fit_end].mean(dim=0)
    feat_std = arr[:fit_end].std(dim=0).clamp_min(1e-6)
    arr_norm = (arr - feat_mean) / feat_std

    temp_idx = feature_cols.index("Temp_C")
    temp_norm = arr_norm[:, temp_idx]

    max_start = arr_norm.shape[0] - window - horizon + 1
    if max_start <= 0:
        raise ValueError("Not enough data points for the selected window/horizon.")

    x_list = [arr_norm[i : i + window].T for i in range(max_start)]
    y_list = [temp_norm[i + window : i + window + horizon].unsqueeze(0) for i in range(max_start)]
    x = torch.stack(x_list)
    y = torch.stack(y_list)
    stats = FeatureStats(mean=feat_mean, std=feat_std)
    return x, y, stats


def prepare_illinois_sequence_tensors(
    df: pd.DataFrame,
    window: int = 48,
    horizon: int = 0,
    train_end_row: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, FeatureStats]:
    """
    Builds strictly CAUSAL boundary-to-downstream sequence pairs:
      Inputs (exogenous only): Kankakee + DesPlaines + Marseilles discharge (+ ERA5 T_eq/K_s if present)
      Target: Downstream Illinois River water temperature (`Seneca_Temp_C`) over the window
              (causal endpoint at index `-1`, with zero future leakage and train-only scaling).
    """
    base_cols = [
        "Kankakee_Temp_C",
        "Kankakee_Discharge_cfs",
        "DesPlaines_Temp_C",
        "DesPlaines_Discharge_cfs",
        "Marseilles_Discharge_cfs",
    ]
    extra_met = [c for c in ("T_eq_C", "K_s_W_m2_K", "WetBulb_C") if c in df.columns]
    feature_cols = base_cols + extra_met

    target_col = "Seneca_Temp_C" if "Seneca_Temp_C" in df.columns else "Marseilles_Temp_C"
    missing = [c for c in base_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected Illinois columns: {missing}")

    feature_arr = torch.tensor(df[feature_cols].to_numpy(dtype=np.float32))
    target_arr = torch.tensor(df[target_col].to_numpy(dtype=np.float32))

    fit_end = int(train_end_row) if train_end_row is not None else max(1, int(0.8 * len(feature_arr)))
    feat_mean = feature_arr[:fit_end].mean(dim=0)
    feat_std = feature_arr[:fit_end].std(dim=0).clamp_min(1e-6)
    feature_norm = (feature_arr - feat_mean) / feat_std

    target_mean = target_arr[:fit_end].mean()
    target_std = target_arr[:fit_end].std().clamp_min(1e-6)
    target_norm = (target_arr - target_mean) / target_std

    max_start = feature_norm.shape[0] - window - horizon
    if max_start <= 0:
        raise ValueError("Not enough aligned Illinois rows for selected window/horizon.")

    x_list = [feature_norm[i : i + window].T for i in range(max_start)]
    y_list = [target_norm[i + horizon : i + horizon + window].unsqueeze(0) for i in range(max_start)]

    x = torch.stack(x_list)
    y = torch.stack(y_list)
    stats = FeatureStats(
        mean=torch.cat([target_mean.view(1), feat_mean]),
        std=torch.cat([target_std.view(1), feat_std]),
    )
    return x, y, stats


def deterministic_time_block_split(
    x: torch.Tensor,
    y: torch.Tensor,
    train_frac: float = 0.8,
    gap: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Chronological train/validation split with an automatic buffer gap equal to
    the window length so sliding windows NEVER leak timestamps across the boundary.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be between 0 and 1.")
    n = x.shape[0]
    eff_gap = int(x.shape[-1]) if gap is None else int(gap)
    split = max(1, int(train_frac * n))
    val_start = min(split + eff_gap, n - 1)
    if val_start <= split and split >= n - 1:
        split = max(1, n - 2)
        val_start = n - 1
    return x[:split], y[:split], x[val_start:], y[val_start:]


# ==========================================
# 2. Repaired Resolution-Safe 1D FNO
# ==========================================
class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.scale = 1.0 / (in_channels * out_channels) ** 0.5
        self.weights = nn.Parameter(
            self.scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat) * 0.25
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize = x.shape[0]
        x_ft = torch.fft.rfft(x, norm="ortho")
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-1) // 2 + 1, device=x.device, dtype=torch.cfloat)
        modes_to_use = min(self.modes, x_ft.size(-1))
        if modes_to_use > 0:
            out_ft[:, :, :modes_to_use] = torch.einsum(
                "bix,iox->box",
                x_ft[:, :, :modes_to_use],
                self.weights[:, :, :modes_to_use],
            )
        return torch.fft.irfft(out_ft, n=x.size(-1), norm="ortho")


class FNO1d(nn.Module):
    def __init__(self, in_channels: int = 1, modes: int = 12, width: int = 32):
        super().__init__()
        self.fc0 = nn.Conv1d(in_channels, width, 1)
        self.conv0 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)
        self.conv1 = SpectralConv1d(width, width, modes)
        self.w1 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Conv1d(width, 64, 1)
        self.fc2 = nn.Conv1d(64, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(-1)
        pad = max(2, L // 4)
        x = F.gelu(self.fc0(x))
        x = F.pad(x, (pad, pad), mode="replicate")
        x = x + F.gelu(self.conv0(x) + self.w0(x))
        x = x + F.gelu(self.conv1(x) + self.w1(x))
        x = x[:, :, pad:-pad]
        x = F.gelu(self.fc1(x))
        return self.fc2(x)


def _build_synthetic_sequences(window: int, samples: int = 120, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    x = torch.linspace(0, 1, window)
    train_x: List[torch.Tensor] = []
    train_y: List[torch.Tensor] = []
    for _ in range(samples):
        phase = float(rng.uniform(0, 2 * np.pi))
        amp = float(rng.uniform(0.5, 1.5))
        u0 = amp * torch.sin(2 * np.pi * x + phase) + 0.15 * torch.sin(6 * np.pi * x - phase)
        u1 = 0.90 * torch.roll(u0, 2) + 0.10
        train_x.append(u0.unsqueeze(0))
        train_y.append(u1.unsqueeze(0))
    return torch.stack(train_x), torch.stack(train_y)


def run_multiresolution_analysis(
    site_id: str = "01463500",
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    window: int = 64,
    epochs: int = 40,
    use_usgs: bool = True,
    use_illinois_cluster: bool = True,
    plot: Optional[bool] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Repaired train-high / run-low experiment on the real Illinois cluster
    (Kankakee + DesPlaines + ERA5 -> Seneca downstream temp) with zero leakage
    and real Rankine condenser thermodynamics.
    """
    torch.manual_seed(seed)
    if plot is None:
        plot = os.environ.get("THERMAL_NO_PLOT", "0").strip() != "1"

    thermo = PowerPlantThermodynamics(design_temp=20.0, base_efficiency=0.35)
    alignment_summary: Optional[UsgsAlignmentSummary] = None
    if use_usgs:
        try:
            if use_illinois_cluster:
                usgs_df, alignment_summary = build_illinois_cluster_dataframe(
                    start_date=start_date,
                    end_date=end_date,
                    resample_rule="1D",
                    max_interp_gap_hours=3,
                    min_site_coverage=0.65,
                )
                train_end = int(0.75 * len(usgs_df))
                train_x, train_y, stats = prepare_illinois_sequence_tensors(
                    usgs_df, window=window, horizon=0, train_end_row=train_end
                )
            else:
                usgs_df = fetch_usgs_timeseries(site_id, start_date, end_date, include_air_temp=False)
                usgs_df = usgs_df.dropna()
                train_end = int(0.75 * len(usgs_df))
                train_x, train_y, stats = prepare_usgs_sequence_tensors(
                    usgs_df, window=window, horizon=1, train_end_row=train_end
                )
            is_usgs = True
        except Exception as exc:
            print(f"USGS fetch/prep failed ({exc}). Falling back to synthetic data.")
            train_x, train_y = _build_synthetic_sequences(window=window, seed=seed)
            stats = None
            is_usgs = False
    else:
        train_x, train_y = _build_synthetic_sequences(window=window, seed=seed)
        stats = None
        is_usgs = False

    x_tr, y_tr, x_val, y_val = deterministic_time_block_split(train_x, train_y, train_frac=0.75)

    model = FNO1d(in_channels=x_tr.shape[1], modes=12, width=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(x_tr)
        # If target horizon is shorter than window (pure forecasting), supervise causal tail
        pred_sup = out[:, :, -y_tr.shape[-1] :]
        loss = F.mse_loss(pred_sup, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)[:, :, -y_val.shape[-1] :]
        val_loss = float(F.mse_loss(val_pred, y_val).item())

    sample_high = x_val[-1:, :, :]
    sample_low = sample_high[:, :, ::4]
    x_coarse = torch.linspace(0, 1, sample_low.shape[-1])

    with torch.no_grad():
        pred_coarse = model(sample_low)

    temp_pred_c = pred_coarse.squeeze(0).squeeze(0)
    if is_usgs and stats is not None:
        temp_mean = stats.mean[0]
        temp_std = stats.std[0]
        temp_pred_c = temp_pred_c * temp_std + temp_mean
        val_rmse_c = float(np.sqrt(val_loss) * float(temp_std.item()))
    else:
        val_rmse_c = float(np.sqrt(val_loss))

    pressure = thermo.condenser_pressure_inhg(temp_pred_c)
    efficiency = thermo.get_efficiency(temp_pred_c)
    output_penalty_pct = thermo.pressure_penalty_percent(pressure)

    if plot:
        fig, ax1 = plt.subplots(figsize=(11, 5))
        ax1.plot(x_coarse, temp_pred_c.cpu(), color="tab:red", marker="o", label="Pred water temp")
        ax1.set_xlabel("Coarse window coordinate")
        ax1.set_ylabel("Water temperature (degC)", color="tab:red")
        ax1.tick_params(axis="y", labelcolor="tab:red")
        ax1.grid(True, alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(x_coarse, efficiency.cpu(), color="tab:green", linestyle="--", label="Efficiency")
        ax2.set_ylabel("Thermal efficiency", color="tab:green")
        ax2.tick_params(axis="y", labelcolor="tab:green")
        plt.title(
            "Illinois Cluster (Seneca target): Water Temp -> Condenser Pressure -> Efficiency"
            if (is_usgs and use_illinois_cluster)
            else "USGS Train-High/Run-Low: Water Temp -> Efficiency"
            if is_usgs
            else "Synthetic Fallback: Water Temp -> Efficiency"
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
        "val_rmse_c": torch.tensor(val_rmse_c),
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


def main() -> None:
    res = run_multiresolution_analysis()
    print(
        f"used_usgs={int(res['used_usgs'])} used_illinois={int(res['used_illinois_cluster'])} "
        f"alignment_rows={int(res['alignment_rows'])} val_rmse_c={float(res['val_rmse_c']):.3f}"
    )


if __name__ == "__main__":
    main()
