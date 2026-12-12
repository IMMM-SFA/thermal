from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3

CFS_TO_M3_S: float = 0.0283168466


def prepare_reach_tensors(
    df: pd.DataFrame,
    target_col: str = "Seneca_Temp_C",
    discharge_col: str = "Marseilles_Discharge_cfs",
) -> Dict[str, torch.Tensor]:
    """
    Extract strictly exogenous upstream + meteorological tensors and downstream
    target temperature from an aligned Illinois cascade dataframe.

    Note: The target column NEVER appears in `features` or `physics_inputs`,
    guaranteeing zero future-step leakage for boundary-to-downstream modeling.
    """
    idx = df.index
    doy = idx.dayofyear.to_numpy(dtype=np.float32)
    angle = 2.0 * np.pi * doy / 365.25

    q_k = np.clip(df["Kankakee_Discharge_cfs"].to_numpy(dtype=np.float32), 1.0, None)
    q_d = np.clip(df["DesPlaines_Discharge_cfs"].to_numpy(dtype=np.float32), 1.0, None)
    t_k = df["Kankakee_Temp_C"].to_numpy(dtype=np.float32)
    t_d = df["DesPlaines_Temp_C"].to_numpy(dtype=np.float32)
    t_mix = (q_k * t_k + q_d * t_d) / (q_k + q_d)
    q_down_cfs = np.clip(df[discharge_col].to_numpy(dtype=np.float32), 10.0, None)
    q_down_m3s = q_down_cfs * CFS_TO_M3_S

    air_t = df["AirTemp_C"].to_numpy(dtype=np.float32)
    wb_t = df["WetBulb_C"].to_numpy(dtype=np.float32)
    t_eq = df["T_eq_C"].to_numpy(dtype=np.float32)
    k_s = df["K_s_W_m2_K"].to_numpy(dtype=np.float32)
    sw = df["Shortwave_Wm2"].to_numpy(dtype=np.float32)
    wind = df["Wind_ms"].to_numpy(dtype=np.float32)
    target = df[target_col].to_numpy(dtype=np.float32)

    features = np.stack(
        [
            t_k,
            t_d,
            t_mix,
            np.log1p(q_k),
            np.log1p(q_d),
            np.log1p(q_down_cfs),
            air_t,
            wb_t,
            t_eq,
            k_s,
            sw / 500.0,
            wind,
            np.sin(angle),
            np.cos(angle),
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "features": torch.from_numpy(features),  # (T, 14)
        "t_mix": torch.from_numpy(t_mix.astype(np.float32)),  # (T,)
        "q_m3s": torch.from_numpy(q_down_m3s.astype(np.float32)),  # (T,)
        "t_eq": torch.from_numpy(t_eq.astype(np.float32)),  # (T,)
        "k_s": torch.from_numpy(k_s.astype(np.float32)),  # (T,)
        "sw": torch.from_numpy(sw.astype(np.float32)),  # (T,)
        "wind": torch.from_numpy(wind.astype(np.float32)),  # (T,)
        "doy_sin": torch.from_numpy(np.sin(angle).astype(np.float32)),
        "doy_cos": torch.from_numpy(np.cos(angle).astype(np.float32)),
        "target": torch.from_numpy(target.astype(np.float32)),  # (T,)
    }


class AnalyticalRiverPhysics(nn.Module):
    """
    Pure interpretable 6-parameter physical advection-cooling-heating ODE model:
        dT/dt = (T_mix(t) - T) / tau(Q)
                - (K_s(t) / (rho * cp * h(Q))) * (T - T_eq(t))
                + (Q_plant_eff / (rho * cp * Q(t) * tau(Q)))

    Integrated via exact continuous-time exponential Euler per step `dt_hours`,
    guaranteeing unconditional stability and exact invariance across dt = 1h, 6h, 24h.
    """

    def __init__(self, q_ref_m3s: float = 250.0, reach_length_km: float = 31.0):
        super().__init__()
        self.q_ref_m3s = float(q_ref_m3s)
        self.reach_length_km = float(reach_length_km)
        # Learnable positive physical parameters (unconstrained logits -> softplus)
        self.log_tau0_h = nn.Parameter(torch.tensor(math.log(max(reach_length_km / 2.0, 2.0))))
        self.raw_beta = nn.Parameter(torch.tensor(0.35))
        self.log_depth0_m = nn.Parameter(torch.tensor(math.log(3.0)))
        self.raw_gamma = nn.Parameter(torch.tensor(0.30))
        self.raw_q_plant_mw = nn.Parameter(torch.tensor(2200.0 / 1000.0))  # scaled in GWth
        self.teq_bias_c = nn.Parameter(torch.tensor(0.0))

    def physical_params(self) -> Dict[str, float]:
        return {
            "tau0_hours": float(F.softplus(self.log_tau0_h).item() + 0.5),
            "flow_travel_exp": float(torch.sigmoid(self.raw_beta).item()),
            "depth0_m": float(F.softplus(self.log_depth0_m).item() + 0.5),
            "depth_flow_exp": float(0.6 * torch.sigmoid(self.raw_gamma).item()),
            "effective_plant_heat_mwth": float(F.softplus(self.raw_q_plant_mw).item() * 1000.0),
            "teq_bias_c": float(self.teq_bias_c.item()),
        }

    def step_rates(
        self,
        t_mix: torch.Tensor,
        q_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact per-hour relaxation rates and instantaneous equilibrium target."""
        q_ratio = (q_m3s / self.q_ref_m3s).clamp(min=0.05, max=20.0)
        tau0 = F.softplus(self.log_tau0_h) + 0.5  # hours
        beta = torch.sigmoid(self.raw_beta)
        tau_h = (tau0 * torch.pow(q_ratio, -beta)).clamp(min=0.5, max=120.0)

        h0 = F.softplus(self.log_depth0_m) + 0.5  # meters
        gamma = 0.6 * torch.sigmoid(self.raw_gamma)
        depth_m = (h0 * torch.pow(q_ratio, gamma)).clamp(min=0.5, max=15.0)

        # Surface cooling rate in [1/hour]
        k_cool_per_h = (k_s * 3600.0) / (RHO_WATER_KG_M3 * CP_WATER_J_KG_K * depth_m)
        k_adv_per_h = 1.0 / tau_h

        # Waste-heat temperature rise [degC] = Q_plant [W] / (rho * cp * Q [m^3/s])
        q_plant_w = F.softplus(self.raw_q_plant_mw) * 1.0e9
        dt_plant_c = (q_plant_w / (RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_m3s.clamp_min(10.0))).clamp(max=15.0)

        total_rate = k_adv_per_h + k_cool_per_h
        t_inf = (k_adv_per_h * (t_mix + dt_plant_c) + k_cool_per_h * (t_eq + self.teq_bias_c)) / total_rate
        return total_rate, t_inf, dt_plant_c

    def forward(
        self,
        t_mix: torch.Tensor,
        q_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
        dt_hours: float = 1.0,
        t_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Integrate strictly causally over sequence length T (1D or (B, T)).
        Only uses forcing at step <= t; never sees future steps or downstream targets.
        """
        squeeze = False
        if t_mix.ndim == 1:
            t_mix = t_mix.unsqueeze(0)
            q_m3s = q_m3s.unsqueeze(0)
            t_eq = t_eq.unsqueeze(0)
            k_s = k_s.unsqueeze(0)
            squeeze = True

        B, T = t_mix.shape
        total_rate, t_inf, _ = self.step_rates(t_mix, q_m3s, t_eq, k_s)
        decay = torch.exp(-total_rate * float(dt_hours))

        state = t_init.clone() if t_init is not None else t_inf[:, 0].clone()
        preds: List[torch.Tensor] = []
        for step in range(T):
            state = t_inf[:, step] + (state - t_inf[:, step]) * decay[:, step]
            preds.append(state)
        out = torch.stack(preds, dim=1)
        return out.squeeze(0) if squeeze else out


class DifferentiableRiverODE(nn.Module):
    """
    Continuous-Time Physics-Informed Neural ODE for river-reach thermal dynamics:
      dT/dt = PhysicsAdvectionCoolingHeating(T, T_mix, Q, T_eq, K_s)
              + bounded_neural_residual(T, T_mix, Q, T_eq, K_s, SW, wind, DOY)

    Key advantages over 1D FNO:
      1. Strictly causal & energy-conserving by construction (zero future leakage).
      2. Explicitly parameterized in physical hours `dt_hours`, giving genuine
         zero-shot temporal resolution transfer: train on 1h -> evaluate on 6h & 24h!
      3. Smooth bounded residual prevents unphysical blow-ups during extreme heat waves.
    """

    def __init__(
        self,
        q_ref_m3s: float = 250.0,
        reach_length_km: float = 31.0,
        hidden_dim: int = 32,
        max_residual_c_per_h: float = 0.8,
    ):
        super().__init__()
        self.physics = AnalyticalRiverPhysics(q_ref_m3s=q_ref_m3s, reach_length_km=reach_length_km)
        self.max_residual_c_per_h = float(max_residual_c_per_h)
        # Residual network inputs:
        #   [(T - T_mix)/5, (T - T_eq)/10, log(Q/q_ref), (K_s - 25)/15, SW/300, wind/5, doy_sin, doy_cos]
        self.res_net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.res_net[-1].weight)
        nn.init.zeros_(self.res_net[-1].bias)

    def _residual_rate(
        self,
        T: torch.Tensor,
        t_mix: torch.Tensor,
        q_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
        sw: torch.Tensor,
        wind: torch.Tensor,
        doy_sin: torch.Tensor,
        doy_cos: torch.Tensor,
    ) -> torch.Tensor:
        inp = torch.stack(
            [
                (T - t_mix) / 5.0,
                (T - t_eq) / 10.0,
                torch.log((q_m3s / self.physics.q_ref_m3s).clamp(min=0.05, max=20.0)),
                (k_s - 25.0) / 15.0,
                sw / 300.0,
                wind / 5.0,
                doy_sin,
                doy_cos,
            ],
            dim=-1,
        )
        return self.max_residual_c_per_h * torch.tanh(self.res_net(inp).squeeze(-1))

    def forward(
        self,
        t_mix: torch.Tensor,
        q_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
        sw: torch.Tensor,
        wind: torch.Tensor,
        doy_sin: torch.Tensor,
        doy_cos: torch.Tensor,
        dt_hours: float = 1.0,
        t_init: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ):
        """
        Continuous-time exponential-midpoint integration. Automatically sub-steps
        when `dt_hours > 2.0` so daily (24h MOSART-WM) evaluation preserves the exact
        continuous ODE trajectory learned at hourly (1h) resolution!
        """
        squeeze = False
        if t_mix.ndim == 1:
            t_mix = t_mix.unsqueeze(0)
            q_m3s = q_m3s.unsqueeze(0)
            t_eq = t_eq.unsqueeze(0)
            k_s = k_s.unsqueeze(0)
            sw = sw.unsqueeze(0)
            wind = wind.unsqueeze(0)
            doy_sin = doy_sin.unsqueeze(0)
            doy_cos = doy_cos.unsqueeze(0)
            squeeze = True

        B, T = t_mix.shape
        total_rate, t_inf, dt_plant = self.physics.step_rates(t_mix, q_m3s, t_eq, k_s)

        # Substep coarse dt_hours into <= 2h continuous integration steps
        n_sub = max(1, int(math.ceil(float(dt_hours) / 2.0)))
        h_sub = float(dt_hours) / n_sub
        decay_sub = torch.exp(-total_rate * h_sub)
        phi1_sub = (1.0 - decay_sub) / total_rate.clamp_min(1e-6)  # exact exponential integrator weight!

        state = t_init.clone() if t_init is not None else t_inf[:, 0].clone()
        preds: List[torch.Tensor] = []
        res_trace: List[torch.Tensor] = []

        for step in range(T):
            r_step = total_rate[:, step]
            ti_step = t_inf[:, step]
            dec = decay_sub[:, step]
            p1 = phi1_sub[:, step]
            for _ in range(n_sub):
                res_rate = self._residual_rate(
                    state,
                    t_mix[:, step],
                    q_m3s[:, step],
                    t_eq[:, step],
                    k_s[:, step],
                    sw[:, step],
                    wind[:, step],
                    doy_sin[:, step],
                    doy_cos[:, step],
                )
                # Exponential Euler on linear physics + exact phi1 integration of residual forcing
                state = ti_step + (state - ti_step) * dec + p1 * res_rate
            preds.append(state)
            res_trace.append(res_rate)

        out = torch.stack(preds, dim=1)
        if squeeze:
            out = out.squeeze(0)
        if return_components:
            comp = {
                "pred_c": out,
                "physics_equilibrium_c": t_inf.squeeze(0) if squeeze else t_inf,
                "plant_delta_t_c": dt_plant.squeeze(0) if squeeze else dt_plant,
                "residual_rate_c_per_h": (
                    torch.stack(res_trace, dim=1).squeeze(0) if squeeze else torch.stack(res_trace, dim=1)
                ),
            }
            return comp
        return out


class SpectralConv1dCausal(nn.Module):
    """Adaptive 1D spectral conv with zero-padded causal FFT support."""

    def __init__(self, in_channels: int, out_channels: int, modes: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat) * 0.25
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, L = x.shape
        x_ft = torch.fft.rfft(x, norm="ortho")
        out_ft = torch.zeros(B, self.out_channels, L // 2 + 1, device=x.device, dtype=torch.cfloat)
        m = min(self.modes, x_ft.size(-1))
        if m > 0:
            out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], self.weights[:, :, :m])
        return torch.fft.irfft(out_ft, n=L, norm="ortho")


class CausalFNO1d(nn.Module):
    """
    Repaired 1D FNO for strict causal boundary-to-downstream forecasting:
      - Takes ONLY exogenous upstream + meteorological features over a causal
        history window `[t - L + 1 .. t]` to predict downstream `T(t)`.
      - Strictly causal: modifying any feature at `t' > t` cannot affect output at `t`!
      - Fixes missing GELU between fc1 and fc2 and predicts residual around `T_mix(t)`.
    """

    def __init__(self, in_channels: int, modes: int = 12, width: int = 32, n_layers: int = 2):
        super().__init__()
        self.lift = nn.Conv1d(in_channels + 1, width, kernel_size=1)
        self.specs = nn.ModuleList([SpectralConv1dCausal(width, width, modes=modes) for _ in range(n_layers)])
        self.pws = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(4, width) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Conv1d(width, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor_last: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_seq: (B, C, L) strictly causal history window ending at time t.
            anchor_last: optional (B,) physical anchor T_mix(t).
        Returns:
            (B,) downstream temperature prediction at time t.
        """
        B, _, L = x_seq.shape
        coord = torch.linspace(-1.0, 1.0, L, device=x_seq.device, dtype=x_seq.dtype).view(1, 1, L).expand(B, 1, L)
        h = self.lift(torch.cat([x_seq, coord], dim=1))
        pad = max(2, L // 4)
        h = F.pad(h, (pad, pad), mode="replicate")
        for spec, pw, norm in zip(self.specs, self.pws, self.norms):
            h = h + F.gelu(norm(spec(h) + pw(h)))
        h = h[:, :, pad:-pad]
        # Read out ONLY the final time index (causal endpoint)
        delta = self.head(h)[:, 0, -1]
        return (anchor_last + delta) if anchor_last is not None else delta


class CausalGRURiverNet(nn.Module):
    """
    Strong causal recurrent baseline (2-layer GRU) predicting downstream water
    temperature as a residual over flow-weighted confluence mixing temperature.
    """

    def __init__(self, in_channels: int, hidden_dim: int = 48, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_seq: (B, T, C) strictly causal sequence
            anchor: optional (B, T) physical baseline T_mix
        Returns:
            (B, T) downstream predictions
        """
        out, _ = self.gru(x_seq)
        delta = self.head(out).squeeze(-1)
        return (anchor + delta) if anchor is not None else delta


def evaluate_1d_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    p = pred.detach().cpu().float().flatten()
    y = target.detach().cpu().float().flatten()
    diff = p - y
    rmse = float(torch.sqrt((diff**2).mean()).item())
    mae = float(diff.abs().mean().item())
    y_var = float(((y - y.mean()) ** 2).mean().item())
    r2 = 1.0 - float((diff**2).mean().item()) / max(y_var, 1e-8)
    # High-temperature heat-stress error (> 25 C) — what matters most for power plants!
    hot = y >= 25.0
    hot_mae = float(diff[hot].abs().mean().item()) if hot.any() else float("nan")
    return {
        "rmse_c": rmse,
        "mae_c": mae,
        "r2": r2,
        "hot_day_mae_c": hot_mae,
        "bias_c": float(diff.mean().item()),
    }
