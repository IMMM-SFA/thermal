"""
0D and 1D cooling-pond thermal models for model-complexity hierarchy assessment
(0D lumped energy balance -> 1D streamline plug-flow / ADE / neural operator -> 2D).

Model ladder implemented here:
  - 0A (`ZeroDSteadyEnergyBalance`): Nonlinear steady Ryan-Harleman 0D energy balance
        with selectable surface wind-function parameterizations.
  - 0B (`ZeroDTransientEnergyBalance`): Exact exponential-Euler 0D transient ODE
        driven by causal hourly ERA5 + NRC/CEMS forcing, with optional diurnal skin model.
  - 0C (`ZeroDScalarMLModel`): Physics-anchored 0D scalar models (Ridge + heteroscedastic
        MLP ensemble) predicting [T_bulk, T_intake_p15, T_hotspot_p95] directly from the
        40-dim forcing vector without any 2D grid.
  - 1A (`OneDAnalyticalPlugFlowModel`): Exact First-Law-conserving 1D analytical NTU
        plug-flow cooling-pond model (closed-loop RC & river-flushed OC) with mixing
        parameter r_mix interpolating smoothly between pure plug-flow and 0D well-mixed.
  - 1B (`OneDTransientADEModel`): Unconditionally stable Danckwerts finite-volume 1D
        Advection-Dispersion-Edinger PDE (steady & transient hourly) with temperature-
        dependent K_s(T(s)) and longitudinal Peclet number Pe.
  - 1C (`ThermalPond1DOperator`): Compact physics-anchored 1D spectral+local FiLM neural
        operator along the outfall-to-intake streamline s in [0, 1] with heteroscedastic
        uncertainty head, projecting cleanly to 2D water masks via geodesic potential phi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal.conus_fleet import ACRES_TO_M2, GPM_TO_M3_S, solve_first_law_pond_equilibrium_general
from thermal.thermodynamics import (
    BOWEN_MMHG_PER_C,
    CP_WATER_J_KG_K,
    HPA_TO_MMHG,
    RHO_WATER_KG_M3,
    STEFAN_BOLTZMANN_W_M2_K4,
    WATER_ALBEDO,
    WATER_EMISSIVITY,
    EdingerSurfaceHeatExchange,
)

RHO_CP_J_M3_K: float = RHO_WATER_KG_M3 * CP_WATER_J_KG_K


# ---------------------------------------------------------------------------
# Physical surface heat-exchange variants (for physics & UQ sensitivity)
# ---------------------------------------------------------------------------

def wind_function_w_m2_mmhg(
    wind_ms: np.ndarray,
    dt_warm_c: Optional[np.ndarray] = None,
    variant: str = "brady",
) -> np.ndarray:
    """
    Evaporative wind function f(w) in W/(m^2 * mmHg) across three standard
    cooling-pond / lake parameterizations:
      - 'brady': Brady, Graves & Geyer (1969): 9.2 + 0.46 * w^2
      - 'ryan_harleman': Ryan, Harleman & Stolzenbach (1974): (3.2 * w + 2.7 * dT^(1/3)) * 0.75006
      - 'sweers_harbeck': Sweers (1976) / Harbeck linear wind form: (4.4 + 1.82 * w) / 0.75006 * 0.75006
                          (equivalently ~5.9 + 2.43 * w in W/(m^2*mmHg))
    """
    w = np.clip(np.asarray(wind_ms, dtype=np.float64), 0.0, 35.0)
    if variant == "brady":
        return 9.2 + 0.46 * (w ** 2)
    if variant == "ryan_harleman":
        dt = np.clip(np.asarray(dt_warm_c, dtype=np.float64), 0.0, 35.0) if dt_warm_c is not None else np.zeros_like(w)
        # Convert W/(m^2*hPa) -> W/(m^2*mmHg) by dividing by HPA_TO_MMHG
        return (3.2 * w + 2.7 * np.power(dt + 0.1, 1.0 / 3.0)) / HPA_TO_MMHG
    if variant == "sweers_harbeck":
        # Sweers (1976): f_hpa = 4.4 + 1.82 * w -> W/(m^2*mmHg) = f_hpa / 0.75006
        return (4.4 + 1.82 * w) / HPA_TO_MMHG
    raise ValueError(f"Unknown wind function variant: {variant!r}")


def compute_edinger_surface_exchange_np(
    air_temp_c: np.ndarray,
    rh_pct: np.ndarray,
    wind_ms: np.ndarray,
    shortwave_wm2: np.ndarray,
    wind_variant: str = "brady",
    k_s_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    NumPy Edinger surface heat exchange returning (T_eq_c, K_s_w_m2_k, wet_bulb_c)
    with selectable wind function and multiplicative K_s scaling for UQ.
    """
    t_a = np.asarray(air_temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 1.0, 100.0)
    w = np.clip(np.asarray(wind_ms, dtype=np.float64), 0.0, 35.0)
    r_sw = np.clip(np.asarray(shortwave_wm2, dtype=np.float64), 0.0, 1400.0)

    # Stull (2011) wet-bulb
    t_wb = (
        t_a * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t_a + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    gamma = np.log(rh / 100.0) + (17.625 * t_a) / (t_a + 243.04)
    t_d = (243.04 * gamma) / (17.625 - gamma)
    t_star = 0.5 * (t_d + t_a)

    es_a = 6.1094 * np.exp((17.625 * t_a) / (t_a + 243.04))
    e_a = es_a * (rh / 100.0)
    es_star = 6.1094 * np.exp((17.625 * t_star) / (t_star + 243.04))
    beta_mmhg = es_star * (17.625 * 243.04) / ((t_star + 243.04) ** 2) * HPA_TO_MMHG

    f_w = wind_function_w_m2_mmhg(w, dt_warm_c=np.zeros_like(w), variant=wind_variant)
    k_lw = 4.0 * WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * ((t_star + 273.15) ** 3)
    eps_air = np.clip(0.605 + 0.048 * np.sqrt(np.maximum(e_a, 0.1)), 0.55, 0.98)
    net_lw_td = WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * (
        eps_air * ((t_a + 273.15) ** 4) - ((t_d + 273.15) ** 4)
    )
    net_sw = (1.0 - WATER_ALBEDO) * r_sw
    sens_td = BOWEN_MMHG_PER_C * f_w * (t_a - t_d)

    k_s = np.clip((k_lw + (beta_mmhg + BOWEN_MMHG_PER_C) * f_w) * float(k_s_scale), 5.0, 140.0)
    t_eq = t_d + (net_sw + net_lw_td + sens_td) / np.maximum(k_lw + (beta_mmhg + BOWEN_MMHG_PER_C) * f_w, 5.0)
    return t_eq.astype(np.float32), k_s.astype(np.float32), t_wb.astype(np.float32)


def nonlinear_ks_eff_np(
    t_water_c: np.ndarray,
    t_air_c: np.ndarray,
    k_s_base_w_m2_k: np.ndarray,
    wind_ms: np.ndarray,
    has_helper_tower: np.ndarray | bool = False,
    k_s_scale: np.ndarray | float = 1.0,
    helper_tower_bonus: float = 1.20,
) -> np.ndarray:
    """Buoyancy- and Clausius-Clapeyron-enhanced surface exchange coefficient K_s_eff(T)."""
    tw = np.asarray(t_water_c, dtype=np.float64)
    ta = np.asarray(t_air_c, dtype=np.float64)
    ks0 = np.asarray(k_s_base_w_m2_k, dtype=np.float64)
    w = np.clip(np.asarray(wind_ms, dtype=np.float64), 0.0, 35.0)

    dt_warm = np.maximum(tw - ta, 0.0)
    es_w = 6.1094 * np.exp((17.625 * tw) / (tw + 243.04))
    beta_w = es_w * (17.625 * 243.04) / ((tw + 243.04) ** 2)
    es_a = 6.1094 * np.exp((17.625 * ta) / (ta + 243.04))
    beta_a = es_a * (17.625 * 243.04) / ((ta + 243.04) ** 2)

    f_w_hpa = (9.2 + 0.46 * (w ** 2)) * HPA_TO_MMHG
    f_buoy_hpa = 2.7 * np.power(dt_warm + 0.1, 1.0 / 3.0) * HPA_TO_MMHG

    ht = np.where(np.asarray(has_helper_tower, dtype=bool), float(helper_tower_bonus), 1.0)
    k_eff = np.clip(ks0 + (beta_w - beta_a) * f_w_hpa + (beta_w + 0.35) * f_buoy_hpa, 12.0, 115.0) * ht * np.asarray(k_s_scale, dtype=np.float64)
    return np.clip(k_eff, 8.0, 160.0)


def estimate_circulation_flow_m3s(
    q_reject_mwth: np.ndarray,
    design_intake_gpm: np.ndarray,
    mean_withdraw_gpm: np.ndarray,
    max_condenser_dt_c: float = 14.0,
    min_condenser_dt_c: float = 3.0,
    default_dt_c: float = 9.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate physical condenser circulation flow Q_circ [m^3/s] and implied
    condenser temperature rise dT_cond [degC].

    EIA-860 `design_intake_gpm` sometimes records makeup water rate rather than
    recirculating condenser flow (yielding unphysical dT > 30 C). We bound Q_circ
    so implied condenser rise stays within physical steam-condenser limits
    [min_condenser_dt_c, max_condenser_dt_c] whenever the plant is rejecting heat.
    """
    q_w = np.maximum(np.asarray(q_reject_mwth, dtype=np.float64), 0.0) * 1.0e6
    q_des = np.maximum(np.asarray(design_intake_gpm, dtype=np.float64), 0.0) * GPM_TO_M3_S
    q_wd = np.maximum(np.asarray(mean_withdraw_gpm, dtype=np.float64), 0.0) * GPM_TO_M3_S

    q_raw = np.where(q_des > 0.5, q_des, np.where(q_wd > 0.5, q_wd, np.maximum(q_w / (RHO_CP_J_M3_K * default_dt_c), 2.0)))
    q_min_phys = q_w / (RHO_CP_J_M3_K * float(max_condenser_dt_c))
    q_max_phys = np.where(q_w > 1.0e5, q_w / (RHO_CP_J_M3_K * float(min_condenser_dt_c)), np.maximum(q_raw, 2.0))
    q_circ = np.where(q_w > 1.0e5, np.clip(q_raw, q_min_phys, np.maximum(q_max_phys, q_min_phys)), np.maximum(q_raw, 2.0))
    q_circ = np.maximum(q_circ, 0.5)
    dt_cond = np.where(q_w > 1.0e5, q_w / (RHO_CP_J_M3_K * q_circ), 0.0)
    return q_circ.astype(np.float64), np.clip(dt_cond, 0.0, float(max_condenser_dt_c)).astype(np.float64)


# ---------------------------------------------------------------------------
# Bidirectional 1D Streamline <-> 2D Pond Coordinate Mapping
# ---------------------------------------------------------------------------

def compute_streamline_coordinate_2d(
    water_mask: np.ndarray,
    flow_potential_phi: Optional[np.ndarray] = None,
    powerhouse_prox: Optional[np.ndarray] = None,
    shore_dist: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Map every water pixel to normalized outfall-to-intake streamline coordinate
    s(x, y) in [0, 1], where s = 0 is the hot outfall and s = 1 is the cool intake.

    - Historical mode (`flow_potential_phi` provided): uses rank/linear mapping of
      geodesic potential phi in [-1, 1] -> s = (1 - phi) / 2, rescaled to [0, 1]
      strictly inside `water_mask`.
    - Zero-shot unseen-plant mode (`flow_potential_phi` is None): builds a physics-
      motivated proxy from EIA-860 powerhouse proximity (higher proximity -> closer
      to outfall s=0) with gentle shore-distance tie-breaking, quantile-mapped to [0, 1].
    """
    w = np.asarray(water_mask, dtype=bool)
    out = np.full(w.shape, 0.5, dtype=np.float32)
    if not w.any():
        return out

    if flow_potential_phi is not None and np.any(np.abs(flow_potential_phi[w]) > 1e-5):
        raw = 0.5 * (1.0 - np.asarray(flow_potential_phi, dtype=np.float64))
        vals = raw[w]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi - lo > 1e-6:
            s_vals = (vals - lo) / (hi - lo)
        else:
            s_vals = np.full_like(vals, 0.5)
        out[w] = np.clip(s_vals, 0.0, 1.0).astype(np.float32)
        return out

    if powerhouse_prox is not None:
        prox = np.asarray(powerhouse_prox, dtype=np.float64)
        sh = np.asarray(shore_dist, dtype=np.float64) if shore_dist is not None else np.zeros_like(prox)
        # Higher proximity -> smaller s (outfall); interior cool water further from powerhouse -> larger s
        score = (1.0 - prox[w]) + 0.05 * sh[w]
        order = np.argsort(score, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(order))
        out[w] = ranks.astype(np.float32)
        return out

    return out


def extract_1d_profile_from_2d(
    field_2d: np.ndarray,
    s_coord_2d: np.ndarray,
    water_mask: np.ndarray,
    n_cells: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bin a 2D water field (H, W) into `n_cells` equal-interval streamline bins
    along s in [0, 1]. Returns (profile_1d (n_cells,), bin_area_frac (n_cells,)).
    Empty bins are linearly interpolated from populated neighbor bins.
    """
    w = np.asarray(water_mask, dtype=bool)
    f = np.asarray(field_2d, dtype=np.float64)
    s = np.clip(np.asarray(s_coord_2d, dtype=np.float64), 0.0, 1.0 - 1e-9)
    if not w.any():
        return np.zeros(n_cells, dtype=np.float32), np.zeros(n_cells, dtype=np.float32)

    s_w = s[w]
    f_w = f[w]
    idx = np.clip((s_w * n_cells).astype(np.int64), 0, n_cells - 1)
    sums = np.bincount(idx, weights=f_w, minlength=n_cells).astype(np.float64)
    cnts = np.bincount(idx, minlength=n_cells).astype(np.float64)
    frac = cnts / max(float(cnts.sum()), 1.0)

    valid = cnts > 0
    prof = np.zeros(n_cells, dtype=np.float64)
    if valid.any():
        centers = (np.arange(n_cells, dtype=np.float64) + 0.5) / n_cells
        prof[valid] = sums[valid] / cnts[valid]
        if not valid.all():
            prof[~valid] = np.interp(centers[~valid], centers[valid], prof[valid])
    return prof.astype(np.float32), frac.astype(np.float32)


def project_1d_profile_to_2d(
    profile_1d: np.ndarray,
    s_coord_2d: np.ndarray,
    water_mask: np.ndarray,
    fill_value: Optional[float] = None,
) -> np.ndarray:
    """
    Interpolate a 1D streamline temperature profile T(s) of shape (n_cells,)
    onto a 2D lake grid using water pixel coordinates s_coord_2d in [0, 1].
    """
    prof = np.asarray(profile_1d, dtype=np.float64)
    n_cells = len(prof)
    centers = (np.arange(n_cells, dtype=np.float64) + 0.5) / n_cells
    w = np.asarray(water_mask, dtype=bool)
    s = np.clip(np.asarray(s_coord_2d, dtype=np.float64), 0.0, 1.0)

    bg = float(np.mean(prof)) if fill_value is None else float(fill_value)
    out = np.full(w.shape, bg, dtype=np.float32)
    if w.any():
        out[w] = np.interp(s[w], centers, prof).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Tier 0: 0D Energy Balance Models (0A Steady, 0B Transient, 0C Scalar ML)
# ---------------------------------------------------------------------------

class ZeroDSteadyEnergyBalance:
    """
    0A: Lumped 0D steady-state nonlinear Ryan-Harleman cooling-pond energy balance.

    Predicts uniform lake temperature T_bulk (and optional empirical intake offset
    T_intake = max(T_bulk - intake_offset_c, T_eq)) with zero site-specific tuning.
    """

    def __init__(
        self,
        effective_area_frac: float = 1.0,
        k_s_scale: float = 1.0,
        helper_tower_bonus: float = 1.20,
        intake_offset_c: float = 0.0,
    ):
        self.effective_area_frac = float(effective_area_frac)
        self.k_s_scale = float(k_s_scale)
        self.helper_tower_bonus = float(helper_tower_bonus)
        self.intake_offset_c = float(intake_offset_c)

    def predict_batch(
        self,
        t_air_c: np.ndarray,
        t_eq_c: np.ndarray,
        k_s_base: np.ndarray,
        wind_ms: np.ndarray,
        q_reject_mwth: np.ndarray,
        pond_area_m2: np.ndarray,
        is_once_through: np.ndarray,
        mean_withdraw_gpm: np.ndarray,
        mean_discharge_gpm: np.ndarray,
        river_flush_frac: np.ndarray,
        has_helper_tower: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        t_air = np.asarray(t_air_c, dtype=np.float64)
        t_eq = np.asarray(t_eq_c, dtype=np.float64)
        ks0 = np.asarray(k_s_base, dtype=np.float64)
        w = np.asarray(wind_ms, dtype=np.float64)
        q_w = np.maximum(np.asarray(q_reject_mwth, dtype=np.float64), 0.0) * 1.0e6
        area = np.maximum(np.asarray(pond_area_m2, dtype=np.float64) * self.effective_area_frac, 5.0e4)
        is_oc = np.asarray(is_once_through, dtype=bool)
        q_wd = np.maximum(np.asarray(mean_withdraw_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.5)
        q_dis = np.maximum(np.asarray(mean_discharge_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.0)
        flush = np.clip(np.asarray(river_flush_frac, dtype=np.float64), 0.0, 0.98)
        ht = np.asarray(has_helper_tower, dtype=bool)

        t_lake = t_eq + 4.0
        k_eff = ks0.copy()
        for _ in range(12):
            k_eff = nonlinear_ks_eff_np(
                t_lake, t_air, ks0, w,
                has_helper_tower=ht, k_s_scale=self.k_s_scale,
                helper_tower_bonus=self.helper_tower_bonus,
            )
            # OC branch
            c_riv = RHO_CP_J_M3_K * np.maximum(q_wd, 3.0)
            ntu = (k_eff * area) / c_riv
            plug_frac = (1.0 - np.exp(-np.minimum(ntu, 50.0))) / np.maximum(ntu, 1e-4)
            dt_oc = np.clip((q_w / (c_riv + k_eff * area)) * plug_frac * (1.0 - 0.85 * flush), 0.0, 18.0)

            # RC branch
            c_bd = RHO_CP_J_M3_K * q_dis
            dt_rc = np.clip(q_w / np.maximum(k_eff * area + c_bd, 1.0), 0.0, 20.0)

            dt_boost = np.where(is_oc, dt_oc, dt_rc)
            t_new = np.clip(t_eq + dt_boost, 0.5, 48.0)
            t_lake = 0.5 * t_lake + 0.5 * t_new

        t_intake = np.maximum(t_lake - self.intake_offset_c, t_eq)
        t_hotspot = t_lake + self.intake_offset_c
        return {
            "t_bulk_c": t_lake.astype(np.float32),
            "t_intake_c": t_intake.astype(np.float32),
            "t_hotspot_c": t_hotspot.astype(np.float32),
            "k_s_eff": k_eff.astype(np.float32),
        }


class ZeroDTransientEnergyBalance:
    """
    0B: Exact exponential-Euler transient 0D cooling-pond ODE integrated over causal
    hourly ERA5 meteorology + hourly CEMS / daily NRC / monthly EIA heat rejection.

    Captures true pond thermal inertia tau_k = rho*cp*D*A / (K_s*A + rho*cp*Q_flush)
    without requiring an arbitrary fixed 72h rolling average.
    """

    def __init__(
        self,
        effective_area_frac: float = 1.0,
        k_s_scale: float = 1.0,
        helper_tower_bonus: float = 1.20,
        dt_hours: float = 1.0,
    ):
        self.effective_area_frac = float(effective_area_frac)
        self.k_s_scale = float(k_s_scale)
        self.helper_tower_bonus = float(helper_tower_bonus)
        self.dt_hours = float(dt_hours)

    def integrate_histories(
        self,
        t_air_seq: np.ndarray,      # (N, L)
        t_eq_seq: np.ndarray,       # (N, L)
        k_s_seq: np.ndarray,        # (N, L)
        wind_seq: np.ndarray,       # (N, L)
        q_reject_seq: np.ndarray,   # (N, L) MWth
        pond_area_m2: np.ndarray,   # (N,)
        pond_depth_m: np.ndarray,   # (N,)
        is_once_through: np.ndarray,
        mean_withdraw_gpm: np.ndarray,
        mean_discharge_gpm: np.ndarray,
        river_flush_frac: np.ndarray,
        has_helper_tower: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Vectorized hourly exponential-Euler integration across N scenes x L hours."""
        n, L = t_air_seq.shape
        area = np.maximum(np.asarray(pond_area_m2, dtype=np.float64) * self.effective_area_frac, 5.0e4)
        depth = np.clip(np.asarray(pond_depth_m, dtype=np.float64), 1.5, 18.0)
        is_oc = np.asarray(is_once_through, dtype=bool)
        q_wd = np.maximum(np.asarray(mean_withdraw_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.5)
        q_dis = np.maximum(np.asarray(mean_discharge_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.0)
        flush = np.clip(np.asarray(river_flush_frac, dtype=np.float64), 0.0, 0.98)
        ht = np.asarray(has_helper_tower, dtype=bool)

        # Initialize from steady equilibrium of the earliest 24h mean of the spinup window
        init_len = min(24, L)
        steady0 = ZeroDSteadyEnergyBalance(
            effective_area_frac=self.effective_area_frac,
            k_s_scale=self.k_s_scale,
            helper_tower_bonus=self.helper_tower_bonus,
        ).predict_batch(
            t_air_seq[:, :init_len].mean(axis=1),
            t_eq_seq[:, :init_len].mean(axis=1),
            k_s_seq[:, :init_len].mean(axis=1),
            wind_seq[:, :init_len].mean(axis=1),
            q_reject_seq[:, :init_len].mean(axis=1),
            pond_area_m2, is_oc, mean_withdraw_gpm, mean_discharge_gpm, flush, ht,
        )
        t_pond = steady0["t_bulk_c"].astype(np.float64)
        heat_cap_j_k = RHO_CP_J_M3_K * depth * area
        dt_sec = self.dt_hours * 3600.0
        c_riv = RHO_CP_J_M3_K * np.maximum(q_wd, 3.0)
        c_bd = RHO_CP_J_M3_K * q_dis
        k_eff = steady0["k_s_eff"].astype(np.float64)

        for step in range(L):
            ta = t_air_seq[:, step]
            te = t_eq_seq[:, step]
            ks0 = k_s_seq[:, step]
            w = wind_seq[:, step]
            qw = np.maximum(q_reject_seq[:, step], 0.0) * 1.0e6

            k_eff = nonlinear_ks_eff_np(
                t_pond, ta, ks0, w,
                has_helper_tower=ht, k_s_scale=self.k_s_scale,
                helper_tower_bonus=self.helper_tower_bonus,
            )
            # Instantaneous steady target & effective thermal sink
            ntu = (k_eff * area) / c_riv
            plug_frac = (1.0 - np.exp(-np.minimum(ntu, 50.0))) / np.maximum(ntu, 1e-4)
            dt_oc = np.clip((qw / (c_riv + k_eff * area)) * plug_frac * (1.0 - 0.85 * flush), 0.0, 18.0)
            sink_rc = k_eff * area + c_bd
            dt_rc = np.clip(qw / np.maximum(sink_rc, 1.0), 0.0, 20.0)
            t_ss = np.clip(te + np.where(is_oc, dt_oc, dt_rc), 0.5, 48.0)

            sink_eff = np.where(is_oc, k_eff * area + c_riv * np.maximum(flush, 0.15), sink_rc)
            tau_sec = np.clip(heat_cap_j_k / np.maximum(sink_eff, 1.0), 6.0 * 3600.0, 30.0 * 86400.0)
            decay = np.exp(-dt_sec / tau_sec)
            t_pond = t_ss + (t_pond - t_ss) * decay

        return {
            "t_bulk_c": t_pond.astype(np.float32),
            "t_intake_c": t_pond.astype(np.float32),
            "t_hotspot_c": t_pond.astype(np.float32),
            "k_s_eff": k_eff.astype(np.float32),
        }


class ZeroDScalarHeteroscedasticMLP(nn.Module):
    """
    0C: Lightweight physics-anchored 0D scalar MLP predicting mean and log-std
    for [T_bulk_mean, T_intake_p15, T_hotspot_p95] directly from the 40-dim forcing
    vector (zero 2D spatial grid).
    """

    def __init__(self, forcing_dim: int = 40, hidden_dim: int = 64, n_targets: int = 3, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(forcing_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head_mean = nn.Linear(hidden_dim, n_targets)
        self.head_log_std = nn.Linear(hidden_dim, n_targets)
        # Initialize close to anchor + ~1.5 C scale
        nn.init.zeros_(self.head_mean.weight)
        nn.init.zeros_(self.head_mean.bias)
        nn.init.zeros_(self.head_log_std.weight)
        nn.init.constant_(self.head_log_std.bias, 0.4)

    def forward(
        self,
        forcing: torch.Tensor,
        anchor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        forcing : (B, F) standardized forcing scalars
        anchor  : (B, 1) or (B, 3) physical 0D bulk anchor temperature (degC)
        """
        h = self.net(forcing)
        delta = self.head_mean(h)
        log_std = torch.clamp(self.head_log_std(h), min=-1.5, max=2.5)
        if anchor.ndim == 1:
            anchor = anchor.unsqueeze(-1)
        if anchor.shape[-1] == 1 and delta.shape[-1] > 1:
            anchor = anchor.expand_as(delta)
        mean = anchor + delta
        std = torch.exp(log_std)
        return mean, std


# ---------------------------------------------------------------------------
# Tier 1: 1D Streamline Cooling-Pond Models (1A Analytical, 1B ADE, 1C 1D-NO)
# ---------------------------------------------------------------------------

class OneDAnalyticalPlugFlowModel:
    """
    1A: Analytical 1D plug-flow cooling-pond model (Ryan & Harleman 1974 NTU theory)
    along normalized outfall-to-intake streamline coordinate s in [0, 1].

    For constant K_s and closed-loop recirculation (f_flush = 0):
      T_in  = T_eq + dT_cond / (exp(NTU) - 1)
      T_out = T_in + dT_cond
      T(s)  = T_eq + (T_out - T_eq) * exp(-NTU * s)
    which satisfies exact First-Law conservation: mean_s(T(s)) == T_0D = T_eq + Q/(K_s*A).

    Blending with mixing parameter r_mix in [0, 1]:
      T_mix(s) = (1 - r_mix) * T_plug(s) + r_mix * T_mean
    preserves exact First-Law bulk conservation while interpolating smoothly from
    pure plug-flow (r_mix = 0) to completely mixed 0D (r_mix = 1).
    """

    def __init__(
        self,
        n_cells: int = 24,
        effective_area_frac: float = 1.0,
        r_mix_rc: float = 0.30,
        r_mix_oc: float = 0.35,
        k_s_scale: float = 1.0,
        helper_tower_bonus: float = 1.20,
    ):
        self.n_cells = int(n_cells)
        self.effective_area_frac = float(effective_area_frac)
        self.r_mix_rc = float(np.clip(r_mix_rc, 0.0, 1.0))
        self.r_mix_oc = float(np.clip(r_mix_oc, 0.0, 1.0))
        self.k_s_scale = float(k_s_scale)
        self.helper_tower_bonus = float(helper_tower_bonus)

    def predict_batch(
        self,
        t_air_c: np.ndarray,
        t_eq_c: np.ndarray,
        k_s_base: np.ndarray,
        wind_ms: np.ndarray,
        q_reject_mwth: np.ndarray,
        pond_area_m2: np.ndarray,
        is_once_through: np.ndarray,
        design_intake_gpm: np.ndarray,
        mean_withdraw_gpm: np.ndarray,
        mean_discharge_gpm: np.ndarray,
        river_flush_frac: np.ndarray,
        has_helper_tower: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        t_air = np.asarray(t_air_c, dtype=np.float64)
        t_eq = np.asarray(t_eq_c, dtype=np.float64)
        ks0 = np.asarray(k_s_base, dtype=np.float64)
        w = np.asarray(wind_ms, dtype=np.float64)
        q_mwth = np.maximum(np.asarray(q_reject_mwth, dtype=np.float64), 0.0)
        area = np.maximum(np.asarray(pond_area_m2, dtype=np.float64) * self.effective_area_frac, 5.0e4)
        is_oc = np.asarray(is_once_through, dtype=bool)
        q_dis = np.maximum(np.asarray(mean_discharge_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.0)
        flush_raw = np.clip(np.asarray(river_flush_frac, dtype=np.float64), 0.0, 0.98)
        ht = np.asarray(has_helper_tower, dtype=bool)

        q_circ, dt_cond = estimate_circulation_flow_m3s(q_mwth, design_intake_gpm, mean_withdraw_gpm)
        # Effective flushing fraction entering the pond loop
        f_bd = np.clip(q_dis / np.maximum(q_circ, 0.5), 0.0, 0.50)
        f_flush = np.where(is_oc, np.clip(0.85 * np.maximum(flush_raw, 0.25), 0.0, 0.95), f_bd)

        # Iterative nonlinear K_s(T_bulk) solution
        t_bulk = t_eq + 3.0
        k_eff = ks0.copy()
        for _ in range(10):
            k_eff = nonlinear_ks_eff_np(
                t_bulk, t_air, ks0, w,
                has_helper_tower=ht, k_s_scale=self.k_s_scale,
                helper_tower_bonus=self.helper_tower_bonus,
            )
            ntu = np.clip((k_eff * area) / np.maximum(RHO_CP_J_M3_K * q_circ, 1.0), 1e-4, 30.0)
            exp_m = np.exp(-ntu)
            recirc = 1.0 - f_flush
            # Closed-form return temperature at s=1 (intake end before mixing with ambient makeup)
            dt_end = (recirc * dt_cond * exp_m) / np.maximum(1.0 - recirc * exp_m, 1e-6)
            dt_out = dt_end + dt_cond
            # Exact spatial mean of exponential profile over s in [0, 1]
            dt_mean = dt_out * (1.0 - exp_m) / ntu
            t_new = np.clip(t_eq + dt_mean, 0.5, 48.0)
            t_bulk = 0.5 * t_bulk + 0.5 * t_new

        # Final profile on cell centers s_j in (0, 1)
        ntu = np.clip((k_eff * area) / np.maximum(RHO_CP_J_M3_K * q_circ, 1.0), 1e-4, 30.0)
        exp_m = np.exp(-ntu)
        recirc = 1.0 - f_flush
        # Cap mean bulk warming to physical 20 C ceiling (prevents 8-acre tower blowdown ponds exploding)
        dt_end_raw = (recirc * dt_cond * exp_m) / np.maximum(1.0 - recirc * exp_m, 1e-6)
        dt_mean_raw = (dt_end_raw + dt_cond) * (1.0 - exp_m) / ntu
        cap_scale = np.where(dt_mean_raw > 20.0, 20.0 / np.maximum(dt_mean_raw, 1e-6), 1.0)
        dt_cond_eff = dt_cond * cap_scale
        dt_end = dt_end_raw * cap_scale
        dt_out = dt_end + dt_cond_eff
        dt_mean = dt_out * (1.0 - exp_m) / ntu

        s_centers = (np.arange(self.n_cells, dtype=np.float64) + 0.5) / self.n_cells  # (Ns,)
        dt_plug_s = dt_out[:, None] * np.exp(-ntu[:, None] * s_centers[None, :])  # (N, Ns)
        r_mix = np.where(is_oc, self.r_mix_oc, self.r_mix_rc)[:, None]
        profile_s = np.clip(t_eq[:, None] + (1.0 - r_mix) * dt_plug_s + r_mix * dt_mean[:, None], 0.5, 48.0)

        # Intake (cool 15th percentile / near s=0.85-1.0) & Outfall hotspot (95th percentile / near s=0.05)
        t_bulk_out = profile_s.mean(axis=1)
        t_intake = np.percentile(profile_s, 15.0, axis=1)
        t_hotspot = np.percentile(profile_s, 95.0, axis=1)

        return {
            "profile_1d": profile_s.astype(np.float32),
            "t_bulk_c": t_bulk_out.astype(np.float32),
            "t_intake_c": t_intake.astype(np.float32),
            "t_hotspot_c": t_hotspot.astype(np.float32),
            "ntu": ntu.astype(np.float32),
            "dt_cond_c": dt_cond.astype(np.float32),
            "k_s_eff": k_eff.astype(np.float32),
        }


class OneDTransientADEModel:
    """
    1B: Unconditionally stable Danckwerts finite-volume 1D Advection-Dispersion-Edinger
    cooling-pond PDE along normalized channel coordinate s in [0, 1]:

        dT/dt + (1/tau_res) dT/ds = (1/(Pe * tau_res)) d^2T/ds^2 - (K_s(T)/(rho*cp*D)) (T - T_eq)

    with closed-loop / river-flushed condenser boundary condition at s = 0:
        T_inlet = (1 - f_flush) * T(s=1) + f_flush * T_eq + dT_cond

    Properties:
      - Exact discrete First-Law conservation for constant K_s at any Pe > 0 and any n_cells.
      - Captures nonlinear Ryan-Harleman spatial K_s(T(s)) enhancement near hot outfall.
      - Bridges completely mixed 0D (Pe -> 0) and pure 1D plug-flow (Pe -> inf).
      - Solves both steady-state (`solve_steady`) and hourly transient (`integrate_histories`).
    """

    def __init__(
        self,
        n_cells: int = 24,
        peclet_rc: float = 4.0,
        peclet_oc: float = 6.0,
        effective_area_frac: float = 1.0,
        k_s_scale: float = 1.0,
        helper_tower_bonus: float = 1.20,
        dt_hours: float = 1.0,
    ):
        self.n_cells = int(n_cells)
        self.peclet_rc = float(peclet_rc)
        self.peclet_oc = float(peclet_oc)
        self.effective_area_frac = float(effective_area_frac)
        self.k_s_scale = float(k_s_scale)
        self.helper_tower_bonus = float(helper_tower_bonus)
        self.dt_hours = float(dt_hours)

    def _assemble_steady_matrix_and_rhs(
        self,
        t_eq: np.ndarray,       # (N,)
        ntu_s: np.ndarray,      # (N, Ns) = K_s(T_j) * A / (rho*cp*Q_circ)
        dt_cond: np.ndarray,    # (N,)
        f_flush: np.ndarray,    # (N,)
        pe: np.ndarray,         # (N,)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assemble steady-state Danckwerts finite-volume system A @ T = b where:
          u* = 1 (dimensionless advection velocity), D* = 1 / Pe,
          reaction rate per unit s = NTU_j = K_s(T_j) * A / (rho * cp * Q_circ).
        """
        n, ns = ntu_s.shape
        ds = 1.0 / ns
        inv_ds = float(ns)
        diff_c = 1.0 / (np.maximum(pe, 1e-3) * (ds ** 2))  # (N,)

        A = np.zeros((n, ns, ns), dtype=np.float64)
        b = ntu_s * t_eq[:, None]

        idx = np.arange(ns)
        # Diagonal: advection out (+1/ds) + reaction (+NTU_j)
        A[:, idx, idx] += inv_ds + ntu_s
        # Interior upwind advection from j-1 -> j
        A[:, idx[1:], idx[:-1]] -= inv_ds
        # Interior diffusion across internal faces (Danckwerts: zero diffusive flux at s=0 and s=1)
        A[:, idx[:-1], idx[:-1]] += diff_c[:, None]
        A[:, idx[:-1], idx[1:]] -= diff_c[:, None]
        A[:, idx[1:], idx[1:]] += diff_c[:, None]
        A[:, idx[1:], idx[:-1]] -= diff_c[:, None]

        # Inlet advective boundary condition at cell 0:
        #   F_{-1/2} = (1/ds) * ((1 - f_flush) * T_{ns-1} + f_flush * T_eq + dT_cond)
        A[:, 0, ns - 1] -= inv_ds * (1.0 - f_flush)
        b[:, 0] += inv_ds * (f_flush * t_eq + dt_cond)
        return A, b

    def solve_steady(
        self,
        t_air_c: np.ndarray,
        t_eq_c: np.ndarray,
        k_s_base: np.ndarray,
        wind_ms: np.ndarray,
        q_reject_mwth: np.ndarray,
        pond_area_m2: np.ndarray,
        is_once_through: np.ndarray,
        design_intake_gpm: np.ndarray,
        mean_withdraw_gpm: np.ndarray,
        mean_discharge_gpm: np.ndarray,
        river_flush_frac: np.ndarray,
        has_helper_tower: np.ndarray,
        n_picard: int = 8,
        constant_ks_override: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        t_air = np.asarray(t_air_c, dtype=np.float64)
        t_eq = np.asarray(t_eq_c, dtype=np.float64)
        ks0 = np.asarray(k_s_base, dtype=np.float64)
        w = np.asarray(wind_ms, dtype=np.float64)
        q_mwth = np.maximum(np.asarray(q_reject_mwth, dtype=np.float64), 0.0)
        area = np.maximum(np.asarray(pond_area_m2, dtype=np.float64) * self.effective_area_frac, 5.0e4)
        is_oc = np.asarray(is_once_through, dtype=bool)
        q_dis = np.maximum(np.asarray(mean_discharge_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.0)
        flush_raw = np.clip(np.asarray(river_flush_frac, dtype=np.float64), 0.0, 0.98)
        ht = np.asarray(has_helper_tower, dtype=bool)

        q_circ, dt_cond = estimate_circulation_flow_m3s(q_mwth, design_intake_gpm, mean_withdraw_gpm)
        f_bd = np.clip(q_dis / np.maximum(q_circ, 0.5), 0.0, 0.50)
        f_flush = np.where(is_oc, np.clip(0.85 * np.maximum(flush_raw, 0.25), 0.0, 0.95), f_bd)
        pe = np.where(is_oc, self.peclet_oc, self.peclet_rc).astype(np.float64)

        n = len(t_eq)
        T = np.broadcast_to((t_eq + 3.0)[:, None], (n, self.n_cells)).copy()
        iters = 1 if constant_ks_override is not None else int(n_picard)
        k_eff_s = np.broadcast_to(ks0[:, None], (n, self.n_cells)).copy()

        for _ in range(iters):
            if constant_ks_override is not None:
                k_eff_s = np.broadcast_to(
                    np.asarray(constant_ks_override, dtype=np.float64)[:, None], (n, self.n_cells)
                )
            else:
                k_eff_s = nonlinear_ks_eff_np(
                    T, t_air[:, None], ks0[:, None], w[:, None],
                    has_helper_tower=ht[:, None], k_s_scale=self.k_s_scale,
                    helper_tower_bonus=self.helper_tower_bonus,
                )
            ntu_s = (k_eff_s * area[:, None]) / np.maximum(RHO_CP_J_M3_K * q_circ[:, None], 1.0)
            if constant_ks_override is None:
                # Cap effective condenser rise so steady bulk excess <= 20 C (matching 0A/0B on tiny tower blowdown ponds)
                max_dt_cond = 20.0 * (ntu_s.mean(axis=1) + f_flush)
                dt_cond_eff = np.minimum(dt_cond, max_dt_cond)
            else:
                dt_cond_eff = dt_cond
            A, b = self._assemble_steady_matrix_and_rhs(t_eq, ntu_s, dt_cond_eff, f_flush, pe)
            T_new = np.linalg.solve(A, b[..., None])[..., 0]
            if constant_ks_override is None:
                T_new = np.clip(T_new, 0.5, 48.0)
                T = 0.5 * T + 0.5 * T_new
            else:
                T = T_new

        return {
            "profile_1d": T.astype(np.float32),
            "t_bulk_c": T.mean(axis=1).astype(np.float32),
            "t_intake_c": np.percentile(T, 15.0, axis=1).astype(np.float32),
            "t_hotspot_c": np.percentile(T, 95.0, axis=1).astype(np.float32),
            "k_s_eff": k_eff_s.mean(axis=1).astype(np.float32),
        }

    def integrate_histories(
        self,
        t_air_seq: np.ndarray,      # (N, L)
        t_eq_seq: np.ndarray,       # (N, L)
        k_s_seq: np.ndarray,        # (N, L)
        wind_seq: np.ndarray,       # (N, L)
        q_reject_seq: np.ndarray,   # (N, L)
        pond_area_m2: np.ndarray,
        pond_depth_m: np.ndarray,
        is_once_through: np.ndarray,
        design_intake_gpm: np.ndarray,
        mean_withdraw_gpm: np.ndarray,
        mean_discharge_gpm: np.ndarray,
        river_flush_frac: np.ndarray,
        has_helper_tower: np.ndarray,
        stride_hours: int = 3,
    ) -> Dict[str, np.ndarray]:
        """
        Implicit backward-Euler integration of the 1D-ADE PDE over causal hourly
        forcing histories (using stride_hours=3h block-averaged steps for fast,
        unconditionally stable marching across thousands of scenes).
        """
        n, L = t_air_seq.shape
        st = max(int(stride_hours), 1)
        n_steps = L // st
        # Trim oldest remainder so the last step ends exactly at overpass time
        off = L - n_steps * st
        ta_b = t_air_seq[:, off:].reshape(n, n_steps, st).mean(axis=2)
        te_b = t_eq_seq[:, off:].reshape(n, n_steps, st).mean(axis=2)
        ks_b = k_s_seq[:, off:].reshape(n, n_steps, st).mean(axis=2)
        w_b = wind_seq[:, off:].reshape(n, n_steps, st).mean(axis=2)
        q_b = q_reject_seq[:, off:].reshape(n, n_steps, st).mean(axis=2)

        area = np.maximum(np.asarray(pond_area_m2, dtype=np.float64) * self.effective_area_frac, 5.0e4)
        depth = np.clip(np.asarray(pond_depth_m, dtype=np.float64), 1.5, 18.0)
        is_oc = np.asarray(is_once_through, dtype=bool)
        q_dis = np.maximum(np.asarray(mean_discharge_gpm, dtype=np.float64) * GPM_TO_M3_S, 0.0)
        flush_raw = np.clip(np.asarray(river_flush_frac, dtype=np.float64), 0.0, 0.98)
        ht = np.asarray(has_helper_tower, dtype=bool)
        pe = np.where(is_oc, self.peclet_oc, self.peclet_rc).astype(np.float64)

        # Initialize from steady 1D-ADE at start of history
        init_steps = min(max(24 // st, 1), n_steps)
        init_res = self.solve_steady(
            ta_b[:, :init_steps].mean(axis=1),
            te_b[:, :init_steps].mean(axis=1),
            ks_b[:, :init_steps].mean(axis=1),
            w_b[:, :init_steps].mean(axis=1),
            q_b[:, :init_steps].mean(axis=1),
            pond_area_m2, is_oc, design_intake_gpm, mean_withdraw_gpm,
            mean_discharge_gpm, flush_raw, ht, n_picard=6,
        )
        T = init_res["profile_1d"].astype(np.float64)
        vol = depth * area  # m^3
        dt_sec = float(st) * self.dt_hours * 3600.0
        eye_ns = np.eye(self.n_cells, dtype=np.float64)[None, :, :]
        k_eff_s = np.broadcast_to(init_res["k_s_eff"][:, None], (n, self.n_cells)).astype(np.float64)

        for k in range(n_steps):
            ta = ta_b[:, k]
            te = te_b[:, k]
            ks0 = ks_b[:, k]
            w = w_b[:, k]
            qm = q_b[:, k]

            q_circ, dt_cond = estimate_circulation_flow_m3s(qm, design_intake_gpm, mean_withdraw_gpm)
            f_bd = np.clip(q_dis / np.maximum(q_circ, 0.5), 0.0, 0.50)
            f_flush = np.where(is_oc, np.clip(0.85 * np.maximum(flush_raw, 0.25), 0.0, 0.95), f_bd)

            tau_res = np.clip(vol / np.maximum(q_circ, 0.5), 1800.0, 60.0 * 86400.0)
            cfl_ratio = dt_sec / tau_res  # dimensionless step dt / tau_res

            k_eff_s = nonlinear_ks_eff_np(
                T, ta[:, None], ks0[:, None], w[:, None],
                has_helper_tower=ht[:, None], k_s_scale=self.k_s_scale,
                helper_tower_bonus=self.helper_tower_bonus,
            )
            ntu_s = (k_eff_s * area[:, None]) / np.maximum(RHO_CP_J_M3_K * q_circ[:, None], 1.0)
            max_dt_cond = 20.0 * (ntu_s.mean(axis=1) + f_flush)
            dt_cond_eff = np.minimum(dt_cond, max_dt_cond)
            A_ss, b_ss = self._assemble_steady_matrix_and_rhs(te, ntu_s, dt_cond_eff, f_flush, pe)
            # Backward Euler: (I + (dt/tau_res) * A_ss) T^{k+1} = T^k + (dt/tau_res) * b_ss
            M = eye_ns + cfl_ratio[:, None, None] * A_ss
            rhs = T + cfl_ratio[:, None] * b_ss
            T = np.clip(np.linalg.solve(M, rhs[..., None])[..., 0], 0.5, 48.0)

        return {
            "profile_1d": T.astype(np.float32),
            "t_bulk_c": T.mean(axis=1).astype(np.float32),
            "t_intake_c": np.percentile(T, 15.0, axis=1).astype(np.float32),
            "t_hotspot_c": np.percentile(T, 95.0, axis=1).astype(np.float32),
            "k_s_eff": k_eff_s.mean(axis=1).astype(np.float32),
        }


# ---------------------------------------------------------------------------
# Tier 1C: Physics-Anchored 1D Neural Operator (Spectral + Local + FiLM + UQ)
# ---------------------------------------------------------------------------

class _SpectralConv1d(nn.Module):
    """Reflect-padded 1D spectral convolution with adaptive mode clamping."""

    def __init__(self, width: int, modes: int = 8):
        super().__init__()
        self.width = width
        self.modes = modes
        scale = 1.0 / (width * np.sqrt(modes))
        self.weight = nn.Parameter(
            torch.complex(
                scale * torch.randn(width, width, modes),
                scale * torch.randn(width, width, modes),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        L = x.shape[-1]
        pad = max(1, L // 6)
        xp = F.pad(x, (pad, pad), mode="reflect")
        Lp = xp.shape[-1]
        x_ft = torch.fft.rfft(xp, dim=-1)
        m = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :, :m] = torch.einsum("bix,iox->box", x_ft[:, :, :m], self.weight[:, :, :m])
        y = torch.fft.irfft(out_ft, n=Lp, dim=-1)
        return y[:, :, pad : pad + L]


class _ThermalPond1DBlock(nn.Module):
    def __init__(self, width: int, forcing_dim: int, modes: int = 8):
        super().__init__()
        self.spec = _SpectralConv1d(width, modes=modes)
        self.loc_dw = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width, padding_mode="replicate")
        self.loc_pw = nn.Conv1d(width, width, kernel_size=1)
        self.skip = nn.Conv1d(width, width, kernel_size=1)
        self.mix_logit = nn.Parameter(torch.zeros(1, width, 1))
        self.norm = nn.GroupNorm(4, width)
        self.film = nn.Sequential(
            nn.Linear(forcing_dim, width),
            nn.GELU(),
            nn.Linear(width, 2 * width),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        h_spec = self.spec(x)
        h_loc = self.loc_pw(F.gelu(self.loc_dw(x)))
        alpha = torch.sigmoid(self.mix_logit)
        h = self.norm(alpha * h_spec + (1.0 - alpha) * h_loc + self.skip(x))
        gb = self.film(forcing).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        return x + F.gelu(h)


class ThermalPond1DOperator(nn.Module):
    """
    1C: Physics-informed 1D streamline neural operator mirroring 2D `ThermalPondOperator`
    along the 1D outfall-to-intake coordinate s in [0, 1].

    Outputs both mean profile T_hat(s) = anchor(s) + delta_T(s) and heteroscedastic
    predictive uncertainty sigma(s) > 0 for direct epistemic + aleatoric UQ.
    """

    def __init__(
        self,
        in_channels: int = 5,
        forcing_dim: int = 40,
        modes: int = 8,
        width: int = 24,
        n_layers: int = 3,
    ):
        super().__init__()
        self.lift = nn.Conv1d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([_ThermalPond1DBlock(width, forcing_dim, modes=modes) for _ in range(n_layers)])
        self.head_mean = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width, 1, kernel_size=1),
        )
        self.head_log_std = nn.Sequential(
            nn.Conv1d(width, width // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(width // 2, 1, kernel_size=1),
        )
        nn.init.zeros_(self.head_mean[-1].weight)
        nn.init.zeros_(self.head_mean[-1].bias)
        nn.init.zeros_(self.head_log_std[-1].weight)
        nn.init.constant_(self.head_log_std[-1].bias, 0.4)

    def forward(
        self,
        spatial_1d: torch.Tensor,  # (B, C_in, Ns)
        forcing: torch.Tensor,     # (B, F)
        anchor_1d: torch.Tensor,   # (B, 1, Ns)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.lift(spatial_1d)
        for blk in self.blocks:
            h = blk(h, forcing)
        delta = self.head_mean(h)
        log_std = torch.clamp(self.head_log_std(h), min=-1.5, max=2.5)
        return anchor_1d + delta, torch.exp(log_std)


# ---------------------------------------------------------------------------
# Causal Hourly History Loader for CONUS Overpasses (feeds 0B and 1B)
# ---------------------------------------------------------------------------

def extract_causal_hourly_histories(
    df: pd.DataFrame,
    data_dir: Path = Path("data/conus_cooling_ponds"),
    raw_dir: Path = Path("data/archive/raw"),
    history_hours: int = 336,
) -> Dict[str, np.ndarray]:
    """
    Extract strictly causal `history_hours` (default 14 days = 336h) hourly forcing
    arrays ending at each scene's overpass timestamp `t <= t_overpass`:
      - t_air_seq, t_eq_seq, k_s_seq, wind_seq, q_reject_seq: shape (N, history_hours)

    Uses archived ERA5 hourly Parquet + pond-linked hourly EPA CAMD CEMS (for fossil
    complexes, with EIA monthly scaling matching `thermal/cems.py` hybrid mode) +
    U.S. NRC daily reactor power (for nuclear complexes) + monthly EIA-923 fallback.
    """
    n = len(df)
    L = int(history_hours)
    t_air_seq = np.zeros((n, L), dtype=np.float32)
    t_eq_seq = np.zeros((n, L), dtype=np.float32)
    k_s_seq = np.zeros((n, L), dtype=np.float32)
    wind_seq = np.zeros((n, L), dtype=np.float32)
    q_rej_seq = np.zeros((n, L), dtype=np.float32)

    era_dir = Path(raw_dir) / "era5_hourly"
    cems_dir = Path(raw_dir) / "epacems_hourly"

    # Load NRC daily power & EIA monthly complex operations for nuclear / fallback
    pc = pd.read_csv(Path(data_dir) / "plant_catalog.csv")
    ops = pd.read_csv(Path(data_dir) / "eia923_monthly_operations.csv")
    nrc = pd.read_csv(Path(data_dir) / "nrc_daily_reactor_power.csv")

    p2c = pc.set_index("plant_id_eia")["pond_complex_id"].to_dict()
    if "pond_complex_id" not in ops.columns:
        ops["pond_complex_id"] = ops["plant_id_eia"].map(p2c)
    ops["report_month"] = pd.to_datetime(ops["report_date"])
    ops_cx_mon = (
        ops.groupby(["pond_complex_id", "report_month"])["q_reject_condenser_mwth"]
        .sum()
        .to_dict()
    )

    # Nuclear complex daily licensed thermal power -> Q_reject ~ 0.67 * Q_core
    nuc_plants = pc[pc["is_nuclear"].astype(bool)].copy()
    nrc["date"] = pd.to_datetime(nrc["date"]).dt.normalize()
    nrc_daily_by_cx: Dict[str, pd.Series] = {}
    for cid, g in nuc_plants.groupby("pond_complex_id"):
        pids = set(g["plant_id_eia"].astype(int).tolist())
        lic_mwth = float(g["licensed_mwth_total"].sum())
        sub_n = nrc[nrc["plant_id_eia"].isin(pids)]
        if len(sub_n) > 0 and lic_mwth > 0:
            daily_frac = sub_n.groupby("date")["power_pct"].mean() / 100.0
            # Typical nuclear thermal efficiency ~0.33 -> 0.67 rejected to condenser
            nrc_daily_by_cx[str(cid)] = (daily_frac * lic_mwth * 0.67).astype(np.float32)

    # Identify mixed pond+tower complexes (same hybrid rule as thermal/cems.py)
    umap_path = Path(data_dir) / "cems_unit_pond_mapping.csv"
    mixed_cids: set[str] = set()
    if umap_path.exists():
        umap = pd.read_csv(umap_path)
        mixed_cids = set(umap.loc[umap["is_mixed_cooling_plant"].astype(bool), "pond_complex_id"].astype(str).unique())

    ts_all = pd.to_datetime(df["datetime_utc"], format="ISO8601", utc=True).dt.tz_localize(None).dt.floor("h")

    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        cid_s = str(cid)
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        epath = era_dir / f"{cid_s}_era5_hourly_2018_2025.parquet"
        if not epath.exists():
            # Fallback to static 72h values if ERA5 file missing
            for k in idx_arr:
                t_air_seq[k, :] = float(df.loc[k, "AirTemp_72h_C"])
                t_eq_seq[k, :] = float(df.loc[k, "T_eq_72h_C"])
                k_s_seq[k, :] = float(df.loc[k, "K_s_72h"])
                wind_seq[k, :] = float(df.loc[k, "Wind_24h_ms"])
                q_rej_seq[k, :] = float(df.loc[k, "q_reject_effective_mwth"])
            continue

        edf = pd.read_parquet(epath)
        # Ensure contiguous hourly index
        e_idx = pd.to_datetime(edf.index)
        if e_idx.tz is not None:
            e_idx = e_idx.tz_localize(None)
        edf = edf.copy()
        edf.index = e_idx
        edf = edf[~edf.index.duplicated(keep="first")].sort_index()

        # Build hourly Q_reject series aligned to edf.index
        q_hourly = np.zeros(len(edf), dtype=np.float32)
        months = edf.index.to_period("M").to_timestamp()
        q_eia_hr = np.array([ops_cx_mon.get((cid_s, m), 0.0) for m in months], dtype=np.float32)

        if cid_s in nrc_daily_by_cx:
            nrc_s = nrc_daily_by_cx[cid_s]
            days = edf.index.normalize()
            q_nrc_hr = nrc_s.reindex(days).to_numpy(dtype=np.float32)
            q_hourly = np.where(np.isfinite(q_nrc_hr), q_nrc_hr, q_eia_hr)
        else:
            cpath = cems_dir / f"{cid_s}_cems_hourly_2018_2025.parquet"
            if cpath.exists():
                cdf = pd.read_parquet(cpath, columns=["operating_datetime_utc", "is_pond_linked", "q_reject_cems_mwth"])
                cdf = cdf[cdf["is_pond_linked"].astype(bool)]
                if len(cdf) > 0:
                    ct = pd.to_datetime(cdf["operating_datetime_utc"], utc=True).dt.tz_localize(None).dt.floor("h")
                    c_hr = cdf.groupby(ct)["q_reject_cems_mwth"].sum().reindex(edf.index)
                    c_arr = c_hr.to_numpy(dtype=np.float32)
                    # Monthly-conserving hybrid scaling for non-mixed complexes (matches thermal/cems.py)
                    if cid_s in mixed_cids:
                        q_hourly = np.where(np.isfinite(c_arr), c_arr, q_eia_hr)
                    else:
                        c_ser = pd.Series(c_arr, index=edf.index)
                        c_mon_mean = c_ser.groupby(months).transform("mean").to_numpy(dtype=np.float32)
                        scale = np.where(c_mon_mean > 1.0, np.clip(q_eia_hr / np.maximum(c_mon_mean, 1.0), 0.0, 4.0), 1.0)
                        q_hourly = np.where(np.isfinite(c_arr), c_arr * scale, q_eia_hr)
                else:
                    q_hourly = q_eia_hr
            else:
                q_hourly = q_eia_hr

        ta_arr = edf["AirTemp_C"].to_numpy(dtype=np.float32)
        te_arr = edf["T_eq_C"].to_numpy(dtype=np.float32)
        ks_arr = edf["K_s_W_m2_K"].to_numpy(dtype=np.float32)
        w_arr = edf["Wind_ms"].to_numpy(dtype=np.float32)

        pos = edf.index.searchsorted(ts_all.iloc[idx_arr].to_numpy(), side="right") - 1
        pos = np.clip(pos, 0, len(edf) - 1)
        for j, k in enumerate(idx_arr):
            end_i = int(pos[j]) + 1
            start_i = end_i - L
            if start_i >= 0:
                t_air_seq[k] = ta_arr[start_i:end_i]
                t_eq_seq[k] = te_arr[start_i:end_i]
                k_s_seq[k] = ks_arr[start_i:end_i]
                wind_seq[k] = w_arr[start_i:end_i]
                q_rej_seq[k] = q_hourly[start_i:end_i]
            else:
                pad = -start_i
                t_air_seq[k, :pad] = ta_arr[0]
                t_air_seq[k, pad:] = ta_arr[:end_i]
                t_eq_seq[k, :pad] = te_arr[0]
                t_eq_seq[k, pad:] = te_arr[:end_i]
                k_s_seq[k, :pad] = ks_arr[0]
                k_s_seq[k, pad:] = ks_arr[:end_i]
                wind_seq[k, :pad] = w_arr[0]
                wind_seq[k, pad:] = w_arr[:end_i]
                q_rej_seq[k, :pad] = q_hourly[0]
                q_rej_seq[k, pad:] = q_hourly[:end_i]

    return {
        "t_air_seq": t_air_seq,
        "t_eq_seq": t_eq_seq,
        "k_s_seq": k_s_seq,
        "wind_seq": wind_seq,
        "q_reject_seq": q_rej_seq,
    }
