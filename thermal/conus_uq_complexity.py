"""
Unified CONUS Uncertainty Quantification (UQ) & Model-Complexity Hierarchy Study
(0D Lumped Energy Balance -> 1D Streamline -> 2D Spatial Neural Operator).

Runs end-to-end offline from the archived CONUS dataset (`data/conus_cooling_ponds/`
and `data/archive/raw/`) and writes reproducible tabular datasets (`data/*.csv`) and
provenance/KPI summary (`results.yaml`) to a self-contained report bundle directory.

Usage:
    python -m thermal.conus_uq_complexity \
        --out-dir reports/uq-and-model-complexity-2026-12-21
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from thermal.conus_dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_RAW_DIR,
    build_chronological_physics_channels,
    downsample_batch_masked,
    evaluate_predictions_np,
    load_conus_scene_dataset,
)
from thermal.conus_fleet import ACRES_TO_M2
from thermal.conus_operators import _fit_predict_ridge, _make_stratified_complex_folds, _zscore
from thermal.pond_models_simple import (
    OneDAnalyticalPlugFlowModel,
    OneDTransientADEModel,
    ThermalPond1DOperator,
    ZeroDScalarHeteroscedasticMLP,
    ZeroDSteadyEnergyBalance,
    ZeroDTransientEnergyBalance,
    compute_edinger_surface_exchange_np,
    compute_streamline_coordinate_2d,
    extract_1d_profile_from_2d,
    extract_causal_hourly_histories,
    project_1d_profile_to_2d,
)
from thermal.thermodynamics import RankineCondenserModel
from thermal.uncertainty import (
    HeteroscedasticThermalPond2D,
    MondrianConformalCalibrator,
    _evaluate_fleet_tier_deterministic_and_mc,
    audit_data_source_uncertainties,
    beta_nll_loss,
    compute_plant_rank_stability,
    compute_saltelli_sobol_indices,
    compute_uq_metrics,
    run_historical_rankine_uq,
    summarize_mc_vector,
)

DEFAULT_OUT_DIR = Path("reports/uq-and-model-complexity-2026-12-21")
N_CELLS_1D = 24


# ---------------------------------------------------------------------------
# Helpers for 0D/1D/2D Evaluation and Ensemble Training
# ---------------------------------------------------------------------------

def _scene_water_summaries(
    fields: np.ndarray,
    masks: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-scene (mean, p15_intake, p95_hotspot) strictly over water pixels."""
    f = fields[:, 0] if fields.ndim == 4 else fields
    m = (masks[:, 0] if masks.ndim == 4 else masks) > 0.5
    n = len(f)
    means = np.zeros(n, dtype=np.float32)
    p15s = np.zeros(n, dtype=np.float32)
    p95s = np.zeros(n, dtype=np.float32)
    for i in range(n):
        mi = m[i]
        vals = f[i][mi] if mi.sum() >= 1 else f[i].ravel()
        means[i] = float(np.mean(vals))
        p15s[i] = float(np.percentile(vals, 15.0))
        p95s[i] = float(np.percentile(vals, 95.0))
    return means, p15s, p95s


def _eval_scalar_bundle(
    obs_bulk: np.ndarray,
    obs_p15: np.ndarray,
    obs_p95: np.ndarray,
    pred_bulk: np.ndarray,
    pred_p15: np.ndarray,
    pred_p95: np.ndarray,
    eia_intake: np.ndarray,
    thermo: RankineCondenserModel,
) -> Dict[str, float]:
    """Unified scalar accuracy metrics (bulk, intake p15, hotspot p95, EIA intake, Rankine eff)."""
    def _rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _mae(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b)))

    e_o = thermo.get_efficiency(torch.as_tensor(obs_p15, dtype=torch.float32)).numpy() * 100.0
    e_p = thermo.get_efficiency(torch.as_tensor(pred_p15, dtype=torch.float32)).numpy() * 100.0

    eia_ok = np.isfinite(eia_intake)
    if eia_ok.sum() >= 3:
        eia_mae = _mae(pred_p15[eia_ok], eia_intake[eia_ok])
        eia_bias = float(np.mean(pred_p15[eia_ok] - eia_intake[eia_ok]))
        eia_r = float(np.corrcoef(pred_p15[eia_ok], eia_intake[eia_ok])[0, 1])
    else:
        eia_mae, eia_bias, eia_r = float("nan"), float("nan"), float("nan")

    return {
        "n_scenes": int(len(obs_bulk)),
        "bulk_rmse_c": _rmse(pred_bulk, obs_bulk),
        "bulk_mae_c": _mae(pred_bulk, obs_bulk),
        "intake_p15_rmse_c": _rmse(pred_p15, obs_p15),
        "intake_p15_mae_c": _mae(pred_p15, obs_p15),
        "hotspot_p95_rmse_c": _rmse(pred_p95, obs_p95),
        "hotspot_p95_mae_c": _mae(pred_p95, obs_p95),
        "rankine_eff_mae_pp": float(np.mean(np.abs(e_p - e_o))),
        "eia_intake_mae_c": eia_mae,
        "eia_intake_bias_c": eia_bias,
        "eia_intake_r": eia_r,
    }


def _train_0c_mlp_member(payload: Tuple[Any, ...]) -> Dict[str, Any]:
    """Train one heteroscedastic 0D scalar MLP member on (F_tr -> [bulk, p15, p95])."""
    (
        member_id, f_tr, a_tr, y_tr, f_val, a_val, f_te, a_te, epochs, seed,
    ) = payload
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ZeroDScalarHeteroscedasticMLP(forcing_dim=f_tr.shape[1], hidden_dim=64, n_targets=3, dropout=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    Ft = torch.from_numpy(f_tr)
    At = torch.from_numpy(a_tr)
    Yt = torch.from_numpy(y_tr)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(Ft)))
        for start in range(0, len(Ft), 64):
            idx = perm[start : start + 64]
            opt.zero_grad(set_to_none=True)
            mu, sd = model(Ft[idx], At[idx])
            loss = beta_nll_loss(mu, sd, Yt[idx], beta=0.5, huber_weight=0.4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        mu_v, sd_v = model(torch.from_numpy(f_val), torch.from_numpy(a_val))
        t0 = time.perf_counter()
        mu_te, sd_te = model(torch.from_numpy(f_te), torch.from_numpy(a_te))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(f_te), 1) * 100.0

    return {
        "member_id": member_id,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "mu_val": mu_v.numpy().astype(np.float32),
        "sd_val": sd_v.numpy().astype(np.float32),
        "mu_te": mu_te.numpy().astype(np.float32),
        "sd_te": sd_te.numpy().astype(np.float32),
        "infer_ms_per_100": float(dt_ms),
    }


def _train_1c_operator_member(payload: Tuple[Any, ...]) -> Dict[str, Any]:
    """Train one heteroscedastic 1D streamline neural operator member."""
    (
        member_id, s_tr, f_tr, a_tr, y_tr, s_val, f_val, a_val, s_te, f_te, a_te, epochs, seed,
    ) = payload
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ThermalPond1DOperator(in_channels=s_tr.shape[1], forcing_dim=f_tr.shape[1], modes=8, width=24, n_layers=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    St, Ft, At, Yt = torch.from_numpy(s_tr), torch.from_numpy(f_tr), torch.from_numpy(a_tr), torch.from_numpy(y_tr)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(St)))
        for start in range(0, len(St), 64):
            idx = perm[start : start + 64]
            opt.zero_grad(set_to_none=True)
            mu, sd = model(St[idx], Ft[idx], At[idx])
            loss = beta_nll_loss(mu, sd, Yt[idx], beta=0.5, huber_weight=0.4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        mu_v, sd_v = model(torch.from_numpy(s_val), torch.from_numpy(f_val), torch.from_numpy(a_val))
        t0 = time.perf_counter()
        mu_te, sd_te = model(torch.from_numpy(s_te), torch.from_numpy(f_te), torch.from_numpy(a_te))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(s_te), 1) * 100.0

    return {
        "member_id": member_id,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "mu_val": mu_v.numpy().astype(np.float32),
        "sd_val": sd_v.numpy().astype(np.float32),
        "mu_te": mu_te.numpy().astype(np.float32),
        "sd_te": sd_te.numpy().astype(np.float32),
        "infer_ms_per_100": float(dt_ms),
    }


def _train_2c_operator_member(payload: Tuple[Any, ...]) -> Dict[str, Any]:
    """Train one heteroscedastic 2D ThermalPondOperator member with multi-res curriculum."""
    (
        member_id, s_tr, f_tr, y_tr, m_tr, a_tr,
        s_val, f_val, a_val,
        s_te, f_te, y_te, m_te, a_te,
        epochs, multires, eval_resolutions, seed, return_state_dict, device_str,
    ) = payload
    dev = torch.device(device_str)
    if dev.type == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = HeteroscedasticThermalPond2D(in_channels=s_tr.shape[1], forcing_dim=f_tr.shape[1], modes=8, width=20, n_layers=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    St, Ft, Yt, Mt, At = (
        torch.from_numpy(s_tr), torch.from_numpy(f_tr), torch.from_numpy(y_tr),
        torch.from_numpy(m_tr), torch.from_numpy(a_tr),
    )
    res_choices = (64, 64, 32, 16) if multires else (64,)
    rng = np.random.default_rng(seed)

    model.train()
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(St)))
        for start in range(0, len(St), 64):
            idx = perm[start : start + 64]
            sb, fb, yb, mb, ab = St[idx], Ft[idx], Yt[idx], Mt[idx], At[idx]
            sz = int(res_choices[(ep * 7 + start) % len(res_choices)])
            if sz != 64:
                sb, yb, mb, ab = downsample_batch_masked(sb, yb, mb, ab, sz)
            sb, fb, yb, mb, ab = sb.to(dev), fb.to(dev), yb.to(dev), mb.to(dev), ab.to(dev)
            opt.zero_grad(set_to_none=True)
            mu, sd = model(sb, fb, anchor=ab, water_mask=mb)
            loss = beta_nll_loss(mu, sd, yb, mask=mb, beta=0.5, huber_weight=0.4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    model.eval()
    # Evaluate on CPU for deterministic latency comparison across 0D/1D/2D
    model_cpu = model.to("cpu")

    def _predict_chunks(s_t: torch.Tensor, f_t: torch.Tensor, a_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, float]:
        mus, sds = [], []
        t0 = time.perf_counter()
        with torch.no_grad():
            for st in range(0, len(s_t), 128):
                mu_b, sd_b = model_cpu(s_t[st : st + 128], f_t[st : st + 128], anchor=a_t[st : st + 128])
                mus.append(mu_b.numpy().astype(np.float32))
                sds.append(sd_b.numpy().astype(np.float32))
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(len(s_t), 1) * 100.0
        return np.concatenate(mus, axis=0), np.concatenate(sds, axis=0), float(dt_ms)

    mu_val, sd_val, _ = _predict_chunks(torch.from_numpy(s_val), torch.from_numpy(f_val), torch.from_numpy(a_val))

    Ste, Fte, Yte, Mte, Ate = (
        torch.from_numpy(s_te), torch.from_numpy(f_te), torch.from_numpy(y_te),
        torch.from_numpy(m_te), torch.from_numpy(a_te),
    )
    preds_by_res: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    latency_by_res: Dict[int, float] = {}
    for sz in eval_resolutions:
        sc, _, _, ac = downsample_batch_masked(Ste, Yte, Mte, Ate, sz)
        mu_r, sd_r, dt_ms = _predict_chunks(sc, Fte, ac)
        preds_by_res[sz] = (mu_r, sd_r)
        latency_by_res[sz] = dt_ms

    out: Dict[str, Any] = {
        "member_id": member_id,
        "n_params": int(sum(p.numel() for p in model_cpu.parameters())),
        "mu_val": mu_val,
        "sd_val": sd_val,
        "preds_by_res": preds_by_res,
        "latency_by_res": latency_by_res,
    }
    if return_state_dict:
        out["state_dict"] = {k: v.detach().cpu() for k, v in model_cpu.state_dict().items()}
    return out


# ---------------------------------------------------------------------------
# Build 1D Dataset Views Aligned With 2D Dataset
# ---------------------------------------------------------------------------

def _build_1d_tensors_from_2d(
    ds: Dict[str, Any],
    s_coords: np.ndarray,           # (N, 64, 64)
    profile_anchor_1d: np.ndarray,  # (N, Ns)
    tpl_raw: Optional[np.ndarray] = None,
    n_cells: int = N_CELLS_1D,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 1D neural-operator inputs aligned with 2D scenes:
      - spatial_1d (N, 5, Ns):
          historical (tpl_raw given): [s_grid, anch_anom_norm, tpl_1d_norm, bin_area_frac, log2_dx]
          zero-shot  (tpl_raw None):  [s_grid, prox_1d, shore_1d, bin_area_frac, log2_dx]
      - target_1d (N, 1, Ns): observed satellite temperature binned along s in [0, 1]
      - anchor_1d (N, 1, Ns): physics 1D anchor profile
    """
    n = len(ds["df"])
    s_grid = (np.arange(n_cells, dtype=np.float32) + 0.5) / n_cells
    spatial_1d = np.zeros((n, 5, n_cells), dtype=np.float32)
    target_1d = np.zeros((n, 1, n_cells), dtype=np.float32)
    anchor_1d = profile_anchor_1d[:, None, :].astype(np.float32)

    temps = ds["temps"][:, 0]
    wmasks = ds["water_masks"][:, 0]
    sp4 = ds["spatial4"]
    dx_ratio = np.log2(np.maximum(ds["df"]["dx_m"].fillna(60.0).to_numpy(dtype=np.float32), 15.0) / 60.0)

    for i in range(n):
        m = wmasks[i] > 0.5
        prof_y, frac = extract_1d_profile_from_2d(temps[i], s_coords[i], m, n_cells=n_cells)
        target_1d[i, 0] = prof_y
        spatial_1d[i, 0] = s_grid
        spatial_1d[i, 3] = frac
        spatial_1d[i, 4] = dx_ratio[i]

        if tpl_raw is not None:
            pa = profile_anchor_1d[i] - float(np.mean(profile_anchor_1d[i]))
            pa_sd = max(float(np.std(pa)), 0.5)
            spatial_1d[i, 1] = np.clip(pa / pa_sd, -3.0, 3.0)
            tpl_1d, _ = extract_1d_profile_from_2d(tpl_raw[i, 0], s_coords[i], m, n_cells=n_cells)
            tpl_sd = max(float(np.std(tpl_1d)), 0.5)
            spatial_1d[i, 2] = np.clip(tpl_1d / tpl_sd, -3.0, 3.0)
        else:
            prox_1d, _ = extract_1d_profile_from_2d(sp4[i, 2], s_coords[i], m, n_cells=n_cells)
            shore_1d, _ = extract_1d_profile_from_2d(sp4[i, 1], s_coords[i], m, n_cells=n_cells)
            spatial_1d[i, 1] = prox_1d
            spatial_1d[i, 2] = shore_1d

    return spatial_1d, target_1d, anchor_1d


def _project_1d_batch_to_2d(
    profiles_1d: np.ndarray,  # (N, Ns)
    s_coords: np.ndarray,     # (N, 64, 64)
    wmasks: np.ndarray,       # (N, 1, 64, 64)
) -> np.ndarray:
    n = len(profiles_1d)
    out = np.zeros((n, 1, 64, 64), dtype=np.float32)
    for i in range(n):
        out[i, 0] = project_1d_profile_to_2d(profiles_1d[i], s_coords[i], wmasks[i, 0] > 0.5)
    return out


# ---------------------------------------------------------------------------
# 2D Operator Heatwave Evaluation on Active CONUS Fleet (Exp F 2D Coupling!)
# ---------------------------------------------------------------------------

def _evaluate_2d_ensemble_on_heatwaves(
    ensemble_state_dicts: List[Dict[str, torch.Tensor]],
    f_mu: np.ndarray,
    f_sd: np.ndarray,
    ds: Dict[str, Any],
    tr_all: np.ndarray,
    extra3: np.ndarray,
    cal_pde_a: np.ndarray,
    plant_df: pd.DataFrame,
    jja_baseline_met: Dict[str, Dict[str, float]],
    scenarios: List[Tuple[str, float, float]],
    solar_hour: float = 10.5,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Evaluate the trained 5-member 2D `HeteroscedasticThermalPond2D` ensemble at
    `8x8` MOSART-WM grid scale on every active CONUS plant under each heatwave
    scenario (Baseline, +2 C, +4 C, +6 C).

    Returns for each scenario name:
      (delta_intake_mean_by_plant (P,), epistemic_std_intake_by_plant (P,))
    where `delta_intake_mean = pred_2d_p15 - anchor_first_law_bulk` captures the
    2D operator's learned spatial + meteorological + diurnal intake shift under
    heatwave extrapolation, and `epistemic_std` captures ensemble disagreement!
    """
    df = ds["df"]
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

    # Instantiate ensemble models
    models: List[HeteroscedasticThermalPond2D] = []
    for sd in ensemble_state_dicts:
        m = HeteroscedasticThermalPond2D(in_channels=7, forcing_dim=len(f_mu), modes=8, width=20, n_layers=3)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    # Pre-cache representative 8x8 spatial geometry & template for each complex present in ds
    cx_geom_8: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, np.ndarray]] = {}
    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        # Use a clear summer Landsat scene (or highest water coverage) for clean geometry
        ls_idx = idx_arr[(df.loc[idx_arr, "sensor"] == "landsat").to_numpy()]
        pick = int(ls_idx[np.argmax(df.loc[ls_idx, "water_pixels"].to_numpy())]) if len(ls_idx) > 0 else int(idx_arr[0])
        s64 = torch.from_numpy(spatial7[pick : pick + 1])
        m64 = torch.from_numpy(ds["water_masks"][pick : pick + 1])
        y_dummy = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        a_dummy = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
        s8, _, m8, _ = downsample_batch_masked(s64, y_dummy, m64, a_dummy, 8)
        # Extract unnormalized PDE anomaly from ch5 * typical spread for anchor
        # Better: compute mean PDE anomaly directly from the complex's train scenes
        dx_m = float(df.loc[pick, "dx_m"])
        f_rep = ds["forcing"][pick].copy()
        cx_geom_8[str(cid)] = (s8, m8, s64[:, 5:6], dx_m, f_rep)

    # Precompute per-complex train-only calibrated PDE anomaly (pde_anom + b_cal) at 8x8
    cx_pde_anom_8: Dict[str, torch.Tensor] = {}
    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        tr_c = idx_arr[tr_all[idx_arr]]
        pick = int(tr_c[0]) if len(tr_c) > 0 else int(idx_arr[0])
        anom64 = torch.from_numpy((cal_pde_a[pick : pick + 1] - ds["fl_anchor"][pick : pick + 1]).astype(np.float32))
        m64 = torch.from_numpy(ds["water_masks"][pick : pick + 1])
        s64 = torch.from_numpy(spatial7[pick : pick + 1])
        _, anom8, _, _ = downsample_batch_masked(s64, anom64, m64, anom64, 8)
        cx_pde_anom_8[str(cid)] = anom8

    P = len(plant_df)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    f_names = ds["forcing_names"]
    name_to_idx = {nm: k for k, nm in enumerate(f_names)}

    for sname, dt_air, w_mult in scenarios:
        delta_mean = np.full(P, -1.27, dtype=np.float64)
        epi_std = np.full(P, 0.75, dtype=np.float64)

        for j, (_, p) in enumerate(plant_df.iterrows()):
            cid = str(p["pond_complex_id"])
            if bool(p["is_primary_tower"]) or cid not in cx_geom_8:
                continue
            s8, m8, _, dx_m, f_base = cx_geom_8[cid]
            anom8 = cx_pde_anom_8[cid]
            met = jja_baseline_met[cid]

            air_s = met["air_p95"] + dt_air
            wind_s = max(0.5, met["wind_p95"] * w_mult)
            rh_s = met["rh_p95"]
            sw_s = met["sw_p95"]
            teq_s, ks_s, twb_s = compute_edinger_surface_exchange_np(
                np.array([air_s]), np.array([rh_s]), np.array([wind_s]), np.array([sw_s])
            )
            teq_v, ks_v, twb_v = float(teq_s[0]), float(ks_s[0]), float(twb_s[0])

            # Solve live 0D First-Law anchor under scenario forcing
            r0 = ZeroDSteadyEnergyBalance().predict_batch(
                np.array([air_s]), np.array([teq_v]), np.array([ks_v]), np.array([wind_s]),
                np.array([float(p["cx_q_pond_peak_mwth"])]),
                np.array([float(p["area_m2_eff"])]),
                np.array([bool(p["is_oc_eff"])]),
                np.array([float(p["mean_withdraw_gpm"])]),
                np.array([float(p["mean_discharge_gpm"])]),
                np.array([float(p["river_flush_fraction"])]),
                np.array([bool(p["has_helper_tower_eff"])]),
            )
            fl_bulk = float(r0["t_bulk_c"][0])
            fl_ks = float(r0["k_s_eff"][0])

            # Populate exact 40-dim diurnal forcing vector (mid-July DOY=196, target solar_hour)
            f_vec = f_base.copy()
            # Daytime peak shortwave vs 24h mean shortwave
            is_day = 1.0 if (6.5 <= solar_hour <= 19.0) else 0.0
            sw_inst = sw_s * (2.2 if 11.0 <= solar_hour <= 16.0 else (1.5 if is_day else 0.0))
            air_inst = air_s + (2.5 if 13.0 <= solar_hour <= 17.0 else (0.5 if 9.0 <= solar_hour <= 12.0 else -2.5))
            teq_i, ks_i, twb_i = compute_edinger_surface_exchange_np(
                np.array([air_inst]), np.array([rh_s]), np.array([wind_s]), np.array([sw_inst])
            )
            updates = {
                "AirTemp_inst_C": air_inst, "WetBulb_inst_C": float(twb_i[0]), "T_eq_inst_C": float(teq_i[0]),
                "K_s_inst": float(ks_i[0]), "Shortwave_inst_Wm2": sw_inst, "Wind_inst_ms": wind_s,
                "AirTemp_24h_C": air_s, "WetBulb_24h_C": twb_v, "T_eq_24h_C": teq_v,
                "K_s_24h": ks_v, "Shortwave_24h_Wm2": sw_s, "Wind_24h_ms": wind_s,
                "AirTemp_72h_C": air_s, "WetBulb_72h_C": twb_v, "T_eq_72h_C": teq_v,
                "K_s_72h": ks_v, "Shortwave_72h_Wm2": sw_s,
                "AirTemp_168h_C": air_s - 0.5, "T_eq_168h_C": teq_v - 0.5,
                "doy_sin": float(np.sin(2.0 * np.pi * 196.0 / 365.25)),
                "doy_cos": float(np.cos(2.0 * np.pi * 196.0 / 365.25)),
                "log1p_q_reject": float(np.log1p(max(float(p["cx_q_pond_peak_mwth"]), 0.0))),
                "log1p_actual_flux": float(np.log1p(max(float(p["cx_q_pond_peak_mwth"]) * 1e6 / max(float(p["area_m2_eff"]), 5e4), 0.0))),
                "log1p_eff_flux": float(np.log1p(max(float(p["cx_q_pond_peak_mwth"]) * 1e6 / max(float(p["area_m2_eff"]), 5e4) * (1.0 - 0.65 * float(p["river_flush_fraction"])), 0.0))),
                "fl_excess_c": fl_bulk - teq_v,
                "fl_k_s_eff": fl_ks,
                "solar_hour_sin": float(np.sin(2.0 * np.pi * solar_hour / 24.0)),
                "solar_hour_cos": float(np.cos(2.0 * np.pi * solar_hour / 24.0)),
                "is_daytime": is_day,
                "skin_warm_proxy": float(np.log1p(max(sw_inst, 0.0) / max(wind_s, 0.5))),
                "diurnal_air_anom_c": air_inst - air_s,
                "is_ecostress": 0.0,  # Landsat calibration for unbiased bulk/intake
            }
            for k_nm, val in updates.items():
                if k_nm in name_to_idx:
                    f_vec[name_to_idx[k_nm]] = float(val)

            f_z = torch.from_numpy(((f_vec - f_mu) / f_sd).astype(np.float32)).unsqueeze(0)
            a8 = fl_bulk + anom8

            m_mask = (m8[0, 0].numpy() > 0.5)
            p15_members = []
            with torch.no_grad():
                for mdl in models:
                    mu8, _ = mdl(s8, f_z, anchor=a8, water_mask=m8)
                    vals = mu8[0, 0].numpy()[m_mask] if m_mask.sum() >= 1 else mu8[0, 0].numpy().ravel()
                    p15_members.append(float(np.percentile(vals, 15.0)))
            p15_arr = np.asarray(p15_members, dtype=np.float64)
            delta_mean[j] = float(np.mean(p15_arr) - fl_bulk)
            epi_std[j] = float(np.std(p15_arr, ddof=0))

        out[sname] = (delta_mean, epi_std)
    return out


# ---------------------------------------------------------------------------
# Main End-to-End Study Runner
# ---------------------------------------------------------------------------

def run_full_uq_and_complexity_study(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    n_ensemble: int = 5,
    epochs_2d: int = 30,
    epochs_1d: int = 36,
    epochs_0d: int = 45,
    n_mc: int = 4000,
    n_sobol_base: int = 1024,
    max_workers: int = 5,
    seed: int = 2026,
    device: str = "auto",
    reuse_zeroshot: bool = False,
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir = Path(out_dir)
    csv_dir = out_dir / "data"
    csv_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    cache_dir = Path("artifacts/uq_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    dev_2d = ("mps" if torch.backends.mps.is_available() else "cpu") if device == "auto" else device
    thermo = RankineCondenserModel(design_temp=20.0, base_efficiency=0.35)

    # =========================================================================
    # PART 1: Empirical Audit of Upstream Data-Source Uncertainties
    # =========================================================================
    print("[1/6] Auditing upstream data-source & physical-parameter uncertainties...")
    audit_df = audit_data_source_uncertainties(data_dir=data_dir, raw_dir=raw_dir)
    audit_df.to_csv(csv_dir / "data_source_uncertainty_audit.csv", index=False)

    # =========================================================================
    # PART 2: Load Full CONUS Multi-Sensor Diurnal + CEMS Archive & 0D/1D Physics
    # =========================================================================
    print("[2/6] Loading CONUS Landsat+ECOSTRESS+CEMS archive & running 0D/1D physics...")
    ds = load_conus_scene_dataset(
        data_dir=data_dir,
        raw_dir=raw_dir,
        min_scenes=8,
        include_ecostress=True,
        include_diurnal_features=True,
        use_cems=True,
        cems_mode="hybrid_tau",
    )
    df = ds["df"].copy()
    cx = ds["complexes"]
    pc = pd.read_csv(data_dir / "plant_catalog.csv")
    cx_des_gpm = pc.groupby("pond_complex_id")["design_intake_gpm"].sum().to_dict()

    des_gpm = df["pond_complex_id"].map(cx_des_gpm).fillna(200000.0).to_numpy(dtype=np.float64)
    w_gpm = df["pond_complex_id"].map(cx["mean_withdraw_gpm"].to_dict()).fillna(100000.0).to_numpy(dtype=np.float64)
    d_gpm = df["pond_complex_id"].map(cx["mean_discharge_gpm"].to_dict()).fillna(0.0).to_numpy(dtype=np.float64)
    area_m2 = df["pond_area_km2"].to_numpy(dtype=np.float64) * 1.0e6
    depth_m = df["pond_depth_m"].to_numpy(dtype=np.float64)
    is_oc = df["is_once_through_pond"].to_numpy(dtype=bool)
    flush = df["river_flush_fraction"].fillna(0.0).to_numpy(dtype=np.float64)
    ht = df["has_helper_tower"].to_numpy(dtype=bool)

    hist = extract_causal_hourly_histories(df, data_dir=data_dir, raw_dir=raw_dir, history_hours=336)

    # Run all pure-physics 0D and 1D tiers across all 3,972 scenes
    t0 = time.perf_counter()
    res_0a = ZeroDSteadyEnergyBalance(intake_offset_c=0.0).predict_batch(
        df["AirTemp_72h_C"], df["T_eq_72h_C"], df["K_s_72h"], df["Wind_24h_ms"],
        df["q_reject_effective_mwth"], area_m2, is_oc, w_gpm, d_gpm, flush, ht,
    )
    lat_0a = (time.perf_counter() - t0) * 1000.0 / len(df) * 100.0

    res_0a_off = ZeroDSteadyEnergyBalance(intake_offset_c=1.27).predict_batch(
        df["AirTemp_72h_C"], df["T_eq_72h_C"], df["K_s_72h"], df["Wind_24h_ms"],
        df["q_reject_effective_mwth"], area_m2, is_oc, w_gpm, d_gpm, flush, ht,
    )

    t0 = time.perf_counter()
    res_0b = ZeroDTransientEnergyBalance().integrate_histories(
        hist["t_air_seq"], hist["t_eq_seq"], hist["k_s_seq"], hist["wind_seq"], hist["q_reject_seq"],
        area_m2, depth_m, is_oc, w_gpm, d_gpm, flush, ht,
    )
    lat_0b = (time.perf_counter() - t0) * 1000.0 / len(df) * 100.0

    t0 = time.perf_counter()
    res_1a = OneDAnalyticalPlugFlowModel(n_cells=N_CELLS_1D).predict_batch(
        df["AirTemp_72h_C"], df["T_eq_72h_C"], df["K_s_72h"], df["Wind_24h_ms"],
        df["q_reject_effective_mwth"], area_m2, is_oc, des_gpm, w_gpm, d_gpm, flush, ht,
    )
    lat_1a = (time.perf_counter() - t0) * 1000.0 / len(df) * 100.0

    t0 = time.perf_counter()
    res_1b = OneDTransientADEModel(n_cells=N_CELLS_1D).integrate_histories(
        hist["t_air_seq"], hist["t_eq_seq"], hist["k_s_seq"], hist["wind_seq"], hist["q_reject_seq"],
        area_m2, depth_m, is_oc, des_gpm, w_gpm, d_gpm, flush, ht, stride_hours=3,
    )
    lat_1b = (time.perf_counter() - t0) * 1000.0 / len(df) * 100.0

    # Observed scene-level ground-truth targets
    obs_bulk_all, obs_p15_all, obs_p95_all = _scene_water_summaries(ds["temps"], ds["water_masks"])
    obs_3_all = np.stack([obs_bulk_all, obs_p15_all, obs_p95_all], axis=1).astype(np.float32)

    # =========================================================================
    # PART 3: Chronological 2024-2025 Holdout — Full 0D / 1D / 2D + UQ Benchmark
    # =========================================================================
    print("[3/6] Running 2024-2025 chronological holdout across 0D, 1D, and 2D ensembles + Mondrian conformal UQ...")
    qual_cids = {
        cid for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep
    te_all = (df["year"] >= 2024).to_numpy() & keep

    extra3, _pde_a, cal_pde_a, tpl_raw = build_chronological_physics_channels(ds, tr_all)
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

    # Streamline coordinates s(x, y) in [0, 1] from train-only geodesic potential phi (ch 6)
    s_coords_hist = np.zeros((len(df), 64, 64), dtype=np.float32)
    for i in range(len(df)):
        s_coords_hist[i] = compute_streamline_coordinate_2d(
            ds["water_masks"][i, 0] > 0.5,
            flow_potential_phi=spatial7[i, 6],
            powerhouse_prox=ds["spatial4"][i, 2],
            shore_dist=ds["spatial4"][i, 1],
        )

    # Build 1D streamline tensors anchored on 1A plug-flow profile (train-calibrated per complex)
    cal_1a_prof = res_1a["profile_1d"].copy()
    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        tr_c = idx_arr[tr_all[idx_arr]]
        if len(tr_c) >= 2:
            b_c = float(np.median(obs_bulk_all[tr_c] - res_1a["t_bulk_c"][tr_c]))
            cal_1a_prof[idx_arr] += b_c

    spatial1d_hist, target1d_hist, anchor1d_hist = _build_1d_tensors_from_2d(
        ds, s_coords_hist, cal_1a_prof, tpl_raw=tpl_raw, n_cells=N_CELLS_1D
    )

    # Strict train normalization (2018-2023 only)
    f_tr_raw = ds["forcing"][tr_all]
    f_mu = f_tr_raw.mean(axis=0, keepdims=True)
    f_sd = np.where(f_tr_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, f_tr_raw.std(axis=0, keepdims=True))
    f_tr_z = ((f_tr_raw - f_mu) / f_sd).astype(np.float32)
    f_te_z = ((ds["forcing"][te_all] - f_mu) / f_sd).astype(np.float32)

    tr_idx_global = np.where(tr_all)[0]
    te_idx_global = np.where(te_all)[0]
    n_tr = len(tr_idx_global)
    n_te = len(te_idx_global)

    # Create 5 deterministic OOB calibration folds inside 2018-2023 (for strictly leak-free cross-conformal!)
    rng_oob = np.random.default_rng(seed)
    oob_fold_id = rng_oob.permutation(n_tr) % n_ensemble

    # Stratification keys for Mondrian conformal calibration: sensor x cooling_mode
    def _mondrian_groups(sub_df: pd.DataFrame) -> np.ndarray:
        cm = np.where(sub_df["is_once_through_pond"].to_numpy(dtype=bool), "OC", "RC")
        return np.array([f"{s}_{c}" for s, c in zip(sub_df["sensor"].astype(str), cm)])

    groups_tr = _mondrian_groups(df.iloc[tr_idx_global])
    groups_te = _mondrian_groups(df.iloc[te_idx_global])
    te_df = df.iloc[te_idx_global].reset_index(drop=True)
    tr_df = df.iloc[tr_idx_global].reset_index(drop=True)

    # ---- Train 0C_MLP 5-member OOB ensemble ----
    a0_all = res_0b["t_bulk_c"][:, None].astype(np.float32)
    a0_tr, a0_te = a0_all[tr_all], a0_all[te_all]
    y0_tr = obs_3_all[tr_all]

    p0_payloads = []
    for m in range(n_ensemble):
        fit_m = oob_fold_id != m
        val_m = oob_fold_id == m
        p0_payloads.append((
            m, f_tr_z[fit_m], a0_tr[fit_m], y0_tr[fit_m],
            f_tr_z[val_m], a0_tr[val_m], f_te_z, a0_te, epochs_0d, seed + 100 + m,
        ))
    with ProcessPoolExecutor(max_workers=min(max_workers, n_ensemble)) as ex:
        res_0c_members = list(ex.map(_train_0c_mlp_member, p0_payloads))

    oob_0c_mu = np.zeros((n_tr, 3), dtype=np.float32)
    oob_0c_sd = np.zeros((n_tr, 3), dtype=np.float32)
    te_0c_mus, te_0c_sds = [], []
    for r in res_0c_members:
        val_m = oob_fold_id == r["member_id"]
        oob_0c_mu[val_m] = r["mu_val"]
        oob_0c_sd[val_m] = r["sd_val"]
        te_0c_mus.append(r["mu_te"])
        te_0c_sds.append(r["sd_te"])
    te_0c_mus_a = np.stack(te_0c_mus, axis=0)  # (M, N_te, 3)
    te_0c_sds_a = np.stack(te_0c_sds, axis=0)
    mu_0c_te = te_0c_mus_a.mean(axis=0)
    epi_0c_te = te_0c_mus_a.std(axis=0)
    alea_0c_te = np.sqrt(np.mean(te_0c_sds_a ** 2, axis=0))
    tot_0c_te = np.sqrt(epi_0c_te ** 2 + alea_0c_te ** 2)
    n_params_0c = res_0c_members[0]["n_params"]
    lat_0c = float(np.mean([r["infer_ms_per_100"] for r in res_0c_members]))

    # ---- 0C_Ridge (0D linear residual on 0B anchor) ----
    oob_0r_mu = np.zeros((n_tr, 3), dtype=np.float32)
    for m in range(n_ensemble):
        fit_m = oob_fold_id != m
        val_m = oob_fold_id == m
        for j_t in range(3):
            oob_0r_mu[val_m, j_t] = a0_tr[val_m, 0] + _fit_predict_ridge(f_tr_z[fit_m], y0_tr[fit_m, j_t] - a0_tr[fit_m, 0], f_tr_z[val_m], alpha=35.0)
    mu_0r_te = np.zeros((n_te, 3), dtype=np.float32)
    t0 = time.perf_counter()
    for j_t in range(3):
        mu_0r_te[:, j_t] = a0_te[:, 0] + _fit_predict_ridge(f_tr_z, y0_tr[:, j_t] - a0_tr[:, 0], f_te_z, alpha=35.0)
    lat_0r = (time.perf_counter() - t0) * 1000.0 / max(n_te, 1) * 100.0

    # ---- Train 1C_ThermalPond1D 5-member OOB ensemble ----
    p1_payloads = []
    for m in range(n_ensemble):
        fit_m = oob_fold_id != m
        val_m = oob_fold_id == m
        p1_payloads.append((
            m,
            spatial1d_hist[tr_all][fit_m], f_tr_z[fit_m], anchor1d_hist[tr_all][fit_m], target1d_hist[tr_all][fit_m],
            spatial1d_hist[tr_all][val_m], f_tr_z[val_m], anchor1d_hist[tr_all][val_m],
            spatial1d_hist[te_all], f_te_z, anchor1d_hist[te_all],
            epochs_1d, seed + 200 + m,
        ))
    with ProcessPoolExecutor(max_workers=min(max_workers, n_ensemble)) as ex:
        res_1c_members = list(ex.map(_train_1c_operator_member, p1_payloads))

    oob_1c_mu = np.zeros((n_tr, N_CELLS_1D), dtype=np.float32)
    oob_1c_sd = np.zeros((n_tr, N_CELLS_1D), dtype=np.float32)
    te_1c_mus, te_1c_sds = [], []
    for r in res_1c_members:
        val_m = oob_fold_id == r["member_id"]
        oob_1c_mu[val_m] = r["mu_val"][:, 0, :]
        oob_1c_sd[val_m] = r["sd_val"][:, 0, :]
        te_1c_mus.append(r["mu_te"][:, 0, :])
        te_1c_sds.append(r["sd_te"][:, 0, :])
    te_1c_mus_a = np.stack(te_1c_mus, axis=0)  # (M, N_te, Ns)
    te_1c_sds_a = np.stack(te_1c_sds, axis=0)
    mu_1c_te_1d = te_1c_mus_a.mean(axis=0)
    epi_1c_te_1d = te_1c_mus_a.std(axis=0)
    alea_1c_te_1d = np.sqrt(np.mean(te_1c_sds_a ** 2, axis=0))
    n_params_1c = res_1c_members[0]["n_params"]
    lat_1c = float(np.mean([r["infer_ms_per_100"] for r in res_1c_members]))

    # Project 1D ensemble members onto 2D water masks so bulk/p15/p95 are strictly water-area-weighted!
    pred_1c_2d_te = _project_1d_batch_to_2d(mu_1c_te_1d, s_coords_hist[te_all], ds["water_masks"][te_all])
    m1c_bulk_l, m1c_p15_l, m1c_p95_l = [], [], []
    for m_idx in range(n_ensemble):
        f2d_m = _project_1d_batch_to_2d(te_1c_mus_a[m_idx], s_coords_hist[te_all], ds["water_masks"][te_all])
        mb, mp15, mp95 = _scene_water_summaries(f2d_m, ds["water_masks"][te_all])
        m1c_bulk_l.append(mb)
        m1c_p15_l.append(mp15)
        m1c_p95_l.append(mp95)
    m1c_bulk = np.stack(m1c_bulk_l, axis=0)
    m1c_p15 = np.stack(m1c_p15_l, axis=0)
    m1c_p95 = np.stack(m1c_p95_l, axis=0)
    epi_1c_p15 = m1c_p15.std(axis=0)
    # Water-area-weighted aleatoric std across the 1D bins
    te_frac_1d = spatial1d_hist[te_all][:, 3, :]  # (N_te, Ns)
    alea_1c_p15 = np.sqrt(np.sum((te_1c_sds_a.mean(axis=0) ** 2) * te_frac_1d, axis=1) / np.maximum(te_frac_1d.sum(axis=1), 1e-6))
    tot_1c_p15 = np.sqrt(epi_1c_p15 ** 2 + alea_1c_p15 ** 2)
    oob_1c_2d = _project_1d_batch_to_2d(oob_1c_mu, s_coords_hist[tr_all], ds["water_masks"][tr_all])
    oob_1c_p15_mu = _scene_water_summaries(oob_1c_2d, ds["water_masks"][tr_all])[1]
    tr_frac_1d = spatial1d_hist[tr_all][:, 3, :]
    oob_1c_p15_sd = np.sqrt(np.sum((oob_1c_sd ** 2) * tr_frac_1d, axis=1) / np.maximum(tr_frac_1d.sum(axis=1), 1e-6))

    # ---- Train or load cached 2C_ThermalPond2D 5-member OOB ensemble ----
    ens2d_cache = cache_dir / f"ens2d_chrono_s{seed}_e{epochs_2d}.pt"
    if reuse_zeroshot and ens2d_cache.exists():
        print(f"      Loading cached {n_ensemble}-member 2D ensemble from {ens2d_cache}...", flush=True)
        cached_sds = torch.load(ens2d_cache, map_location="cpu", weights_only=False)
        res_2c_members = []
        Ste, Fte, Yte, Mte, Ate = (
            torch.from_numpy(spatial7[te_all]), torch.from_numpy(f_te_z),
            torch.from_numpy(ds["temps"][te_all]), torch.from_numpy(ds["water_masks"][te_all]),
            torch.from_numpy(cal_pde_a[te_all]),
        )
        for m, sd_m in enumerate(cached_sds):
            mdl = HeteroscedasticThermalPond2D(in_channels=7, forcing_dim=f_tr_z.shape[1], modes=8, width=20, n_layers=3)
            mdl.load_state_dict(sd_m)
            mdl.eval()
            val_m = oob_fold_id == m
            with torch.no_grad():
                def _run_c(st_t, ft_t, at_t):
                    mus, sds_l = [], []
                    t0_c = time.perf_counter()
                    for st in range(0, len(st_t), 128):
                        mu_b, sd_b = mdl(st_t[st : st + 128], ft_t[st : st + 128], anchor=at_t[st : st + 128])
                        mus.append(mu_b.numpy().astype(np.float32))
                        sds_l.append(sd_b.numpy().astype(np.float32))
                    return np.concatenate(mus, 0), np.concatenate(sds_l, 0), float((time.perf_counter() - t0_c) * 1000.0 / max(len(st_t), 1) * 100.0)
                mu_v, sd_v, _ = _run_c(torch.from_numpy(spatial7[tr_all][val_m]), torch.from_numpy(f_tr_z[val_m]), torch.from_numpy(cal_pde_a[tr_all][val_m]))
                preds_r, lats_r = {}, {}
                for sz in (64, 8):
                    sc, _, _, ac = downsample_batch_masked(Ste, Yte, Mte, Ate, sz)
                    mu_r, sd_r, dt_r = _run_c(sc, Fte, ac)
                    preds_r[sz] = (mu_r, sd_r)
                    lats_r[sz] = dt_r
            res_2c_members.append({
                "member_id": m, "n_params": int(sum(p.numel() for p in mdl.parameters())),
                "mu_val": mu_v, "sd_val": sd_v, "preds_by_res": preds_r, "latency_by_res": lats_r, "state_dict": sd_m,
            })
    else:
        print(f"      Training {n_ensemble}-member 2D HeteroscedasticThermalPond2D ensemble ({epochs_2d} epochs on {dev_2d})...", flush=True)
        p2_payloads = []
        for m in range(n_ensemble):
            fit_m = oob_fold_id != m
            val_m = oob_fold_id == m
            p2_payloads.append((
                m,
                spatial7[tr_all][fit_m], f_tr_z[fit_m], ds["temps"][tr_all][fit_m], ds["water_masks"][tr_all][fit_m], cal_pde_a[tr_all][fit_m],
                spatial7[tr_all][val_m], f_tr_z[val_m], cal_pde_a[tr_all][val_m],
                spatial7[te_all], f_te_z, ds["temps"][te_all], ds["water_masks"][te_all], cal_pde_a[te_all],
                epochs_2d, True, (64, 8), seed + 300 + m, True, dev_2d,
            ))
        if dev_2d == "mps":
            res_2c_members = [_train_2c_operator_member(pl) for pl in p2_payloads]
        else:
            with ProcessPoolExecutor(max_workers=min(max_workers, n_ensemble)) as ex:
                res_2c_members = list(ex.map(_train_2c_operator_member, p2_payloads))
        torch.save([r["state_dict"] for r in res_2c_members], ens2d_cache)

    oob_2c_mu64 = np.zeros_like(ds["temps"][tr_all])
    oob_2c_sd64 = np.zeros_like(ds["temps"][tr_all])
    te_2c_mu64_list, te_2c_sd64_list = [], []
    te_2c_mu8_list, te_2c_sd8_list = [], []
    state_dicts_2c = []
    for r in res_2c_members:
        val_m = oob_fold_id == r["member_id"]
        oob_2c_mu64[val_m] = r["mu_val"]
        oob_2c_sd64[val_m] = r["sd_val"]
        te_2c_mu64_list.append(r["preds_by_res"][64][0])
        te_2c_sd64_list.append(r["preds_by_res"][64][1])
        te_2c_mu8_list.append(r["preds_by_res"][8][0])
        te_2c_sd8_list.append(r["preds_by_res"][8][1])
        state_dicts_2c.append(r["state_dict"])

    te_2c_mu64_ens = np.mean(np.stack(te_2c_mu64_list, axis=0), axis=0)
    te_2c_mu8_ens = np.mean(np.stack(te_2c_mu8_list, axis=0), axis=0)
    n_params_2c = res_2c_members[0]["n_params"]
    lat_2c_64 = float(np.mean([r["latency_by_res"][64] for r in res_2c_members]))
    lat_2c_8 = float(np.mean([r["latency_by_res"][8] for r in res_2c_members]))

    # Compute 2C scalar p15/bulk/p95 epistemic & aleatoric uncertainties at 64x64 and 8x8
    Y_te_t = torch.from_numpy(ds["temps"][te_all])
    M_te_t = torch.from_numpy(ds["water_masks"][te_all])
    S_te_t = torch.from_numpy(spatial7[te_all])
    A_te_t = torch.from_numpy(cal_pde_a[te_all])
    _, Y_te_8, M_te_8, A_te_8 = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, A_te_t, 8)
    M_te_8_np = M_te_8.numpy()
    Y_te_8_np = Y_te_8.numpy()

    def _extract_2d_ens_p15_uq(mu_list: List[np.ndarray], sd_list: List[np.ndarray], masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_p15 = np.stack([_scene_water_summaries(mu_m, masks)[1] for mu_m in mu_list], axis=0)  # (M, N)
        m_bulk = np.stack([_scene_water_summaries(mu_m, masks)[0] for mu_m in mu_list], axis=0)
        sd_a = np.stack(sd_list, axis=0)  # (M, N, 1, H, W)
        alea_p15 = np.zeros(len(masks), dtype=np.float32)
        for i in range(len(masks)):
            mi = masks[i, 0] > 0.5
            if mi.sum() >= 2:
                alea_p15[i] = float(np.sqrt(np.mean(sd_a[:, i, 0][:, mi] ** 2)))
            else:
                alea_p15[i] = float(np.sqrt(np.mean(sd_a[:, i, 0] ** 2)))
        epi_p15 = m_p15.std(axis=0).astype(np.float32)
        tot_p15 = np.sqrt(epi_p15 ** 2 + alea_p15 ** 2).astype(np.float32)
        return m_p15.mean(axis=0).astype(np.float32), epi_p15, alea_p15, tot_p15

    mu_2c_p15_64, epi_2c_p15_64, alea_2c_p15_64, tot_2c_p15_64 = _extract_2d_ens_p15_uq(
        te_2c_mu64_list, te_2c_sd64_list, ds["water_masks"][te_all]
    )
    mu_2c_p15_8, epi_2c_p15_8, alea_2c_p15_8, tot_2c_p15_8 = _extract_2d_ens_p15_uq(
        te_2c_mu8_list, te_2c_sd8_list, M_te_8_np
    )
    oob_2c_p15_mu = _scene_water_summaries(oob_2c_mu64, ds["water_masks"][tr_all])[1]
    oob_2c_p15_sd = np.array([
        float(np.sqrt(np.mean(oob_2c_sd64[i, 0][ds["water_masks"][tr_all][i, 0] > 0.5] ** 2)))
        if (ds["water_masks"][tr_all][i, 0] > 0.5).any() else 1.5
        for i in range(n_tr)
    ], dtype=np.float32)

    # ---- Classical 2B: Per-complex Weather+Ops Ridge + Train-only Plume Template ----
    ridge2b_pred = np.zeros_like(ds["temps"][te_all])
    w_cols = [0, 2, 6, 8, 12, 14, 21, 31, 34, 35, 37, 39]
    t0 = time.perf_counter()
    for cid, g_te in te_df.groupby("pond_complex_id"):
        idx_te_l = g_te.index.to_numpy()
        idx_tr_l = tr_df[tr_df["pond_complex_id"] == cid].index.to_numpy()
        b_hat = _fit_predict_ridge(f_tr_z[idx_tr_l][:, w_cols], obs_bulk_all[tr_all][idx_tr_l], f_te_z[idx_te_l][:, w_cols], alpha=10.0)
        for j_l, k_l in enumerate(idx_te_l):
            ridge2b_pred[k_l, 0] = b_hat[j_l] + tpl_raw[te_all][k_l, 0]
    lat_2b = (time.perf_counter() - t0) * 1000.0 / max(n_te, 1) * 100.0

    # Project 1A and 1B profiles onto 2D grid for 64x64 and 8x8 pixel evaluation
    pred_1a_2d_te = _project_1d_batch_to_2d(res_1a["profile_1d"][te_all], s_coords_hist[te_all], ds["water_masks"][te_all])
    pred_1b_2d_te = _project_1d_batch_to_2d(res_1b["profile_1d"][te_all], s_coords_hist[te_all], ds["water_masks"][te_all])
    # Uniform broadcast 2D fields for 0D models (for fair water_rmse_c comparison!)
    pred_0a_2d_te = np.broadcast_to(res_0a["t_bulk_c"][te_all][:, None, None, None], ds["temps"][te_all].shape).copy()
    pred_0b_2d_te = np.broadcast_to(res_0b["t_bulk_c"][te_all][:, None, None, None], ds["temps"][te_all].shape).copy()
    pred_0r_2d_te = np.broadcast_to(mu_0r_te[:, 0:1, None, None], ds["temps"][te_all].shape).copy()
    pred_0c_2d_te = np.broadcast_to(mu_0c_te[:, 0:1, None, None], ds["temps"][te_all].shape).copy()

    # Assemble chronological comparison table across ALL 11 variants (0A..2C)!
    ls_te = (te_df["sensor"] == "landsat").to_numpy()
    eco_te = (te_df["sensor"] == "ecostress").to_numpy()
    eia_te = te_df["eia_intake_avg_c"].to_numpy(dtype=np.float64)

    chrono_specs = [
        ("0A_Steady_FirstLaw", "0D Physics", 0, lat_0a, pred_0a_2d_te, res_0a["t_bulk_c"][te_all], res_0a["t_intake_c"][te_all], res_0a["t_hotspot_c"][te_all], None),
        ("0A_Steady_Offset1.27C", "0D Physics", 1, lat_0a, pred_0a_2d_te, res_0a_off["t_bulk_c"][te_all], res_0a_off["t_intake_c"][te_all], res_0a_off["t_hotspot_c"][te_all], None),
        ("0B_Transient_ODE", "0D Physics", 0, lat_0b, pred_0b_2d_te, res_0b["t_bulk_c"][te_all], res_0b["t_intake_c"][te_all], res_0b["t_hotspot_c"][te_all], None),
        ("0C_Scalar_Ridge", "0D ML", 123, lat_0r, pred_0r_2d_te, mu_0r_te[:, 0], mu_0r_te[:, 1], mu_0r_te[:, 2], None),
        ("0C_Scalar_MLP_Ens", "0D ML", n_params_0c, lat_0c, pred_0c_2d_te, mu_0c_te[:, 0], mu_0c_te[:, 1], mu_0c_te[:, 2], None),
        ("1A_PlugFlow_NTU", "1D Physics", 0, lat_1a, pred_1a_2d_te, res_1a["t_bulk_c"][te_all], res_1a["t_intake_c"][te_all], res_1a["t_hotspot_c"][te_all], None),
        ("1B_Transient_ADE", "1D Physics", 0, lat_1b, pred_1b_2d_te, res_1b["t_bulk_c"][te_all], res_1b["t_intake_c"][te_all], res_1b["t_hotspot_c"][te_all], None),
        ("1C_ThermalPond1D_Ens", "1D ML", n_params_1c, lat_1c, pred_1c_2d_te, m1c_bulk.mean(axis=0), m1c_p15.mean(axis=0), m1c_p95.mean(axis=0), None),
        ("2A_PDE_Prior_Cal", "2D Physics", 0, 250.0, cal_pde_a[te_all], None, None, None, None),
        ("2B_Ridge_Template", "2D Stat", 1183, lat_2b, ridge2b_pred, None, None, None, None),
        ("2C_ThermalPond2D_Ens", "2D ML", n_params_2c, lat_2c_8, te_2c_mu64_ens, None, None, None, te_2c_mu8_ens),
    ]

    chrono_rows: List[Dict[str, Any]] = []
    for name, tier_grp, n_par, lat_ms, field64, p_bulk, p_in, p_hot, field8_direct in chrono_specs:
        m64_all = evaluate_predictions_np(field64, ds["temps"][te_all], ds["water_masks"][te_all])
        m64_ls = evaluate_predictions_np(field64[ls_te], ds["temps"][te_all][ls_te], ds["water_masks"][te_all][ls_te])
        m64_eco = evaluate_predictions_np(field64[eco_te], ds["temps"][te_all][eco_te], ds["water_masks"][te_all][eco_te])

        if field8_direct is not None:
            f8 = field8_direct
        else:
            _, f8_t, _, _ = downsample_batch_masked(S_te_t, torch.from_numpy(field64), M_te_t, A_te_t, 8)
            f8 = f8_t.numpy()
        m8_all = evaluate_predictions_np(f8, Y_te_8_np, M_te_8_np)
        m8_ls = evaluate_predictions_np(f8[ls_te], Y_te_8_np[ls_te], M_te_8_np[ls_te])
        m8_eco = evaluate_predictions_np(f8[eco_te], Y_te_8_np[eco_te], M_te_8_np[eco_te])

        if p_bulk is None:
            p_bulk, p_in, p_hot = _scene_water_summaries(field64, ds["water_masks"][te_all])
        p_bulk_8, p_in_8, _ = _scene_water_summaries(f8, M_te_8_np)
        sc_all = _eval_scalar_bundle(obs_bulk_all[te_all], obs_p15_all[te_all], obs_p95_all[te_all], p_bulk, p_in, p_hot, eia_te, thermo)
        eia_ok = np.isfinite(eia_te)
        eia_mae_8 = float(np.mean(np.abs((p_in if tier_grp.startswith("0D") else p_in_8)[eia_ok] - eia_te[eia_ok])))
        eia_bias_8 = float(np.mean((p_in if tier_grp.startswith("0D") else p_in_8)[eia_ok] - eia_te[eia_ok]))
        eia_r_8 = float(np.corrcoef((p_in if tier_grp.startswith("0D") else p_in_8)[eia_ok], eia_te[eia_ok])[0, 1])

        chrono_rows.append({
            "model": name,
            "tier": tier_grp,
            "n_params": int(n_par),
            "infer_ms_per_100": float(lat_ms),
            "water_rmse_64_all_c": m64_all["water_rmse_c"],
            "water_rmse_8_all_c": m8_all["water_rmse_c"],
            "water_rmse_64_ls_c": m64_ls["water_rmse_c"],
            "water_rmse_8_ls_c": m8_ls["water_rmse_c"],
            "water_rmse_64_eco_c": m64_eco["water_rmse_c"],
            "water_rmse_8_eco_c": m8_eco["water_rmse_c"],
            "spatial_r2_64": m64_all["spatial_r2"],
            "bulk_mae_c": sc_all["bulk_mae_c"],
            "intake_p15_mae_c": sc_all["intake_p15_mae_c"],
            "hotspot_p95_mae_c": sc_all["hotspot_p95_mae_c"],
            "rankine_eff_mae_pp": sc_all["rankine_eff_mae_pp"],
            "eia_intake_mae_64_c": sc_all["eia_intake_mae_c"],
            "eia_intake_mae_8_c": eia_mae_8,
            "eia_intake_bias_8_c": eia_bias_8,
            "eia_intake_r_8": eia_r_8,
        })
    chrono_df = pd.DataFrame(chrono_rows)
    chrono_df.to_csv(csv_dir / "model_complexity_chronological_2024_2025.csv", index=False)

    # ---- Mondrian Conformal Calibration & UQ Diagnostics on 2024-2025 Holdout ----
    uq_rows: List[Dict[str, Any]] = []

    def _eval_and_record_uq(
        model_name: str,
        tier_label: str,
        target_label: str,
        y_cal: np.ndarray, mu_cal: np.ndarray, sd_cal: np.ndarray, g_cal: np.ndarray,
        y_eval: np.ndarray, mu_eval: np.ndarray, sd_tot: np.ndarray, g_eval: np.ndarray,
        sd_epi: Optional[np.ndarray] = None, sd_alea: Optional[np.ndarray] = None,
        slices: Optional[Dict[str, np.ndarray]] = None,
    ) -> MondrianConformalCalibrator:
        cal = MondrianConformalCalibrator(sigma_floor=0.30, min_group_size=25).fit(
            y_cal, mu_cal, sd_cal, groups_cal=g_cal, levels=(0.50, 0.80, 0.90)
        )
        q_te = cal.predict_multipliers(len(y_eval), groups=g_eval, levels=(0.50, 0.80, 0.90))
        m_all = compute_uq_metrics(y_eval, mu_eval, sd_tot, sd_epi, sd_alea, conformal_q=q_te)
        uq_rows.append({"model": model_name, "tier": tier_label, "target": target_label, "slice": "All_2024_2025", **m_all})
        if slices is not None:
            for sl_name, sl_mask in slices.items():
                if sl_mask.sum() < 10:
                    continue
                q_sl = {lvl: arr[sl_mask] for lvl, arr in q_te.items()}
                m_sl = compute_uq_metrics(
                    y_eval[sl_mask], mu_eval[sl_mask], sd_tot[sl_mask],
                    sd_epi[sl_mask] if sd_epi is not None else None,
                    sd_alea[sl_mask] if sd_alea is not None else None,
                    conformal_q=q_sl,
                )
                uq_rows.append({"model": model_name, "tier": tier_label, "target": target_label, "slice": sl_name, **m_sl})
        return cal

    te_slices = {
        "Landsat": ls_te,
        "ECOSTRESS": eco_te,
        "ECO_Night_00_06": (te_df["sensor"] == "ecostress").to_numpy() & (te_df["diurnal_bin"] == "night_00_06").to_numpy(),
        "ECO_Afternoon_12_18": (te_df["sensor"] == "ecostress").to_numpy() & (te_df["diurnal_bin"] == "afternoon_12_18").to_numpy(),
        "RC_Ponds": (~te_df["is_once_through_pond"].to_numpy(dtype=bool)),
        "OC_Ponds": te_df["is_once_through_pond"].to_numpy(dtype=bool),
        "CEMS_Matched": te_df["cems_matched"].to_numpy(dtype=bool),
        "Nuclear_NRC": te_df["primary_fuel_group"].isin(["NUC", "NUCLEAR"]).to_numpy(),
    }

    # Physics baselines with constant sigma=1.0 -> pure split/Mondrian conformal residual intervals
    _eval_and_record_uq(
        "0A_Steady_Offset1.27C", "0D Physics", "intake_p15",
        obs_p15_all[tr_all], res_0a_off["t_intake_c"][tr_all], np.ones(n_tr), groups_tr,
        obs_p15_all[te_all], res_0a_off["t_intake_c"][te_all], np.ones(n_te), groups_te,
        slices={"Landsat": ls_te, "ECOSTRESS": eco_te},
    )
    _eval_and_record_uq(
        "1A_PlugFlow_NTU", "1D Physics", "intake_p15",
        obs_p15_all[tr_all], res_1a["t_intake_c"][tr_all], np.ones(n_tr), groups_tr,
        obs_p15_all[te_all], res_1a["t_intake_c"][te_all], np.ones(n_te), groups_te,
        slices={"Landsat": ls_te, "ECOSTRESS": eco_te},
    )
    _eval_and_record_uq(
        "0C_Scalar_MLP_Ens", "0D ML", "intake_p15",
        obs_p15_all[tr_all], oob_0c_mu[:, 1], oob_0c_sd[:, 1], groups_tr,
        obs_p15_all[te_all], mu_0c_te[:, 1], tot_0c_te[:, 1], groups_te,
        sd_epi=epi_0c_te[:, 1], sd_alea=alea_0c_te[:, 1], slices=te_slices,
    )
    _eval_and_record_uq(
        "1C_ThermalPond1D_Ens", "1D ML", "intake_p15",
        obs_p15_all[tr_all], oob_1c_p15_mu, oob_1c_p15_sd, groups_tr,
        obs_p15_all[te_all], m1c_p15.mean(axis=0), tot_1c_p15, groups_te,
        sd_epi=epi_1c_p15, sd_alea=alea_1c_p15, slices=te_slices,
    )
    _eval_and_record_uq(
        "2C_ThermalPond2D_Ens_64x64", "2D ML", "intake_p15",
        obs_p15_all[tr_all], oob_2c_p15_mu, oob_2c_p15_sd, groups_tr,
        obs_p15_all[te_all], mu_2c_p15_64, tot_2c_p15_64, groups_te,
        sd_epi=epi_2c_p15_64, sd_alea=alea_2c_p15_64, slices=te_slices,
    )
    _eval_and_record_uq(
        "2C_ThermalPond2D_Ens_8x8", "2D ML", "intake_p15",
        obs_p15_all[tr_all], oob_2c_p15_mu, oob_2c_p15_sd, groups_tr,
        obs_p15_all[te_all], mu_2c_p15_8, tot_2c_p15_8, groups_te,
        sd_epi=epi_2c_p15_8, sd_alea=alea_2c_p15_8, slices={"Landsat": ls_te, "ECOSTRESS": eco_te},
    )

    # Also test conformal calibration against INDEPENDENT IN-SITU EIA-923 intake thermometers!
    eia_tr_ok = np.isfinite(tr_df["eia_intake_avg_c"].to_numpy(dtype=np.float64))
    eia_te_ok = np.isfinite(eia_te)
    for m_nm, t_lbl, mu_c, sd_c, mu_e, sd_e in [
        ("0A_Steady_Offset1.27C", "0D Physics", res_0a_off["t_intake_c"][tr_all], np.ones(n_tr), res_0a_off["t_intake_c"][te_all], np.ones(n_te)),
        ("1A_PlugFlow_NTU", "1D Physics", res_1a["t_intake_c"][tr_all], np.ones(n_tr), res_1a["t_intake_c"][te_all], np.ones(n_te)),
        ("0C_Scalar_MLP_Ens", "0D ML", oob_0c_mu[:, 1], oob_0c_sd[:, 1], mu_0c_te[:, 1], tot_0c_te[:, 1]),
        ("1C_ThermalPond1D_Ens", "1D ML", oob_1c_p15_mu, oob_1c_p15_sd, m1c_p15.mean(axis=0), tot_1c_p15),
        ("2C_ThermalPond2D_Ens_8x8", "2D ML", oob_2c_p15_mu, oob_2c_p15_sd, mu_2c_p15_8, tot_2c_p15_8),
    ]:
        _eval_and_record_uq(
            m_nm, t_lbl, "eia923_insitu_intake",
            tr_df["eia_intake_avg_c"].to_numpy(dtype=np.float64)[eia_tr_ok], mu_c[eia_tr_ok], sd_c[eia_tr_ok], groups_tr[eia_tr_ok],
            eia_te[eia_te_ok], mu_e[eia_te_ok], sd_e[eia_te_ok], groups_te[eia_te_ok],
        )

    uq_df = pd.DataFrame(uq_rows)
    uq_df.to_csv(csv_dir / "uq_calibration_and_sharpness.csv", index=False)

    # =========================================================================
    # PART 4: 5-Fold Complex-Grouped Zero-Shot Unseen-Plant Transfer (0D/1D/2D)
    # =========================================================================
    zs_csv_path = csv_dir / "model_complexity_zeroshot_cv.csv"
    if reuse_zeroshot and zs_csv_path.exists():
        print("[4/6] Reusing verified 5-fold zero-shot CV table:", zs_csv_path, flush=True)
        zs_df = pd.read_csv(zs_csv_path)
    else:
        print(f"[4/6] Running 5-fold complex-grouped zero-shot unseen-plant CV across 0D, 1D, and 2D (2D on {dev_2d})...", flush=True)
        folds = _make_stratified_complex_folds(df, n_folds=5)

        s_coords_zs = np.zeros((len(df), 64, 64), dtype=np.float32)
        for i in range(len(df)):
            s_coords_zs[i] = compute_streamline_coordinate_2d(
                ds["water_masks"][i, 0] > 0.5,
                flow_potential_phi=None,
                powerhouse_prox=ds["spatial4"][i, 2],
                shore_dist=ds["spatial4"][i, 1],
            )
        spatial1d_zs, target1d_zs, anchor1d_zs = _build_1d_tensors_from_2d(
            ds, s_coords_zs, res_1a["profile_1d"], tpl_raw=None, n_cells=N_CELLS_1D
        )

        oof_0r_zs = np.zeros((len(df), 3), dtype=np.float32)
        oof_0c_zs_mu = np.zeros((len(df), 3), dtype=np.float32)
        oof_0c_zs_sd = np.zeros((len(df), 3), dtype=np.float32)
        oof_1c_zs_mu = np.zeros((len(df), N_CELLS_1D), dtype=np.float32)
        oof_1c_zs_sd = np.zeros((len(df), N_CELLS_1D), dtype=np.float32)
        oof_2c_zs_mu = np.zeros_like(ds["temps"])
        oof_2c_zs_sd = np.zeros_like(ds["temps"])

        p0_zs_pl, p1_zs_pl, p2_zs_pl = [], [], []
        for k in range(5):
            te_k = folds == k
            tr_k = ~te_k
            assert set(df.loc[tr_k, "pond_complex_id"]).isdisjoint(set(df.loc[te_k, "pond_complex_id"]))
            fk_tr, fk_te = _zscore(ds["forcing"][tr_k], ds["forcing"][te_k])
            for j_t in range(3):
                oof_0r_zs[te_k, j_t] = a0_all[te_k, 0] + _fit_predict_ridge(fk_tr, obs_3_all[tr_k, j_t] - a0_all[tr_k, 0], fk_te, alpha=35.0)
            p0_zs_pl.append((k, fk_tr, a0_all[tr_k], obs_3_all[tr_k], fk_te, a0_all[te_k], fk_te, a0_all[te_k], epochs_0d, seed + 400 + k))
            p1_zs_pl.append((k, spatial1d_zs[tr_k], fk_tr, anchor1d_zs[tr_k], target1d_zs[tr_k], spatial1d_zs[te_k], fk_te, anchor1d_zs[te_k], spatial1d_zs[te_k], fk_te, anchor1d_zs[te_k], epochs_1d, seed + 500 + k))
            p2_zs_pl.append((
                k, ds["spatial4"][tr_k], fk_tr, ds["temps"][tr_k], ds["water_masks"][tr_k], ds["fl_anchor"][tr_k],
                ds["spatial4"][te_k], fk_te, ds["fl_anchor"][te_k],
                ds["spatial4"][te_k], fk_te, ds["temps"][te_k], ds["water_masks"][te_k], ds["fl_anchor"][te_k],
                26, True, (64,), seed + 600 + k, False, dev_2d,
            ))

        with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as ex:
            for r in ex.map(_train_0c_mlp_member, p0_zs_pl):
                te_k = folds == r["member_id"]
                oof_0c_zs_mu[te_k] = r["mu_te"]
                oof_0c_zs_sd[te_k] = r["sd_te"]
        with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as ex:
            for r in ex.map(_train_1c_operator_member, p1_zs_pl):
                te_k = folds == r["member_id"]
                oof_1c_zs_mu[te_k] = r["mu_te"][:, 0, :]
                oof_1c_zs_sd[te_k] = r["sd_te"][:, 0, :]
        if dev_2d == "mps":
            r2_zs_list = [_train_2c_operator_member(pl) for pl in p2_zs_pl]
        else:
            with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as ex:
                r2_zs_list = list(ex.map(_train_2c_operator_member, p2_zs_pl))
        for r in r2_zs_list:
            te_k = folds == r["member_id"]
            oof_2c_zs_mu[te_k] = r["preds_by_res"][64][0]
            oof_2c_zs_sd[te_k] = r["preds_by_res"][64][1]

        ls_all = (df["sensor"] == "landsat").to_numpy()
        eia_all = df["eia_intake_avg_c"].to_numpy(dtype=np.float64)
        p1c_zs_2d = _project_1d_batch_to_2d(oof_1c_zs_mu, s_coords_zs, ds["water_masks"])
        p1a_zs_2d = _project_1d_batch_to_2d(res_1a["profile_1d"], s_coords_zs, ds["water_masks"])
        p1b_zs_2d = _project_1d_batch_to_2d(res_1b["profile_1d"], s_coords_zs, ds["water_masks"])
        p0a_zs_2d = np.broadcast_to(res_0a["t_bulk_c"][:, None, None, None], ds["temps"].shape).copy()
        p0b_zs_2d = np.broadcast_to(res_0b["t_bulk_c"][:, None, None, None], ds["temps"].shape).copy()
        p0r_zs_2d = np.broadcast_to(oof_0r_zs[:, 0:1, None, None], ds["temps"].shape).copy()
        p0c_zs_2d = np.broadcast_to(oof_0c_zs_mu[:, 0:1, None, None], ds["temps"].shape).copy()

        zs_specs = [
            ("0A_Steady_FirstLaw", "0D Physics", p0a_zs_2d, res_0a["t_bulk_c"], res_0a["t_intake_c"], res_0a["t_hotspot_c"], np.ones(len(df))),
            ("0A_Steady_Offset1.27C", "0D Physics", p0a_zs_2d, res_0a_off["t_bulk_c"], res_0a_off["t_intake_c"], res_0a_off["t_hotspot_c"], np.ones(len(df))),
            ("0B_Transient_ODE", "0D Physics", p0b_zs_2d, res_0b["t_bulk_c"], res_0b["t_intake_c"], res_0b["t_hotspot_c"], np.ones(len(df))),
            ("0C_Scalar_Ridge_ZS", "0D ML", p0r_zs_2d, oof_0r_zs[:, 0], oof_0r_zs[:, 1], oof_0r_zs[:, 2], np.ones(len(df))),
            ("0C_Scalar_MLP_ZS", "0D ML", p0c_zs_2d, oof_0c_zs_mu[:, 0], oof_0c_zs_mu[:, 1], oof_0c_zs_mu[:, 2], oof_0c_zs_sd[:, 1]),
            ("1A_PlugFlow_NTU", "1D Physics", p1a_zs_2d, res_1a["t_bulk_c"], res_1a["t_intake_c"], res_1a["t_hotspot_c"], np.ones(len(df))),
            ("1B_Transient_ADE", "1D Physics", p1b_zs_2d, res_1b["t_bulk_c"], res_1b["t_intake_c"], res_1b["t_hotspot_c"], np.ones(len(df))),
            ("1C_ThermalPond1D_ZS", "1D ML", p1c_zs_2d, oof_1c_zs_mu.mean(axis=1), np.percentile(oof_1c_zs_mu, 15.0, axis=1), np.percentile(oof_1c_zs_mu, 95.0, axis=1), np.sqrt(np.mean(oof_1c_zs_sd[:, -6:] ** 2, axis=1))),
            ("2C_ThermalPond2D_ZS", "2D ML", oof_2c_zs_mu, None, None, None, np.array([float(np.sqrt(np.mean(oof_2c_zs_sd[i, 0][ds["water_masks"][i, 0] > 0.5] ** 2))) if (ds["water_masks"][i, 0] > 0.5).any() else 2.0 for i in range(len(df))], dtype=np.float32)),
        ]

        zs_rows: List[Dict[str, Any]] = []
        groups_all = _mondrian_groups(df)
        for name, tier_grp, field64, p_b, p_i, p_h, sig_i in zs_specs:
            m_all = evaluate_predictions_np(field64, ds["temps"], ds["water_masks"])
            m_ls = evaluate_predictions_np(field64[ls_all], ds["temps"][ls_all], ds["water_masks"][ls_all])
            if p_b is None:
                p_b, p_i, p_h = _scene_water_summaries(field64, ds["water_masks"])
            sc = _eval_scalar_bundle(obs_bulk_all, obs_p15_all, obs_p95_all, p_b, p_i, p_h, eia_all, thermo)
            lo90 = np.zeros(len(df))
            hi90 = np.zeros(len(df))
            for k in range(5):
                te_k = folds == k
                tr_k = ~te_k
                cal_k = MondrianConformalCalibrator(sigma_floor=0.35, min_group_size=30).fit(
                    obs_p15_all[tr_k], p_i[tr_k], sig_i[tr_k], groups_cal=groups_all[tr_k], levels=(0.90,)
                )
                lo90[te_k], hi90[te_k] = cal_k.predict_intervals(p_i[te_k], sig_i[te_k], groups=groups_all[te_k], level=0.90)
            cov90_zs = float(np.mean((obs_p15_all >= lo90) & (obs_p15_all <= hi90)))
            width90_zs = float(np.mean(hi90 - lo90))

            zs_rows.append({
                "model": name,
                "tier": tier_grp,
                "water_rmse_all_c": m_all["water_rmse_c"],
                "water_rmse_ls_c": m_ls["water_rmse_c"],
                "bulk_mae_c": sc["bulk_mae_c"],
                "intake_p15_mae_c": sc["intake_p15_mae_c"],
                "hotspot_p95_mae_c": sc["hotspot_p95_mae_c"],
                "rankine_eff_mae_pp": sc["rankine_eff_mae_pp"],
                "eia_intake_mae_c": sc["eia_intake_mae_c"],
                "eia_intake_r": sc["eia_intake_r"],
                "zs_conformal90_cov": cov90_zs,
                "zs_conformal90_width_c": width90_zs,
            })
        zs_df = pd.DataFrame(zs_rows)
        zs_df.to_csv(zs_csv_path, index=False)

    # =========================================================================
    # PART 5: Historical Nuclear Rankine UQ Validation
    # =========================================================================
    print("[5/6] Propagating UQ through all 10 U.S. nuclear cooling-pond stations...")
    hist_rankine_df = run_historical_rankine_uq(data_dir=data_dir, raw_dir=raw_dir, n_mc=1500, seed=seed)
    hist_rankine_df.to_csv(csv_dir / "historical_rankine_uq.csv", index=False)

    # =========================================================================
    # PART 6: CONUS Compound Heatwave Stress Test (Exp F) — 0D/1D/2D + MC + Sobol
    # =========================================================================
    print("[6/6] Running Exp F CONUS heatwave stress test across 0D, 1D, and 2D with Monte Carlo UQ & Saltelli Sobol decomposition...")
    ops = pd.read_csv(data_dir / "eia923_monthly_operations.csv")
    active = pc[pc["fleet_tier"].isin(["tier1_primary_active", "tier2_extended_active"])].copy().reset_index(drop=True)
    q95_eia = ops.groupby("plant_id_eia")["q_reject_condenser_mwth"].quantile(0.95)
    active["q_peak_mwth"] = active["plant_id_eia"].map(q95_eia)
    miss = active["q_peak_mwth"].isna() | (active["q_peak_mwth"] <= 1.0)
    active.loc[miss, "q_peak_mwth"] = active.loc[miss, "summer_capacity_mw"] * (1.0 / 0.35 - 1.0)

    active["is_primary_tower"] = active["cooling_type_1"].isin(["RI", "RN", "RF"])
    active["is_hybrid_pond_tower"] = (~active["is_primary_tower"]) & active["cooling_type_2"].isin(["RI", "RN", "RF"])
    active["q_pond_peak_mwth"] = np.where(
        active["is_primary_tower"], 0.0,
        np.where(active["is_hybrid_pond_tower"], 0.50 * active["q_peak_mwth"], active["q_peak_mwth"]),
    )
    cx_q_peak = active.groupby("pond_complex_id")["q_pond_peak_mwth"].sum().to_dict()
    active["cx_q_pond_peak_mwth"] = active["pond_complex_id"].map(cx_q_peak)
    active["cx_q_ratio"] = np.where(
        active["q_pond_peak_mwth"] > 1.0,
        active["cx_q_pond_peak_mwth"] / active["q_pond_peak_mwth"],
        1.0,
    )

    # Map complex attributes onto active plants
    cx_idx = cx
    active["area_m2_eff"] = active.apply(
        lambda r: max(
            float(cx_idx.loc[r["pond_complex_id"], "reconciled_pond_area_m2"]),
            float(cx_idx.loc[r["pond_complex_id"], "sat_water_area_acres"]) * ACRES_TO_M2
            if (str(r["cooling_type_1"]) in ("ON", "OC") and pd.notna(cx_idx.loc[r["pond_complex_id"], "sat_water_area_acres"]))
            else 0.0,
        ),
        axis=1,
    )
    active["pond_depth_m"] = active["pond_complex_id"].map(cx_idx["eia_pond_depth_m"].to_dict()).fillna(3.5)
    active["is_oc_eff"] = active.apply(
        lambda r: bool(cx_idx.loc[r["pond_complex_id"], "is_once_through_pond"]) or str(r["cooling_type_1"]) == "ON",
        axis=1,
    )
    active["has_helper_tower_eff"] = active.apply(
        lambda r: bool(cx_idx.loc[r["pond_complex_id"], "has_helper_tower"]) or bool(r["is_hybrid_pond_tower"]),
        axis=1,
    )
    active["mean_withdraw_gpm"] = active["pond_complex_id"].map(cx_idx["mean_withdraw_gpm"].to_dict()).fillna(100000.0)
    active["mean_discharge_gpm"] = active["pond_complex_id"].map(cx_idx["mean_discharge_gpm"].to_dict()).fillna(0.0)
    active["river_flush_fraction"] = active["pond_complex_id"].map(cx_idx["river_flush_fraction"].to_dict()).fillna(0.0)
    active["audit_is_open"] = active["pond_complex_id"].map(
        cx_idx["eia_area_audit_status"].isin(["open_reservoir_or_bay", "smaller_or_partial_water", "larger_shared_reservoir"]).to_dict()
    ).fillna(False)

    # Extract 8 annual JJA 72h p95 heatwave samples + overall p95 baseline per active complex
    era_dir = raw_dir / "era5_hourly"
    jja_annual_samples: Dict[str, np.ndarray] = {}
    jja_baseline_met: Dict[str, Dict[str, float]] = {}
    for cid in active["pond_complex_id"].unique():
        edf = pd.read_parquet(era_dir / f"{cid}_era5_hourly_2018_2025.parquet")
        jja = edf[edf.index.month.isin([6, 7, 8])][["AirTemp_C", "RH_pct", "Wind_ms", "Shortwave_Wm2", "T_eq_C"]].rolling(72, min_periods=24).mean().dropna()
        idx_p95 = (jja["T_eq_C"] - jja["T_eq_C"].quantile(0.95)).abs().idxmin()
        r95 = jja.loc[idx_p95]
        jja_baseline_met[str(cid)] = {
            "air_p95": float(r95["AirTemp_C"]), "rh_p95": float(r95["RH_pct"]),
            "wind_p95": float(r95["Wind_ms"]), "sw_p95": float(r95["Shortwave_Wm2"]),
            "air_mean": float(jja["AirTemp_C"].mean()),
        }
        yr_rows = []
        for _, gy in jja.groupby(jja.index.year):
            if len(gy) < 48:
                continue
            iy = (gy["T_eq_C"] - gy["T_eq_C"].quantile(0.95)).abs().idxmin()
            ry = gy.loc[iy]
            yr_rows.append([float(ry["AirTemp_C"]), float(ry["RH_pct"]), float(ry["Wind_ms"]), float(ry["Shortwave_Wm2"])])
        jja_annual_samples[str(cid)] = np.asarray(yr_rows, dtype=np.float64)
    active["jja_air_mean"] = active["pond_complex_id"].map({k: v["air_mean"] for k, v in jja_baseline_met.items()})

    scenarios = [
        ("baseline_2018_2025_p95", 0.0, 1.00),
        ("moderate_plus2C_m10w", 2.0, 0.90),
        ("severe_plus4C_m15w", 4.0, 0.85),
        ("extreme_plus6C_m20w", 6.0, 0.80),
    ]

    # Evaluate the trained 5-member 2D ThermalPondOperator ensemble on all active plants across all 4 heatwave scenarios!
    op2d_shifts_1030 = _evaluate_2d_ensemble_on_heatwaves(
        state_dicts_2c, f_mu.squeeze(0), f_sd.squeeze(0), ds, tr_all, extra3, cal_pde_a,
        active, jja_baseline_met, scenarios, solar_hour=10.5,
    )
    op2d_shifts_1500 = _evaluate_2d_ensemble_on_heatwaves(
        state_dicts_2c, f_mu.squeeze(0), f_sd.squeeze(0), ds, tr_all, extra3, cal_pde_a,
        active, jja_baseline_met, scenarios, solar_hour=15.0,
    )

    # Calibrated residual intake stds (from held-out 2024-2025 Landsat p15 / EIA validation, de-biased for spatial residual)
    # Note: we use empirical held-out intake MAE * sqrt(pi/2) scaled to physical intake error
    tier_intake_sigmas = {
        "0A_steady": float(chrono_df.loc[chrono_df["model"] == "0A_Steady_Offset1.27C", "intake_p15_mae_c"].iloc[0]) * 0.70,
        "0B_transient": float(chrono_df.loc[chrono_df["model"] == "0B_Transient_ODE", "intake_p15_mae_c"].iloc[0]) * 0.65,
        "1A_plugflow": float(chrono_df.loc[chrono_df["model"] == "1A_PlugFlow_NTU", "intake_p15_mae_c"].iloc[0]) * 0.65,
        "1B_ade": float(chrono_df.loc[chrono_df["model"] == "1B_Transient_ADE", "intake_p15_mae_c"].iloc[0]) * 0.65,
        "2C_operator2d": float(chrono_df.loc[chrono_df["model"] == "2C_ThermalPond2D_Ens", "intake_p15_mae_c"].iloc[0]) * 0.85,
    }

    P = len(active)
    group_dims = {"G1": 3 + P, "G2": 1 + P, "G3": 4, "G4": 2 + P, "G5": 4, "G6": 1 + P}
    rng_mc = np.random.default_rng(seed + 900)
    u_mc = {g: rng_mc.random((n_mc, d)) for g, d in group_dims.items()}
    # Deterministic point-estimate helper (median u=0.5, zero local noise)
    u_det = {g: np.full((1, d), 0.5, dtype=np.float64) for g, d in group_dims.items()}
    # Use overall p95 year approximation by averaging across all years for deterministic comparison
    jja_det_samples = {cid: np.array([[v["air_p95"], v["rh_p95"], v["wind_p95"], v["sw_p95"]]]) for cid, v in jja_baseline_met.items()}

    is_rc_mask = (~active["is_primary_tower"].to_numpy(dtype=bool)) & (~active["is_oc_eff"].to_numpy(dtype=bool))
    is_oc_mask = (~active["is_primary_tower"].to_numpy(dtype=bool)) & active["is_oc_eff"].to_numpy(dtype=bool)
    rc_cap_gw = float(active.loc[is_rc_mask, "summer_capacity_mw"].sum() / 1e3)
    oc_cap_gw = float(active.loc[is_oc_mask, "summer_capacity_mw"].sum() / 1e3)

    heatwave_rows: List[Dict[str, Any]] = []
    mc_store: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for humidity_mode, vary_rh in [("const_RH", False), ("uncertain_humidity", True)]:
        for tier_key, op2d_dict in [
            ("0A_steady", None),
            ("0B_transient", None),
            ("1A_plugflow", None),
            ("1B_ade", None),
            ("2C_operator2d", op2d_shifts_1030),
        ]:
            for sname, dt_air, w_mult in scenarios:
                op_pair = op2d_dict[sname] if op2d_dict is not None else None
                det = _evaluate_fleet_tier_deterministic_and_mc(
                    tier_key, active, jja_det_samples, dt_air, w_mult, u_det,
                    op2d_shift_by_plant=op_pair, calibrated_intake_sigma_c=0.0,
                    vary_humidity_regime=False, fixed_trip_40c=True,
                )
                mc = _evaluate_fleet_tier_deterministic_and_mc(
                    tier_key, active, jja_annual_samples, dt_air, w_mult, u_mc,
                    op2d_shift_by_plant=op_pair, calibrated_intake_sigma_c=tier_intake_sigmas[tier_key],
                    vary_humidity_regime=vary_rh, fixed_trip_40c=False,
                )
                mc_store[(humidity_mode, tier_key, sname)] = mc

                st_tot = summarize_mc_vector(mc["fleet_total_gw"])
                st_sm = summarize_mc_vector(mc["fleet_smooth_gw"])
                st_tr = summarize_mc_vector(mc["fleet_trip_gw"])
                st_in = summarize_mc_vector(mc["mean_intake_c"])
                st_nt = summarize_mc_vector(mc["n_tripped"])

                # RC vs OC fractional capacity loss ratio posterior
                rc_pct = (mc["total_derate_mw"][:, is_rc_mask].sum(axis=1) / 1e3) / max(rc_cap_gw, 1e-6) * 100.0
                oc_pct = (mc["total_derate_mw"][:, is_oc_mask].sum(axis=1) / 1e3) / max(oc_cap_gw, 1e-6) * 100.0
                rc_oc_ratio = rc_pct / np.maximum(oc_pct, 0.25)
                st_rat = summarize_mc_vector(rc_oc_ratio)

                heatwave_rows.append({
                    "humidity_mode": humidity_mode,
                    "tier": tier_key,
                    "scenario": sname,
                    "delta_air_c": dt_air,
                    "wind_mult": w_mult,
                    "det_total_gw": float(det["fleet_total_gw"][0]),
                    "det_smooth_gw": float(det["fleet_smooth_gw"][0]),
                    "det_n_tripped": int(det["n_tripped"][0]),
                    "det_mean_intake_c": float(det["mean_intake_c"][0]),
                    "total_gw_p50": st_tot["p50"],
                    "total_gw_mean": st_tot["mean"],
                    "total_gw_mcse": st_tot["mcse_mean"],
                    "total_gw_p05": st_tot["p05"],
                    "total_gw_p95": st_tot["p95"],
                    "total_gw_ci90_width": st_tot["ci90_width"],
                    "smooth_gw_p50": st_sm["p50"],
                    "smooth_gw_p05": st_sm["p05"],
                    "smooth_gw_p95": st_sm["p95"],
                    "smooth_gw_ci90_width": st_sm["ci90_width"],
                    "trip_gw_p50": st_tr["p50"],
                    "trip_gw_p05": st_tr["p05"],
                    "trip_gw_p95": st_tr["p95"],
                    "n_tripped_p50": st_nt["p50"],
                    "n_tripped_p05": st_nt["p05"],
                    "n_tripped_p95": st_nt["p95"],
                    "mean_intake_p50_c": st_in["p50"],
                    "mean_intake_p05_c": st_in["p05"],
                    "mean_intake_p95_c": st_in["p95"],
                    "rc_loss_pct_p50": float(np.median(rc_pct)),
                    "oc_loss_pct_p50": float(np.median(oc_pct)),
                    "rc_over_oc_ratio_p50": st_rat["p50"],
                    "rc_over_oc_ratio_p05": st_rat["p05"],
                    "rc_over_oc_ratio_p95": st_rat["p95"],
                    "prob_rc_gt_2x_oc": float(np.mean(rc_pct > 2.0 * oc_pct)),
                })

    # Also add 2C afternoon peak (15:00 local solar hour) check under const_RH for diurnal contrast
    for sname, dt_air, w_mult in scenarios:
        op_pair = op2d_shifts_1500[sname]
        det = _evaluate_fleet_tier_deterministic_and_mc(
            "2C_operator2d", active, jja_det_samples, dt_air, w_mult, u_det,
            op2d_shift_by_plant=op_pair, calibrated_intake_sigma_c=0.0,
            vary_humidity_regime=False, fixed_trip_40c=True,
        )
        mc = _evaluate_fleet_tier_deterministic_and_mc(
            "2C_operator2d", active, jja_annual_samples, dt_air, w_mult, u_mc,
            op2d_shift_by_plant=op_pair, calibrated_intake_sigma_c=tier_intake_sigmas["2C_operator2d"],
            vary_humidity_regime=False, fixed_trip_40c=False,
        )
        st_tot = summarize_mc_vector(mc["fleet_total_gw"])
        st_sm = summarize_mc_vector(mc["fleet_smooth_gw"])
        st_tr = summarize_mc_vector(mc["fleet_trip_gw"])
        st_in = summarize_mc_vector(mc["mean_intake_c"])
        st_nt = summarize_mc_vector(mc["n_tripped"])
        rc_pct = (mc["total_derate_mw"][:, is_rc_mask].sum(axis=1) / 1e3) / max(rc_cap_gw, 1e-6) * 100.0
        oc_pct = (mc["total_derate_mw"][:, is_oc_mask].sum(axis=1) / 1e3) / max(oc_cap_gw, 1e-6) * 100.0
        st_rat = summarize_mc_vector(rc_pct / np.maximum(oc_pct, 0.25))
        heatwave_rows.append({
            "humidity_mode": "const_RH",
            "tier": "2C_operator2d_15h",
            "scenario": sname,
            "delta_air_c": dt_air,
            "wind_mult": w_mult,
            "det_total_gw": float(det["fleet_total_gw"][0]),
            "det_smooth_gw": float(det["fleet_smooth_gw"][0]),
            "det_n_tripped": int(det["n_tripped"][0]),
            "det_mean_intake_c": float(det["mean_intake_c"][0]),
            "total_gw_p50": st_tot["p50"], "total_gw_mean": st_tot["mean"], "total_gw_mcse": st_tot["mcse_mean"],
            "total_gw_p05": st_tot["p05"], "total_gw_p95": st_tot["p95"], "total_gw_ci90_width": st_tot["ci90_width"],
            "smooth_gw_p50": st_sm["p50"], "smooth_gw_p05": st_sm["p05"], "smooth_gw_p95": st_sm["p95"], "smooth_gw_ci90_width": st_sm["ci90_width"],
            "trip_gw_p50": st_tr["p50"], "trip_gw_p05": st_tr["p05"], "trip_gw_p95": st_tr["p95"],
            "n_tripped_p50": st_nt["p50"], "n_tripped_p05": st_nt["p05"], "n_tripped_p95": st_nt["p95"],
            "mean_intake_p50_c": st_in["p50"], "mean_intake_p05_c": st_in["p05"], "mean_intake_p95_c": st_in["p95"],
            "rc_loss_pct_p50": float(np.median(rc_pct)), "oc_loss_pct_p50": float(np.median(oc_pct)),
            "rc_over_oc_ratio_p50": st_rat["p50"], "rc_over_oc_ratio_p05": st_rat["p05"], "rc_over_oc_ratio_p95": st_rat["p95"],
            "prob_rc_gt_2x_oc": float(np.mean(rc_pct > 2.0 * oc_pct)),
        })

    heatwave_df = pd.DataFrame(heatwave_rows)
    heatwave_df.to_csv(csv_dir / "heatwave_exp_f_uq_scenarios.csv", index=False)

    # ---- Scenario Pairwise Separability & Plant-Level Trip Probabilities + Rank Stability ----
    sep_rows: List[Dict[str, Any]] = []
    for humidity_mode in ("const_RH", "uncertain_humidity"):
        for tier_key in ("0A_steady", "1A_plugflow", "2C_operator2d"):
            for s1, s2 in [
                ("baseline_2018_2025_p95", "moderate_plus2C_m10w"),
                ("moderate_plus2C_m10w", "severe_plus4C_m15w"),
                ("severe_plus4C_m15w", "extreme_plus6C_m20w"),
                ("baseline_2018_2025_p95", "severe_plus4C_m15w"),
            ]:
                m1 = mc_store[(humidity_mode, tier_key, s1)]
                m2 = mc_store[(humidity_mode, tier_key, s2)]
                # Paired probability (same MC world) vs unpaired marginal overlap
                p_tot_paired = float(np.mean(m2["fleet_total_gw"] > m1["fleet_total_gw"]))
                p_sm_paired = float(np.mean(m2["fleet_smooth_gw"] > m1["fleet_smooth_gw"]))
                # Unpaired (independent draws — tests whether two separate uncertain estimates even separate!)
                rng_sep = np.random.default_rng(seed + 77)
                perm_s = rng_sep.permutation(n_mc)
                p_tot_indep = float(np.mean(m2["fleet_total_gw"][perm_s] > m1["fleet_total_gw"]))
                p_sm_indep = float(np.mean(m2["fleet_smooth_gw"][perm_s] > m1["fleet_smooth_gw"]))
                # 90% CI non-overlap
                tot_no_overlap = bool(np.percentile(m2["fleet_total_gw"], 5) > np.percentile(m1["fleet_total_gw"], 95))
                sm_no_overlap = bool(np.percentile(m2["fleet_smooth_gw"], 5) > np.percentile(m1["fleet_smooth_gw"], 95))
                sep_rows.append({
                    "humidity_mode": humidity_mode, "tier": tier_key,
                    "scenario_low": s1, "scenario_high": s2,
                    "prob_total_gt_paired": p_tot_paired, "prob_total_gt_unpaired": p_tot_indep, "ci90_total_disjoint": tot_no_overlap,
                    "prob_smooth_gt_paired": p_sm_paired, "prob_smooth_gt_unpaired": p_sm_indep, "ci90_smooth_disjoint": sm_no_overlap,
                })
    sep_df = pd.DataFrame(sep_rows)
    sep_df.to_csv(csv_dir / "heatwave_scenario_separability.csv", index=False)

    # Plant-level Severe +4C trip probabilities and rank stability across 0A, 1A, 2C
    mc_0a_sev = mc_store[("const_RH", "0A_steady", "severe_plus4C_m15w")]
    mc_1a_sev = mc_store[("const_RH", "1A_plugflow", "severe_plus4C_m15w")]
    mc_2c_sev = mc_store[("const_RH", "2C_operator2d", "severe_plus4C_m15w")]
    rk_0a = compute_plant_rank_stability(mc_0a_sev["total_derate_mw"], seed=seed + 1)
    rk_1a = compute_plant_rank_stability(mc_1a_sev["total_derate_mw"], seed=seed + 2)
    rk_2c = compute_plant_rank_stability(mc_2c_sev["total_derate_mw"], seed=seed + 3)
    rk_2c_smooth = compute_plant_rank_stability(mc_2c_sev["smooth_derate_mw"], seed=seed + 4)

    plant_prob_rows: List[Dict[str, Any]] = []
    for j, (_, p) in enumerate(active.iterrows()):
        in0, in1, in2 = mc_0a_sev["t_intake_c"][:, j], mc_1a_sev["t_intake_c"][:, j], mc_2c_sev["t_intake_c"][:, j]
        d0, d1, d2 = mc_0a_sev["total_derate_mw"][:, j], mc_1a_sev["total_derate_mw"][:, j], mc_2c_sev["total_derate_mw"][:, j]
        plant_prob_rows.append({
            "plant_id_eia": int(p["plant_id_eia"]),
            "plant_name": str(p["plant_name_eia"]),
            "state": str(p["state"]),
            "cooling_mode": "Tower" if bool(p["is_primary_tower"]) else ("OC" if bool(p["is_oc_eff"]) else "RC"),
            "primary_fuel_group": str(p["primary_fuel_group"]),
            "summer_capacity_mw": float(p["summer_capacity_mw"]),
            "t_in_0a_p50_c": float(np.median(in0)), "t_in_0a_p05_c": float(np.percentile(in0, 5)), "t_in_0a_p95_c": float(np.percentile(in0, 95)),
            "t_in_1a_p50_c": float(np.median(in1)), "t_in_1a_p05_c": float(np.percentile(in1, 5)), "t_in_1a_p95_c": float(np.percentile(in1, 95)),
            "t_in_2c_p50_c": float(np.median(in2)), "t_in_2c_p05_c": float(np.percentile(in2, 5)), "t_in_2c_p95_c": float(np.percentile(in2, 95)),
            "prob_trip_0a": float(mc_0a_sev["tripped"][:, j].mean()),
            "prob_trip_1a": float(mc_1a_sev["tripped"][:, j].mean()),
            "prob_trip_2c": float(mc_2c_sev["tripped"][:, j].mean()),
            "exp_derate_0a_mw": float(d0.mean()),
            "exp_derate_1a_mw": float(d1.mean()),
            "exp_derate_2c_mw": float(d2.mean()),
            "derate_2c_p05_mw": float(np.percentile(d2, 5)),
            "derate_2c_p95_mw": float(np.percentile(d2, 95)),
            "prob_top15_2c": float(rk_2c["top_k_prob_per_plant"][j]),
        })
    plant_prob_df = pd.DataFrame(plant_prob_rows).sort_values("exp_derate_2c_mw", ascending=False).reset_index(drop=True)
    plant_prob_df.to_csv(csv_dir / "heatwave_plant_trip_probabilities.csv", index=False)

    # ---- Saltelli / Sobol Variance Decomposition at Severe +4C (for 0A, 1A, 2C, both humidity modes) ----
    group_labels = {
        "G1": "Pond Geometry & Hydraulics",
        "G2": "Operational Heat Load (CEMS/EIA)",
        "G3": "Meteorology, K_s & Humidity",
        "G4": "Spatial/Intake Model & Residual",
        "G5": "Rankine Condenser Curve",
        "G6": "Thermal Trip Threshold (40 C Cliff)",
    }
    sobol_rows: List[Dict[str, Any]] = []
    for humidity_mode, vary_rh in [("const_RH", False), ("uncertain_humidity", True)]:
        for tier_key, op_pair in [
            ("0A_steady", None),
            ("1A_plugflow", None),
            ("2C_operator2d", op2d_shifts_1030["severe_plus4C_m15w"]),
        ]:
            def _eval_sobol(u_mat: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
                res = _evaluate_fleet_tier_deterministic_and_mc(
                    tier_key, active, jja_annual_samples, 4.0, 0.85, u_mat,
                    op2d_shift_by_plant=op_pair, calibrated_intake_sigma_c=tier_intake_sigmas[tier_key],
                    vary_humidity_regime=vary_rh, fixed_trip_40c=False,
                )
                return {
                    "fleet_total_gw": res["fleet_total_gw"],
                    "fleet_smooth_gw": res["fleet_smooth_gw"],
                    "mean_intake_c": res["mean_intake_c"],
                }

            sb = compute_saltelli_sobol_indices(_eval_sobol, group_dims, n_base=n_sobol_base, seed=seed + 1200)
            for tgt, gmap in sb.items():
                for gk, vals in gmap.items():
                    sobol_rows.append({
                        "humidity_mode": humidity_mode,
                        "tier": tier_key,
                        "output_metric": tgt,
                        "group_id": gk,
                        "uncertainty_source": group_labels[gk],
                        "S1": vals["S1"],
                        "ST": vals["ST"],
                        "S1_mcse": vals["S1_mcse"],
                        "ST_mcse": vals["ST_mcse"],
                    })
    sobol_df = pd.DataFrame(sobol_rows)
    sobol_df.to_csv(csv_dir / "heatwave_sobol_sensitivity.csv", index=False)

    # ---- Also quantify 2D OOD Epistemic Uncertainty Growth across +0/+2/+4/+6 C ----
    ood_rows = []
    for sname, dt_air, w_mult in scenarios:
        d10, e10 = op2d_shifts_1030[sname]
        d15, e15 = op2d_shifts_1500[sname]
        valid = (~active["is_primary_tower"].to_numpy(dtype=bool)) & active["pond_complex_id"].isin(df["pond_complex_id"].unique()).to_numpy()
        ood_rows.append({
            "scenario": sname, "delta_air_c": dt_air,
            "mean_delta_2d_1030_c": float(np.mean(d10[valid])),
            "mean_delta_2d_1500_c": float(np.mean(d15[valid])),
            "median_epi_std_1030_c": float(np.median(e10[valid])),
            "p90_epi_std_1030_c": float(np.percentile(e10[valid], 90)),
            "median_epi_std_1500_c": float(np.median(e15[valid])),
            "p90_epi_std_1500_c": float(np.percentile(e15[valid], 90)),
        })
    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(csv_dir / "operator2d_heatwave_ood_epistemic.csv", index=False)

    # =========================================================================
    # Write Provenance & Headline KPIs to `results.yaml`
    # =========================================================================
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        git_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    except Exception:
        git_sha, git_branch = "unknown", "unknown"

    def _row_val(frame: pd.DataFrame, col_key: str, key_val: str, target_col: str) -> float:
        return round(float(frame.loc[frame[col_key] == key_val, target_col].iloc[0]), 4)

    sev_0a_rh = heatwave_df[(heatwave_df["humidity_mode"] == "const_RH") & (heatwave_df["tier"] == "0A_steady") & (heatwave_df["scenario"] == "severe_plus4C_m15w")].iloc[0]
    sev_1a_rh = heatwave_df[(heatwave_df["humidity_mode"] == "const_RH") & (heatwave_df["tier"] == "1A_plugflow") & (heatwave_df["scenario"] == "severe_plus4C_m15w")].iloc[0]
    sev_2c_rh = heatwave_df[(heatwave_df["humidity_mode"] == "const_RH") & (heatwave_df["tier"] == "2C_operator2d") & (heatwave_df["scenario"] == "severe_plus4C_m15w")].iloc[0]
    sev_2c_hum = heatwave_df[(heatwave_df["humidity_mode"] == "uncertain_humidity") & (heatwave_df["tier"] == "2C_operator2d") & (heatwave_df["scenario"] == "severe_plus4C_m15w")].iloc[0]

    uq_2c_all = uq_df[(uq_df["model"] == "2C_ThermalPond2D_Ens_64x64") & (uq_df["target"] == "intake_p15") & (uq_df["slice"] == "All_2024_2025")].iloc[0]
    uq_1c_all = uq_df[(uq_df["model"] == "1C_ThermalPond1D_Ens") & (uq_df["target"] == "intake_p15") & (uq_df["slice"] == "All_2024_2025")].iloc[0]
    uq_0c_all = uq_df[(uq_df["model"] == "0C_Scalar_MLP_Ens") & (uq_df["target"] == "intake_p15") & (uq_df["slice"] == "All_2024_2025")].iloc[0]

    nuc_fleet = hist_rankine_df[hist_rankine_df["plant_name"] == "ALL_10_NUCLEAR_FLEET"].iloc[0]

    results_yaml = {
        "provenance": {
            "report_id": out_dir.name,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_branch": git_branch,
            "git_commit": git_sha,
            "python_version": platform.python_version(),
            "seed": int(seed),
            "elapsed_seconds": round(float(time.time() - t_start), 1),
        },
        "study_design": {
            "n_total_scenes": int(len(df)),
            "n_complexes_dataset": int(df["pond_complex_id"].nunique()),
            "n_train_scenes_2018_2023": int(n_tr),
            "n_test_scenes_2024_2025": int(n_te),
            "n_ensemble_members": int(n_ensemble),
            "n_cells_1d": int(N_CELLS_1D),
            "n_mc_draws": int(n_mc),
            "n_sobol_base": int(n_sobol_base),
            "n_active_heatwave_plants": int(P),
            "total_active_capacity_gw": round(float(active["summer_capacity_mw"].sum() / 1e3), 2),
        },
        "headline_complexity_2024_2025": {
            "water_rmse_64_0A_steady_c": _row_val(chrono_df, "model", "0A_Steady_FirstLaw", "water_rmse_64_all_c"),
            "water_rmse_64_0B_transient_c": _row_val(chrono_df, "model", "0B_Transient_ODE", "water_rmse_64_all_c"),
            "water_rmse_64_0C_mlp_c": _row_val(chrono_df, "model", "0C_Scalar_MLP_Ens", "water_rmse_64_all_c"),
            "water_rmse_64_1A_plugflow_c": _row_val(chrono_df, "model", "1A_PlugFlow_NTU", "water_rmse_64_all_c"),
            "water_rmse_64_1B_ade_c": _row_val(chrono_df, "model", "1B_Transient_ADE", "water_rmse_64_all_c"),
            "water_rmse_64_1C_1d_op_c": _row_val(chrono_df, "model", "1C_ThermalPond1D_Ens", "water_rmse_64_all_c"),
            "water_rmse_64_2C_2d_op_c": _row_val(chrono_df, "model", "2C_ThermalPond2D_Ens", "water_rmse_64_all_c"),
            "intake_p15_mae_0C_mlp_c": _row_val(chrono_df, "model", "0C_Scalar_MLP_Ens", "intake_p15_mae_c"),
            "intake_p15_mae_1C_1d_op_c": _row_val(chrono_df, "model", "1C_ThermalPond1D_Ens", "intake_p15_mae_c"),
            "intake_p15_mae_2C_2d_op_c": _row_val(chrono_df, "model", "2C_ThermalPond2D_Ens", "intake_p15_mae_c"),
            "eia_intake_mae_0C_mlp_c": _row_val(chrono_df, "model", "0C_Scalar_MLP_Ens", "eia_intake_mae_8_c"),
            "eia_intake_mae_1C_1d_op_c": _row_val(chrono_df, "model", "1C_ThermalPond1D_Ens", "eia_intake_mae_8_c"),
            "eia_intake_mae_2C_2d_op_c": _row_val(chrono_df, "model", "2C_ThermalPond2D_Ens", "eia_intake_mae_8_c"),
        },
        "headline_uq_calibration": {
            "cov90_cal_0C_mlp": round(float(uq_0c_all["cov90_cal"]), 4),
            "width90_cal_0C_mlp_c": round(float(uq_0c_all["width90_cal_c"]), 3),
            "cov90_cal_1C_1d_op": round(float(uq_1c_all["cov90_cal"]), 4),
            "width90_cal_1C_1d_op_c": round(float(uq_1c_all["width90_cal_c"]), 3),
            "cov90_cal_2C_2d_op": round(float(uq_2c_all["cov90_cal"]), 4),
            "width90_cal_2C_2d_op_c": round(float(uq_2c_all["width90_cal_c"]), 3),
            "epistemic_var_frac_2C": round(float(uq_2c_all["epistemic_var_frac"]), 4),
        },
        "headline_historical_nuclear_uq": {
            "obs_fleet_summer_loss_mw": round(float(nuc_fleet["obs_summer_loss_mw"]), 1),
            "pred_0d_ci90_mw": [round(float(nuc_fleet["pred_0d_p05_mw"]), 1), round(float(nuc_fleet["pred_0d_p95_mw"]), 1)],
            "pred_1d_ci90_mw": [round(float(nuc_fleet["pred_1d_p05_mw"]), 1), round(float(nuc_fleet["pred_1d_p95_mw"]), 1)],
            "n_stations_in_0d_ci90": int(hist_rankine_df[hist_rankine_df["plant_id_eia"] > 0]["obs_in_0d_ci90"].sum()),
            "n_stations_in_1d_ci90": int(hist_rankine_df[hist_rankine_df["plant_id_eia"] > 0]["obs_in_1d_ci90"].sum()),
        },
        "headline_heatwave_severe_plus4C": {
            "0A_constRH_det_gw": round(float(sev_0a_rh["det_total_gw"]), 2),
            "0A_constRH_p50_ci90_gw": [round(float(sev_0a_rh["total_gw_p50"]), 2), round(float(sev_0a_rh["total_gw_p05"]), 2), round(float(sev_0a_rh["total_gw_p95"]), 2)],
            "1A_constRH_p50_ci90_gw": [round(float(sev_1a_rh["total_gw_p50"]), 2), round(float(sev_1a_rh["total_gw_p05"]), 2), round(float(sev_1a_rh["total_gw_p95"]), 2)],
            "2C_constRH_p50_ci90_gw": [round(float(sev_2c_rh["total_gw_p50"]), 2), round(float(sev_2c_rh["total_gw_p05"]), 2), round(float(sev_2c_rh["total_gw_p95"]), 2)],
            "2C_uncertain_hum_p50_ci90_gw": [round(float(sev_2c_hum["total_gw_p50"]), 2), round(float(sev_2c_hum["total_gw_p05"]), 2), round(float(sev_2c_hum["total_gw_p95"]), 2)],
            "2C_constRH_smooth_p50_ci90_gw": [round(float(sev_2c_rh["smooth_gw_p50"]), 2), round(float(sev_2c_rh["smooth_gw_p05"]), 2), round(float(sev_2c_rh["smooth_gw_p95"]), 2)],
            "plant_rank_spearman_total_2C": round(float(rk_2c["spearman_median"]), 3),
            "plant_rank_spearman_smooth_2C": round(float(rk_2c_smooth["spearman_median"]), 3),
            "plant_top15_jaccard_total_2C": round(float(rk_2c["top15_jaccard_median"]), 3),
            "rc_over_oc_ratio_p50_2C": round(float(sev_2c_rh["rc_over_oc_ratio_p50"]), 2),
            "prob_rc_gt_2x_oc_2C": round(float(sev_2c_rh["prob_rc_gt_2x_oc"]), 4),
        },
    }
    with open(out_dir / "results.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(results_yaml, f, sort_keys=False)

    print(f"Done in {time.time() - t_start:.1f}s -> {out_dir}")
    return results_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CONUS UQ & 0D/1D/2D model complexity study.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--epochs-2d", type=int, default=30)
    parser.add_argument("--n-mc", type=int, default=4000)
    parser.add_argument("--n-sobol", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--reuse-zeroshot", action="store_true")
    args = parser.parse_args()

    run_full_uq_and_complexity_study(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        n_ensemble=args.n_ensemble,
        epochs_2d=args.epochs_2d,
        n_mc=args.n_mc,
        n_sobol_base=args.n_sobol,
        seed=args.seed,
        device=args.device,
        reuse_zeroshot=args.reuse_zeroshot,
    )


if __name__ == "__main__":
    main()
