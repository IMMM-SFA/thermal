from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pyproj import Transformer

from thermal.pond_physics import solve_real_lake_physics_prior
from thermal.thermodynamics import RankineCondenserModel

DEFAULT_DATA_DIR = Path("data/conus_cooling_ponds")
DEFAULT_RAW_DIR = Path("data/archive/raw")


def bfs_shore_distance(mask: np.ndarray) -> np.ndarray:
    """Normalized [0, 1] Euclidean-like BFS distance from shoreline inside water mask."""
    h, w = mask.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q: deque[Tuple[int, int]] = deque()
    water = mask.astype(bool)
    for r in range(h):
        for c in range(w):
            if not water[r, c]:
                dist[r, c] = 0
                q.append((r, c))
    if not q:
        return np.ones((h, w), dtype=np.float32)
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] < 0:
                dist[nr, nc] = nd
                q.append((nr, nc))
    out = np.where(water, np.maximum(dist, 0), 0).astype(np.float32)
    mx = float(out.max())
    return (out / mx) if mx > 0.0 else out


def powerhouse_proximity_map(
    pond_lat: float,
    pond_lon: float,
    plant_lat: float,
    plant_lon: float,
    utm_epsg: int,
    dx_m: float,
    size: int = 64,
) -> np.ndarray:
    """Zero-leakage Gaussian proximity [0, 1] to public EIA-860 powerhouse coordinates."""
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{int(utm_epsg)}", always_xy=True)
    cx_u, cy_u = tf.transform(float(pond_lon), float(pond_lat))
    px_u, py_u = tf.transform(float(plant_lon), float(plant_lat))
    offs = (np.arange(size, dtype=np.float64) - (size - 1) / 2.0) * float(dx_m)
    gx = cx_u + offs[None, :]
    gy = cy_u - offs[:, None]
    dist_m = np.hypot(gx - px_u, gy - py_u)
    scale_m = max(0.35 * size * float(dx_m), 400.0)
    return np.exp(-dist_m / scale_m).astype(np.float32)


def _extract_forcing_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Build 30-dim strictly public ERA5 + EIA-860/923 + NRC + First-Law forcing vector."""
    cols_raw = [
        "AirTemp_inst_C", "WetBulb_inst_C", "T_eq_inst_C", "K_s_inst", "Shortwave_inst_Wm2", "Wind_inst_ms",
        "AirTemp_24h_C", "WetBulb_24h_C", "T_eq_24h_C", "K_s_24h", "Shortwave_24h_Wm2", "Wind_24h_ms",
        "AirTemp_72h_C", "WetBulb_72h_C", "T_eq_72h_C", "K_s_72h", "Shortwave_72h_Wm2",
        "AirTemp_168h_C", "T_eq_168h_C", "doy_sin", "doy_cos",
    ]
    feats = [df[c].fillna(0.0).to_numpy(dtype=np.float32) for c in cols_raw]
    names = list(cols_raw)
    derived = [
        ("log1p_q_reject", np.log1p(np.maximum(df["q_reject_effective_mwth"].fillna(0.0).to_numpy(), 0.0))),
        ("log1p_actual_flux", np.log1p(np.maximum(df["actual_heat_flux_w_m2"].fillna(0.0).to_numpy(), 0.0))),
        ("log1p_eff_flux", np.log1p(np.maximum(df["effective_pond_flux_w_m2"].fillna(0.0).to_numpy(), 0.0))),
        ("log1p_pond_area", np.log1p(np.maximum(df["pond_area_km2"].fillna(1.0).to_numpy(), 0.01))),
        ("pond_depth_m", df["pond_depth_m"].fillna(3.5).to_numpy()),
        ("is_once_through", df["is_once_through_pond"].astype(float).to_numpy()),
        ("has_helper_tower", df["has_helper_tower"].astype(float).to_numpy()),
        ("river_flush_frac", df["river_flush_fraction"].fillna(0.0).to_numpy()),
        ("log1p_cap_mw", np.log1p(np.maximum(df["total_complex_capacity_mw"].fillna(100.0).to_numpy(), 0.0))),
        ("is_nuclear", df["primary_fuel_group"].isin(["NUC", "NUCLEAR"]).astype(float).to_numpy()),
        ("fl_excess_c", (df["first_law_t_lake_c"] - df["T_eq_72h_C"]).fillna(0.0).to_numpy()),
        ("fl_k_s_eff", df["first_law_k_s_eff_w_m2_k"].fillna(30.0).to_numpy()),
        ("log2_dx_ratio", np.log2(np.maximum(df["dx_m"].fillna(60.0).to_numpy(), 15.0) / 60.0)),
    ]
    for name, arr in derived:
        feats.append(np.asarray(arr, dtype=np.float32))
        names.append(name)
    X = np.stack(feats, axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def load_conus_scene_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    min_scenes: int = 1,
) -> Dict[str, Any]:
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")
    ov["year"] = pd.to_datetime(ov["datetime_utc"], utc=True).dt.year

    counts = ov.groupby("pond_complex_id")["item_id"].transform("count")
    ov = ov[counts >= int(min_scenes)].reset_index(drop=True)
    n = len(ov)

    temps = np.zeros((n, 64, 64), dtype=np.float32)
    wmasks = np.zeros((n, 64, 64), dtype=np.float32)
    for i, rel in enumerate(ov["npz_relpath"].tolist()):
        z = np.load(raw_dir / rel, allow_pickle=False)
        t = z["temp_c"].astype(np.float32)
        m = z["water_mask"].astype(bool) & np.isfinite(t)
        med = float(np.median(t[m])) if m.any() else float(ov.loc[i, "water_median_c"])
        temps[i] = np.where(m, t, med)
        wmasks[i] = m.astype(np.float32)

    # Static zero-leakage per-complex optical/geographic geometry maps
    spatial4 = np.zeros((n, 4, 64, 64), dtype=np.float32)
    consensus_by_cx: Dict[str, np.ndarray] = {}
    for cid, idxs in ov.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        cons = (wmasks[idx_arr].mean(axis=0) >= 0.40)
        if cons.sum() < 16:
            cons = (wmasks[idx_arr].mean(axis=0) > 0.15)
        consensus_by_cx[str(cid)] = cons
        shore = bfs_shore_distance(cons)
        cmeta = cx.loc[cid]
        dx_m = float(ov.loc[idx_arr[0], "dx_m"])
        prox = powerhouse_proximity_map(
            float(cmeta["pond_center_lat"]), float(cmeta["pond_center_lon"]),
            float(cmeta["plant_latitude"]), float(cmeta["plant_longitude"]),
            int(cmeta["utm_epsg"]), dx_m, size=64,
        ) * cons.astype(np.float32)
        scale_val = float(np.log2(max(dx_m, 15.0) / 60.0))
        for k in idx_arr:
            wm = wmasks[k]
            spatial4[k, 0] = wm
            spatial4[k, 1] = shore * wm
            spatial4[k, 2] = prox * wm
            spatial4[k, 3] = scale_val * wm

    forcing, forcing_names = _extract_forcing_matrix(ov)
    fl_anchor = np.broadcast_to(
        ov["first_law_t_lake_c"].to_numpy(dtype=np.float32)[:, None, None, None], (n, 1, 64, 64)
    ).copy()
    teq_anchor = np.broadcast_to(
        ov["T_eq_72h_C"].to_numpy(dtype=np.float32)[:, None, None, None], (n, 1, 64, 64)
    ).copy()

    return {
        "df": ov,
        "complexes": cx,
        "temps": temps[:, None, :, :],         # (N, 1, 64, 64)
        "water_masks": wmasks[:, None, :, :],  # (N, 1, 64, 64)
        "spatial4": spatial4,                  # (N, 4, 64, 64)
        "forcing": forcing,                    # (N, F)
        "forcing_names": forcing_names,
        "fl_anchor": fl_anchor,                # (N, 1, 64, 64)
        "teq_anchor": teq_anchor,              # (N, 1, 64, 64)
        "consensus_by_cx": consensus_by_cx,
    }


def build_chronological_physics_channels(
    ds: Dict[str, Any],
    train_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly using ONLY training scenes (`train_mask`), build per-complex:
      - extra3: [tpl_norm, pde_anom_norm, flow_potential_phi]
      - pde_anchor: First-Law bulk + clipped PDE spatial plume anomaly
      - cal_pde_anchor: train-only scalar bias-calibrated First-Law + PDE anchor
      - tpl_raw: raw train-only spatial plume anomaly (degC) for Ridge+Template baseline
    """
    df = ds["df"]
    temps = ds["temps"][:, 0]
    wmasks = ds["water_masks"][:, 0]
    n = len(df)
    extra3 = np.zeros((n, 3, 64, 64), dtype=np.float32)
    tpl_raw = np.zeros((n, 1, 64, 64), dtype=np.float32)
    pde_anchor = ds["fl_anchor"].copy()
    cal_pde_anchor = ds["fl_anchor"].copy()

    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        tr_idx = idx_arr[train_mask[idx_arr]]
        if len(tr_idx) < 2:
            continue
        cons = ds["consensus_by_cx"][str(cid)]
        # Train-only spatial plume anomaly template
        anom_sum = np.zeros((64, 64), dtype=np.float64)
        anom_cnt = np.zeros((64, 64), dtype=np.float64)
        for k in tr_idx:
            m = wmasks[k] > 0.5
            med = float(np.median(temps[k][m])) if m.any() else 20.0
            anom_sum += np.where(m, temps[k] - med, 0.0)
            anom_cnt += m.astype(np.float64)
        tpl = np.where(anom_cnt >= 1.0, anom_sum / np.maximum(anom_cnt, 1.0), 0.0).astype(np.float32)
        tpl_vals = tpl[cons]
        tpl_centered = np.where(cons, tpl - float(np.mean(tpl_vals)) if tpl_vals.size else 0.0, 0.0).astype(np.float32)
        tpl_centered = np.clip(tpl_centered, -8.0, 12.0).astype(np.float32)
        tpl_std = max(float(np.std(tpl_centered[cons])) if cons.any() else 1.0, 0.5)
        tpl_norm = np.clip(tpl_centered / tpl_std, -3.0, 3.0).astype(np.float32)

        sub = df.iloc[idx_arr]
        dx_m = float(sub["dx_m"].iloc[0])
        depth_m = float(np.clip(sub["pond_depth_m"].iloc[0], 1.5, 10.0))
        cond_dt = float(np.clip(2.2 * tpl_std, 1.5, 11.0))
        pde_fields, _out_m, _in_m, phi = solve_real_lake_physics_prior(
            cons, tpl_centered,
            sub["T_eq_72h_C"].to_numpy(dtype=np.float32),
            sub["K_s_72h"].to_numpy(dtype=np.float32),
            depth_m=depth_m, dx_m=dx_m, condenser_dt_c=cond_dt,
            duration_hours=36.0, return_flow_potential=True,
        )

        # Combine First-Law bulk level + bounded PDE spatial plume anomaly
        fl_vals = sub["first_law_t_lake_c"].to_numpy(dtype=np.float32)
        for j, k in enumerate(idx_arr):
            m = wmasks[k] > 0.5
            p_mean = float(pde_fields[j][m].mean()) if m.any() else float(pde_fields[j].mean())
            pa = np.clip(pde_fields[j] - p_mean, -6.0, 10.0) * m
            pde_anchor[k, 0] = fl_vals[j] + pa
            tpl_raw[k, 0] = tpl_centered * m
            pa_std = max(float(np.std(pa[m])) if m.any() else 1.0, 0.5)
            extra3[k, 0] = tpl_norm * m
            extra3[k, 1] = np.clip(pa / pa_std, -3.0, 3.0) * m
            extra3[k, 2] = phi * m

        # Train-only scalar bias calibration (zero test leakage)
        tr_biases = []
        for k in tr_idx:
            m = wmasks[k] > 0.5
            if m.any():
                tr_biases.append(float(temps[k][m].mean() - pde_anchor[k, 0][m].mean()))
        b_cal = float(np.median(tr_biases)) if tr_biases else 0.0
        for k in idx_arr:
            cal_pde_anchor[k, 0] = pde_anchor[k, 0] + b_cal

    return extra3, pde_anchor, cal_pde_anchor, tpl_raw


def downsample_batch_masked(
    spatial: torch.Tensor,
    target: torch.Tensor,
    water_mask: torch.Tensor,
    anchor: torch.Tensor,
    size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Water-masked area-averaged coarsening (64 -> 32 -> 16 -> 8) without land contamination."""
    h = target.shape[-1]
    if size == h:
        return spatial, target, water_mask, anchor
    factor = h // size
    w = (water_mask > 0.5).to(target.dtype)
    w_pool = F.avg_pool2d(w, kernel_size=factor, stride=factor)
    w_bin = (w_pool >= 0.25).to(target.dtype)
    denom = w_pool.clamp_min(1e-4)

    t_c = F.avg_pool2d(target * w, kernel_size=factor, stride=factor) / denom
    a_c = F.avg_pool2d(anchor * w, kernel_size=factor, stride=factor) / denom
    s_c = F.avg_pool2d(spatial * w, kernel_size=factor, stride=factor) / denom
    s_c[:, 0:1] = w_bin
    t_c = torch.where(w_bin > 0.5, t_c, a_c)
    return s_c, t_c, w_bin, a_c


def evaluate_predictions_np(
    pred: np.ndarray,
    target: np.ndarray,
    water_mask: np.ndarray,
) -> Dict[str, float]:
    """Comprehensive strictly-water 2D evaluation metrics + propagated Rankine efficiency error."""
    thermo = RankineCondenserModel(design_temp=20.0, base_efficiency=0.35)
    p = pred[:, 0] if pred.ndim == 4 else pred
    t = target[:, 0] if target.ndim == 4 else target
    m = (water_mask[:, 0] if water_mask.ndim == 4 else water_mask) > 0.5

    sq_sum, abs_sum, pix_cnt = 0.0, 0.0, 0
    r2s, p15_errs, p95_errs, mean_errs, eff_errs = [], [], [], [], []
    obs_means, pred_means = [], []

    for i in range(len(p)):
        mi = m[i]
        if mi.sum() < 4:
            continue
        pi, ti = p[i][mi].astype(np.float64), t[i][mi].astype(np.float64)
        diff = pi - ti
        sq_sum += float(np.sum(diff ** 2))
        abs_sum += float(np.sum(np.abs(diff)))
        pix_cnt += int(mi.sum())

        obs_m, pred_m = float(np.mean(ti)), float(np.mean(pi))
        obs_means.append(obs_m)
        pred_means.append(pred_m)
        mean_errs.append(abs(pred_m - obs_m))

        p15_o, p15_p = float(np.percentile(ti, 15)), float(np.percentile(pi, 15))
        p95_o, p95_p = float(np.percentile(ti, 95)), float(np.percentile(pi, 95))
        p15_errs.append(abs(p15_p - p15_o))
        p95_errs.append(abs(p95_p - p95_o))

        e_o = float(thermo.get_efficiency(torch.tensor(p15_o)).item()) * 100.0
        e_p = float(thermo.get_efficiency(torch.tensor(p15_p)).item()) * 100.0
        eff_errs.append(abs(e_p - e_o))

        if np.std(ti) > 0.25 and np.std(pi) > 1e-6:
            r = float(np.corrcoef(ti, pi)[0, 1])
            if np.isfinite(r):
                r2s.append(max(r, 0.0) ** 2)

    bulk_r = float(np.corrcoef(obs_means, pred_means)[0, 1]) if len(obs_means) >= 3 else float("nan")
    return {
        "n_scenes": int(len(obs_means)),
        "water_rmse_c": float(np.sqrt(sq_sum / max(pix_cnt, 1))),
        "water_mae_c": float(abs_sum / max(pix_cnt, 1)),
        "bulk_mean_mae_c": float(np.mean(mean_errs)) if mean_errs else float("nan"),
        "bulk_r": bulk_r,
        "intake_p15_mae_c": float(np.mean(p15_errs)) if p15_errs else float("nan"),
        "hotspot_p95_mae_c": float(np.mean(p95_errs)) if p95_errs else float("nan"),
        "spatial_r2": float(np.mean(r2s)) if r2s else float("nan"),
        "rankine_eff_mae_pct_pts": float(np.mean(eff_errs)) if eff_errs else float("nan"),
    }
