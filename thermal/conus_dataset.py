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


def _compute_solar_hour_series(dt_utc: pd.Series, lon_deg: pd.Series) -> np.ndarray:
    """Compute local solar hour in [0, 24) from UTC timestamps and longitudes."""
    ts = pd.to_datetime(dt_utc, format="ISO8601", utc=True)
    utc_hr = ts.dt.hour.to_numpy(dtype=np.float64) + ts.dt.minute.to_numpy(dtype=np.float64) / 60.0 + ts.dt.second.to_numpy(dtype=np.float64) / 3600.0
    lon = lon_deg.fillna(-95.0).to_numpy(dtype=np.float64)
    return ((utc_hr + lon / 15.0) % 24.0).astype(np.float32)


def _diurnal_bin_array(solar_hour: np.ndarray) -> np.ndarray:
    h = np.asarray(solar_hour, dtype=np.float32) % 24.0
    out = np.full(len(h), "evening_18_24", dtype=object)
    out[h < 18.0] = "afternoon_12_18"
    out[h < 12.0] = "morning_06_12"
    out[h < 6.0] = "night_00_06"
    return out


def _extract_forcing_matrix(
    df: pd.DataFrame,
    include_diurnal: bool = False,
    include_cems_ramp: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build strictly public ERA5 + EIA-860/923 + NRC + EPA CAMD CEMS + First-Law forcing vector:
      - `include_diurnal=False` (default): 34-dim Landsat-compatible vector.
      - `include_diurnal=True`: 40-dim multi-sensor diurnal vector (`mosartwmpy`-compatible)
        adding local solar phase (`solar_hour_sin`, `solar_hour_cos`), `is_daytime`, diurnal
        warm-layer proxy `log1p(Shortwave_inst / max(Wind_inst, 0.5))`, `diurnal_air_anom_c`,
        and `is_ecostress`.
      - `include_cems_ramp=True` (ablation only): appends 3 transient hourly dispatch ramp
        features (`cems_ramp_24_72`, `cems_ramp_72_168`, `cems_op_frac_24h`).
    """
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
    if include_diurnal:
        sh = df["local_solar_hour"].fillna(10.5).to_numpy(dtype=np.float32)
        ang = (2.0 * np.pi * sh / 24.0).astype(np.float32)
        sw_inst = np.maximum(df["Shortwave_inst_Wm2"].fillna(0.0).to_numpy(dtype=np.float32), 0.0)
        w_inst = np.maximum(df["Wind_inst_ms"].fillna(2.5).to_numpy(dtype=np.float32), 0.5)
        air_anom = (df["AirTemp_inst_C"].fillna(0.0) - df["AirTemp_24h_C"].fillna(0.0)).to_numpy(dtype=np.float32)
        sensor_col = df["sensor"].astype(str).str.lower() if "sensor" in df.columns else pd.Series(["landsat"] * len(df))
        derived.extend(
            [
                ("solar_hour_sin", np.sin(ang)),
                ("solar_hour_cos", np.cos(ang)),
                ("is_daytime", (sw_inst > 10.0).astype(np.float32)),
                ("skin_warm_proxy", np.log1p(sw_inst / w_inst)),
                ("diurnal_air_anom_c", air_anom),
                ("is_ecostress", (sensor_col == "ecostress").to_numpy(dtype=np.float32)),
            ]
        )
    if include_cems_ramp:
        q24 = np.maximum(
            df["q_reject_cems_hybrid_24h_mwth"].fillna(df["q_reject_effective_mwth"]).fillna(0.0).to_numpy(dtype=np.float32)
            if "q_reject_cems_hybrid_24h_mwth" in df.columns
            else df["q_reject_effective_mwth"].fillna(0.0).to_numpy(dtype=np.float32),
            0.0,
        )
        q72 = np.maximum(
            df["q_reject_cems_hybrid_72h_mwth"].fillna(df["q_reject_effective_mwth"]).fillna(0.0).to_numpy(dtype=np.float32)
            if "q_reject_cems_hybrid_72h_mwth" in df.columns
            else df["q_reject_effective_mwth"].fillna(0.0).to_numpy(dtype=np.float32),
            0.0,
        )
        q168 = np.maximum(
            df["q_reject_cems_hybrid_168h_mwth"].fillna(df["q_reject_effective_mwth"]).fillna(0.0).to_numpy(dtype=np.float32)
            if "q_reject_cems_hybrid_168h_mwth" in df.columns
            else df["q_reject_effective_mwth"].fillna(0.0).to_numpy(dtype=np.float32),
            0.0,
        )
        op24 = (
            df["cems_op_frac_24h"].fillna(1.0).to_numpy(dtype=np.float32)
            if "cems_op_frac_24h" in df.columns
            else np.ones(len(df), dtype=np.float32)
        )
        derived.extend(
            [
                ("cems_ramp_24_72", np.log1p(q24) - np.log1p(q72)),
                ("cems_ramp_72_168", np.log1p(q72) - np.log1p(q168)),
                ("cems_op_frac_24h", op24),
            ]
        )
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
    include_ecostress: bool = False,
    include_diurnal_features: bool = False,
    use_cems: bool = False,
    cems_mode: str = "hybrid_72h",
    include_cems_ramp_features: bool = False,
) -> Dict[str, Any]:
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")
    ov["sensor"] = "landsat"
    lon_map = cx["pond_center_lon"].fillna(cx["plant_longitude"]).to_dict()
    ov["local_solar_hour"] = _compute_solar_hour_series(
        ov["datetime_utc"], ov["pond_complex_id"].map(lon_map)
    )
    ov["diurnal_bin"] = _diurnal_bin_array(ov["local_solar_hour"].to_numpy())

    if include_ecostress:
        eco_path = data_dir / "ecostress_overpass_matched.csv"
        if eco_path.exists():
            eco = pd.read_csv(eco_path)
            if len(eco) > 0:
                eco["sensor"] = "ecostress"
                if "local_solar_hour" not in eco.columns:
                    eco["local_solar_hour"] = _compute_solar_hour_series(
                        eco["datetime_utc"], eco["pond_complex_id"].map(lon_map)
                    )
                if "diurnal_bin" not in eco.columns:
                    eco["diurnal_bin"] = _diurnal_bin_array(eco["local_solar_hour"].to_numpy())
                ov = pd.concat([ov, eco], ignore_index=True, sort=False)

    ov["year"] = pd.to_datetime(ov["datetime_utc"], format="ISO8601", utc=True).dt.year

    # Optionally join EPA CAMD hourly CEMS fossil heat rejection & First-Law equilibrium
    cems_path = Path(data_dir) / "cems_overpass_hourly_features.csv"
    if cems_path.exists():
        cems_df = pd.read_csv(cems_path)
        join_keys = ["sensor", "pond_complex_id", "item_id"]
        extra_cols = [c for c in cems_df.columns if c not in ov.columns or c in join_keys]
        ov = ov.merge(cems_df[extra_cols].drop_duplicates(join_keys), on=join_keys, how="left")
        ov["cems_matched"] = ov["cems_matched"].fillna(False).astype(bool)
    else:
        ov["cems_matched"] = False

    if use_cems and cems_path.exists():
        q_col = f"q_reject_cems_{cems_mode}_mwth"
        fl_col = f"first_law_t_lake_cems_{cems_mode}_c"
        ks_col = f"first_law_k_s_eff_cems_{cems_mode}"
        if q_col not in ov.columns or fl_col not in ov.columns:
            raise ValueError(f"Requested cems_mode={cems_mode!r} not found in {cems_path}")
        cmask = ov["cems_matched"].to_numpy(dtype=bool) & ov[q_col].notna().to_numpy() & ov[fl_col].notna().to_numpy()
        ov["q_reject_effective_mwth"] = np.where(cmask, ov[q_col].to_numpy(dtype=np.float32), ov["q_reject_effective_mwth"].to_numpy(dtype=np.float32))
        area_m2 = np.maximum(ov["pond_area_km2"].fillna(1.0).to_numpy(dtype=np.float32) * 1.0e6, 5.0e4)
        flush_f = ov["river_flush_fraction"].fillna(0.0).to_numpy(dtype=np.float32)
        raw_flux = (ov["q_reject_effective_mwth"].to_numpy(dtype=np.float32) * 1.0e6) / area_m2
        ov["actual_heat_flux_w_m2"] = raw_flux
        ov["effective_pond_flux_w_m2"] = raw_flux * (1.0 - 0.65 * flush_f)
        ov["first_law_t_lake_c"] = np.where(cmask, ov[fl_col].to_numpy(dtype=np.float32), ov["first_law_t_lake_c"].to_numpy(dtype=np.float32))
        if ks_col in ov.columns:
            ov["first_law_k_s_eff_w_m2_k"] = np.where(
                cmask & ov[ks_col].notna().to_numpy(),
                ov[ks_col].to_numpy(dtype=np.float32),
                ov["first_law_k_s_eff_w_m2_k"].to_numpy(dtype=np.float32),
            )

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
    # When fusing Landsat + ECOSTRESS, derive consensus shoreline strictly from Landsat optical masks
    is_ls = (ov["sensor"] == "landsat").to_numpy()
    spatial4 = np.zeros((n, 4, 64, 64), dtype=np.float32)
    consensus_by_cx: Dict[str, np.ndarray] = {}
    for cid, idxs in ov.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        ls_idx = idx_arr[is_ls[idx_arr]]
        mask_src = ls_idx if len(ls_idx) >= 2 else idx_arr
        cons = (wmasks[mask_src].mean(axis=0) >= 0.40)
        if cons.sum() < 16:
            cons = (wmasks[mask_src].mean(axis=0) > 0.15)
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

    use_diurnal = bool(include_diurnal_features or include_ecostress)
    forcing, forcing_names = _extract_forcing_matrix(
        ov,
        include_diurnal=use_diurnal,
        include_cems_ramp=bool(include_cems_ramp_features),
    )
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
        "is_ecostress": (ov["sensor"] == "ecostress").to_numpy(dtype=bool),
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
