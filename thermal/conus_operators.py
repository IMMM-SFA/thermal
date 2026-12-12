from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from thermal.conus_dataset import (
    DEFAULT_DATA_DIR,
    DEFAULT_RAW_DIR,
    build_chronological_physics_channels,
    downsample_batch_masked,
    evaluate_predictions_np,
    load_conus_scene_dataset,
)
from thermal.conus_fleet import sha256_file
from thermal.conus_observational import DEFAULT_RESULTS_PATH, _reg_metrics, merge_study_results
from thermal.operators_2d import (
    FNO2dSurrogate,
    ThermalPondOperator,
    UNet2dSurrogate,
    masked_water_huber,
    masked_water_mse,
)

EXAMPLES_NPZ_PATH = Path("artifacts/benchmarks/conus_plume_examples.npz")
DIURNAL_CKPT_PATH = Path("thermal/checkpoints/thermal_pond_conus_diurnal_v2.pt")
ZEROSHOT_DIURNAL_CKPT_PATH = Path("thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2.pt")
DIURNAL_CEMS_CKPT_PATH = Path("thermal/checkpoints/thermal_pond_conus_diurnal_v2_cems.pt")
ZEROSHOT_DIURNAL_CEMS_CKPT_PATH = Path("thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2_cems.pt")


def _zscore(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.where(X_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_tr.std(axis=0, keepdims=True))
    return ((X_tr - mu) / sd).astype(np.float32), ((X_te - mu) / sd).astype(np.float32)


def _fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 25.0) -> np.ndarray:
    Xa = np.hstack([X_tr, np.ones((len(X_tr), 1), dtype=np.float64)])
    Xb = np.hstack([X_te, np.ones((len(X_te), 1), dtype=np.float64)])
    reg = np.eye(Xa.shape[1], dtype=np.float64) * float(alpha)
    reg[-1, -1] = 1e-6
    w = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y_tr.astype(np.float64))
    return (Xb @ w).astype(np.float32)


def _make_model(arch: str, in_ch: int, f_dim: int) -> nn.Module:
    if arch == "unet":
        return UNet2dSurrogate(in_channels=in_ch, forcing_dim=f_dim, base_ch=16)
    if arch == "fno":
        return FNO2dSurrogate(in_channels=in_ch, forcing_dim=f_dim, modes=8, width=20, n_layers=3)
    if arch == "geo":
        return ThermalPondOperator(in_channels=in_ch, forcing_dim=f_dim, modes=8, width=20, n_layers=3)
    raise ValueError(f"Unknown architecture: {arch}")


def _train_and_predict_model(
    arch: str,
    s_tr: np.ndarray, f_tr: np.ndarray, y_tr: np.ndarray, m_tr: np.ndarray, a_tr: np.ndarray,
    s_te: np.ndarray, f_te: np.ndarray, y_te: np.ndarray, m_te: np.ndarray, a_te: np.ndarray,
    epochs: int = 28,
    batch_size: int = 64,
    lr: float = 3e-3,
    multires: bool = False,
    eval_resolutions: Tuple[int, ...] = (64,),
    seed: int = 42,
    num_threads: int = 3,
    return_all_preds: bool = False,
    return_state_dict: bool = False,
) -> Dict[str, Any]:
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = _make_model(arch, s_tr.shape[1], f_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    S_tr = torch.from_numpy(s_tr)
    F_tr = torch.from_numpy(f_tr)
    Y_tr = torch.from_numpy(y_tr)
    M_tr = torch.from_numpy(m_tr)
    A_tr = torch.from_numpy(a_tr)

    n = len(S_tr)
    res_choices = (64, 64, 32, 16) if multires else (64,)
    rng = np.random.default_rng(seed)

    model.train()
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            sb, fb, yb, mb, ab = S_tr[idx], F_tr[idx], Y_tr[idx], M_tr[idx], A_tr[idx]
            sz = int(res_choices[(ep * 7 + start) % len(res_choices)])
            if sz != 64:
                sb, yb, mb, ab = downsample_batch_masked(sb, yb, mb, ab, sz)
            opt.zero_grad(set_to_none=True)
            pred = model(sb, fb, anchor=ab)
            loss = 0.5 * masked_water_mse(pred, yb, mb) + 0.5 * masked_water_huber(pred, yb, mb, delta=1.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    model.eval()
    S_te = torch.from_numpy(s_te)
    F_te = torch.from_numpy(f_te)
    Y_te = torch.from_numpy(y_te)
    M_te = torch.from_numpy(m_te)
    A_te = torch.from_numpy(a_te)

    preds_by_res: Dict[int, np.ndarray] = {}
    metrics_by_res: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for sz in eval_resolutions:
            sc, yc, mc, ac = downsample_batch_masked(S_te, Y_te, M_te, A_te, sz)
            out_chunks = []
            for start in range(0, len(sc), 128):
                out_chunks.append(model(sc[start : start + 128], F_te[start : start + 128], anchor=ac[start : start + 128]))
            p_c = torch.cat(out_chunks, dim=0).numpy().astype(np.float32)
            preds_by_res[sz] = p_c
            metrics_by_res[f"{sz}x{sz}"] = evaluate_predictions_np(p_c, yc.numpy(), mc.numpy())

    out: Dict[str, Any] = {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "pred_64": preds_by_res.get(64),
        "metrics_by_res": metrics_by_res,
    }
    if return_all_preds:
        out["preds_by_res"] = preds_by_res
    if return_state_dict:
        out["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return out


def _make_stratified_complex_folds(df: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Deterministic complex-grouped 5-fold split stratified by cooling mode, region, capacity."""
    cx_tbl = df.groupby("pond_complex_id").agg(
        is_oc=("is_once_through_pond", "first"),
        region=("climate_region", "first"),
        cap=("total_complex_capacity_mw", "first"),
    ).reset_index()
    cx_tbl = cx_tbl.sort_values(["is_oc", "region", "cap"], ascending=[True, True, False]).reset_index(drop=True)
    fold_map = {str(cid): int(i % n_folds) for i, cid in enumerate(cx_tbl["pond_complex_id"])}
    return df["pond_complex_id"].map(fold_map).to_numpy(dtype=np.int32)


def _worker_fold_exp_d(payload: Tuple[Any, ...]) -> Tuple[int, Dict[str, np.ndarray], Dict[str, int]]:
    fold_id, s_tr, f_tr, y_tr, m_tr, a_tr, s_te, f_te, y_te, m_te, a_te, epochs = payload
    f_tr_z, f_te_z = _zscore(f_tr, f_te)
    preds: Dict[str, np.ndarray] = {}
    params: Dict[str, int] = {}

    # Global Metadata+Weather Ridge baseline (predicts bulk level strictly out-of-fold)
    y_tr_bulk = np.array([y_tr[i, 0][m_tr[i, 0] > 0.5].mean() for i in range(len(y_tr))], dtype=np.float32)
    bulk_hat = _fit_predict_ridge(f_tr_z, y_tr_bulk, f_te_z, alpha=35.0)
    preds["GlobalMetadataWeatherRidge"] = np.broadcast_to(bulk_hat[:, None, None, None], y_te.shape).copy()

    specs = [
        ("UNet2d_CONUS_ZeroShot", "unet", False),
        ("FNO2d_CONUS_ZeroShot", "fno", False),
        ("ThermalPondOperator_CONUS_ZeroShot", "geo", True),
    ]
    for name, arch, mres in specs:
        res = _train_and_predict_model(
            arch, s_tr, f_tr_z, y_tr, m_tr, a_tr, s_te, f_te_z, y_te, m_te, a_te,
            epochs=epochs, batch_size=64, lr=3e-3, multires=mres,
            eval_resolutions=(64,), seed=100 + fold_id, num_threads=3,
        )
        preds[name] = res["pred_64"]
        params[name] = res["n_params"]
    return fold_id, preds, params


def run_exp_d_cross_plant_cv(
    ds: Dict[str, Any],
    n_folds: int = 5,
    epochs: int = 28,
    max_workers: int = 5,
) -> Dict[str, Any]:
    t0 = time.time()
    df = ds["df"]
    folds = _make_stratified_complex_folds(df, n_folds=n_folds)
    n = len(df)
    oof: Dict[str, np.ndarray] = {
        "AmbientEquilibrium_T_eq": ds["teq_anchor"].copy(),
        "EIA_FirstLaw_ZeroML": ds["fl_anchor"].copy(),
        "GlobalMetadataWeatherRidge": np.zeros_like(ds["temps"]),
        "UNet2d_CONUS_ZeroShot": np.zeros_like(ds["temps"]),
        "FNO2d_CONUS_ZeroShot": np.zeros_like(ds["temps"]),
        "ThermalPondOperator_CONUS_ZeroShot": np.zeros_like(ds["temps"]),
    }

    payloads = []
    for k in range(n_folds):
        te = folds == k
        tr = ~te
        # Verify zero complex leakage
        assert set(df.loc[tr, "pond_complex_id"]).isdisjoint(set(df.loc[te, "pond_complex_id"]))
        payloads.append((
            k,
            ds["spatial4"][tr], ds["forcing"][tr], ds["temps"][tr], ds["water_masks"][tr], ds["fl_anchor"][tr],
            ds["spatial4"][te], ds["forcing"][te], ds["temps"][te], ds["water_masks"][te], ds["fl_anchor"][te],
            epochs,
        ))

    param_counts: Dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, n_folds)) as ex:
        for fold_id, fpreds, fparams in ex.map(_worker_fold_exp_d, payloads):
            te = folds == fold_id
            for name, arr in fpreds.items():
                oof[name][te] = arr
            param_counts.update(fparams)

    overall = {name: evaluate_predictions_np(arr, ds["temps"], ds["water_masks"]) for name, arr in oof.items()}
    for name, m in overall.items():
        if name in param_counts:
            m["n_params"] = param_counts[name]

    # Stratified zero-shot breakdowns for ThermalPondOperator vs FirstLaw vs Ridge
    df_meta = df.copy()
    df_meta["cooling_mode"] = np.where(df_meta["is_once_through_pond"], "OC_once_through", "RC_recirculating")

    def _slice_eval(col: str) -> Dict[str, Any]:
        out = {}
        for val, g in df_meta.groupby(col):
            idx = g.index.to_numpy()
            out[str(val)] = {
                "n_complexes": int(g["pond_complex_id"].nunique()),
                "n_scenes": int(len(idx)),
                "EIA_FirstLaw_ZeroML": evaluate_predictions_np(oof["EIA_FirstLaw_ZeroML"][idx], ds["temps"][idx], ds["water_masks"][idx]),
                "GlobalMetadataWeatherRidge": evaluate_predictions_np(oof["GlobalMetadataWeatherRidge"][idx], ds["temps"][idx], ds["water_masks"][idx]),
                "ThermalPondOperator_CONUS_ZeroShot": evaluate_predictions_np(oof["ThermalPondOperator_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
            }
        return out

    # Direct comparison on the 4 Illinois nuclear lakes from the original study
    il_names = ["Dresden Generating Station", "Braidwood Generation Station", "LaSalle Generating Station", "Clinton Power Station"]
    il_zero_shot: Dict[str, Any] = {}
    for pname in il_names:
        sub = df_meta[df_meta["rep_plant_name"] == pname]
        if len(sub) > 0:
            idx = sub.index.to_numpy()
            il_zero_shot[pname] = {
                "n_scenes": int(len(idx)),
                "fold_id": int(folds[idx[0]]),
                "EIA_FirstLaw_ZeroML": evaluate_predictions_np(oof["EIA_FirstLaw_ZeroML"][idx], ds["temps"][idx], ds["water_masks"][idx]),
                "UNet2d_CONUS_ZeroShot": evaluate_predictions_np(oof["UNet2d_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
                "FNO2d_CONUS_ZeroShot": evaluate_predictions_np(oof["FNO2d_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
                "ThermalPondOperator_CONUS_ZeroShot": evaluate_predictions_np(oof["ThermalPondOperator_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
            }

    return {
        "n_folds": n_folds,
        "n_complexes": int(df["pond_complex_id"].nunique()),
        "n_scenes": int(n),
        "epochs": epochs,
        "elapsed_s": float(time.time() - t0),
        "overall_zero_shot": overall,
        "by_cooling_mode": _slice_eval("cooling_mode"),
        "by_fuel_group": _slice_eval("primary_fuel_group"),
        "by_climate_region": _slice_eval("climate_region"),
        "illinois_4_nuclear_unseen": il_zero_shot,
    }


def _worker_model_exp_e(payload: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    name, arch, mres, s_tr, f_tr, y_tr, m_tr, a_tr, s_te, f_te, y_te, m_te, a_te, epochs, seed = payload
    res = _train_and_predict_model(
        arch, s_tr, f_tr, y_tr, m_tr, a_tr, s_te, f_te, y_te, m_te, a_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=mres,
        eval_resolutions=(64, 32, 16, 8), seed=seed, num_threads=3,
    )
    return name, res


def run_exp_e_chronological_and_resolution(
    ds: Dict[str, Any],
    epochs: int = 32,
    max_workers: int = 4,
) -> Dict[str, Any]:
    t0 = time.time()
    df = ds["df"]
    # Keep complexes with >=2 train scenes (<=2023) and >=1 test scene (>=2024)
    qual_cids = {
        cid for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep
    te_all = (df["year"] >= 2024).to_numpy() & keep

    extra3, _pde_a, cal_pde_a, tpl_raw = build_chronological_physics_channels(ds, tr_all)
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)  # ch6 = flow_potential_phi
    spatial7_nophi = spatial7.copy()
    spatial7_nophi[:, 6] = 0.0

    f_tr_z, f_te_z = _zscore(ds["forcing"][tr_all], ds["forcing"][te_all])
    y_tr, m_tr, a_tr = ds["temps"][tr_all], ds["water_masks"][tr_all], cal_pde_a[tr_all]
    y_te, m_te, a_te = ds["temps"][te_all], ds["water_masks"][te_all], cal_pde_a[te_all]

    # Classical baseline 1: Train-calibrated First-Law + PDE prior across all 4 resolutions
    results_models: Dict[str, Dict[str, Any]] = {"EIA_FirstLaw_PDE_Prior": {"metrics_by_res": {}}}
    Y_te_t, M_te_t, A_te_t, S_te_t = torch.from_numpy(y_te), torch.from_numpy(m_te), torch.from_numpy(a_te), torch.from_numpy(spatial7[te_all])
    for sz in (64, 32, 16, 8):
        _, yc, mc, ac = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, A_te_t, sz)
        results_models["EIA_FirstLaw_PDE_Prior"]["metrics_by_res"][f"{sz}x{sz}"] = evaluate_predictions_np(ac.numpy(), yc.numpy(), mc.numpy())

    # Classical baseline 2: Per-complex Weather+Ops Ridge + Train-only Plume Template
    te_df = df.loc[te_all].reset_index(drop=True)
    tr_df = df.loc[tr_all].reset_index(drop=True)
    ridge_pred = np.zeros_like(y_te)
    tr_bulk = np.array([y_tr[i, 0][m_tr[i, 0] > 0.5].mean() for i in range(len(y_tr))], dtype=np.float32)
    tpl_te = tpl_raw[te_all]
    # Compact weather/ops subset (8 features) for stable per-complex Ridge
    w_cols = [0, 2, 6, 8, 12, 14, 21, 31]
    for cid, g_te in te_df.groupby("pond_complex_id"):
        idx_te = g_te.index.to_numpy()
        idx_tr = tr_df[tr_df["pond_complex_id"] == cid].index.to_numpy()
        b_hat = _fit_predict_ridge(f_tr_z[idx_tr][:, w_cols], tr_bulk[idx_tr], f_te_z[idx_te][:, w_cols], alpha=8.0)
        for j, k in enumerate(idx_te):
            ridge_pred[k, 0] = b_hat[j] + tpl_te[k, 0]
    results_models["PerComplex_WeatherRidge+Template"] = {"metrics_by_res": {}}
    R_te_t = torch.from_numpy(ridge_pred)
    for sz in (64, 32, 16, 8):
        _, yc, mc, rc = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, R_te_t, sz)
        results_models["PerComplex_WeatherRidge+Template"]["metrics_by_res"][f"{sz}x{sz}"] = evaluate_predictions_np(rc.numpy(), yc.numpy(), mc.numpy())

    # 4 Neural models in parallel across CPU cores
    payloads = [
        ("UNet2d_CONUS_SimToReal", "unet", False, spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 201),
        ("FNO2d_CONUS_SimToReal", "fno", False, spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 202),
        ("ThermalPondOperator_NoPhi", "geo", True, spatial7_nophi[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7_nophi[te_all], f_te_z, y_te, m_te, a_te, epochs, 203),
        ("ThermalPondOperator_CONUS_SimToReal", "geo", True, spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 204),
    ]
    geo_pred_64 = None
    with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as ex:
        for name, res in ex.map(_worker_model_exp_e, payloads):
            results_models[name] = {"n_params": res["n_params"], "metrics_by_res": res["metrics_by_res"]}
            if name == "ThermalPondOperator_CONUS_SimToReal":
                geo_pred_64 = res["pred_64"]

    # Save 4 diverse iconic U.S. lake 2024-2025 plume examples for Figure 5
    EXAMPLES_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    target_plants = ["Braidwood Generation Station", "Comanche Peak", "W A Parish", "Roxboro"]
    ex_pack: Dict[str, Any] = {}
    for slot, pname in enumerate(target_plants):
        sub = te_df[te_df["rep_plant_name"] == pname]
        if len(sub) == 0:
            continue
        # Pick warmest summer scene with strong plume spread
        best_i = int((sub["water_p95_c"] - sub["water_p15_c"]).idxmax())
        ex_pack[f"name_{slot}"] = np.array(f"{pname} ({sub.loc[best_i, 'state']})")
        ex_pack[f"date_{slot}"] = np.array(str(sub.loc[best_i, "datetime_utc"])[:10])
        ex_pack[f"obs_{slot}"] = y_te[best_i, 0]
        ex_pack[f"prior_{slot}"] = a_te[best_i, 0]
        ex_pack[f"pred_{slot}"] = geo_pred_64[best_i, 0]
        ex_pack[f"mask_{slot}"] = m_te[best_i, 0]
        ex_pack[f"phi_{slot}"] = spatial7[te_all][best_i, 6]
    np.savez_compressed(EXAMPLES_NPZ_PATH, **ex_pack)

    return {
        "n_complexes": int(len(qual_cids)),
        "n_train_scenes_2018_2023": int(tr_all.sum()),
        "n_test_scenes_2024_2025": int(te_all.sum()),
        "epochs": epochs,
        "elapsed_s": float(time.time() - t0),
        "models": results_models,
        "examples_npz": str(EXAMPLES_NPZ_PATH),
    }


def _compute_observational_diurnal_validation(df: pd.DataFrame) -> Dict[str, Any]:
    """Cross-sensor observational audit of ECOSTRESS vs. EIA-923 intake and near-coincident Landsat."""
    ls = df[df["sensor"] == "landsat"].copy()
    eco = df[df["sensor"] == "ecostress"].copy()
    diurnal_bins = ("night_00_06", "morning_06_12", "afternoon_12_18", "evening_18_24")

    # 1. Diurnal skin warming & plume spread across all 4 bins
    diurnal_cycle: Dict[str, Any] = {}
    for b in diurnal_bins:
        sub = eco[eco["diurnal_bin"] == b]
        if len(sub) == 0:
            continue
        excess_med = sub["water_median_c"] - sub["T_eq_72h_C"]
        excess_p15 = sub["water_p15_c"] - sub["T_eq_72h_C"]
        spread = sub["water_p95_c"] - sub["water_p15_c"]
        diurnal_cycle[b] = {
            "n_scenes": int(len(sub)),
            "n_complexes": int(sub["pond_complex_id"].nunique()),
            "median_excess_over_teq72_c": float(excess_med.median()),
            "median_p15_excess_over_teq72_c": float(excess_p15.median()),
            "median_plume_spread_c": float(spread.median()),
            "median_lst_err_k": float(sub["lst_err_med_k"].median()) if "lst_err_med_k" in sub.columns else None,
        }

    # 2. ECOSTRESS vs EIA-923 monthly intake thermometers (overall + by diurnal bin)
    eco_in = eco[eco["eia_intake_avg_c"].notna()].copy()
    ls_in = ls[ls["eia_intake_avg_c"].notna()].copy()
    eia_by_bin: Dict[str, Any] = {}
    for b in diurnal_bins:
        sub = eco_in[eco_in["diurnal_bin"] == b]
        if len(sub) >= 5:
            m = _reg_metrics(sub["eia_intake_avg_c"].to_numpy(), sub["water_p15_c"].to_numpy())
            m["n_complexes"] = int(sub["pond_complex_id"].nunique())
            eia_by_bin[b] = m

    # 3. Near-coincident cross-calibration: morning ECOSTRESS vs Landsat within +/- 48h at same complex
    ls_dt = pd.to_datetime(ls["datetime_utc"], format="ISO8601", utc=True)
    eco_dt = pd.to_datetime(eco["datetime_utc"], format="ISO8601", utc=True)
    ls = ls.assign(_dt=ls_dt)
    eco = eco.assign(_dt=eco_dt)
    pair_ls_p15, pair_eco_p15, pair_ls_med, pair_eco_med = [], [], [], []
    for cid, g_ls in ls.groupby("pond_complex_id"):
        g_eco = eco[(eco["pond_complex_id"] == cid) & (eco["diurnal_bin"] == "morning_06_12")]
        if len(g_eco) == 0:
            continue
        t_ls = g_ls["_dt"].astype("int64").to_numpy() / 3.6e12  # hours
        t_eco = g_eco["_dt"].astype("int64").to_numpy() / 3.6e12
        for i, te_h in enumerate(t_eco):
            diffs = np.abs(t_ls - te_h)
            j = int(np.argmin(diffs))
            if diffs[j] <= 48.0:
                pair_ls_p15.append(float(g_ls["water_p15_c"].iloc[j]))
                pair_eco_p15.append(float(g_eco["water_p15_c"].iloc[i]))
                pair_ls_med.append(float(g_ls["water_median_c"].iloc[j]))
                pair_eco_med.append(float(g_eco["water_median_c"].iloc[i]))

    return {
        "counts": {
            "n_landsat_total": int(len(ls)),
            "n_ecostress_total": int(len(eco)),
            "n_ecostress_complexes": int(eco["pond_complex_id"].nunique()) if len(eco) else 0,
            "n_ecostress_train_le_2023": int((eco["year"] <= 2023).sum()),
            "n_ecostress_test_ge_2024": int((eco["year"] >= 2024).sum()),
            "n_combined_total": int(len(df)),
        },
        "diurnal_cycle": diurnal_cycle,
        "eia923_intake_validation": {
            "landsat_all": _reg_metrics(ls_in["eia_intake_avg_c"].to_numpy(), ls_in["water_p15_c"].to_numpy()),
            "ecostress_all": _reg_metrics(eco_in["eia_intake_avg_c"].to_numpy(), eco_in["water_p15_c"].to_numpy()),
            "ecostress_by_diurnal_bin": eia_by_bin,
        },
        "near_coincident_morning_48h_cross_cal": {
            "n_pairs": int(len(pair_ls_med)),
            "water_median": _reg_metrics(np.array(pair_ls_med), np.array(pair_eco_med)),
            "water_p15": _reg_metrics(np.array(pair_ls_p15), np.array(pair_eco_p15)),
        },
    }


def _worker_model_exp_g(payload: Tuple[Any, ...]) -> Tuple[str, Dict[str, Any]]:
    name, arch, mres, s_tr, f_tr, y_tr, m_tr, a_tr, s_te, f_te, y_te, m_te, a_te, epochs, seed, ret_sd = payload
    res = _train_and_predict_model(
        arch, s_tr, f_tr, y_tr, m_tr, a_tr, s_te, f_te, y_te, m_te, a_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=mres,
        eval_resolutions=(64, 32, 16, 8), seed=seed, num_threads=3,
        return_all_preds=True, return_state_dict=ret_sd,
    )
    return name, res


def _worker_fold_exp_g_zeroshot(payload: Tuple[Any, ...]) -> Tuple[int, Dict[str, np.ndarray]]:
    fold_id, s_tr, f_tr, y_tr, m_tr, a_tr, is_eco_tr, s_te, f_te, y_te, m_te, a_te, epochs = payload
    f_tr_z, f_te_z = _zscore(f_tr, f_te)
    # 1. Strictly Landsat-only 34-feature zero-shot model (zero ECOSTRESS info anywhere)
    ls_tr = ~is_eco_tr
    f_ls_tr_z, f_te_ls_z = _zscore(f_tr[ls_tr, :34], f_te[:, :34])
    res_ls = _train_and_predict_model(
        "geo", s_tr[ls_tr], f_ls_tr_z, y_tr[ls_tr], m_tr[ls_tr], a_tr[ls_tr],
        s_te, f_te_ls_z, y_te, m_te, a_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=True,
        eval_resolutions=(64,), seed=300 + fold_id, num_threads=3,
    )
    # 2. Fused 40-feature Landsat + ECOSTRESS diurnal zero-shot model
    res_fused = _train_and_predict_model(
        "geo", s_tr, f_tr_z, y_tr, m_tr, a_tr,
        s_te, f_te_z, y_te, m_te, a_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=True,
        eval_resolutions=(64,), seed=400 + fold_id, num_threads=3,
    )
    return fold_id, {
        "ThermalPondOperator_ZeroShot_LandsatOnly": res_ls["pred_64"],
        "ThermalPondOperator_ZeroShot_Fused": res_fused["pred_64"],
    }


def _eval_pred_slices(
    preds_by_res: Dict[int, np.ndarray],
    y_by_res: Dict[int, np.ndarray],
    m_by_res: Dict[int, np.ndarray],
    te_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate predictions across resolutions, sensors, diurnal bins, and EIA-923 intake thermometers."""
    is_eco = (te_df["sensor"] == "ecostress").to_numpy()
    is_ls = ~is_eco
    diurnal_bins = ("night_00_06", "morning_06_12", "afternoon_12_18", "evening_18_24")

    out: Dict[str, Any] = {
        "combined_by_res": {},
        "landsat_by_res": {},
        "ecostress_by_res": {},
        "ecostress_by_diurnal_64": {},
        "ecostress_by_diurnal_8": {},
        "eia923_intake_p15": {},
    }
    for sz in (64, 32, 16, 8):
        p, y, m = preds_by_res[sz], y_by_res[sz], m_by_res[sz]
        out["combined_by_res"][f"{sz}x{sz}"] = evaluate_predictions_np(p, y, m)
        if is_ls.any():
            out["landsat_by_res"][f"{sz}x{sz}"] = evaluate_predictions_np(p[is_ls], y[is_ls], m[is_ls])
        if is_eco.any():
            out["ecostress_by_res"][f"{sz}x{sz}"] = evaluate_predictions_np(p[is_eco], y[is_eco], m[is_eco])

    for b in diurnal_bins:
        bm = is_eco & (te_df["diurnal_bin"].to_numpy() == b)
        if bm.sum() >= 3:
            out["ecostress_by_diurnal_64"][b] = evaluate_predictions_np(
                preds_by_res[64][bm], y_by_res[64][bm], m_by_res[64][bm]
            )
            out["ecostress_by_diurnal_8"][b] = evaluate_predictions_np(
                preds_by_res[8][bm], y_by_res[8][bm], m_by_res[8][bm]
            )

    # Validate predicted p15 against in-situ EIA-923 monthly intake temperatures
    has_eia = te_df["eia_intake_avg_c"].notna().to_numpy()
    if has_eia.sum() >= 10:
        eia_obs = te_df.loc[has_eia, "eia_intake_avg_c"].to_numpy(dtype=np.float64)
        for sz in (64, 8):
            p_arr, m_arr = preds_by_res[sz][has_eia, 0], m_by_res[sz][has_eia, 0] > 0.5
            p15_pred = np.array(
                [float(np.percentile(p_arr[i][m_arr[i]], 15)) if m_arr[i].sum() >= 4 else np.nan for i in range(len(p_arr))],
                dtype=np.float64,
            )
            out["eia923_intake_p15"][f"{sz}x{sz}_all"] = _reg_metrics(eia_obs, p15_pred)
            eco_sub = is_eco[has_eia]
            if eco_sub.sum() >= 10:
                out["eia923_intake_p15"][f"{sz}x{sz}_ecostress"] = _reg_metrics(eia_obs[eco_sub], p15_pred[eco_sub])
            night_sub = is_eco[has_eia] & (te_df.loc[has_eia, "diurnal_bin"].to_numpy() == "night_00_06")
            if night_sub.sum() >= 5:
                out["eia923_intake_p15"][f"{sz}x{sz}_ecostress_night"] = _reg_metrics(eia_obs[night_sub], p15_pred[night_sub])
    return out


def run_exp_g_ecostress_diurnal_fusion(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    epochs: int = 36,
    epochs_cv: int = 28,
    max_workers: int = 4,
    save_checkpoints: bool = True,
) -> Dict[str, Any]:
    """
    Exp G: Multi-Sensor Diurnal Fusion (Landsat 8/9 + ECOSTRESS Collection 2).
      1. Observational diurnal skin-cycle & EIA-923 intake validation across 4 solar-time windows.
      2. Paired 2024-2025 chronological holdout + 64->32->16->8 resolution shootout comparing
         Landsat-only ThermalPondOperator vs. fused Landsat+ECOSTRESS (ThermalPond, FNO2d, UNet2d).
      3. 5-fold complex-grouped zero-shot cross-plant CV (unseen lakes) on combined diurnal archive.
      4. Exports SHA-256-verified pretrained ThermalPondOperator checkpoints.
    """
    t0 = time.time()
    ds = load_conus_scene_dataset(
        data_dir=data_dir, raw_dir=raw_dir, min_scenes=8, include_ecostress=True, include_diurnal_features=True
    )
    df = ds["df"]
    obs_diag = _compute_observational_diurnal_validation(df)

    # Chronological split: keep complexes with >=2 train scenes (<=2023) and >=1 test scene (>=2024)
    qual_cids = {
        cid for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep
    te_all = (df["year"] >= 2024).to_numpy() & keep
    is_eco = ds["is_ecostress"]
    tr_ls_only = tr_all & (~is_eco)

    extra3, _pde_a, cal_pde_a, _tpl_raw = build_chronological_physics_channels(ds, tr_all)
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

    # Strictly Landsat-only physics channels & 34-dim z-score (zero ECOSTRESS info anywhere)
    extra3_ls, _pde_ls, cal_pde_a_ls, _tpl_ls = build_chronological_physics_channels(ds, tr_ls_only)
    spatial7_ls = np.concatenate([ds["spatial4"], extra3_ls], axis=1).astype(np.float32)

    # Fused 40-dim z-score stats (strictly train <= 2023)
    f_tr_raw = ds["forcing"][tr_all]
    f_mu = f_tr_raw.mean(axis=0, keepdims=True)
    f_sd = np.where(f_tr_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, f_tr_raw.std(axis=0, keepdims=True))
    f_tr_z = ((f_tr_raw - f_mu) / f_sd).astype(np.float32)
    f_te_z = ((ds["forcing"][te_all] - f_mu) / f_sd).astype(np.float32)

    # Landsat-only 34-dim z-score stats (exact Exp E / geothermal_conus_27k.pt formulation)
    f_ls_tr_z, f_te_ls_z = _zscore(ds["forcing"][tr_ls_only, :34], ds["forcing"][te_all, :34])

    y_tr, m_tr, a_tr = ds["temps"][tr_all], ds["water_masks"][tr_all], cal_pde_a[tr_all]
    y_te, m_te, a_te = ds["temps"][te_all], ds["water_masks"][te_all], cal_pde_a[te_all]
    te_df = df.loc[te_all].reset_index(drop=True)

    # Precompute coarsened test targets/masks/anchors across (64, 32, 16, 8)
    S_te_t = torch.from_numpy(spatial7[te_all])
    Y_te_t, M_te_t, A_te_t = torch.from_numpy(y_te), torch.from_numpy(m_te), torch.from_numpy(a_te)
    y_by_res: Dict[int, np.ndarray] = {}
    m_by_res: Dict[int, np.ndarray] = {}
    a_by_res: Dict[int, np.ndarray] = {}
    for sz in (64, 32, 16, 8):
        _, yc, mc, ac = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, A_te_t, sz)
        y_by_res[sz] = yc.numpy()
        m_by_res[sz] = mc.numpy()
        a_by_res[sz] = ac.numpy()

    models_out: Dict[str, Any] = {
        "EIA_FirstLaw_PDE_Prior": {
            "n_params": 0,
            **_eval_pred_slices(a_by_res, y_by_res, m_by_res, te_df),
        }
    }

    payloads = [
        (
            "ThermalPondOperator_LandsatOnly", "geo", True,
            spatial7_ls[tr_ls_only], f_ls_tr_z, ds["temps"][tr_ls_only], ds["water_masks"][tr_ls_only], cal_pde_a_ls[tr_ls_only],
            spatial7_ls[te_all], f_te_ls_z, y_te, m_te, cal_pde_a_ls[te_all], epochs, 501, False,
        ),
        (
            "UNet2d_Landsat+ECOSTRESS", "unet", False,
            spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr,
            spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 502, False,
        ),
        (
            "FNO2d_Landsat+ECOSTRESS", "fno", False,
            spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr,
            spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 503, False,
        ),
        (
            "ThermalPondOperator_Landsat+ECOSTRESS", "geo", True,
            spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr,
            spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 504, True,
        ),
    ]

    best_state_dict = None
    with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as ex:
        for name, res in ex.map(_worker_model_exp_g, payloads):
            models_out[name] = {
                "n_params": res["n_params"],
                **_eval_pred_slices(res["preds_by_res"], y_by_res, m_by_res, te_df),
            }
            if name == "ThermalPondOperator_Landsat+ECOSTRESS":
                best_state_dict = res.get("state_dict")

    # Part 3: 5-Fold Complex-Grouped Zero-Shot Cross-Plant CV on Combined Diurnal Archive
    folds = _make_stratified_complex_folds(df, n_folds=5)
    oof_zs: Dict[str, np.ndarray] = {
        "ThermalPondOperator_ZeroShot_LandsatOnly": np.zeros_like(ds["temps"]),
        "ThermalPondOperator_ZeroShot_Fused": np.zeros_like(ds["temps"]),
    }
    cv_payloads = []
    for k in range(5):
        te_k = folds == k
        tr_k = ~te_k
        assert set(df.loc[tr_k, "pond_complex_id"]).isdisjoint(set(df.loc[te_k, "pond_complex_id"]))
        cv_payloads.append((
            k,
            ds["spatial4"][tr_k], ds["forcing"][tr_k], ds["temps"][tr_k], ds["water_masks"][tr_k], ds["fl_anchor"][tr_k], is_eco[tr_k],
            ds["spatial4"][te_k], ds["forcing"][te_k], ds["temps"][te_k], ds["water_masks"][te_k], ds["fl_anchor"][te_k],
            epochs_cv,
        ))
    with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as ex:
        for fold_id, fpreds in ex.map(_worker_fold_exp_g_zeroshot, cv_payloads):
            te_k = folds == fold_id
            for name, arr in fpreds.items():
                oof_zs[name][te_k] = arr

    zs_summary: Dict[str, Any] = {}
    is_ls_all = ~is_eco
    for name, arr in oof_zs.items():
        by_bin = {}
        for b in ("night_00_06", "morning_06_12", "afternoon_12_18", "evening_18_24"):
            bm = is_eco & (df["diurnal_bin"].to_numpy() == b)
            if bm.sum() >= 5:
                by_bin[b] = evaluate_predictions_np(arr[bm], ds["temps"][bm], ds["water_masks"][bm])
        zs_summary[name] = {
            "combined": evaluate_predictions_np(arr, ds["temps"], ds["water_masks"]),
            "landsat": evaluate_predictions_np(arr[is_ls_all], ds["temps"][is_ls_all], ds["water_masks"][is_ls_all]),
            "ecostress": evaluate_predictions_np(arr[is_eco], ds["temps"][is_eco], ds["water_masks"][is_eco]),
            "ecostress_by_diurnal": by_bin,
        }

    # Part 4: Export SHA-256-verified pretrained ThermalPondOperator checkpoints
    ckpt_info: Dict[str, Any] = {}
    if save_checkpoints and best_state_dict is not None:
        now_utc = datetime.now(timezone.utc).isoformat()
        DIURNAL_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "ThermalPondOperator",
                "state_dict": best_state_dict,
                "config": {
                    "in_channels": 7,
                    "forcing_dim": int(f_tr_z.shape[1]),
                    "modes": 8,
                    "width": 20,
                    "n_layers": 3,
                },
                "forcing_mean": f_mu.squeeze(0).astype(np.float32),
                "forcing_std": f_sd.squeeze(0).astype(np.float32),
                "forcing_names": ds["forcing_names"],
                "spatial_channels": [
                    "water_mask", "bfs_shore_distance", "powerhouse_proximity",
                    "log2_dx_ratio", "tpl_norm", "pde_anom_norm", "flow_potential_phi",
                ],
                "sensors": ["landsat-8", "landsat-9", "ecostress-c2"],
                "n_train_scenes": int(tr_all.sum()),
                "n_test_scenes": int(te_all.sum()),
                "seed": 504,
                "created_utc": now_utc,
                "validation_metrics": models_out["ThermalPondOperator_Landsat+ECOSTRESS"],
            },
            DIURNAL_CKPT_PATH,
        )
        ckpt_info["diurnal_7ch"] = {
            "path": str(DIURNAL_CKPT_PATH),
            "size_bytes": int(DIURNAL_CKPT_PATH.stat().st_size),
            "sha256": sha256_file(DIURNAL_CKPT_PATH),
            "n_params": int(models_out["ThermalPondOperator_Landsat+ECOSTRESS"]["n_params"]),
        }

        # Also train & export 4-channel unseen-plant zero-shot diurnal checkpoint on all 2018-2023 scenes
        res_zs4 = _train_and_predict_model(
            "geo",
            ds["spatial4"][tr_all], f_tr_z, y_tr, m_tr, ds["fl_anchor"][tr_all],
            ds["spatial4"][te_all], f_te_z, y_te, m_te, ds["fl_anchor"][te_all],
            epochs=epochs, batch_size=64, lr=3e-3, multires=True,
            eval_resolutions=(64, 8), seed=505, num_threads=4, return_state_dict=True,
        )
        torch.save(
            {
                "model_class": "ThermalPondOperator",
                "state_dict": res_zs4["state_dict"],
                "config": {
                    "in_channels": 4,
                    "forcing_dim": int(f_tr_z.shape[1]),
                    "modes": 8,
                    "width": 20,
                    "n_layers": 3,
                },
                "forcing_mean": f_mu.squeeze(0).astype(np.float32),
                "forcing_std": f_sd.squeeze(0).astype(np.float32),
                "forcing_names": ds["forcing_names"],
                "spatial_channels": [
                    "water_mask", "bfs_shore_distance", "powerhouse_proximity", "log2_dx_ratio",
                ],
                "sensors": ["landsat-8", "landsat-9", "ecostress-c2"],
                "n_train_scenes": int(tr_all.sum()),
                "seed": 505,
                "created_utc": now_utc,
                "cv_zero_shot_metrics": zs_summary["ThermalPondOperator_ZeroShot_Fused"],
            },
            ZEROSHOT_DIURNAL_CKPT_PATH,
        )
        ckpt_info["zeroshot_4ch"] = {
            "path": str(ZEROSHOT_DIURNAL_CKPT_PATH),
            "size_bytes": int(ZEROSHOT_DIURNAL_CKPT_PATH.stat().st_size),
            "sha256": sha256_file(ZEROSHOT_DIURNAL_CKPT_PATH),
            "n_params": int(res_zs4["n_params"]),
        }

    return {
        "n_complexes_chronological": int(len(qual_cids)),
        "n_train_total": int(tr_all.sum()),
        "n_train_landsat": int(tr_ls_only.sum()),
        "n_train_ecostress": int((tr_all & is_eco).sum()),
        "n_test_total": int(te_all.sum()),
        "n_test_landsat": int((te_all & (~is_eco)).sum()),
        "n_test_ecostress": int((te_all & is_eco).sum()),
        "forcing_dim": int(f_tr_z.shape[1]),
        "epochs": epochs,
        "elapsed_s": float(time.time() - t0),
        "observational_diurnal": obs_diag,
        "chronological_2024_2025": models_out,
        "cross_plant_zero_shot_fused": zs_summary,
        "checkpoints": ckpt_info,
    }


def _eval_cems_slices(
    preds_by_res: Dict[int, np.ndarray],
    y_by_res: Dict[int, np.ndarray],
    m_by_res: Dict[int, np.ndarray],
    te_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Comprehensive paired evaluation across resolutions, sensors, fuels, outages, and mixed plants."""
    is_eco = (te_df["sensor"] == "ecostress").to_numpy()
    is_ls = ~is_eco
    is_nuc = te_df["primary_fuel_group"].isin(["NUC", "NUCLEAR"]).to_numpy()
    is_fos = ~is_nuc
    is_cems = te_df["cems_matched"].fillna(False).astype(bool).to_numpy()
    is_out = te_df["cems_is_submonthly_outage_72h"].fillna(False).astype(bool).to_numpy()
    is_curt = te_df["cems_is_submonthly_curtail_72h"].fillna(False).astype(bool).to_numpy()
    is_srg = te_df["cems_is_submonthly_surge_72h"].fillna(False).astype(bool).to_numpy()
    is_div = is_cems & (te_df["cems_rel_divergence_72h"].fillna(0.0).abs().to_numpy() >= 0.40)
    is_mix = te_df["is_mixed_cooling_complex"].fillna(False).astype(bool).to_numpy() & is_cems

    out: Dict[str, Any] = {
        "combined_by_res": {},
        "landsat_by_res": {},
        "ecostress_by_res": {},
        "fossil_by_res": {},
        "fossil_landsat_by_res": {},
        "fossil_ecostress_by_res": {},
        "nuclear_by_res": {},
        "submonthly_outage": {},
        "submonthly_curtail": {},
        "submonthly_surge": {},
        "high_divergence_40pct": {},
        "mixed_cooling_complexes": {},
        "by_fuel_64": {},
        "by_fuel_8": {},
        "ecostress_by_diurnal_8": {},
        "eia923_intake_p15": {},
    }

    for sz in (64, 32, 16, 8):
        if sz not in preds_by_res:
            continue
        p, y, m = preds_by_res[sz], y_by_res[sz], m_by_res[sz]
        rk = f"{sz}x{sz}"
        out["combined_by_res"][rk] = evaluate_predictions_np(p, y, m)
        if is_fos.any():
            out["fossil_by_res"][rk] = evaluate_predictions_np(p[is_fos], y[is_fos], m[is_fos])
        if sz in (64, 8):
            if is_ls.any():
                out["landsat_by_res"][rk] = evaluate_predictions_np(p[is_ls], y[is_ls], m[is_ls])
            if is_eco.any():
                out["ecostress_by_res"][rk] = evaluate_predictions_np(p[is_eco], y[is_eco], m[is_eco])
            if (is_fos & is_ls).any():
                out["fossil_landsat_by_res"][rk] = evaluate_predictions_np(p[is_fos & is_ls], y[is_fos & is_ls], m[is_fos & is_ls])
            if (is_fos & is_eco).any():
                out["fossil_ecostress_by_res"][rk] = evaluate_predictions_np(p[is_fos & is_eco], y[is_fos & is_eco], m[is_fos & is_eco])
            if is_nuc.any():
                out["nuclear_by_res"][rk] = evaluate_predictions_np(p[is_nuc], y[is_nuc], m[is_nuc])
            for key, mask_k in (
                ("submonthly_outage", is_out),
                ("submonthly_curtail", is_curt),
                ("submonthly_surge", is_srg),
                ("high_divergence_40pct", is_div),
                ("mixed_cooling_complexes", is_mix),
            ):
                if mask_k.sum() >= 3:
                    out[key][rk] = evaluate_predictions_np(p[mask_k], y[mask_k], m[mask_k])

    for fg, g in te_df.groupby("primary_fuel_group"):
        idx = g.index.to_numpy()
        if len(idx) >= 3:
            if 64 in preds_by_res:
                out["by_fuel_64"][str(fg)] = evaluate_predictions_np(preds_by_res[64][idx], y_by_res[64][idx], m_by_res[64][idx])
            if 8 in preds_by_res:
                out["by_fuel_8"][str(fg)] = evaluate_predictions_np(preds_by_res[8][idx], y_by_res[8][idx], m_by_res[8][idx])

    if 8 in preds_by_res:
        for b in ("night_00_06", "morning_06_12", "afternoon_12_18", "evening_18_24"):
            bm = is_eco & (te_df["diurnal_bin"].to_numpy() == b)
            if bm.sum() >= 3:
                out["ecostress_by_diurnal_8"][b] = evaluate_predictions_np(preds_by_res[8][bm], y_by_res[8][bm], m_by_res[8][bm])

    has_eia = te_df["eia_intake_avg_c"].notna().to_numpy()
    if has_eia.sum() >= 10:
        eia_obs = te_df.loc[has_eia, "eia_intake_avg_c"].to_numpy(dtype=np.float64)
        fos_eia = is_fos[has_eia]
        for sz in (64, 8):
            if sz not in preds_by_res:
                continue
            p_arr, m_arr = preds_by_res[sz][has_eia, 0], m_by_res[sz][has_eia, 0] > 0.5
            p15_pred = np.array(
                [float(np.percentile(p_arr[i][m_arr[i]], 15)) if m_arr[i].sum() >= 4 else np.nan for i in range(len(p_arr))],
                dtype=np.float64,
            )
            out["eia923_intake_p15"][f"{sz}x{sz}_all"] = _reg_metrics(eia_obs, p15_pred)
            if fos_eia.sum() >= 10:
                out["eia923_intake_p15"][f"{sz}x{sz}_fossil"] = _reg_metrics(eia_obs[fos_eia], p15_pred[fos_eia])
    return out


def _worker_fold_exp_h_zeroshot(payload: Tuple[Any, ...]) -> Tuple[int, Dict[str, np.ndarray]]:
    fold_id, s_tr, f_eia_tr, a_eia_tr, f_cems_tr, a_cems_tr, y_tr, m_tr, s_te, f_eia_te, a_eia_te, f_cems_te, a_cems_te, y_te, m_te, epochs = payload
    fe_tr, fe_te = _zscore(f_eia_tr, f_eia_te)
    fc_tr, fc_te = _zscore(f_cems_tr, f_cems_te)
    res_eia = _train_and_predict_model(
        "geo", s_tr, fe_tr, y_tr, m_tr, a_eia_tr, s_te, fe_te, y_te, m_te, a_eia_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=True,
        eval_resolutions=(64,), seed=600 + fold_id, num_threads=3,
    )
    res_cems = _train_and_predict_model(
        "geo", s_tr, fc_tr, y_tr, m_tr, a_cems_tr, s_te, fc_te, y_te, m_te, a_cems_te,
        epochs=epochs, batch_size=64, lr=3e-3, multires=True,
        eval_resolutions=(64,), seed=600 + fold_id, num_threads=3,
    )
    return fold_id, {
        "ThermalPondOperator_ZeroShot_40f_MonthlyEIA": res_eia["pred_64"],
        "ThermalPondOperator_ZeroShot_40f_HourlyCEMS": res_cems["pred_64"],
    }


def run_exp_h_cems_operators(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    cems_mode: str = "hybrid_tau",
    epochs: int = 36,
    epochs_cv: int = 28,
    max_workers: int = 4,
    seeds: Tuple[int, ...] = (504, 514, 524),
    update_v2_checkpoints: bool = False,
) -> Dict[str, Any]:
    """
    Exp H (Part H5): Strictly Paired Monthly EIA-923 vs. Hourly EPA CAMD CEMS 2D Neural Operator
    Evaluation preserving the exact 40-dim `mosartwmpy`-compatible forcing interface (28,064 params):
      1. Paired 2024-2025 Fused Landsat+ECOSTRESS Diurnal Holdout (64->32->16->8) across 3 seeds,
         plus UNet2d/FNO2d CEMS baselines and a 43-dim CEMS ramp-feature ablation.
      2. Paired 2024-2025 Landsat-Only Holdout (34-dim, 64->8).
      3. Paired 5-Fold Complex-Grouped Zero-Shot Unseen-Plant CV (4-ch, 40-dim).
    """
    t0 = time.time()
    ds_eia = load_conus_scene_dataset(
        data_dir=data_dir, raw_dir=raw_dir, min_scenes=8,
        include_ecostress=True, include_diurnal_features=True, use_cems=False,
    )
    ds_cems = load_conus_scene_dataset(
        data_dir=data_dir, raw_dir=raw_dir, min_scenes=8,
        include_ecostress=True, include_diurnal_features=True, use_cems=True, cems_mode=cems_mode,
    )
    ds_ramp = load_conus_scene_dataset(
        data_dir=data_dir, raw_dir=raw_dir, min_scenes=8,
        include_ecostress=True, include_diurnal_features=True, use_cems=True, cems_mode=cems_mode,
        include_cems_ramp_features=True,
    )

    df = ds_cems["df"]
    assert len(ds_eia["df"]) == len(df)
    qual_cids = {
        cid for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep
    te_all = (df["year"] >= 2024).to_numpy() & keep
    te_df = df.loc[te_all].reset_index(drop=True)

    # Build train-only physics channels & calibrated PDE anchors for both Monthly EIA and Hourly CEMS
    extra3_eia, _pa_e, cal_a_eia, _ = build_chronological_physics_channels(ds_eia, tr_all)
    extra3_cems, _pa_c, cal_a_cems, _ = build_chronological_physics_channels(ds_cems, tr_all)
    spatial7_eia = np.concatenate([ds_eia["spatial4"], extra3_eia], axis=1).astype(np.float32)
    spatial7_cems = np.concatenate([ds_cems["spatial4"], extra3_cems], axis=1).astype(np.float32)

    f_eia_tr, f_eia_te = _zscore(ds_eia["forcing"][tr_all], ds_eia["forcing"][te_all])
    f_cems_raw_tr = ds_cems["forcing"][tr_all]
    f_cems_mu = f_cems_raw_tr.mean(axis=0, keepdims=True)
    f_cems_sd = np.where(f_cems_raw_tr.std(axis=0, keepdims=True) < 1e-6, 1.0, f_cems_raw_tr.std(axis=0, keepdims=True))
    f_cems_tr = ((f_cems_raw_tr - f_cems_mu) / f_cems_sd).astype(np.float32)
    f_cems_te = ((ds_cems["forcing"][te_all] - f_cems_mu) / f_cems_sd).astype(np.float32)
    f_ramp_tr, f_ramp_te = _zscore(ds_ramp["forcing"][tr_all], ds_ramp["forcing"][te_all])

    y_tr, m_tr = ds_cems["temps"][tr_all], ds_cems["water_masks"][tr_all]
    y_te, m_te = ds_cems["temps"][te_all], ds_cems["water_masks"][te_all]

    # Coarsened ground-truth & anchors across (64, 32, 16, 8)
    S_te_t = torch.from_numpy(spatial7_cems[te_all])
    Y_te_t, M_te_t = torch.from_numpy(y_te), torch.from_numpy(m_te)
    A_eia_t, A_cems_t = torch.from_numpy(cal_a_eia[te_all]), torch.from_numpy(cal_a_cems[te_all])
    y_by_res, m_by_res, a_eia_by_res, a_cems_by_res = {}, {}, {}, {}
    for sz in (64, 32, 16, 8):
        _, yc, mc, ae = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, A_eia_t, sz)
        _, _, _, ac = downsample_batch_masked(S_te_t, Y_te_t, M_te_t, A_cems_t, sz)
        y_by_res[sz], m_by_res[sz] = yc.numpy(), mc.numpy()
        a_eia_by_res[sz], a_cems_by_res[sz] = ae.numpy(), ac.numpy()

    chron_models: Dict[str, Any] = {
        "FirstLaw_PDE_Prior_MonthlyEIA": {
            "n_params": 0,
            **_eval_cems_slices(a_eia_by_res, y_by_res, m_by_res, te_df),
        },
        "FirstLaw_PDE_Prior_HourlyCEMS": {
            "n_params": 0,
            **_eval_cems_slices(a_cems_by_res, y_by_res, m_by_res, te_df),
        },
    }

    # Primary seed-504 comparison + ramp ablation + UNet2d/FNO2d CEMS baselines
    primary_seed = int(seeds[0])
    payloads = [
        (
            "ThermalPondOperator_40f_MonthlyEIA", "geo", True,
            spatial7_eia[tr_all], f_eia_tr, y_tr, m_tr, cal_a_eia[tr_all],
            spatial7_eia[te_all], f_eia_te, y_te, m_te, cal_a_eia[te_all], epochs, primary_seed, False,
        ),
        (
            "ThermalPondOperator_40f_HourlyCEMS", "geo", True,
            spatial7_cems[tr_all], f_cems_tr, y_tr, m_tr, cal_a_cems[tr_all],
            spatial7_cems[te_all], f_cems_te, y_te, m_te, cal_a_cems[te_all], epochs, primary_seed, True,
        ),
        (
            "ThermalPondOperator_43f_HourlyCEMS_Ramp", "geo", True,
            spatial7_cems[tr_all], f_ramp_tr, y_tr, m_tr, cal_a_cems[tr_all],
            spatial7_cems[te_all], f_ramp_te, y_te, m_te, cal_a_cems[te_all], epochs, primary_seed, False,
        ),
        (
            "UNet2d_40f_HourlyCEMS", "unet", False,
            spatial7_cems[tr_all], f_cems_tr, y_tr, m_tr, cal_a_cems[tr_all],
            spatial7_cems[te_all], f_cems_te, y_te, m_te, cal_a_cems[te_all], epochs, 502, False,
        ),
        (
            "FNO2d_40f_HourlyCEMS", "fno", False,
            spatial7_cems[tr_all], f_cems_tr, y_tr, m_tr, cal_a_cems[tr_all],
            spatial7_cems[te_all], f_cems_te, y_te, m_te, cal_a_cems[te_all], epochs, 503, False,
        ),
    ]

    best_cems_sd = None
    with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as ex:
        for name, res in ex.map(_worker_model_exp_g, payloads):
            chron_models[name] = {
                "n_params": res["n_params"],
                **_eval_cems_slices(res["preds_by_res"], y_by_res, m_by_res, te_df),
            }
            if name == "ThermalPondOperator_40f_HourlyCEMS":
                best_cems_sd = res.get("state_dict")

    # Multi-seed paired stability check (extra seeds beyond primary_seed)
    seed_runs: Dict[str, List[Dict[str, Any]]] = {
        "MonthlyEIA": [chron_models["ThermalPondOperator_40f_MonthlyEIA"]],
        "HourlyCEMS": [chron_models["ThermalPondOperator_40f_HourlyCEMS"]],
    }
    extra_payloads = []
    for sd in seeds[1:]:
        extra_payloads.append((
            f"MonthlyEIA_s{sd}", "geo", True,
            spatial7_eia[tr_all], f_eia_tr, y_tr, m_tr, cal_a_eia[tr_all],
            spatial7_eia[te_all], f_eia_te, y_te, m_te, cal_a_eia[te_all], epochs, int(sd), False,
        ))
        extra_payloads.append((
            f"HourlyCEMS_s{sd}", "geo", True,
            spatial7_cems[tr_all], f_cems_tr, y_tr, m_tr, cal_a_cems[tr_all],
            spatial7_cems[te_all], f_cems_te, y_te, m_te, cal_a_cems[te_all], epochs, int(sd), False,
        ))
    if extra_payloads:
        with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as ex:
            for name, res in ex.map(_worker_model_exp_g, extra_payloads):
                ev = _eval_cems_slices(res["preds_by_res"], y_by_res, m_by_res, te_df)
                if name.startswith("MonthlyEIA_"):
                    seed_runs["MonthlyEIA"].append(ev)
                else:
                    seed_runs["HourlyCEMS"].append(ev)

    def _agg_seeds(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        def _ms(getter) -> Dict[str, float]:
            vals = [float(getter(r)) for r in runs]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "values": vals}
        return {
            "combined_64_rmse": _ms(lambda r: r["combined_by_res"]["64x64"]["water_rmse_c"]),
            "combined_8_rmse": _ms(lambda r: r["combined_by_res"]["8x8"]["water_rmse_c"]),
            "fossil_64_rmse": _ms(lambda r: r["fossil_by_res"]["64x64"]["water_rmse_c"]),
            "fossil_8_rmse": _ms(lambda r: r["fossil_by_res"]["8x8"]["water_rmse_c"]),
            "fossil_landsat_64_rmse": _ms(lambda r: r["fossil_landsat_by_res"]["64x64"]["water_rmse_c"]),
            "fossil_landsat_8_rmse": _ms(lambda r: r["fossil_landsat_by_res"]["8x8"]["water_rmse_c"]),
            "outage_64_rmse": _ms(lambda r: r["submonthly_outage"]["64x64"]["water_rmse_c"]),
            "outage_8_rmse": _ms(lambda r: r["submonthly_outage"]["8x8"]["water_rmse_c"]),
            "high_div_64_rmse": _ms(lambda r: r["high_divergence_40pct"]["64x64"]["water_rmse_c"]),
            "high_div_8_rmse": _ms(lambda r: r["high_divergence_40pct"]["8x8"]["water_rmse_c"]),
            "mixed_64_rmse": _ms(lambda r: r["mixed_cooling_complexes"]["64x64"]["water_rmse_c"]),
            "mixed_8_rmse": _ms(lambda r: r["mixed_cooling_complexes"]["8x8"]["water_rmse_c"]),
            "eia923_8_all_mae": _ms(lambda r: r["eia923_intake_p15"]["8x8_all"]["mae"]),
            "eia923_8_fossil_mae": _ms(lambda r: r["eia923_intake_p15"]["8x8_fossil"]["mae"]),
        }

    multiseed_summary = {
        "seeds": [int(s) for s in seeds],
        "MonthlyEIA": _agg_seeds(seed_runs["MonthlyEIA"]),
        "HourlyCEMS": _agg_seeds(seed_runs["HourlyCEMS"]),
    }

    # Part 2: Paired Landsat-Only 34-dim Exp E comparison (Monthly EIA vs Hourly CEMS)
    is_ls = ~ds_cems["is_ecostress"]
    tr_ls = tr_all & is_ls
    te_ls = te_all & is_ls
    te_ls_df = df.loc[te_ls].reset_index(drop=True)
    ex3_ls_e, _, cal_ls_e, _ = build_chronological_physics_channels(ds_eia, tr_ls)
    ex3_ls_c, _, cal_ls_c, _ = build_chronological_physics_channels(ds_cems, tr_ls)
    s7_ls_e = np.concatenate([ds_eia["spatial4"], ex3_ls_e], axis=1).astype(np.float32)
    s7_ls_c = np.concatenate([ds_cems["spatial4"], ex3_ls_c], axis=1).astype(np.float32)
    fls_e_tr, fls_e_te = _zscore(ds_eia["forcing"][tr_ls, :34], ds_eia["forcing"][te_ls, :34])
    fls_c_tr, fls_c_te = _zscore(ds_cems["forcing"][tr_ls, :34], ds_cems["forcing"][te_ls, :34])
    y_ls_tr, m_ls_tr = ds_cems["temps"][tr_ls], ds_cems["water_masks"][tr_ls]
    y_ls_te, m_ls_te = ds_cems["temps"][te_ls], ds_cems["water_masks"][te_ls]

    y_ls_res, m_ls_res = {}, {}
    S_lste_t, Y_lste_t, M_lste_t = torch.from_numpy(s7_ls_c[te_ls]), torch.from_numpy(y_ls_te), torch.from_numpy(m_ls_te)
    for sz in (64, 32, 16, 8):
        _, yc, mc, _ = downsample_batch_masked(S_lste_t, Y_lste_t, M_lste_t, Y_lste_t, sz)
        y_ls_res[sz], m_ls_res[sz] = yc.numpy(), mc.numpy()

    ls_payloads = [
        (
            "ThermalPondOperator_Landsat34f_MonthlyEIA", "geo", True,
            s7_ls_e[tr_ls], fls_e_tr, y_ls_tr, m_ls_tr, cal_ls_e[tr_ls],
            s7_ls_e[te_ls], fls_e_te, y_ls_te, m_ls_te, cal_ls_e[te_ls], 32, 204, False,
        ),
        (
            "ThermalPondOperator_Landsat34f_HourlyCEMS", "geo", True,
            s7_ls_c[tr_ls], fls_c_tr, y_ls_tr, m_ls_tr, cal_ls_c[tr_ls],
            s7_ls_c[te_ls], fls_c_te, y_ls_te, m_ls_te, cal_ls_c[te_ls], 32, 204, False,
        ),
    ]
    landsat_only_models: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, res in ex.map(_worker_model_exp_g, ls_payloads):
            landsat_only_models[name] = {
                "n_params": res["n_params"],
                **_eval_cems_slices(res["preds_by_res"], y_ls_res, m_ls_res, te_ls_df),
            }

    # Part 3: Paired 5-Fold Complex-Grouped Zero-Shot Unseen-Plant CV (4-ch, 40-dim)
    folds = _make_stratified_complex_folds(df, n_folds=5)
    oof_h: Dict[str, np.ndarray] = {
        "FirstLaw_ZeroML_MonthlyEIA": ds_eia["fl_anchor"].copy(),
        "FirstLaw_ZeroML_HourlyCEMS": ds_cems["fl_anchor"].copy(),
        "ThermalPondOperator_ZeroShot_40f_MonthlyEIA": np.zeros_like(ds_cems["temps"]),
        "ThermalPondOperator_ZeroShot_40f_HourlyCEMS": np.zeros_like(ds_cems["temps"]),
    }
    cv_payloads = []
    for k in range(5):
        te_k = folds == k
        tr_k = ~te_k
        assert set(df.loc[tr_k, "pond_complex_id"]).isdisjoint(set(df.loc[te_k, "pond_complex_id"]))
        cv_payloads.append((
            k,
            ds_cems["spatial4"][tr_k],
            ds_eia["forcing"][tr_k], ds_eia["fl_anchor"][tr_k],
            ds_cems["forcing"][tr_k], ds_cems["fl_anchor"][tr_k],
            ds_cems["temps"][tr_k], ds_cems["water_masks"][tr_k],
            ds_cems["spatial4"][te_k],
            ds_eia["forcing"][te_k], ds_eia["fl_anchor"][te_k],
            ds_cems["forcing"][te_k], ds_cems["fl_anchor"][te_k],
            ds_cems["temps"][te_k], ds_cems["water_masks"][te_k],
            epochs_cv,
        ))
    with ProcessPoolExecutor(max_workers=min(max_workers, 5)) as ex:
        for fold_id, fpreds in ex.map(_worker_fold_exp_h_zeroshot, cv_payloads):
            te_k = folds == fold_id
            for name, arr in fpreds.items():
                oof_h[name][te_k] = arr

    zs_summary: Dict[str, Any] = {}
    for name, arr in oof_h.items():
        zs_summary[name] = _eval_cems_slices(
            {64: arr}, {64: ds_cems["temps"]}, {64: ds_cems["water_masks"]}, df
        )

    # Export SHA-256-verified 40-dim CEMS-upgraded checkpoints (`*_v2_cems.pt`, preserving byte-identical
    # Exp G `*_v2.pt` checkpoints unless `update_v2_checkpoints=True` is explicitly requested)
    ckpt_info: Dict[str, Any] = {}
    if best_cems_sd is not None:
        now_utc = datetime.now(timezone.utc).isoformat()
        dst_7ch = DIURNAL_CKPT_PATH if update_v2_checkpoints else DIURNAL_CEMS_CKPT_PATH
        dst_4ch = ZEROSHOT_DIURNAL_CKPT_PATH if update_v2_checkpoints else ZEROSHOT_DIURNAL_CEMS_CKPT_PATH
        dst_7ch.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": "ThermalPondOperator",
                "state_dict": best_cems_sd,
                "config": {
                    "in_channels": 7,
                    "forcing_dim": int(f_cems_tr.shape[1]),
                    "modes": 8,
                    "width": 20,
                    "n_layers": 3,
                },
                "forcing_mean": f_cems_mu.squeeze(0).astype(np.float32),
                "forcing_std": f_cems_sd.squeeze(0).astype(np.float32),
                "forcing_names": ds_cems["forcing_names"],
                "spatial_channels": [
                    "water_mask", "bfs_shore_distance", "powerhouse_proximity",
                    "log2_dx_ratio", "tpl_norm", "pde_anom_norm", "flow_potential_phi",
                ],
                "sensors": ["landsat-8", "landsat-9", "ecostress-c2"],
                "operational_forcing": ["nrc-daily-nuclear", f"epacamd-cems-hourly-{cems_mode}", "eia923-monthly-fallback"],
                "n_train_scenes": int(tr_all.sum()),
                "n_test_scenes": int(te_all.sum()),
                "seed": primary_seed,
                "created_utc": now_utc,
                "validation_metrics": chron_models["ThermalPondOperator_40f_HourlyCEMS"],
            },
            dst_7ch,
        )
        ckpt_info["diurnal_7ch_cems"] = {
            "path": str(dst_7ch),
            "size_bytes": int(dst_7ch.stat().st_size),
            "sha256": sha256_file(dst_7ch),
            "n_params": int(chron_models["ThermalPondOperator_40f_HourlyCEMS"]["n_params"]),
        }

        res_zs4 = _train_and_predict_model(
            "geo",
            ds_cems["spatial4"][tr_all], f_cems_tr, y_tr, m_tr, ds_cems["fl_anchor"][tr_all],
            ds_cems["spatial4"][te_all], f_cems_te, y_te, m_te, ds_cems["fl_anchor"][te_all],
            epochs=epochs, batch_size=64, lr=3e-3, multires=True,
            eval_resolutions=(64, 8), seed=505, num_threads=4, return_state_dict=True,
        )
        torch.save(
            {
                "model_class": "ThermalPondOperator",
                "state_dict": res_zs4["state_dict"],
                "config": {
                    "in_channels": 4,
                    "forcing_dim": int(f_cems_tr.shape[1]),
                    "modes": 8,
                    "width": 20,
                    "n_layers": 3,
                },
                "forcing_mean": f_cems_mu.squeeze(0).astype(np.float32),
                "forcing_std": f_cems_sd.squeeze(0).astype(np.float32),
                "forcing_names": ds_cems["forcing_names"],
                "spatial_channels": [
                    "water_mask", "bfs_shore_distance", "powerhouse_proximity", "log2_dx_ratio",
                ],
                "sensors": ["landsat-8", "landsat-9", "ecostress-c2"],
                "operational_forcing": ["nrc-daily-nuclear", f"epacamd-cems-hourly-{cems_mode}", "eia923-monthly-fallback"],
                "n_train_scenes": int(tr_all.sum()),
                "seed": 505,
                "created_utc": now_utc,
                "cv_zero_shot_metrics": zs_summary["ThermalPondOperator_ZeroShot_40f_HourlyCEMS"],
            },
            dst_4ch,
        )
        ckpt_info["zeroshot_4ch_cems"] = {
            "path": str(dst_4ch),
            "size_bytes": int(dst_4ch.stat().st_size),
            "sha256": sha256_file(dst_4ch),
            "n_params": int(res_zs4["n_params"]),
        }

    return {
        "cems_mode": cems_mode,
        "n_complexes_chronological": int(len(qual_cids)),
        "n_train_total": int(tr_all.sum()),
        "n_test_total": int(te_all.sum()),
        "n_test_fossil": int((~te_df["primary_fuel_group"].isin(["NUC", "NUCLEAR"])).sum()),
        "n_test_submonthly_outage": int(te_df["cems_is_submonthly_outage_72h"].fillna(False).sum()),
        "n_test_high_divergence_40pct": int(
            (te_df["cems_matched"].fillna(False) & (te_df["cems_rel_divergence_72h"].fillna(0.0).abs() >= 0.40)).sum()
        ),
        "forcing_dim_mosartwmpy_compatible": int(f_cems_tr.shape[1]),
        "epochs": epochs,
        "elapsed_s": float(time.time() - t0),
        "chronological_2024_2025": chron_models,
        "multiseed_paired_40f": multiseed_summary,
        "landsat_only_34f_2024_2025": landsat_only_models,
        "cross_plant_zero_shot_40f": zs_summary,
        "checkpoints": ckpt_info,
    }


def run_all_operators(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_path: Path = DEFAULT_RESULTS_PATH,
    epochs_d: int = 28,
    epochs_e: int = 32,
    include_ecostress: bool = True,
) -> Dict[str, Any]:
    ds = load_conus_scene_dataset(data_dir=data_dir, raw_dir=raw_dir, min_scenes=8)
    exp_d = run_exp_d_cross_plant_cv(ds, n_folds=5, epochs=epochs_d, max_workers=5)
    exp_e = run_exp_e_chronological_and_resolution(ds, epochs=epochs_e, max_workers=4)
    patch: Dict[str, Any] = {
        "exp_d_cross_plant_zero_shot": exp_d,
        "exp_e_chronological_and_resolution": exp_e,
    }
    if include_ecostress and (data_dir / "ecostress_overpass_matched.csv").exists():
        patch["exp_g_ecostress_diurnal_fusion"] = run_exp_g_ecostress_diurnal_fusion(
            data_dir=data_dir, raw_dir=raw_dir, epochs=max(epochs_e, 36), epochs_cv=epochs_d, max_workers=4
        )
    return merge_study_results(patch, out_path=out_path)


if __name__ == "__main__":
    out = run_all_operators()
    print("=== EXP D (5-Fold CONUS Zero-Shot Cross-Plant) ===")
    for k, v in out["exp_d_cross_plant_zero_shot"]["overall_zero_shot"].items():
        print(f"  {k:36s} RMSE={v['water_rmse_c']:.2f}C  MAE={v['water_mae_c']:.2f}C  p15={v['intake_p15_mae_c']:.2f}C  p95={v['hotspot_p95_mae_c']:.2f}C  bulk_r={v['bulk_r']:.3f}")
    print("=== EXP E (2024-2025 Chronological + Zero-Shot Resolution Transfer) ===")
    for k, v in out["exp_e_chronological_and_resolution"]["models"].items():
        r64 = v["metrics_by_res"]["64x64"]
        r32 = v["metrics_by_res"]["32x32"]
        r16 = v["metrics_by_res"]["16x16"]
        r8 = v["metrics_by_res"]["8x8"]
        print(f"  {k:36s} 64={r64['water_rmse_c']:.2f}  32={r32['water_rmse_c']:.2f}  16={r16['water_rmse_c']:.2f}  8={r8['water_rmse_c']:.2f}  R2_64={r64['spatial_r2']:.3f}")
