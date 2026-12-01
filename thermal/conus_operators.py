from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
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
from thermal.conus_observational import DEFAULT_RESULTS_PATH, merge_study_results
from thermal.operators_2d import (
    FNO2dSurrogate,
    GeoThermalOperator,
    UNet2dSurrogate,
    masked_water_huber,
    masked_water_mse,
)

EXAMPLES_NPZ_PATH = Path("artifacts/benchmarks/conus_plume_examples.npz")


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
        return GeoThermalOperator(in_channels=in_ch, forcing_dim=f_dim, modes=8, width=20, n_layers=3)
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

    return {
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "pred_64": preds_by_res.get(64),
        "metrics_by_res": metrics_by_res,
    }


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
        ("GeoThermalOperator_CONUS_ZeroShot", "geo", True),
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
        "GeoThermalOperator_CONUS_ZeroShot": np.zeros_like(ds["temps"]),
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

    # Stratified zero-shot breakdowns for GeoThermalOperator vs FirstLaw vs Ridge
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
                "GeoThermalOperator_CONUS_ZeroShot": evaluate_predictions_np(oof["GeoThermalOperator_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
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
                "GeoThermalOperator_CONUS_ZeroShot": evaluate_predictions_np(oof["GeoThermalOperator_CONUS_ZeroShot"][idx], ds["temps"][idx], ds["water_masks"][idx]),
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
        ("GeoThermalOperator_NoPhi", "geo", True, spatial7_nophi[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7_nophi[te_all], f_te_z, y_te, m_te, a_te, epochs, 203),
        ("GeoThermalOperator_CONUS_SimToReal", "geo", True, spatial7[tr_all], f_tr_z, y_tr, m_tr, a_tr, spatial7[te_all], f_te_z, y_te, m_te, a_te, epochs, 204),
    ]
    geo_pred_64 = None
    with ProcessPoolExecutor(max_workers=min(max_workers, 4)) as ex:
        for name, res in ex.map(_worker_model_exp_e, payloads):
            results_models[name] = {"n_params": res["n_params"], "metrics_by_res": res["metrics_by_res"]}
            if name == "GeoThermalOperator_CONUS_SimToReal":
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


def run_all_operators(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_path: Path = DEFAULT_RESULTS_PATH,
    epochs_d: int = 28,
    epochs_e: int = 32,
) -> Dict[str, Any]:
    ds = load_conus_scene_dataset(data_dir=data_dir, raw_dir=raw_dir, min_scenes=8)
    exp_d = run_exp_d_cross_plant_cv(ds, n_folds=5, epochs=epochs_d, max_workers=5)
    exp_e = run_exp_e_chronological_and_resolution(ds, epochs=epochs_e, max_workers=4)
    return merge_study_results(
        {"exp_d_cross_plant_zero_shot": exp_d, "exp_e_chronological_and_resolution": exp_e},
        out_path=out_path,
    )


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
