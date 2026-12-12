from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from thermal.eia_data import (
    GPM_TO_M3_S,
    ILLINOIS_PLANT_EIA_MAP,
    PlantCoolingMetadata,
    load_conus_cooling_pond_catalog,
    load_illinois_nuclear_operational_monthly,
    match_plant_ops_to_overpass_timestamps,
)
from thermal.operators_2d import (
    FNO2dSurrogate,
    ThermalPondOperator,
    SpectralDeepONet2d,
    UNet2dSurrogate,
    evaluate_2d_plume_metrics,
    masked_water_huber,
    masked_water_mse,
    pde_steady_residual_loss,
)
from thermal.pond_physics import (
    CoolingPondSimulator2D,
    generate_synthetic_cooling_pond_dataset,
    solve_real_lake_physics_prior,
    water_aware_downsample_2d,
)
from thermal.river_data import (
    build_illinois_cascade_dataset,
    chronological_split_with_gap,
)
from thermal.river_graph import (
    RiverThermalGNO,
    prepare_graph_tensors,
    run_heatwave_cascade_scenarios,
)
from thermal.river_models import (
    AnalyticalRiverPhysics,
    CausalFNO1d,
    CausalGRURiverNet,
    DifferentiableRiverODE,
    evaluate_1d_metrics,
    prepare_reach_tensors,
)
from thermal.satellite_thermal import (
    ILLINOIS_COOLING_LAKES,
    MPCConfig,
    SatelliteThermalDataset,
    SatelliteThermalSequenceDataset,
    WeatherForcedSatelliteDataset,
)
from thermal.thermodynamics import (
    CP_WATER_J_KG_K,
    RHO_WATER_KG_M3,
    EdingerSurfaceHeatExchange,
    RankineCondenserModel,
)

OUT_DIR = Path("artifacts/benchmarks")


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# EXPERIMENT 1: 2D Synthetic Cooling Ponds — Architecture Shootout &
#               Zero-Shot Fine-to-Coarse Transfer (64 -> 32 -> 16 -> 8)
# ==============================================================================
def _coarsen_pond_batch(
    spatial: torch.Tensor,
    target: torch.Tensor,
    water: torch.Tensor,
    outfall: torch.Tensor,
    intake: torch.Tensor,
    target_res: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if spatial.shape[-1] == target_res:
        return spatial, target, water, outfall, intake

    # Coarsen masks via area pooling (keeps fractional presence for point outfalls/intakes)
    factor = spatial.shape[-1] // target_res
    w_c = (F.avg_pool2d(water, factor, factor) > 0.25).float()
    out_c = (F.avg_pool2d(outfall, factor, factor) > 0.05).float() * w_c
    in_c = (F.avg_pool2d(intake, factor, factor) > 0.05).float() * w_c
    # Ensure outfall/intake never vanish on very coarse 8x8 grids
    for b in range(spatial.shape[0]):
        if out_c[b].sum() < 0.5:
            om_f = F.avg_pool2d(outfall[b : b + 1], factor, factor)
            idx = int(om_f.argmax().item())
            out_c[b, 0, idx // target_res, idx % target_res] = 1.0
        if in_c[b].sum() < 0.5:
            im_f = F.avg_pool2d(intake[b : b + 1], factor, factor)
            idx = int(im_f.argmax().item())
            in_c[b, 0, idx // target_res, idx % target_res] = 1.0

    vx_c, _ = water_aware_downsample_2d(spatial[:, 3:4], water, target_res)
    vy_c, _ = water_aware_downsample_2d(spatial[:, 4:5], water, target_res)
    t_init_c, _ = water_aware_downsample_2d(spatial[:, 5:6], water, target_res)
    tgt_c, _ = water_aware_downsample_2d(target, water, target_res)
    sp_c = torch.cat([w_c, out_c, in_c, vx_c, vy_c, t_init_c], dim=1)
    return sp_c, tgt_c, w_c, out_c, in_c


def run_exp1_2d_synthetic_cross_resolution(
    n_samples: int = 140,
    epochs: int = 65,
    seed: int = 42,
) -> Dict[str, object]:
    print("\n=== EXP 1: 2D Cooling-Pond Cross-Resolution Shootout (64 -> 32 -> 16 -> 8) ===")
    _set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = generate_synthetic_cooling_pond_dataset(
        n_samples=n_samples, grid_size=64, dx_m=45.0, seed=seed, warmup_hours=36.0, step_hours=6.0
    )
    spatial_raw = ds["spatial_inputs"]  # (N, 6, 64, 64) -> [w, out, in, vx, vy, T_curr]
    forcing_raw = ds["forcing_scalars"]  # (N, 5) -> [T_eq, K_s, depth, diff, cond_dt]
    target = ds["target_steady"]
    water = ds["water_mask"]
    outfall = ds["outfall_mask"]
    intake = ds["intake_mask"]

    n_tr = int(0.70 * n_samples)
    n_val = int(0.15 * n_samples)
    tr_sl = slice(0, n_tr)
    va_sl = slice(n_tr, n_tr + n_val)
    te_sl = slice(n_tr + n_val, n_samples)

    # Train-only normalization for forcing scalars and velocity channels
    f_mean = forcing_raw[tr_sl].mean(dim=0, keepdim=True)
    f_std = forcing_raw[tr_sl].std(dim=0, keepdim=True).clamp_min(1e-4)
    forcing_norm = (forcing_raw - f_mean) / f_std

    def _prep_spatial(sp: torch.Tensor, f_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Channels for steady plume surrogate (NO T_curr shortcut!):
        # [water_mask, outfall_mask, intake_mask, vx_scaled, vy_scaled] (5 channels)
        # Anchor = T_eq broadcast over grid -> model predicts physical plume excess dT(x, y)!
        B, _, H, W = sp.shape
        x_in = torch.cat([sp[:, 0:3], sp[:, 3:5] / 0.20], dim=1)
        anchor = f_raw[:, 0].view(B, 1, 1, 1).expand(B, 1, H, W)
        return x_in, anchor

    # Baseline 0: Equilibrium temperature everywhere (T = T_eq)
    thermo = RankineCondenserModel(design_temp=20.0, base_efficiency=0.35)
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    eq_res: Dict[str, Dict[str, float]] = {}
    for res in (64, 32, 16, 8):
        sp_c, tgt_c, w_c, _, in_c = _coarsen_pond_batch(
            spatial_raw[te_sl], target[te_sl], water[te_sl], outfall[te_sl], intake[te_sl], res
        )
        _, anc_c = _prep_spatial(sp_c, forcing_raw[te_sl])
        eq_res[f"{res}x{res}"] = evaluate_2d_plume_metrics(anc_c, tgt_c, w_c, in_c, thermo)
    results["EquilibriumBaseline(T=T_eq)"] = eq_res

    model_specs = [
        ("FNO2d_Repaired", lambda: FNO2dSurrogate(in_channels=5, forcing_dim=5, modes=12, width=28, n_layers=3), False, False),
        ("UNet2d_Spatial", lambda: UNet2dSurrogate(in_channels=5, forcing_dim=5, base_ch=20), False, False),
        ("SpectralDeepONet2d", lambda: SpectralDeepONet2d(in_channels=5, forcing_dim=5, basis_dim=48), False, False),
        ("ThermalPondOp_SingleRes", lambda: ThermalPondOperator(in_channels=5, forcing_dim=5, modes=12, width=28, n_layers=4), False, False),
        ("ThermalPondOp_MultiRes_PINO", lambda: ThermalPondOperator(in_channels=5, forcing_dim=5, modes=12, width=28, n_layers=4), True, True),
    ]

    trained_models: Dict[str, nn.Module] = {}
    batch_size = 16

    for name, ctor, use_multires, use_pino in model_specs:
        _set_seed(seed)
        model = ctor()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_val = float("inf")
        best_state = None

        tr_idx = torch.arange(0, n_tr)
        for ep in range(epochs):
            model.train()
            perm = tr_idx[torch.randperm(n_tr)]
            for s in range(0, n_tr, batch_size):
                bi = perm[s : s + batch_size]
                sp_b, tgt_b, w_b, out_b, in_b = spatial_raw[bi], target[bi], water[bi], outfall[bi], intake[bi]
                fn_b, fr_b = forcing_norm[bi], forcing_raw[bi]
                x_in, anc = _prep_spatial(sp_b, fr_b)

                opt.zero_grad()
                pred = model(x_in, forcing=fn_b, anchor=anc)
                loss = masked_water_mse(pred, tgt_b, w_b)

                if use_pino:
                    # Intake & outfall auxiliary loss (prioritizes power-plant relevant regions!)
                    in_m = (in_b > 0.5).float()
                    out_m = (out_b > 0.5).float()
                    t_in_p = (pred * in_m).sum(dim=(-2, -1)) / in_m.sum(dim=(-2, -1)).clamp_min(1.0)
                    t_in_y = (tgt_b * in_m).sum(dim=(-2, -1)) / in_m.sum(dim=(-2, -1)).clamp_min(1.0)
                    t_out_p = (pred * out_m).sum(dim=(-2, -1)) / out_m.sum(dim=(-2, -1)).clamp_min(1.0)
                    t_out_y = (tgt_b * out_m).sum(dim=(-2, -1)) / out_m.sum(dim=(-2, -1)).clamp_min(1.0)
                    loss_aux = F.mse_loss(t_in_p, t_in_y) + 0.5 * F.mse_loss(t_out_p, t_out_y)

                    # PDE advection-diffusion-cooling residual penalty
                    loss_pde = pde_steady_residual_loss(
                        pred_temp=pred,
                        water_mask=w_b,
                        outfall_mask=out_b,
                        vx=sp_b[:, 3],
                        vy=sp_b[:, 4],
                        t_eq=fr_b[:, 0],
                        k_s=fr_b[:, 1],
                        depth=fr_b[:, 2],
                        diffusivity=fr_b[:, 3],
                        dx_m=45.0,
                    )
                    loss = loss + 0.35 * loss_aux + 0.03 * loss_pde

                if use_multires and (ep % 2 == 0):
                    # Multi-resolution consistency training at 32x32 (and 16x16 periodically)
                    c_res = 32 if (ep % 4 == 0) else 16
                    sp_c, tgt_c, w_c, _, _ = _coarsen_pond_batch(sp_b, tgt_b, w_b, out_b, in_b, c_res)
                    x_c, anc_c = _prep_spatial(sp_c, fr_b)
                    pred_c = model(x_c, forcing=fn_b, anchor=anc_c)
                    loss = loss + 0.5 * masked_water_mse(pred_c, tgt_c, w_c)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                x_v, anc_v = _prep_spatial(spatial_raw[va_sl], forcing_raw[va_sl])
                val_mse = float(masked_water_mse(model(x_v, forcing=forcing_norm[va_sl], anchor=anc_v), target[va_sl], water[va_sl]).item())
                if val_mse < best_val:
                    best_val = val_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        trained_models[name] = model

        # Evaluate zero-shot across 64x64, 32x32, 16x16, 8x8 on held-out unseen ponds
        per_res: Dict[str, Dict[str, float]] = {}
        with torch.no_grad():
            for res in (64, 32, 16, 8):
                sp_c, tgt_c, w_c, _, in_c = _coarsen_pond_batch(
                    spatial_raw[te_sl], target[te_sl], water[te_sl], outfall[te_sl], intake[te_sl], res
                )
                x_c, anc_c = _prep_spatial(sp_c, forcing_raw[te_sl])
                pred_c = model(x_c, forcing=forcing_norm[te_sl], anchor=anc_c)
                per_res[f"{res}x{res}"] = evaluate_2d_plume_metrics(pred_c, tgt_c, w_c, in_c, thermo)
        results[name] = per_res
        print(
            f"  {name:28s} | RMSE 64={per_res['64x64']['water_rmse_c']:.2f}C "
            f"32={per_res['32x32']['water_rmse_c']:.2f}C "
            f"16={per_res['16x16']['water_rmse_c']:.2f}C "
            f"8={per_res['8x8']['water_rmse_c']:.2f}C | "
            f"IntakeMAE(64)={per_res['64x64']['intake_mae_c']:.2f}C"
        )

    # Diagnostic Figure 1: Visual plume comparison (64x64 and 16x16) + cross-resolution RMSE curves
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])

    sample_idx = 0
    sp_te = spatial_raw[te_sl][sample_idx : sample_idx + 1]
    tgt_te = target[te_sl][sample_idx : sample_idx + 1]
    w_te = water[te_sl][sample_idx : sample_idx + 1]
    out_te = outfall[te_sl][sample_idx : sample_idx + 1]
    in_te = intake[te_sl][sample_idx : sample_idx + 1]
    fn_te = forcing_norm[te_sl][sample_idx : sample_idx + 1]
    fr_te = forcing_raw[te_sl][sample_idx : sample_idx + 1]
    x_64, anc_64 = _prep_spatial(sp_te, fr_te)

    with torch.no_grad():
        p_fno64 = trained_models["FNO2d_Repaired"](x_64, forcing=fn_te, anchor=anc_64)
        p_geo64 = trained_models["ThermalPondOp_MultiRes_PINO"](x_64, forcing=fn_te, anchor=anc_64)
        sp_16, tgt_16, w_16, _, _ = _coarsen_pond_batch(sp_te, tgt_te, w_te, out_te, in_te, 16)
        x_16, anc_16 = _prep_spatial(sp_16, fr_te)
        p_geo16 = trained_models["ThermalPondOp_MultiRes_PINO"](x_16, forcing=fn_te, anchor=anc_16)

    w_np = w_te[0, 0].numpy() > 0.5
    gt_np = np.where(w_np, tgt_te[0, 0].numpy(), np.nan)
    fno_np = np.where(w_np, p_fno64[0, 0].numpy(), np.nan)
    geo_np = np.where(w_np, p_geo64[0, 0].numpy(), np.nan)
    geo16_np = np.where(w_16[0, 0].numpy() > 0.5, p_geo16[0, 0].numpy(), np.nan)

    vmin = float(np.nanpercentile(gt_np, 2))
    vmax = float(np.nanpercentile(gt_np, 98))
    panels = [
        (gt_np, "Ground Truth PDE (64×64, 45m)"),
        (fno_np, "Repaired FNO2d (64×64)"),
        (geo_np, "ThermalPondOperator PINO (64×64)"),
        (geo16_np, "Zero-Shot Coarse 16×16 (180m)"),
    ]
    for col, (arr, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="°C")

    # Bottom-left: Cross-resolution Water RMSE
    ax_rmse = fig.add_subplot(gs[1, :2])
    res_labels = ["64x64", "32x32", "16x16", "8x8"]
    x_pos = np.arange(len(res_labels))
    for name in ("FNO2d_Repaired", "UNet2d_Spatial", "SpectralDeepONet2d", "ThermalPondOp_SingleRes", "ThermalPondOp_MultiRes_PINO"):
        vals = [results[name][r]["water_rmse_c"] for r in res_labels]
        ax_rmse.plot(x_pos, vals, marker="o", linewidth=2, label=name)
    ax_rmse.set_xticks(x_pos)
    ax_rmse.set_xticklabels(["64×64 (45m)", "32×32 (90m)", "16×16 (180m)", "8×8 (360m)"])
    ax_rmse.set_ylabel("Water RMSE (°C)")
    ax_rmse.set_title("Zero-Shot Fine-to-Coarse Transfer (Unseen Baffled Ponds)")
    ax_rmse.grid(alpha=0.3)
    ax_rmse.legend(fontsize=8)

    # Bottom-right: Intake Temperature MAE & Efficiency Error
    ax_in = fig.add_subplot(gs[1, 2:])
    for name in ("FNO2d_Repaired", "UNet2d_Spatial", "SpectralDeepONet2d", "ThermalPondOp_SingleRes", "ThermalPondOp_MultiRes_PINO"):
        vals = [results[name][r]["intake_mae_c"] for r in res_labels]
        ax_in.plot(x_pos, vals, marker="s", linewidth=2, label=name)
    ax_in.set_xticks(x_pos)
    ax_in.set_xticklabels(["64×64 (45m)", "32×32 (90m)", "16×16 (180m)", "8×8 (360m)"])
    ax_in.set_ylabel("Plant Intake MAE (°C)")
    ax_in.set_title("Intake Temperature Error Across Coarse Grids")
    ax_in.grid(alpha=0.3)
    ax_in.legend(fontsize=8)

    fig.suptitle("Exp 1: 2D Cooling-Pond Surrogate Shootout & Cross-Scale Resolution Transfer", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_path = OUT_DIR / "exp1_2d_cross_resolution.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"metrics": results, "figure": str(fig_path)}


# ==============================================================================
# EXPERIMENT 2: Real Landsat 8/9 Cooling Lakes (Braidwood, LaSalle, Dresden)
#   2A: Negative proof — Unforced T(t) -> T(t + 8..16 days) fails
#   2B: Positive proof — Weather-Forced & Sim-to-Real PDE-Prior Residual Operator
#   2C: Real-data Cross-Resolution (30m -> 60m -> 120m -> 240m) & Cross-Plant Transfer
# ==============================================================================
def _load_real_lake_bundle(
    lake_name: str,
    max_scenes: int = 45,
    prefer_offline_cache: bool = False,
) -> Dict[str, object]:
    site = ILLINOIS_COOLING_LAKES[lake_name]
    cfg = MPCConfig(
        lat=site.lat,
        lon=site.lon,
        start_date="2018-01-01",
        end_date="2025-12-31",
        cloud_cover_max=20.0,
        resolution_m=30,
        patch_size=64,
        max_scenes=max_scenes,
        min_water_fraction=0.10,
        cache_dir="artifacts/satellite_cache_v2",
    )
    base_ds = SatelliteThermalDataset(cfg, use_cache=True, offline_only=prefer_offline_cache)
    if prefer_offline_cache and len(base_ds) == 0:
        base_ds = SatelliteThermalDataset(cfg, use_cache=True, offline_only=False)
    wf_ds = WeatherForcedSatelliteDataset(base_ds)
    n = len(wf_ds)
    split = max(4, int(0.75 * n))
    train_idx = np.arange(0, split)
    test_idx = np.arange(split, n)

    # Strictly train-only plume template (zero test leakage!)
    template = wf_ds.compute_train_plume_template(train_idx)

    # Run 2D PDE physics prior directly on real lake shoreline forced by ERA5 72h T_eq & K_s
    t_eq_72 = wf_ds.met_features_df["T_eq_72h_C"].to_numpy(dtype=np.float32)
    k_s_72 = wf_ds.met_features_df["K_s_72h"].to_numpy(dtype=np.float32)
    phys_fields, out_mask, in_mask = solve_real_lake_physics_prior(
        consensus_water_mask=wf_ds.consensus_mask,
        train_plume_template=template,
        t_eq_series=t_eq_72,
        k_s_series=k_s_72,
        depth_m=site.pond_depth_m,
        dx_m=30.0,
        condenser_dt_c=9.0,
        duration_hours=60.0,
    )
    wf_ds.physics_prior_fields = phys_fields

    return {
        "name": lake_name,
        "site": site,
        "base_ds": base_ds,
        "wf_ds": wf_ds,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "template": template,
        "outfall_mask": out_mask,
        "intake_mask": in_mask,
        "summary": base_ds.summary(),
    }


def _pack_lake_tensors(
    bundle: Dict[str, object],
    include_template: bool = True,
) -> Dict[str, torch.Tensor]:
    wf_ds: WeatherForcedSatelliteDataset = bundle["wf_ds"]  # type: ignore[assignment]
    template: np.ndarray = bundle["template"]  # type: ignore[assignment]
    in_mask: np.ndarray = bundle["intake_mask"]  # type: ignore[assignment]
    N = len(wf_ds)
    H, W = wf_ds.consensus_mask.shape

    temps = torch.stack([wf_ds[i]["temp_c"] for i in range(N)])  # (N, 1, H, W)
    w_masks = torch.stack([wf_ds[i]["water_mask"].float() for i in range(N)])  # (N, 1, H, W)
    cons = torch.from_numpy(wf_ds.consensus_mask.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)
    shore = torch.from_numpy(wf_ds.shore_dist.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)
    phys = torch.from_numpy(wf_ds.physics_prior_fields.astype(np.float32)).unsqueeze(1)  # (N, 1, H, W)
    # Relative spatial plume shape from PDE prior (mean-centered per scene so spatial shape is scale-invariant!)
    w_bool = cons > 0.5
    phys_mean = (phys * cons).sum(dim=(-2, -1), keepdim=True) / cons.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    phys_anom = ((phys - phys_mean) * cons) / 5.0
    in_m = torch.from_numpy(in_mask.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)

    chans = [cons, shore, phys_anom]
    if include_template:
        tmpl = torch.from_numpy(template / 5.0).view(1, 1, H, W).expand(N, 1, H, W)
        chans.append(tmpl)

    spatial = torch.cat(chans, dim=1)
    met = torch.from_numpy(wf_ds.met_features.astype(np.float32))
    return {
        "spatial": spatial,
        "met": met,
        "phys_prior": phys,
        "target": temps,
        "water_mask": w_masks,
        "intake_mask": in_m,
    }


def _train_real_2d_model(
    model: nn.Module,
    sp_tr: torch.Tensor,
    met_tr: torch.Tensor,
    anc_tr: torch.Tensor,
    tgt_tr: torch.Tensor,
    w_tr: torch.Tensor,
    epochs: int = 110,
    lr: float = 2e-3,
    multires: bool = False,
) -> nn.Module:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = sp_tr.shape[0]
    bs = min(12, max(4, N // 4))

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            bi = perm[s : s + bs]
            opt.zero_grad()
            pred = model(sp_tr[bi], forcing=met_tr[bi], anchor=anc_tr[bi])
            loss = masked_water_huber(pred, tgt_tr[bi], w_tr[bi], delta=2.0)
            if multires and (ep % 2 == 0):
                c_res = 32 if (ep % 4 == 0) else 16
                factor = sp_tr.shape[-1] // c_res
                sp_c = F.avg_pool2d(sp_tr[bi], factor, factor)
                anc_c, w_c = water_aware_downsample_2d(anc_tr[bi], w_tr[bi], c_res)
                tgt_c, _ = water_aware_downsample_2d(tgt_tr[bi], w_tr[bi], c_res)
                pred_c = model(sp_c, forcing=met_tr[bi], anchor=anc_c)
                loss = loss + 0.5 * masked_water_huber(pred_c, tgt_c, w_c, delta=2.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def run_exp2_real_landsat_cooling_lakes(
    max_scenes_per_lake: int = 45,
    seed: int = 42,
) -> Dict[str, object]:
    print("\n=== EXP 2: Real Landsat 8/9 Cooling Lakes (Braidwood, LaSalle, Dresden 2018-2025) ===")
    _set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thermo = RankineCondenserModel(design_temp=20.0, base_efficiency=0.34)

    bundles = {}
    for lake_name in ("Braidwood", "LaSalle", "Dresden"):
        print(f"  Loading/caching real Landsat 8/9 + ERA5 for {lake_name}...")
        b = _load_real_lake_bundle(lake_name, max_scenes=max_scenes_per_lake)
        bundles[lake_name] = b
        s = b["summary"]
        print(
            f"    {lake_name}: {s['accepted_items']}/{s['total_items']} clear scenes, "
            f"water_frac={s['mean_water_fraction']:.2f}, water_med={s['water_temp_min_c']:.1f}..{s['water_temp_max_c']:.1f} C"
        )

    # ------------------------------------------------------------------
    # PART 2A: Negative Proof — Unforced Landsat-to-Landsat T(t)->T(t+dt)
    # ------------------------------------------------------------------
    bw = bundles["Braidwood"]
    seq_ds = SatelliteThermalSequenceDataset(bw["base_ds"], max_delta_days=16)  # type: ignore[arg-type]
    exp2a: Dict[str, object] = {"num_pairs_le_16d": len(seq_ds)}
    if len(seq_ds) >= 6:
        pairs = [seq_ds.get_pair_with_masks(i) for i in range(len(seq_ds))]
        x_p = torch.stack([p["x"] for p in pairs])  # type: ignore[misc]
        y_p = torch.stack([p["y"] for p in pairs])  # type: ignore[misc]
        w_p = torch.stack([p["water_mask"].float() for p in pairs])  # type: ignore[union-attr]
        sp = max(3, int(0.75 * len(seq_ds)))

        # Persistence baseline: predict T(t+dt) = T(t)
        pers_m = evaluate_2d_plume_metrics(x_p[sp:], y_p[sp:], w_p[sp:], thermo=thermo)

        # Unforced FNO2d trained strictly on T(t) -> T(t+dt)
        _set_seed(seed)
        mu_x = float(x_p[:sp].mean().item())
        sd_x = float(x_p[:sp].std().clamp_min(1.0).item())
        fno_unf = FNO2dSurrogate(in_channels=1, forcing_dim=0, modes=8, width=20, n_layers=2)
        opt = torch.optim.AdamW(fno_unf.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(80):
            fno_unf.train()
            opt.zero_grad()
            pred = fno_unf((x_p[:sp] - mu_x) / sd_x, anchor=x_p[:sp])
            loss = masked_water_mse(pred, y_p[:sp], w_p[:sp])
            loss.backward()
            opt.step()
        fno_unf.eval()
        with torch.no_grad():
            pred_unf = fno_unf((x_p[sp:] - mu_x) / sd_x, anchor=x_p[sp:])
            unf_m = evaluate_2d_plume_metrics(pred_unf, y_p[sp:], w_p[sp:], thermo=thermo)

        exp2a["Persistence_T(t)"] = pers_m
        exp2a["Unforced_FNO2d_T(t)->T(t+dt)"] = unf_m
        print(
            f"  [2A Unforced Autoregression ({len(seq_ds)} pairs <=16d)] "
            f"Persistence RMSE={pers_m['water_rmse_c']:.2f}C | Unforced FNO2d RMSE={unf_m['water_rmse_c']:.2f}C"
        )

    # ------------------------------------------------------------------
    # PART 2B: Positive Proof — Weather-Forced & Sim-to-Real on Braidwood (Chronological Holdout)
    # ------------------------------------------------------------------
    bw_t = _pack_lake_tensors(bw, include_template=True)
    tr_i = bw["train_idx"]  # type: ignore[assignment]
    te_i = bw["test_idx"]  # type: ignore[assignment]

    met_mu = bw_t["met"][tr_i].mean(dim=0, keepdim=True)
    met_sd = bw_t["met"][tr_i].std(dim=0, keepdim=True).clamp_min(1e-4)
    met_n = (bw_t["met"] - met_mu) / met_sd

    exp2b: Dict[str, Dict[str, float]] = {}

    # 1. Climatology baseline (train mean water temp)
    tr_w_mean = float(
        ((bw_t["target"][tr_i] * bw_t["water_mask"][tr_i]).sum() / bw_t["water_mask"][tr_i].sum()).item()
    )
    clim_pred = torch.full_like(bw_t["target"][te_i], tr_w_mean)
    exp2b["ClimatologyBaseline"] = evaluate_2d_plume_metrics(
        clim_pred, bw_t["target"][te_i], bw_t["water_mask"][te_i], bw_t["intake_mask"][te_i], thermo
    )

    # 2. Pure 2D PDE Physics Prior (ZERO ML fitting, real Landsat mask + ERA5)
    exp2b["PDE_PhysicsPrior_ZeroML"] = evaluate_2d_plume_metrics(
        bw_t["phys_prior"][te_i], bw_t["target"][te_i], bw_t["water_mask"][te_i], bw_t["intake_mask"][te_i], thermo
    )

    # 3. Ridge Regression on ERA5 Met + Train Plume Template (strong statistical baseline!)
    y_tr_med = np.array(
        [
            float(bw_t["target"][int(i), 0][bw_t["water_mask"][int(i), 0] > 0.5].median().item())
            for i in tr_i
        ],
        dtype=np.float32,
    )
    X_tr_m = np.hstack([met_n[tr_i].numpy(), np.ones((len(tr_i), 1), dtype=np.float32)])
    X_te_m = np.hstack([met_n[te_i].numpy(), np.ones((len(te_i), 1), dtype=np.float32)])
    reg = 5.0 * np.eye(X_tr_m.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    w_ridge = np.linalg.solve(X_tr_m.T @ X_tr_m + reg, X_tr_m.T @ y_tr_med)
    pred_med_te = torch.from_numpy((X_te_m @ w_ridge).astype(np.float32)).view(-1, 1, 1, 1)
    tmpl_t = torch.from_numpy(bw["template"].astype(np.float32)).view(1, 1, 64, 64)  # type: ignore[union-attr]
    pred_linear = pred_med_te + tmpl_t
    exp2b["WeatherRidge+TrainTemplate"] = evaluate_2d_plume_metrics(
        pred_linear, bw_t["target"][te_i], bw_t["water_mask"][te_i], bw_t["intake_mask"][te_i], thermo
    )

    # 4-6. Deep 2D Operator Models (Sim-to-Real residual on top of PDE Physics Prior!)
    real_models = {
        "FNO2d_SimToReal": (FNO2dSurrogate(in_channels=4, forcing_dim=met_n.shape[1], modes=10, width=24, n_layers=3), False),
        "UNet2d_SimToReal": (UNet2dSurrogate(in_channels=4, forcing_dim=met_n.shape[1], base_ch=16), False),
        "ThermalPondOp_SimToReal": (ThermalPondOperator(in_channels=4, forcing_dim=met_n.shape[1], modes=10, width=24, n_layers=3), True),
    }
    bw_preds: Dict[str, torch.Tensor] = {}
    for m_name, (m_obj, use_mr) in real_models.items():
        _set_seed(seed)
        _train_real_2d_model(
            m_obj,
            bw_t["spatial"][tr_i],
            met_n[tr_i],
            bw_t["phys_prior"][tr_i],
            bw_t["target"][tr_i],
            bw_t["water_mask"][tr_i],
            epochs=110,
            lr=2e-3,
            multires=use_mr,
        )
        with torch.no_grad():
            p_te = m_obj(bw_t["spatial"][te_i], forcing=met_n[te_i], anchor=bw_t["phys_prior"][te_i])
        bw_preds[m_name] = p_te
        exp2b[m_name] = evaluate_2d_plume_metrics(
            p_te, bw_t["target"][te_i], bw_t["water_mask"][te_i], bw_t["intake_mask"][te_i], thermo
        )

    for k, v in exp2b.items():
        print(
            f"  [2B Braidwood Holdout] {k:28s} | WaterRMSE={v['water_rmse_c']:.2f}C "
            f"MAE={v['water_mae_c']:.2f}C IntakeMAE={v['intake_mae_c']:.2f}C "
            f"HotspotMAE={v['hotspot_mae_c']:.2f}C EffErr={v['efficiency_mae_pct_pts']:.3f}pp"
        )

    # ------------------------------------------------------------------
    # PART 2C-i: Real-Landsat Cross-Resolution Transfer (30m -> 60m -> 120m -> 240m)
    # ------------------------------------------------------------------
    exp2c_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m_name, (m_obj, _) in real_models.items():
        per_r = {}
        with torch.no_grad():
            for res in (64, 32, 16, 8):
                factor = 64 // res
                sp_c = F.avg_pool2d(bw_t["spatial"][te_i], factor, factor) if factor > 1 else bw_t["spatial"][te_i]
                anc_c, w_c = water_aware_downsample_2d(bw_t["phys_prior"][te_i], bw_t["water_mask"][te_i], res)
                tgt_c, _ = water_aware_downsample_2d(bw_t["target"][te_i], bw_t["water_mask"][te_i], res)
                in_c = (F.avg_pool2d(bw_t["intake_mask"][te_i], factor, factor) > 0.05).float() if factor > 1 else bw_t["intake_mask"][te_i]
                p_c = m_obj(sp_c, forcing=met_n[te_i], anchor=anc_c)
                per_r[f"{res}x{res}"] = evaluate_2d_plume_metrics(p_c, tgt_c, w_c, in_c, thermo)
        exp2c_res[m_name] = per_r
        print(
            f"  [2C Real Coarse Transfer] {m_name:24s} | "
            f"30m={per_r['64x64']['water_rmse_c']:.2f}C "
            f"60m={per_r['32x32']['water_rmse_c']:.2f}C "
            f"120m={per_r['16x16']['water_rmse_c']:.2f}C "
            f"240m={per_r['8x8']['water_rmse_c']:.2f}C"
        )

    # ------------------------------------------------------------------
    # PART 2C-ii: Zero-Shot Cross-Plant Transfer (Train Braidwood + LaSalle -> Unseen Dresden!)
    # ------------------------------------------------------------------
    # Uses ONLY lake-agnostic channels [consensus_mask, shore_dist, phys_prior_anom] + ERA5!
    bw_ag = _pack_lake_tensors(bundles["Braidwood"], include_template=False)
    ls_ag = _pack_lake_tensors(bundles["LaSalle"], include_template=False)
    dr_ag = _pack_lake_tensors(bundles["Dresden"], include_template=False)

    sp_cp_tr = torch.cat([bw_ag["spatial"], ls_ag["spatial"]], dim=0)
    met_cp_tr_raw = torch.cat([bw_ag["met"], ls_ag["met"]], dim=0)
    anc_cp_tr = torch.cat([bw_ag["phys_prior"], ls_ag["phys_prior"]], dim=0)
    tgt_cp_tr = torch.cat([bw_ag["target"], ls_ag["target"]], dim=0)
    w_cp_tr = torch.cat([bw_ag["water_mask"], ls_ag["water_mask"]], dim=0)

    cp_mu = met_cp_tr_raw.mean(dim=0, keepdim=True)
    cp_sd = met_cp_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-4)
    met_cp_tr = (met_cp_tr_raw - cp_mu) / cp_sd
    met_dr_te = (dr_ag["met"] - cp_mu) / cp_sd

    exp2c_cross_plant: Dict[str, Dict[str, float]] = {}
    exp2c_cross_plant["Dresden_PDE_PhysicsPrior_ZeroShot"] = evaluate_2d_plume_metrics(
        dr_ag["phys_prior"], dr_ag["target"], dr_ag["water_mask"], dr_ag["intake_mask"], thermo
    )

    for cname, ctor, mr in (
        ("Dresden_FNO2d_ZeroShot", lambda: FNO2dSurrogate(in_channels=3, forcing_dim=met_cp_tr.shape[1], modes=10, width=24, n_layers=3), False),
        ("Dresden_ThermalPondOp_ZeroShot", lambda: ThermalPondOperator(in_channels=3, forcing_dim=met_cp_tr.shape[1], modes=10, width=24, n_layers=3), True),
    ):
        _set_seed(seed)
        m_cp = _train_real_2d_model(
            ctor(), sp_cp_tr, met_cp_tr, anc_cp_tr, tgt_cp_tr, w_cp_tr, epochs=90, lr=2e-3, multires=mr
        )
        with torch.no_grad():
            p_dr = m_cp(dr_ag["spatial"], forcing=met_dr_te, anchor=dr_ag["phys_prior"])
        exp2c_cross_plant[cname] = evaluate_2d_plume_metrics(
            p_dr, dr_ag["target"], dr_ag["water_mask"], dr_ag["intake_mask"], thermo
        )
        print(
            f"  [2C Cross-Plant -> Dresden] {cname:30s} | "
            f"WaterRMSE={exp2c_cross_plant[cname]['water_rmse_c']:.2f}C "
            f"IntakeMAE={exp2c_cross_plant[cname]['intake_mae_c']:.2f}C"
        )

    # Diagnostic Figure 2: Real Landsat Braidwood Plume vs PDE Prior vs ThermalPondOperator + Bar Chart
    # Pick warmest held-out summer Braidwood test scene for vivid thermal plume visualization
    te_meds = [
        float(bw_t["target"][int(i), 0][bw_t["water_mask"][int(i), 0] > 0.5].median().item())
        for i in te_i
    ]
    best_te_local = int(np.argmax(te_meds))
    global_idx = int(te_i[best_te_local])
    dt_str = str(bw["wf_ds"].timestamps[global_idx].date())  # type: ignore[attr-defined]

    w_vis = bw_t["water_mask"][global_idx, 0].numpy() > 0.5
    obs_vis = np.where(w_vis, bw_t["target"][global_idx, 0].numpy(), np.nan)
    pde_vis = np.where(w_vis, bw_t["phys_prior"][global_idx, 0].numpy(), np.nan)
    geo_vis = np.where(w_vis, bw_preds["ThermalPondOp_SimToReal"][best_te_local, 0].numpy(), np.nan)
    err_vis = np.where(w_vis, geo_vis - obs_vis, np.nan)

    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])
    vmin = float(np.nanpercentile(obs_vis, 2))
    vmax = float(np.nanpercentile(obs_vis, 98))

    for col, (arr, title, cmap, lo, hi) in enumerate(
        [
            (obs_vis, f"Landsat 8/9 Observed ({dt_str})", "inferno", vmin, vmax),
            (pde_vis, "2D PDE Physics Prior (ERA5)", "inferno", vmin, vmax),
            (geo_vis, "ThermalPondOperator Sim-to-Real", "inferno", vmin, vmax),
            (err_vis, "Residual Error (Pred - Obs)", "coolwarm", -4.0, 4.0),
        ]
    ):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="°C")

    # Bottom-left: Braidwood held-out RMSE comparison (including Unforced failure vs Weather-Forced!)
    ax_bar = fig.add_subplot(gs[1, :2])
    labels_b = []
    rmses_b = []
    colors_b = []
    if "Unforced_FNO2d_T(t)->T(t+dt)" in exp2a:
        labels_b.append("Unforced FNO2d\n(T(t)→T(t+Δt))")
        rmses_b.append(exp2a["Unforced_FNO2d_T(t)->T(t+dt)"]["water_rmse_c"])  # type: ignore[index]
        colors_b.append("tab:red")
    for k, lbl, col in [
        ("ClimatologyBaseline", "Climatology\nMean", "gray"),
        ("PDE_PhysicsPrior_ZeroML", "2D PDE Prior\n(Zero ML)", "tab:purple"),
        ("WeatherRidge+TrainTemplate", "ERA5 Ridge +\nTemplate", "tab:orange"),
        ("FNO2d_SimToReal", "FNO2d\nSim-to-Real", "tab:blue"),
        ("UNet2d_SimToReal", "UNet2d\nSim-to-Real", "tab:cyan"),
        ("ThermalPondOp_SimToReal", "ThermalPondOp\nSim-to-Real", "tab:green"),
    ]:
        labels_b.append(lbl)
        rmses_b.append(exp2b[k]["water_rmse_c"])
        colors_b.append(col)
    bars = ax_bar.bar(np.arange(len(labels_b)), rmses_b, color=colors_b, alpha=0.85)
    ax_bar.set_xticks(np.arange(len(labels_b)))
    ax_bar.set_xticklabels(labels_b, fontsize=8)
    ax_bar.set_ylabel("Water-Pixel RMSE (°C)")
    ax_bar.set_title("Braidwood Held-Out Landsat 8/9 Test RMSE (2024–2025)")
    ax_bar.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, rmses_b):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    # Bottom-right: Real-Landsat Coarse Resolution Transfer
    ax_cr = fig.add_subplot(gs[1, 2:])
    r_keys = ["64x64", "32x32", "16x16", "8x8"]
    xp = np.arange(len(r_keys))
    for m_name in ("FNO2d_SimToReal", "UNet2d_SimToReal", "ThermalPondOp_SimToReal"):
        ax_cr.plot(xp, [exp2c_res[m_name][r]["water_rmse_c"] for r in r_keys], marker="o", linewidth=2, label=m_name)
    ax_cr.set_xticks(xp)
    ax_cr.set_xticklabels(["64×64 (30m)", "32×32 (60m)", "16×16 (120m)", "8×8 (240m)"])
    ax_cr.set_ylabel("Water RMSE (°C)")
    ax_cr.set_title("Real Landsat Zero-Shot Fine-to-Coarse Transfer")
    ax_cr.grid(alpha=0.3)
    ax_cr.legend(fontsize=8)

    fig.suptitle("Exp 2: Real Landsat 8/9 Cooling-Lake Plumes (Braidwood / LaSalle / Dresden)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig_path = OUT_DIR / "exp2_real_landsat_plumes.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "lake_summaries": {k: v["summary"] for k, v in bundles.items()},
        "exp2a_unforced_autoregression": exp2a,
        "exp2b_braidwood_holdout": exp2b,
        "exp2c_real_coarse_transfer": exp2c_res,
        "exp2c_cross_plant_zero_shot_dresden": exp2c_cross_plant,
        "figure": str(fig_path),
    }


# ==============================================================================
# EXPERIMENT 3: Real Upper Illinois River — 1D Cross-Scale (1h -> 6h -> 24h)
#               & Multi-Reach RiverThermalGNO Cascade + Heat-Wave Stress Test
# ==============================================================================
def _build_causal_windows(feats: torch.Tensor, t_mix: torch.Tensor, target: torch.Tensor, window: int):
    N = feats.shape[0]
    xs = torch.stack([feats[i : i + window].T for i in range(N - window + 1)])  # (M, C, L)
    anc = t_mix[window - 1 :]
    ys = target[window - 1 :]
    return xs, anc, ys


def run_exp3_real_illinois_river_1d_and_gno(seed: int = 42) -> Dict[str, object]:
    print("\n=== EXP 3A: Real Illinois River Hourly (1h) -> Zero-Shot 6h & 24h MOSART-WM Transfer ===")
    _set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch 17 months of REAL hourly (iv) USGS + ERA5 data covering TWO full summer heat seasons
    # (2023 summer + winter for training/val, full unseen 2024 summer for chronological holdout!)
    df_1h, rep_1h = build_illinois_cascade_dataset(
        start_date="2023-05-01",
        end_date="2024-09-30",
        service="iv",
        include_downstream_cascade=False,
        include_meteorology=True,
        max_interp_gap=6,
        min_column_coverage=0.65,
    )
    print(f"  Hourly USGS+ERA5 aligned: {rep_1h.rows_aligned} rows ({rep_1h.start} -> {rep_1h.end})")

    # Strictly chronological 3-way split with 72-hour buffer gaps!
    split = chronological_split_with_gap(len(df_1h), train_frac=0.65, val_frac=0.15, gap=72)
    df_tr = df_1h.iloc[split.train]
    df_va = df_1h.iloc[split.val]
    df_te_1h = df_1h.iloc[split.test]
    df_te_6h = df_te_1h.resample("6h").mean().dropna()
    df_te_24h = df_te_1h.resample("1D").mean().dropna()

    t_tr = prepare_reach_tensors(df_tr)
    t_va = prepare_reach_tensors(df_va)
    te_scales = {
        "1h": (1.0, prepare_reach_tensors(df_te_1h), df_te_1h.index),
        "6h": (6.0, prepare_reach_tensors(df_te_6h), df_te_6h.index),
        "24h": (24.0, prepare_reach_tensors(df_te_24h), df_te_24h.index),
    }

    # Train-only normalization for sequence models
    f_mu = t_tr["features"].mean(dim=0, keepdim=True)
    f_sd = t_tr["features"].std(dim=0, keepdim=True).clamp_min(1e-4)

    exp3a_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}

    # 1. Zero-parameter Confluence Mixing Baseline (exposes Dresden's thermal jump!)
    exp3a_metrics["ConfluenceMix_NoPlant"] = {
        s: evaluate_1d_metrics(td["t_mix"], td["target"]) for s, (_, td, _) in te_scales.items()
    }

    # 2. Pure 6-parameter Analytical River Physics ODE
    _set_seed(seed)
    phys_model = AnalyticalRiverPhysics(q_ref_m3s=float(t_tr["q_m3s"].median().item()), reach_length_km=31.0)
    opt = torch.optim.Adam(phys_model.parameters(), lr=3e-2)
    # Train on 240h chunks (10-day trajectories) for fast vectorized backprop
    chunk_len = 240
    n_chunks = len(t_tr["target"]) // chunk_len
    tm_c = t_tr["t_mix"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    qm_c = t_tr["q_m3s"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    teq_c = t_tr["t_eq"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    ks_c = t_tr["k_s"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    y_c = t_tr["target"][: n_chunks * chunk_len].view(n_chunks, chunk_len)

    for _ in range(90):
        opt.zero_grad()
        pred_c = phys_model(tm_c, qm_c, teq_c, ks_c, dt_hours=1.0)
        # Skip first 12h transient warmup per chunk
        loss = F.mse_loss(pred_c[:, 12:], y_c[:, 12:])
        loss.backward()
        opt.step()
    phys_model.eval()
    exp3a_metrics["AnalyticalRiverPhysics(6p)"] = {}
    with torch.no_grad():
        for s, (dt_h, td, _) in te_scales.items():
            p = phys_model(td["t_mix"], td["q_m3s"], td["t_eq"], td["k_s"], dt_hours=dt_h)
            exp3a_metrics["AnalyticalRiverPhysics(6p)"][s] = evaluate_1d_metrics(p, td["target"])

    # 3. Continuous-Time DifferentiableRiverODE (Warm-started from AnalyticalRiverPhysics!)
    _set_seed(seed)
    ode_model = DifferentiableRiverODE(
        q_ref_m3s=float(t_tr["q_m3s"].median().item()), reach_length_km=31.0, hidden_dim=32
    )
    ode_model.physics.load_state_dict(phys_model.state_dict())
    sw_c = t_tr["sw"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    wd_c = t_tr["wind"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    ds_c = t_tr["doy_sin"][: n_chunks * chunk_len].view(n_chunks, chunk_len)
    dc_c = t_tr["doy_cos"][: n_chunks * chunk_len].view(n_chunks, chunk_len)

    opt_ode = torch.optim.AdamW(ode_model.parameters(), lr=4e-3, weight_decay=1e-4)
    best_val_ode = float("inf")
    best_ode_state = None
    for ep in range(70):
        ode_model.train()
        opt_ode.zero_grad()
        pred_c = ode_model(tm_c, qm_c, teq_c, ks_c, sw_c, wd_c, ds_c, dc_c, dt_hours=1.0)
        loss = F.mse_loss(pred_c[:, 12:], y_c[:, 12:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ode_model.parameters(), 1.0)
        opt_ode.step()
        if (ep + 1) % 5 == 0:
            ode_model.eval()
            with torch.no_grad():
                vp = ode_model(
                    t_va["t_mix"], t_va["q_m3s"], t_va["t_eq"], t_va["k_s"],
                    t_va["sw"], t_va["wind"], t_va["doy_sin"], t_va["doy_cos"], dt_hours=1.0
                )
                vl = float(F.mse_loss(vp[24:], t_va["target"][24:]).item())
                if vl < best_val_ode:
                    best_val_ode = vl
                    best_ode_state = {k: v.detach().cpu().clone() for k, v in ode_model.state_dict().items()}
    if best_ode_state is not None:
        ode_model.load_state_dict(best_ode_state)
    ode_model.eval()

    exp3a_metrics["DifferentiableRiverODE"] = {}
    ode_te_preds: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for s, (dt_h, td, _) in te_scales.items():
            p = ode_model(
                td["t_mix"], td["q_m3s"], td["t_eq"], td["k_s"],
                td["sw"], td["wind"], td["doy_sin"], td["doy_cos"], dt_hours=dt_h
            )
            ode_te_preds[s] = p
            exp3a_metrics["DifferentiableRiverODE"][s] = evaluate_1d_metrics(p, td["target"])

    # 4. CausalGRURiverNet (trained on 1h chunks, evaluated on 1h / 6h / 24h)
    _set_seed(seed)
    gru_model = CausalGRURiverNet(in_channels=t_tr["features"].shape[1], hidden_dim=48, num_layers=2)
    f_tr_n = ((t_tr["features"] - f_mu) / f_sd)[: n_chunks * chunk_len].view(n_chunks, chunk_len, -1)
    f_va_n = ((t_va["features"] - f_mu) / f_sd).unsqueeze(0)
    opt_gru = torch.optim.AdamW(gru_model.parameters(), lr=3e-3, weight_decay=2e-4)
    best_vg, best_g_state = float("inf"), None
    for ep in range(80):
        gru_model.train()
        opt_gru.zero_grad()
        pg = gru_model(f_tr_n, anchor=tm_c)
        loss = F.mse_loss(pg[:, 12:], y_c[:, 12:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru_model.parameters(), 1.0)
        opt_gru.step()
        if (ep + 1) % 5 == 0:
            gru_model.eval()
            with torch.no_grad():
                vp = gru_model(f_va_n, anchor=t_va["t_mix"].unsqueeze(0)).squeeze(0)
                vl = float(F.mse_loss(vp[24:], t_va["target"][24:]).item())
                if vl < best_vg:
                    best_vg = vl
                    best_g_state = {k: v.detach().cpu().clone() for k, v in gru_model.state_dict().items()}
    if best_g_state is not None:
        gru_model.load_state_dict(best_g_state)
    gru_model.eval()
    exp3a_metrics["CausalGRURiverNet"] = {}
    gru_te_preds: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for s, (_, td, _) in te_scales.items():
            fn = ((td["features"] - f_mu) / f_sd).unsqueeze(0)
            p = gru_model(fn, anchor=td["t_mix"].unsqueeze(0)).squeeze(0)
            gru_te_preds[s] = p
            exp3a_metrics["CausalGRURiverNet"][s] = evaluate_1d_metrics(p, td["target"])

    # 5. Repaired CausalFNO1d (trained on 48-step causal windows at 1h; tested at 1h, 6h [8-step], 24h [4-step])
    _set_seed(seed)
    fno1 = CausalFNO1d(in_channels=t_tr["features"].shape[1], modes=12, width=32, n_layers=2)
    win_1h = 48
    # Stride by 4h during training so batches stay fast while covering the full 1.6-year training history
    x_tr_w, anc_tr_w, y_tr_w = _build_causal_windows((t_tr["features"] - f_mu) / f_sd, t_tr["t_mix"], t_tr["target"], win_1h)
    x_tr_w, anc_tr_w, y_tr_w = x_tr_w[::4], anc_tr_w[::4], y_tr_w[::4]
    x_va_w, anc_va_w, y_va_w = _build_causal_windows((t_va["features"] - f_mu) / f_sd, t_va["t_mix"], t_va["target"], win_1h)
    x_va_w, anc_va_w, y_va_w = x_va_w[::4], anc_va_w[::4], y_va_w[::4]

    loader_f1 = DataLoader(TensorDataset(x_tr_w, anc_tr_w, y_tr_w), batch_size=64, shuffle=True)
    opt_f1 = torch.optim.AdamW(fno1.parameters(), lr=3e-3, weight_decay=2e-4)
    best_vf, best_f_state = float("inf"), None
    for ep in range(25):
        fno1.train()
        for xb, ab, yb in loader_f1:
            opt_f1.zero_grad()
            loss = F.mse_loss(fno1(xb, anchor_last=ab), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fno1.parameters(), 1.0)
            opt_f1.step()
        fno1.eval()
        with torch.no_grad():
            vl = float(F.mse_loss(fno1(x_va_w, anchor_last=anc_va_w), y_va_w).item())
            if vl < best_vf:
                best_vf = vl
                best_f_state = {k: v.detach().cpu().clone() for k, v in fno1.state_dict().items()}
    if best_f_state is not None:
        fno1.load_state_dict(best_f_state)
    fno1.eval()

    exp3a_metrics["CausalFNO1d_Repaired"] = {}
    fno1_te_preds: Dict[str, torch.Tensor] = {}
    win_by_scale = {"1h": 48, "6h": 8, "24h": 4}  # Fixed ~48-96h physical memory window across grids
    with torch.no_grad():
        for s, (_, td, _) in te_scales.items():
            wlen = win_by_scale[s]
            xw, aw, yw = _build_causal_windows((td["features"] - f_mu) / f_sd, td["t_mix"], td["target"], wlen)
            pf = fno1(xw, anchor_last=aw)
            fno1_te_preds[s] = pf
            exp3a_metrics["CausalFNO1d_Repaired"][s] = evaluate_1d_metrics(pf, yw)

    for m_name, sc_dict in exp3a_metrics.items():
        print(
            f"  [3A 1D Cross-Scale] {m_name:26s} | "
            f"1h RMSE={sc_dict['1h']['rmse_c']:.2f}C | "
            f"6h RMSE={sc_dict['6h']['rmse_c']:.2f}C | "
            f"24h(MOSART) RMSE={sc_dict['24h']['rmse_c']:.2f}C | "
            f"HotDayMAE(24h)={sc_dict['24h']['hot_day_mae_c']:.2f}C"
        )

    # Diagnostic Figure 3A: Held-out 2024 Daily (24h MOSART-WM) Trajectory + Cross-Scale Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.6, 1.0]})
    idx_24 = te_scales["24h"][2]
    y_24 = te_scales["24h"][1]["target"].numpy()
    ax1.plot(idx_24, y_24, color="black", linewidth=2.0, label="Observed Seneca (below Dresden)")
    ax1.plot(idx_24, te_scales["24h"][1]["t_mix"].numpy(), color="gray", linestyle=":", linewidth=1.4, label="Upstream Mix (no plant heat)")
    ax1.plot(idx_24, ode_te_preds["24h"].numpy(), color="tab:green", linewidth=1.8, label="DifferentiableRiverODE (0-shot 24h)")
    ax1.plot(idx_24, gru_te_preds["24h"].numpy(), color="tab:orange", linestyle="--", linewidth=1.4, label="CausalGRU (0-shot 24h)")
    ax1.plot(idx_24[3:], fno1_te_preds["24h"].numpy(), color="tab:blue", linestyle="-.", linewidth=1.3, label="CausalFNO1d (0-shot 24h)")
    ax1.set_title("Held-Out 2024 Seneca Temp: Zero-Shot 1h → 24h (MOSART-WM Daily)")
    ax1.set_ylabel("Water Temperature (°C)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    m_order = ["ConfluenceMix_NoPlant", "AnalyticalRiverPhysics(6p)", "CausalFNO1d_Repaired", "CausalGRURiverNet", "DifferentiableRiverODE"]
    x_m = np.arange(len(m_order))
    width = 0.25
    for j, sc in enumerate(("1h", "6h", "24h")):
        vals = [exp3a_metrics[m][sc]["rmse_c"] for m in m_order]
        ax2.bar(x_m + (j - 1) * width, vals, width=width, label=f"dt={sc}")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(["Mix\n(No Plant)", "Analytical\nPhysics", "Causal\nFNO1d", "Causal\nGRU", "DiffRiver\nODE"], fontsize=8)
    ax2.set_ylabel("Held-Out RMSE (°C)")
    ax2.set_title("Temporal Resolution Transfer (Trained on 1h Only)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()
    fig.suptitle("Exp 3A: Real Illinois River 1D Model Shootout & Zero-Shot Temporal Transfer", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig3a_path = OUT_DIR / "exp3a_river_1d_cross_scale.png"
    fig.savefig(fig3a_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # PART 3B: Real Multi-Reach RiverThermalGNO Cascade & Compound Heat-Wave Stress Test
    # ------------------------------------------------------------------
    print("\n=== EXP 3B: Multi-Reach RiverThermalGNO Cascade & Heat-Wave Stress Test ===")
    df_dv, rep_dv = build_illinois_cascade_dataset(
        start_date="2021-10-01",
        end_date="2025-04-01",
        service="dv",
        include_downstream_cascade=True,
        include_meteorology=True,
        max_interp_gap=4,
        min_column_coverage=0.65,
    )
    print(f"  Daily 3-reach cascade aligned: {rep_dv.rows_aligned} rows ({rep_dv.start} -> {rep_dv.end})")

    sp_g = chronological_split_with_gap(len(df_dv), train_frac=0.65, val_frac=0.10, gap=7)
    g_tr = prepare_graph_tensors(df_dv.iloc[sp_g.train])
    g_va = prepare_graph_tensors(df_dv.iloc[sp_g.val])
    g_te = prepare_graph_tensors(df_dv.iloc[sp_g.test])
    idx_g_te = df_dv.iloc[sp_g.test].index

    _set_seed(seed)
    gno = RiverThermalGNO(hidden_dim=24)
    opt_g = torch.optim.AdamW(gno.parameters(), lr=8e-3, weight_decay=2e-4)
    best_vgno, best_gno_state = float("inf"), None

    for ep in range(140):
        gno.train()
        opt_g.zero_grad()
        out = gno(
            g_tr["t_kankakee"], g_tr["q_kankakee_m3s"], g_tr["t_desplaines"], g_tr["q_desplaines_m3s"],
            g_tr["q_marseilles_m3s"], g_tr["t_eq"], g_tr["k_s"], g_tr["doy_sin"], g_tr["doy_cos"], dt_hours=24.0
        )
        loss = (
            F.mse_loss(out["DesPlaines_Channahon_Temp_C"][5:], g_tr["target_channahon"][5:])
            + F.mse_loss(out["Seneca_Temp_C"][5:], g_tr["target_seneca"][5:])
            + F.mse_loss(out["StarvedRock_Temp_C"][5:], g_tr["target_starved"][5:])
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gno.parameters(), 1.5)
        opt_g.step()

        if (ep + 1) % 10 == 0:
            gno.eval()
            with torch.no_grad():
                vout = gno(
                    g_va["t_kankakee"], g_va["q_kankakee_m3s"], g_va["t_desplaines"], g_va["q_desplaines_m3s"],
                    g_va["q_marseilles_m3s"], g_va["t_eq"], g_va["k_s"], g_va["doy_sin"], g_va["doy_cos"], dt_hours=24.0
                )
                vl = float(
                    (
                        F.mse_loss(vout["DesPlaines_Channahon_Temp_C"][3:], g_va["target_channahon"][3:])
                        + F.mse_loss(vout["Seneca_Temp_C"][3:], g_va["target_seneca"][3:])
                        + F.mse_loss(vout["StarvedRock_Temp_C"][3:], g_va["target_starved"][3:])
                    ).item()
                )
                if vl < best_vgno:
                    best_vgno = vl
                    best_gno_state = {k: v.detach().cpu().clone() for k, v in gno.state_dict().items()}

    if best_gno_state is not None:
        gno.load_state_dict(best_gno_state)
    gno.eval()

    with torch.no_grad():
        te_out = gno(
            g_te["t_kankakee"], g_te["q_kankakee_m3s"], g_te["t_desplaines"], g_te["q_desplaines_m3s"],
            g_te["q_marseilles_m3s"], g_te["t_eq"], g_te["k_s"], g_te["doy_sin"], g_te["doy_cos"], dt_hours=24.0
        )

    gno_node_metrics = {
        "Reach1_DesPlaines_Channahon": evaluate_1d_metrics(te_out["DesPlaines_Channahon_Temp_C"], g_te["target_channahon"]),
        "Reach2_Seneca_PostDresden": evaluate_1d_metrics(te_out["Seneca_Temp_C"], g_te["target_seneca"]),
        "Reach3_StarvedRock_PostLaSalle": evaluate_1d_metrics(te_out["StarvedRock_Temp_C"], g_te["target_starved"]),
    }
    for node_n, nm in gno_node_metrics.items():
        print(
            f"  [3B GNO Holdout] {node_n:32s} | RMSE={nm['rmse_c']:.2f}C MAE={nm['mae_c']:.2f}C "
            f"R2={nm['r2']:.4f} HotDayMAE={nm['hot_day_mae_c']:.2f}C"
        )

    # Compound Heat-Wave + Drought Stress Test on held-out 2024-2025 full year
    scenarios = run_heatwave_cascade_scenarios(gno, g_te, dt_hours=24.0)
    for sc_name, sc_vals in scenarios.items():
        print(
            f"  [HeatWave {sc_name:30s}] SenecaMax={sc_vals['seneca_max_c']:.1f}C "
            f"(days>32C={int(sc_vals['seneca_days_over_32c'])}) | "
            f"DresdenPeakP={sc_vals['dresden_peak_pressure_inhg']:.2f}inHg "
            f"PeakDerate={sc_vals['dresden_peak_derate_mw']:.1f}MW ({sc_vals['dresden_peak_penalty_pct']:.2f}%)"
        )

    # Diagnostic Figure 3B: 3-Reach Cascading Predictions + Compound Heatwave Plant Derating
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    axes[0, 0].plot(idx_g_te, g_te["target_channahon"].numpy(), color="black", label="Observed Channahon")
    axes[0, 0].plot(idx_g_te, te_out["DesPlaines_Channahon_Temp_C"].numpy(), "--", color="tab:blue", label="GNO Predicted")
    axes[0, 0].set_title(f"Reach 1: Des Plaines → Channahon (RMSE={gno_node_metrics['Reach1_DesPlaines_Channahon']['rmse_c']:.2f}°C)")
    axes[0, 0].set_ylabel("Water Temp (°C)")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(idx_g_te, g_te["target_seneca"].numpy(), color="black", label="Observed Seneca (below Dresden)")
    axes[0, 1].plot(idx_g_te, te_out["Seneca_Temp_C"].numpy(), "--", color="tab:red", label="GNO Predicted (with Dresden Plant)")
    axes[0, 1].set_title(f"Reach 2: Confluence + Dresden → Seneca (RMSE={gno_node_metrics['Reach2_Seneca_PostDresden']['rmse_c']:.2f}°C)")
    axes[0, 1].set_ylabel("Water Temp (°C)")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(idx_g_te, g_te["target_starved"].numpy(), color="black", label="Observed Starved Rock")
    axes[1, 0].plot(idx_g_te, te_out["StarvedRock_Temp_C"].numpy(), "--", color="tab:green", label="GNO Cascaded Pred (No Teacher Forcing)")
    axes[1, 0].set_title(f"Reach 3: Seneca → Starved Rock (RMSE={gno_node_metrics['Reach3_StarvedRock_PostLaSalle']['rmse_c']:.2f}°C)")
    axes[1, 0].set_ylabel("Water Temp (°C)")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8)

    sc_keys = list(scenarios.keys())
    sc_short = ["Baseline\n(2024 Obs)", "+2°C Air\n-20% Flow", "+4°C Air\n-40% Flow", "+6°C Air\n-50% Flow"]
    peak_derates = [scenarios[k]["dresden_peak_derate_mw"] for k in sc_keys]
    peak_temps = [scenarios[k]["seneca_max_c"] for k in sc_keys]
    ax_hw = axes[1, 1]
    b1 = ax_hw.bar(np.arange(len(sc_keys)), peak_derates, color=["tab:blue", "gold", "tab:orange", "tab:red"], alpha=0.85)
    ax_hw.set_xticks(np.arange(len(sc_keys)))
    ax_hw.set_xticklabels(sc_short, fontsize=8)
    ax_hw.set_ylabel("Dresden Peak Derate (MWe)", color="tab:red")
    ax_hw.set_title("Compound Heat-Wave + Drought Stress Cascade")
    ax_hw.grid(axis="y", alpha=0.3)
    ax_hw2 = ax_hw.twinx()
    ax_hw2.plot(np.arange(len(sc_keys)), peak_temps, color="black", marker="o", linewidth=2, label="Peak Seneca Temp")
    ax_hw2.set_ylabel("Peak Seneca River Temp (°C)")
    for bar, dval in zip(b1, peak_derates):
        ax_hw.text(bar.get_x() + bar.get_width() / 2, dval + 1.5, f"{dval:.0f} MW", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Exp 3B: Real Upper Illinois RiverThermalGNO Cascade & Plant Efficiency Risk", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig3b_path = OUT_DIR / "exp3b_river_gno_cascade.png"
    fig.savefig(fig3b_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "exp3a_hourly_rows": rep_1h.rows_aligned,
        "exp3a_physics_params": phys_model.physical_params(),
        "exp3a_cross_scale_metrics": exp3a_metrics,
        "exp3b_daily_rows": rep_dv.rows_aligned,
        "exp3b_gno_node_metrics": gno_node_metrics,
        "exp3b_learned_plant_river_fractions": gno.plant_river_fractions(),
        "exp3b_heatwave_scenarios": scenarios,
        "figures": [str(fig3a_path), str(fig3b_path)],
    }


# ==============================================================================
# EXPERIMENT 4: Real EIA-860/923 + NRC Operational Validation &
#               Metadata-Conditioned Zero-Shot Cross-Plant Transfer
# ==============================================================================
def _solve_first_law_pond_equilibrium(
    met_df: pd.DataFrame,
    ops_df: pd.DataFrame,
    meta: PlantCoolingMetadata,
    licensed_mwth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    First-law nonlinear cooling-pond energy balance using ONLY ERA5 meteorology,
    EIA-860 pond area & cooling type, EIA-923 mean river flush rate, and NRC 3-day
    reactor thermal power (ZERO site-specific parameter fitting!):

    Incorporates:
      1. Ryan, Harleman & Stolzenbach (1974) heated-pond buoyancy free convection
         in the evaporative wind function: f_heated(w, dT) = 2.7 * dT^(1/3) + 3.2 * w
      2. Clausius-Clapeyron nonlinear vapor pressure slope beta(T_lake)
      3. Distinction between closed recirculating ponds (RC) and once-through river
         helper ponds (OC, plug-flow cooling with continuous ambient river exchange)
    """
    t_air = torch.tensor(met_df["AirTemp_72h_C"].to_numpy(dtype=np.float32))
    t_eq_base = torch.tensor(met_df["T_eq_72h_C"].to_numpy(dtype=np.float32))
    k_s_base = torch.tensor(met_df["K_s_72h"].to_numpy(dtype=np.float32))
    wind = torch.tensor(met_df["Wind_24h_ms"].to_numpy(dtype=np.float32))
    nrc_3d = torch.tensor(ops_df["nrc_power_3d_frac"].to_numpy(dtype=np.float32))

    # Reject heat [W] = licensed thermal power * (1 - eta ~ 0.67) * NRC_3d_frac
    q_reject_w = float(licensed_mwth) * 0.67 * 1.0e6 * nrc_3d

    # Convective river through-flow thermal sink [W/K]
    q_withdraw_m3s = float(meta.mean_withdraw_gpm) * GPM_TO_M3_S
    q_discharge_m3s = float(meta.mean_discharge_gpm) * GPM_TO_M3_S
    # Helper cooling towers (cooling_type_2 == 'HT') add supplemental evaporative sink
    ht_bonus = 1.20 if meta.cooling_type_2.upper() == "HT" else 1.0

    t_lake = t_eq_base + 6.0
    for _ in range(8):
        dt_warm = torch.clamp(t_lake - t_air, min=0.0)
        # Ryan-Harleman (1974) free-convection buoyancy enhancement for heated water bodies
        beta_lake = EdingerSurfaceHeatExchange.saturation_vapor_pressure_slope_hpa_per_c(t_lake)
        beta_amb = EdingerSurfaceHeatExchange.saturation_vapor_pressure_slope_hpa_per_c(t_air)
        f_w_hpa = EdingerSurfaceHeatExchange.brady_wind_function_w_m2_mmhg(wind) * 0.75006168
        f_buoy_hpa = 2.7 * torch.pow(dt_warm + 0.1, 1.0 / 3.0) * 0.75006168
        k_s_eff = torch.clamp(
            k_s_base + (beta_lake - beta_amb) * f_w_hpa + (beta_lake + 0.35) * f_buoy_hpa,
            min=12.0,
            max=110.0,
        ) * ht_bonus

        if meta.is_once_through_pond:
            # Once-through with helper pond (OC): river water enters at ambient T_e,
            # receives plant heat (partially pre-cooled by helper canal/towers proportional to
            # river flush fraction), and decays along the pond via plug-flow NTU!
            c_river = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * max(q_withdraw_m3s, 5.0)
            ntu = (k_s_eff * float(meta.pond_area_m2)) / c_river
            # Exact plug-flow mean temperature excess fraction: (1 - exp(-NTU)) / NTU
            plug_mean_frac = (1.0 - torch.exp(-ntu)) / ntu.clamp_min(1e-4)
            # Effective fraction reaching the open cooling lake after helper river/canal bypass
            dt_boost = torch.clamp(
                (q_reject_w / (c_river + k_s_eff * float(meta.pond_area_m2)))
                * plug_mean_frac
                * (1.0 - meta.river_flush_fraction),
                min=0.0,
                max=18.0,
            )
        else:
            # Closed recirculating cooling lake (RC): full pond heat balance with blowdown
            c_blowdown = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_discharge_m3s
            total_sink_w_k = k_s_eff * float(meta.pond_area_m2) + c_blowdown
            dt_boost = torch.clamp(q_reject_w / total_sink_w_k, min=0.0, max=20.0)

        t_lake_new = torch.clamp(t_eq_base + dt_boost, min=0.5, max=46.0)
        t_lake = 0.5 * t_lake + 0.5 * t_lake_new

    return t_lake.numpy().astype(np.float32), k_s_eff.numpy().astype(np.float32)


def run_exp4_eia_validation_and_cross_plant(
    max_scenes_per_lake: int = 45,
    seed: int = 42,
) -> Dict[str, object]:
    print("\n=== EXP 4: Real EIA-860/923 + NRC Empirical Validation & Metadata-Conditioned Cross-Plant Transfer ===")
    _set_seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PART 4A: Validate RankineCondenserModel against REAL EIA-923 + NRC Full-Power Data!
    # ------------------------------------------------------------------
    ops_monthly = load_illinois_nuclear_operational_monthly("2018-01-01", "2025-12-31")
    conus_ponds = load_conus_cooling_pond_catalog()
    print(f"  Loaded EIA-860 CONUS active cooling-pond catalog: {len(conus_ponds)} unique plants")
    print(f"  Loaded EIA-923 + NRC monthly IL nuclear operational dataset: {len(ops_monthly)} plant-months")

    thermo_val = RankineCondenserModel(
        design_temp=15.0,
        base_efficiency=0.33,
        condenser_temp_rise_c=10.0,
        terminal_temp_diff_c=3.0,
        backpressure_linear_coeff=0.018,
        backpressure_quad_coeff=0.005,
        trip_temp=40.0,
    )

    exp4a_thermo: Dict[str, Dict[str, float]] = {}
    full_pwr_rows: Dict[str, pd.DataFrame] = {}
    for lake_name, spec in ILLINOIS_PLANT_EIA_MAP.items():
        pid = int(spec["plant_id_eia"])
        sub = ops_monthly[(ops_monthly["plant_id_eia"] == pid) & (ops_monthly["nrc_power_pct"] >= 98.0)].dropna(
            subset=["eia_intake_avg_c", "mw_normalized_100pct"]
        ).copy()
        full_pwr_rows[lake_name] = sub

        # Anchor winter cold-water baseline MW (<= 14 C median) so our physical Rankine curve
        # predicts warm-water derating purely from first-principles steam saturation pressure!
        cold_mask = sub["eia_intake_avg_c"] <= 14.0
        mw_cold = float(sub.loc[cold_mask, "mw_normalized_100pct"].median()) if cold_mask.any() else float(sub["mw_normalized_100pct"].quantile(0.85))
        t_in_t = torch.tensor(sub["eia_intake_avg_c"].to_numpy(dtype=np.float32))
        p_inhg = thermo_val.condenser_pressure_inhg(t_in_t)
        pen_frac = thermo_val.pressure_penalty_fraction(p_inhg).numpy()
        mw_pred = mw_cold * (1.0 - pen_frac)
        mw_obs = sub["mw_normalized_100pct"].to_numpy(dtype=np.float32)

        sub["mw_pred"] = mw_pred
        full_pwr_rows[lake_name] = sub

        err = mw_pred - mw_obs
        rmse_mw = float(np.sqrt(np.mean(err**2)))
        mae_mw = float(np.mean(np.abs(err)))
        corr_obs = float(np.corrcoef(sub["eia_intake_avg_c"].to_numpy(), mw_obs)[0, 1])
        obs_warm = sub[sub["eia_intake_avg_c"] >= 25.0]["mw_normalized_100pct"]
        pred_warm = sub[sub["eia_intake_avg_c"] >= 25.0]["mw_pred"]
        obs_drop_pct = float(100.0 * (mw_cold - obs_warm.mean()) / mw_cold) if len(obs_warm) else float("nan")
        pred_drop_pct = float(100.0 * (mw_cold - pred_warm.mean()) / mw_cold) if len(pred_warm) else float("nan")

        exp4a_thermo[lake_name] = {
            "n_full_power_months": int(len(sub)),
            "cold_baseline_mw": mw_cold,
            "obs_warm_drop_pct": obs_drop_pct,
            "rankine_pred_warm_drop_pct": pred_drop_pct,
            "mw_rmse": rmse_mw,
            "mw_mae": mae_mw,
            "temp_vs_mw_corr_r": corr_obs,
        }
        print(
            f"  [4A Rankine vs EIA-923/NRC] {lake_name:10s} (n={len(sub):2d}) | "
            f"ObsDrop={obs_drop_pct:.2f}% vs PredDrop={pred_drop_pct:.2f}% | "
            f"RMSE={rmse_mw:.1f} MW ({100*rmse_mw/mw_cold:.2f}%) | r={corr_obs:.3f}"
        )

    # ------------------------------------------------------------------
    # PART 4B & 4C: Load ALL 4 Real Illinois Cooling Lakes (Braidwood, LaSalle, Clinton, Dresden)
    #               Validate Landsat vs EIA-923 Thermometers & Test EIA/NRC-Conditioned Transfer!
    # ------------------------------------------------------------------
    lake_bundles: Dict[str, Dict[str, object]] = {}
    exp4b_cross_sensor: Dict[str, Dict[str, float]] = {}

    for lake_name in ("Braidwood", "LaSalle", "Clinton", "Dresden"):
        print(f"  Loading Landsat 8/9 + ERA5 + EIA-860/923 + NRC for {lake_name}...")
        b = _load_real_lake_bundle(lake_name, max_scenes=max_scenes_per_lake, prefer_offline_cache=True)
        wf_ds: WeatherForcedSatelliteDataset = b["wf_ds"]  # type: ignore[assignment]
        ops_df, meta = match_plant_ops_to_overpass_timestamps(lake_name, wf_ds.timestamps)
        licensed_mwth = float(ILLINOIS_PLANT_EIA_MAP[lake_name]["licensed_mwth_total"])

        # First-law energy-balance equilibrium temp using ONLY ERA5 + EIA-860 + NRC!
        t_first_law, k_s_eff = _solve_first_law_pond_equilibrium(
            wf_ds.met_features_df, ops_df, meta, licensed_mwth
        )

        # Build EIA/NRC-calibrated 2D prior field:
        # Combine the first-law bulk lake temperature with the 2D PDE spatial plume gradient
        # scaled by real NRC reactor power fraction!
        raw_pde = wf_ds.physics_prior_fields  # (N, H, W)
        w_c = wf_ds.consensus_mask.astype(bool)
        pde_centered = np.zeros_like(raw_pde)
        nrc_f = ops_df["nrc_power_3d_frac"].to_numpy(dtype=np.float32)
        for i in range(len(wf_ds)):
            med_i = float(np.median(raw_pde[i][w_c])) if w_c.any() else 0.0
            # Scale spatial plume amplitude by actual NRC reactor load & OC/RC damping
            amp = float(nrc_f[i]) * (0.65 if meta.is_once_through_pond else 0.85)
            pde_centered[i] = np.where(w_c, t_first_law[i] + amp * (raw_pde[i] - med_i), t_first_law[i])

        b["ops_df"] = ops_df
        b["meta"] = meta
        b["t_first_law"] = t_first_law
        b["eia_pde_prior"] = pde_centered.astype(np.float32)
        lake_bundles[lake_name] = b

        # Cross-sensor check: Landsat cool-end (p15) & hot-end (p95) vs EIA-923 monthly intake/discharge!
        ls_p15, ls_med, ls_p95 = [], [], []
        for i in range(len(wf_ds)):
            f_i = wf_ds[i]
            t_arr = f_i["temp_c"].squeeze(0).numpy()
            wm = f_i["water_mask"].squeeze(0).numpy().astype(bool)
            vals = t_arr[wm]
            ls_p15.append(float(np.percentile(vals, 15)))
            ls_med.append(float(np.median(vals)))
            ls_p95.append(float(np.percentile(vals, 95)))
        eia_in = ops_df["eia_intake_avg_c_val_only"].to_numpy(dtype=np.float32)
        eia_out = ops_df["eia_disch_avg_c_val_only"].to_numpy(dtype=np.float32)
        valid_in = np.isfinite(eia_in)
        valid_out = np.isfinite(eia_out)

        b["ls_p15"] = np.array(ls_p15, dtype=np.float32)
        b["ls_p95"] = np.array(ls_p95, dtype=np.float32)

        exp4b_cross_sensor[lake_name] = {
            "n_matched_scenes": int(valid_in.sum()),
            "landsat_p15_vs_eia_intake_corr_r": float(np.corrcoef(np.array(ls_p15)[valid_in], eia_in[valid_in])[0, 1]) if valid_in.sum() > 2 else float("nan"),
            "landsat_p15_vs_eia_intake_mae_c": float(np.mean(np.abs(np.array(ls_p15)[valid_in] - eia_in[valid_in]))) if valid_in.sum() > 0 else float("nan"),
            "landsat_p15_minus_eia_intake_bias_c": float(np.mean(np.array(ls_p15)[valid_in] - eia_in[valid_in])) if valid_in.sum() > 0 else float("nan"),
            "landsat_p95_vs_eia_disch_corr_r": float(np.corrcoef(np.array(ls_p95)[valid_out], eia_out[valid_out])[0, 1]) if valid_out.sum() > 2 else float("nan"),
            "landsat_p95_vs_eia_disch_mae_c": float(np.mean(np.abs(np.array(ls_p95)[valid_out] - eia_out[valid_out]))) if valid_out.sum() > 0 else float("nan"),
        }
        cs_m = exp4b_cross_sensor[lake_name]
        print(
            f"  [4B Landsat vs EIA-923] {lake_name:10s} (n={cs_m['n_matched_scenes']:2d}) | "
            f"Intake r={cs_m['landsat_p15_vs_eia_intake_corr_r']:.3f} MAE={cs_m['landsat_p15_vs_eia_intake_mae_c']:.2f}C "
            f"(bias={cs_m['landsat_p15_minus_eia_intake_bias_c']:+.2f}C) | "
            f"Outfall r={cs_m['landsat_p95_vs_eia_disch_corr_r']:.3f}"
        )

    # ------------------------------------------------------------------
    # PART 4C: Zero-Shot Cross-Plant Transfer WITH EIA-860/923 + NRC Conditioning!
    #   Train on Braidwood + LaSalle + Clinton -> Evaluate ZERO-SHOT on Unseen Dresden!
    # ------------------------------------------------------------------
    # Continuous, physically meaningful operational features (avoid zero-variance binary
    # columns that blow up under z-scoring on unseen cooling types!)
    ops_feature_cols = [
        "nrc_power_3d_frac",
        "nrc_power_7d_frac",
        "pond_area_km2",
        "pond_depth_m",
        "effective_pond_flux_w_m2",
    ]

    def _pack_eia_lake(b: Dict[str, object]) -> Dict[str, torch.Tensor]:
        wf_ds: WeatherForcedSatelliteDataset = b["wf_ds"]  # type: ignore[assignment]
        ops_df: pd.DataFrame = b["ops_df"]  # type: ignore[assignment]
        eia_prior: np.ndarray = b["eia_pde_prior"]  # type: ignore[assignment]
        in_mask: np.ndarray = b["intake_mask"]  # type: ignore[assignment]
        N = len(wf_ds)
        H, W = wf_ds.consensus_mask.shape

        temps = torch.stack([wf_ds[i]["temp_c"] for i in range(N)])
        w_masks = torch.stack([wf_ds[i]["water_mask"].float() for i in range(N)])
        cons = torch.from_numpy(wf_ds.consensus_mask.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)
        shore = torch.from_numpy(wf_ds.shore_dist.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)
        prior_t = torch.from_numpy(eia_prior).unsqueeze(1)
        p_mean = (prior_t * cons).sum(dim=(-2, -1), keepdim=True) / cons.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        p_anom = ((prior_t - p_mean) * cons) / 5.0
        in_m = torch.from_numpy(in_mask.astype(np.float32)).view(1, 1, H, W).expand(N, 1, H, W)

        met_plus_ops = np.hstack([wf_ds.met_features, ops_df[ops_feature_cols].to_numpy(dtype=np.float32)]).astype(np.float32)
        return {
            "spatial": torch.cat([cons, shore, p_anom], dim=1),  # 3 lake-agnostic channels!
            "forcing": torch.from_numpy(met_plus_ops),
            "anchor": prior_t,
            "target": temps,
            "water_mask": w_masks,
            "intake_mask": in_m,
        }

    packed = {k: _pack_eia_lake(v) for k, v in lake_bundles.items()}
    thermo_eff = RankineCondenserModel(design_temp=20.0, base_efficiency=0.34)

    # Zero-shot Dresden evaluation (Train: Braidwood + LaSalle + Clinton -> Test: Unseen Dresden)
    tr_lakes = ("Braidwood", "LaSalle", "Clinton")
    sp_tr = torch.cat([packed[k]["spatial"] for k in tr_lakes], dim=0)
    f_tr_raw = torch.cat([packed[k]["forcing"] for k in tr_lakes], dim=0)
    anc_tr = torch.cat([packed[k]["anchor"] for k in tr_lakes], dim=0)
    tgt_tr = torch.cat([packed[k]["target"] for k in tr_lakes], dim=0)
    w_tr = torch.cat([packed[k]["water_mask"] for k in tr_lakes], dim=0)

    f_mu = f_tr_raw.mean(dim=0, keepdim=True)
    f_sd = f_tr_raw.std(dim=0, keepdim=True)
    # Guard against near-constant features and clip extreme OOD z-scores cleanly
    f_sd = torch.where(f_sd < 1e-2, torch.ones_like(f_sd), f_sd)
    f_tr = torch.clamp((f_tr_raw - f_mu) / f_sd, -5.0, 5.0)
    f_dr = torch.clamp((packed["Dresden"]["forcing"] - f_mu) / f_sd, -5.0, 5.0)

    exp4c_dresden: Dict[str, Dict[str, float]] = {}
    exp4c_dresden["Dresden_EIA_FirstLaw_PDE_Prior_ZeroML"] = evaluate_2d_plume_metrics(
        packed["Dresden"]["anchor"], packed["Dresden"]["target"], packed["Dresden"]["water_mask"], packed["Dresden"]["intake_mask"], thermo_eff
    )

    for m_name, ctor, use_mr in (
        ("Dresden_FNO2d_EIA_NRC_ZeroShot", lambda: FNO2dSurrogate(in_channels=3, forcing_dim=f_tr.shape[1], modes=10, width=24, n_layers=3), False),
        ("Dresden_ThermalPondOp_EIA_NRC_ZeroShot", lambda: ThermalPondOperator(in_channels=3, forcing_dim=f_tr.shape[1], modes=10, width=24, n_layers=3), True),
    ):
        _set_seed(seed)
        m = _train_real_2d_model(
            ctor(), sp_tr, f_tr, anc_tr, tgt_tr, w_tr, epochs=95, lr=1.5e-3, multires=use_mr
        )
        with torch.no_grad():
            p_dr = m(packed["Dresden"]["spatial"], forcing=f_dr, anchor=packed["Dresden"]["anchor"])
        exp4c_dresden[m_name] = evaluate_2d_plume_metrics(
            p_dr, packed["Dresden"]["target"], packed["Dresden"]["water_mask"], packed["Dresden"]["intake_mask"], thermo_eff
        )

    for k, v in exp4c_dresden.items():
        print(
            f"  [4C Cross-Plant + EIA/NRC -> Unseen Dresden] {k:40s} | "
            f"WaterRMSE={v['water_rmse_c']:.2f}C MAE={v['water_mae_c']:.2f}C IntakeMAE={v['intake_mae_c']:.2f}C"
        )

    # Also check leave-one-plant-out First-Law Energy-Balance Prior accuracy across ALL 4 lakes!
    exp4c_first_law_all_lakes: Dict[str, Dict[str, float]] = {}
    for k in ("Braidwood", "LaSalle", "Clinton", "Dresden"):
        exp4c_first_law_all_lakes[k] = evaluate_2d_plume_metrics(
            packed[k]["anchor"], packed[k]["target"], packed[k]["water_mask"], packed[k]["intake_mask"], thermo_eff
        )
        m = exp4c_first_law_all_lakes[k]
        print(f"  [4C Zero-ML First-Law EIA+NRC Prior] {k:10s} | WaterRMSE={m['water_rmse_c']:.2f}C IntakeMAE={m['intake_mae_c']:.2f}C")

    # ------------------------------------------------------------------
    # Diagnostic Figure 4 (4-panel publication plot)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

    # Panel A: Real EIA-923 + NRC Full-Power Output Drop (%) vs Intake Water Temp + Rankine Curve
    ax_a = axes[0, 0]
    colors_l = {"Braidwood": "tab:blue", "LaSalle": "tab:orange", "Dresden": "tab:red", "Clinton": "tab:green"}
    for lake_name in ("Braidwood", "LaSalle", "Dresden"):
        sub = full_pwr_rows[lake_name]
        mw_cold = exp4a_thermo[lake_name]["cold_baseline_mw"]
        rel_loss_pct = 100.0 * (mw_cold - sub["mw_normalized_100pct"]) / mw_cold
        ax_a.scatter(
            sub["eia_intake_avg_c"], rel_loss_pct, alpha=0.55, s=26, color=colors_l[lake_name],
            label=f"{lake_name} (r={exp4a_thermo[lake_name]['temp_vs_mw_corr_r']:.2f})"
        )
    tg = torch.linspace(4.0, 34.0, 80)
    pred_pen = thermo_val.pressure_penalty_percent(thermo_val.condenser_pressure_inhg(tg)).numpy()
    ax_a.plot(tg.numpy(), pred_pen, color="black", linewidth=2.5, label="RankineCondenserModel (First-Principles)")
    ax_a.set_xlabel("EIA-923 Monthly Avg Intake Water Temp (°C)")
    ax_a.set_ylabel("Observed Output Loss vs. Winter Baseline (%)")
    ax_a.set_title("A) Real EIA-923 + NRC Condenser Backpressure Derating (≥98% Power)")
    ax_a.grid(alpha=0.25)
    ax_a.legend(fontsize=8)

    # Panel B: Cross-Sensor Validation — Landsat 8/9 p15 vs EIA-923 In-Situ Intake Water Temp
    ax_b = axes[0, 1]
    for lake_name in ("Braidwood", "LaSalle", "Dresden", "Clinton"):
        b = lake_bundles[lake_name]
        eia_in = b["ops_df"]["eia_intake_avg_c_val_only"].to_numpy(dtype=np.float32)  # type: ignore[index]
        ls15 = b["ls_p15"]  # type: ignore[assignment]
        ok = np.isfinite(eia_in)
        r_v = exp4b_cross_sensor[lake_name]["landsat_p15_vs_eia_intake_corr_r"]
        ax_b.scatter(eia_in[ok], ls15[ok], alpha=0.65, s=28, color=colors_l[lake_name], label=f"{lake_name} (r={r_v:.2f})")
    ax_b.plot([0, 38], [0, 38], "k--", linewidth=1.2, label="1:1 Identity")
    ax_b.set_xlabel("EIA-923 Schedule 8D Measured Plant Intake Temp (°C)")
    ax_b.set_ylabel("Landsat 8/9 30m Water p15 Temp (°C)")
    ax_b.set_title("B) Cross-Sensor Check: Landsat 8/9 vs. In-Situ EIA-923 Thermometers")
    ax_b.grid(alpha=0.25)
    ax_b.legend(fontsize=8)

    # Panel C: Before vs After EIA-860/923 + NRC on Unseen Dresden Zero-Shot Cross-Plant Transfer
    ax_c = axes[1, 0]
    labels_c = [
        "No-EIA PDE\nPrior (Exp 2C)",
        "No-EIA FNO2d\n(Exp 2C)",
        "No-EIA GeoOp\n(Exp 2C)",
        "EIA+NRC 1st-Law\nPrior (Zero ML)",
        "EIA+NRC FNO2d\nZero-Shot",
        "EIA+NRC GeoOp\nZero-Shot",
    ]
    vals_c = [
        7.04,
        6.98,
        5.95,
        exp4c_dresden["Dresden_EIA_FirstLaw_PDE_Prior_ZeroML"]["water_rmse_c"],
        exp4c_dresden["Dresden_FNO2d_EIA_NRC_ZeroShot"]["water_rmse_c"],
        exp4c_dresden["Dresden_ThermalPondOp_EIA_NRC_ZeroShot"]["water_rmse_c"],
    ]
    cols_c = ["lightgray", "lightcoral", "salmon", "tab:purple", "tab:blue", "tab:green"]
    bars_c = ax_c.bar(np.arange(len(labels_c)), vals_c, color=cols_c, alpha=0.9)
    ax_c.set_xticks(np.arange(len(labels_c)))
    ax_c.set_xticklabels(labels_c, fontsize=7.5)
    ax_c.set_ylabel("Unseen Dresden Water RMSE (°C)")
    ax_c.set_title("C) Closing the Zero-Shot Cross-Plant Gap with EIA-860/923 + NRC")
    ax_c.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars_c, vals_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}°C", ha="center", va="bottom", fontsize=8)

    # Panel D: CONUS EIA-860 Active Cooling-Pond Footprint (75 Plants)
    ax_d = axes[1, 1]
    conus_geo = conus_ponds.dropna(subset=["latitude", "longitude"]).copy()
    conus_geo = conus_geo[(conus_geo["longitude"] >= -126) & (conus_geo["longitude"] <= -66) & (conus_geo["latitude"] >= 24) & (conus_geo["latitude"] <= 50)]
    for ct, col, lbl in [("RC", "tab:blue", "Recirculating Pond (RC)"), ("OC", "tab:red", "Once-Through w/ Pond (OC)")]:
        sub_g = conus_geo[conus_geo["cooling_type_1"] == ct]
        sizes = np.clip(sub_g["plant_summer_capacity_mw"].fillna(200.0).to_numpy() / 12.0, 20.0, 240.0)
        ax_d.scatter(sub_g["longitude"], sub_g["latitude"], s=sizes, alpha=0.72, color=col, edgecolors="black", linewidths=0.5, label=f"{lbl} (n={len(sub_g)})")
    ax_d.set_xlabel("Longitude (°W)")
    ax_d.set_ylabel("Latitude (°N)")
    ax_d.set_title(f"D) EIA-860 Active CONUS Cooling-Pond Fleet (n={len(conus_ponds)} plants)")
    ax_d.grid(alpha=0.25)
    ax_d.legend(fontsize=8)

    fig.suptitle("Exp 4: Real EIA-860/923 + NRC Operational Validation & Cross-Plant Generalization", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig4_path = OUT_DIR / "exp4_eia_validation_and_cross_plant.png"
    fig.savefig(fig4_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "conus_active_cooling_pond_plants": int(len(conus_ponds)),
        "exp4a_rankine_vs_eia923_nrc": exp4a_thermo,
        "exp4b_landsat_vs_eia923_thermometers": exp4b_cross_sensor,
        "exp4c_first_law_prior_all_lakes": exp4c_first_law_all_lakes,
        "exp4c_cross_plant_dresden_with_eia_nrc": exp4c_dresden,
        "figure": str(fig4_path),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run thermal feasibility benchmark suite.")
    parser.add_argument(
        "--suite",
        choices=["exp1", "exp2", "exp3", "exp4", "all"],
        default="all",
        help="Which experiment suite to execute.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUT_DIR / "results.json"
    all_results: Dict[str, object] = {}
    if results_path.exists():
        try:
            all_results = json.loads(results_path.read_text())
        except Exception:
            all_results = {}

    if args.suite in ("exp1", "all"):
        all_results["exp1_2d_synthetic"] = run_exp1_2d_synthetic_cross_resolution(seed=args.seed)
    if args.suite in ("exp2", "all"):
        all_results["exp2_real_landsat"] = run_exp2_real_landsat_cooling_lakes(seed=args.seed)
    if args.suite in ("exp3", "all"):
        all_results["exp3_real_illinois_river"] = run_exp3_real_illinois_river_1d_and_gno(seed=args.seed)
    if args.suite in ("exp4", "all"):
        all_results["exp4_eia_validation_and_cross_plant"] = run_exp4_eia_validation_and_cross_plant(seed=args.seed)

    results_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nSaved complete benchmark metrics to {results_path}")


if __name__ == "__main__":
    main()
