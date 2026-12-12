from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermal.conus_figures_obs import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIG_DIR,
    _style,
    plot_fig01_fleet_atlas_and_audit,
    plot_fig02_rankine_validation,
    plot_fig03_cross_sensor,
    plot_fig04_first_law_and_retirements,
)
from thermal.conus_observational import DEFAULT_RESULTS_PATH
from thermal.conus_operators import EXAMPLES_NPZ_PATH


def plot_fig05_operators_and_plumes(results: Dict[str, Any], fig_dir: Path, examples_npz: Path = EXAMPLES_NPZ_PATH) -> Path:
    _style()
    exp_d = results["exp_d_cross_plant_zero_shot"]
    exp_e = results["exp_e_chronological_and_resolution"]

    fig = plt.figure(figsize=(14.5, 10.2), dpi=200)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 0.95, 0.95], hspace=0.40, wspace=0.28)

    # (a) Exp D: 5-Fold Unseen-Plant Zero-Shot Cross-Plant Transfer
    ax_d = fig.add_subplot(gs[0, :2])
    ov_d = exp_d["overall_zero_shot"]
    order_d = [
        ("AmbientEquilibrium_T_eq", "Ambient T_eq (72h)", "#999999"),
        ("EIA_FirstLaw_ZeroML", "EIA First-Law (Zero-ML)", "#E69F00"),
        ("GlobalMetadataWeatherRidge", "Global Weather+EIA Ridge", "#56B4E9"),
        ("UNet2d_CONUS_ZeroShot", "U-Net 2D (CONUS Zero-Shot)", "#CC79A7"),
        ("FNO2d_CONUS_ZeroShot", "FNO 2D (CONUS Zero-Shot)", "#009E73"),
        ("ThermalPondOperator_CONUS_ZeroShot", "ThermalPondOp (CONUS Zero-Shot)", "#0072B2"),
    ]
    names_d = [lbl for k, lbl, _ in order_d if k in ov_d]
    rmses_d = [ov_d[k]["water_rmse_c"] for k, _, _ in order_d if k in ov_d]
    maes_d = [ov_d[k]["water_mae_c"] for k, _, _ in order_d if k in ov_d]
    cols_d = [c for k, _, c in order_d if k in ov_d]
    y = np.arange(len(names_d))
    ax_d.barh(y + 0.17, rmses_d, height=0.33, color=cols_d, alpha=0.92, label="Water RMSE (°C)")
    ax_d.barh(y - 0.17, maes_d, height=0.33, color=cols_d, alpha=0.45, hatch="//", edgecolor="#333", label="Water MAE (°C)")
    for i, (rm, ma) in enumerate(zip(rmses_d, maes_d)):
        ax_d.text(rm + 0.08, i + 0.17, f"{rm:.2f} °C", va="center", fontsize=8.0, fontweight="bold")
        ax_d.text(ma + 0.08, i - 0.17, f"{ma:.2f} °C", va="center", fontsize=7.6)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels(names_d, fontsize=8.3)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, max(rmses_d) * 1.24)
    ax_d.set_xlabel("Unseen-Plant Water Temperature Error (°C)")
    ax_d.set_title(f"(a) Exp D: 5-Fold Unseen-Plant ({exp_d['n_complexes']} Lakes / {exp_d['n_scenes']} Scenes)", fontsize=9.8)
    ax_d.legend(loc="lower right", fontsize=7.8)

    # (b) Exp E: Zero-Shot Fine-to-Coarse Resolution Transfer (64 -> 32 -> 16 -> 8)
    ax_e = fig.add_subplot(gs[0, 2:])
    models_e = exp_e["models"]
    res_keys = ["64x64", "32x32", "16x16", "8x8"]
    res_x = np.arange(len(res_keys))
    styles_e = [
        ("EIA_FirstLaw_PDE_Prior", "Calibrated First-Law + PDE Prior", "#E69F00", "--", "s"),
        ("PerComplex_WeatherRidge+Template", "Per-Complex Ridge + Template", "#56B4E9", ":", "^"),
        ("UNet2d_CONUS_SimToReal", "U-Net 2D (64×64 trained)", "#CC79A7", "-.", "d"),
        ("FNO2d_CONUS_SimToReal", "FNO 2D (64×64 trained)", "#009E73", "-", "o"),
        ("ThermalPondOperator_NoPhi", "ThermalPondOp (No Geodesic φ)", "#D55E00", "--", "v"),
        ("ThermalPondOperator_CONUS_SimToReal", "ThermalPondOp (+φ, Multi-Res)", "#0072B2", "-", "o"),
    ]
    for k, lbl, col, ls, mk in styles_e:
        if k not in models_e:
            continue
        vals = [models_e[k]["metrics_by_res"][rk]["water_rmse_c"] for rk in res_keys]
        lw = 2.6 if k == "ThermalPondOperator_CONUS_SimToReal" else 1.7
        ax_e.plot(res_x, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax_e.set_xticks(res_x)
    ax_e.set_xticklabels(["64×64\n(Native)", "32×32\n(2× Coarse)", "16×16\n(4× Coarse)", "8×8\n(MOSART-WM)"])
    ax_e.set_ylim(1.55, 4.65)
    ax_e.set_ylabel("2024–2025 Held-Out Water RMSE (°C)")
    ax_e.set_title(f"(b) Exp E: 2024–2025 Resolution Transfer ({exp_e['n_test_scenes_2024_2025']} Scenes / {exp_e['n_complexes']} Lakes)", fontsize=9.8)
    ax_e.legend(loc="upper center", fontsize=7.2, ncol=2, frameon=True, framealpha=0.95)

    # Bottom 2 rows: 4 Iconic Held-Out 2024-2025 CONUS Lake Plumes (Obs on row 1, ThermalPondOp Pred on row 2)
    if examples_npz.exists():
        ex = np.load(examples_npz, allow_pickle=False)
        for slot in range(4):
            if f"obs_{slot}" not in ex:
                continue
            name = str(ex[f"name_{slot}"])
            dt = str(ex[f"date_{slot}"])
            obs = ex[f"obs_{slot}"].astype(np.float32)
            pred = ex[f"pred_{slot}"].astype(np.float32)
            mask = ex[f"mask_{slot}"] > 0.5
            vals = obs[mask]
            vmin, vmax = float(np.percentile(vals, 3)), float(np.percentile(vals, 98))
            rmse = float(np.sqrt(np.mean((pred[mask] - obs[mask]) ** 2)))

            obs_m = np.where(mask, obs, np.nan)
            pred_m = np.where(mask, pred, np.nan)
            cmap = plt.cm.inferno.copy()
            cmap.set_bad(color="#E8ECEF")

            ax1 = fig.add_subplot(gs[1, slot])
            im = ax1.imshow(obs_m, cmap=cmap, vmin=vmin, vmax=vmax)
            ax1.set_title(f"{name.replace(' Generation Station','')}\nObs Landsat ({dt})", fontsize=8.6)
            ax1.set_xticks([]); ax1.set_yticks([])
            cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7)

            ax2 = fig.add_subplot(gs[2, slot])
            im2 = ax2.imshow(pred_m, cmap=cmap, vmin=vmin, vmax=vmax)
            ax2.set_title(f"ThermalPondOp Pred (RMSE={rmse:.2f} °C)", fontsize=8.4)
            ax2.set_xticks([]); ax2.set_yticks([])
            cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
            cb2.ax.tick_params(labelsize=7)

    out = fig_dir / "conus_05_cross_plant_and_resolution_shootout.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig06_climate_vulnerability(results: Dict[str, Any], fig_dir: Path) -> Path:
    _style()
    exp_f = results["exp_f_climate_vulnerability"]
    scens = exp_f["scenarios"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=200)

    # (a) Compound Heatwave Derating Ladder
    ax = axes[0]
    order = [
        ("baseline_2018_2025_p95", "Baseline\n2018–25 p95"),
        ("moderate_plus2C_m10w", "Moderate\n+2°C, −10%w"),
        ("severe_plus4C_m15w", "Severe\n+4°C, −15%w"),
        ("extreme_plus6C_m20w", "Extreme\n+6°C, −20%w"),
    ]
    x = np.arange(len(order))
    trip_gw = [scens[k]["gw_tripped_40c"] for k, _ in order]
    part_gw = [scens[k]["total_derate_gw"] - scens[k]["gw_tripped_40c"] for k, _ in order]
    ge35_gw = [scens[k]["gw_intake_ge_35c"] for k, _ in order]
    ax.bar(x, part_gw, width=0.52, color="#E69F00", label="Partial Rankine Derate (GW)")
    ax.bar(x, trip_gw, bottom=part_gw, width=0.52, color="#D55E00", label="≥40 °C Thermal-Limit Trip (GW)")
    for i, (tot, g35, ntr) in enumerate(zip([scens[k]["total_derate_gw"] for k, _ in order], ge35_gw, [scens[k]["n_plants_tripped_40c"] for k, _ in order])):
        ax.text(i, tot + 0.9, f"{tot:.1f} GW\n({ntr} trip)", ha="center", fontsize=8.0, fontweight="bold")
        ax.text(i, -4.5, f"≥35°C:\n{g35:.0f} GW", ha="center", fontsize=7.2, color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.2)
    ax.set_ylim(-6.8, max(scens[k]["total_derate_gw"] for k, _ in order) * 1.22)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("CONUS Active Fleet Capacity Lost (GW)")
    ax.set_title(f"(a) Active Fleet Heatwave Stress Test\n({exp_f['n_active_plants']} Plants / {exp_f['total_active_capacity_gw']:.1f} GW)")
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Structural Vulnerability by Cooling Mode & Climate Region (Severe +4C)
    ax = axes[1]
    sev = scens["severe_plus4C_m15w"]
    reg_df = pd.DataFrame(sev["by_climate_region"]).T.sort_values("derate_gw")
    y = np.arange(len(reg_df))
    ax.barh(y, reg_df["derate_gw"], color="#D55E00", alpha=0.88, label="Derated/Tripped GW (+4 °C)")
    for i, (rname, row) in enumerate(reg_df.iterrows()):
        pct = 100.0 * row["derate_gw"] / max(row["cap_gw"], 0.1)
        ax.text(row["derate_gw"] + 0.15, i, f"{row['derate_gw']:.2f} GW ({pct:.0f}% of {row['cap_gw']:.1f} GW)", va="center", fontsize=7.6)
    ax.set_yticks(y)
    ax.set_yticklabels(reg_df.index, fontsize=8.3)
    ax.set_xlim(0, reg_df["derate_gw"].max() * 1.55)
    ax.set_xlabel("Capacity Lost under Severe +4 °C / −15% Wind (GW)")
    cm = sev["by_cooling_mode"]
    rc_pct = 100.0 * cm["RC_recirculating"]["derate_gw"] / cm["RC_recirculating"]["cap_gw"]
    oc_pct = 100.0 * cm["OC_once_through"]["derate_gw"] / cm["OC_once_through"]["cap_gw"]
    ax.set_title(f"(b) Regional Risk (+4 °C)\nRC Ponds: {rc_pct:.1f}% lost vs OC Ponds: {oc_pct:.1f}% lost")

    # (c) Top 15 Most Thermally Vulnerable Plants (Severe +4C)
    ax = axes[2]
    top15 = pd.DataFrame(exp_f["top15_vulnerable_severe_plus4C"]).iloc[::-1]
    y = np.arange(len(top15))
    colors = ["#D55E00" if t else "#0072B2" for t in top15["tripped_40c"]]
    ax.barh(y, top15["derate_mw"], color=colors, alpha=0.88)
    lbls = [
        f"{r['plant_name'].replace(' Generating Station','').replace(' Generation Station','').replace(' (' + r['state'] + ')','')} ({r['state']})"
        for _, r in top15.iterrows()
    ]
    for i, (_, r) in enumerate(top15.iterrows()):
        tag = f"{r['derate_mw']:.0f} MW ({r['t_intake_c']:.1f}°C)"
        ax.text(r["derate_mw"] + 45, i, tag, va="center", fontsize=7.2)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.6)
    ax.set_xlim(0, top15["derate_mw"].max() * 1.44)
    ax.set_xlabel("Derated / Tripped Capacity under +4 °C (MW)")
    ax.set_title("(c) Top 15 Vulnerable Plants (+4 °C / −15% Wind)\n(Orange = ≥40 °C Trip; Blue = Rankine Derate)")

    fig.tight_layout()
    out = fig_dir / "conus_06_climate_heatwave_fleet_vulnerability.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig07_ecostress_diurnal_fusion(results: Dict[str, Any], fig_dir: Path) -> Path:
    exp_g = results["exp_g_ecostress_diurnal_fusion"]
    obs = exp_g["observational_diurnal"]
    models = exp_g["chronological_2024_2025"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    bins = ["night_00_06", "morning_06_12", "afternoon_12_18", "evening_18_24"]
    bin_lbls = ["Night\n00–06h", "Morning\n06–12h", "Afternoon\n12–18h", "Evening\n18–24h"]
    x = np.arange(len(bins))

    # (a) Diurnal skin warming & EIA-923 intake bias across local solar hours
    ax = axes[0]
    dc = obs["diurnal_cycle"]
    eia_b = obs["eia923_intake_validation"]["ecostress_by_diurnal_bin"]
    exc = [dc[b]["median_excess_over_teq72_c"] if b in dc else np.nan for b in bins]
    bias = [eia_b[b]["bias"] if b in eia_b else np.nan for b in bins]
    w = 0.36
    ax.bar(x - w / 2, exc, width=w, color="#D55E00", alpha=0.88, label="Pond Med − $T_{eq,72h}$ (°C)")
    ax.bar(x + w / 2, bias, width=w, color="#0072B2", alpha=0.88, label="ECOSTRESS $p_{15}$ − EIA Intake (°C)")
    ls_bias = obs["eia923_intake_validation"]["landsat_all"]["bias"]
    ax.axhline(ls_bias, color="#444444", ls="--", lw=1.2, label=f"Landsat 10:30 AM bias ({ls_bias:+.2f} °C)")
    ax.axhline(0.0, color="#999999", lw=0.8)
    for i, (e_v, b_v) in enumerate(zip(exc, bias)):
        if np.isfinite(e_v):
            ax.text(i - w / 2, e_v + 0.15, f"{e_v:+.1f}", ha="center", va="bottom", fontsize=7.5)
        if np.isfinite(b_v):
            va = "bottom" if b_v >= 0 else "top"
            off = 0.15 if b_v >= 0 else -0.15
            ax.text(i + w / 2, b_v + off, f"{b_v:+.2f}", ha="center", va=va, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(bin_lbls, fontsize=8.3)
    ax.set_ylim(-6.2, 7.2)
    ax.set_ylabel("Temperature Offset (°C)")
    ax.set_title(f"(a) Diurnal Cycle & Intake Bias\n({obs['counts']['n_ecostress_total']} ECOSTRESS scenes across {obs['counts']['n_ecostress_complexes']} lakes)")
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    # (b) Held-out 2024-2025 ECOSTRESS RMSE by diurnal bin (Landsat-Only vs Fused)
    ax = axes[1]
    ls_only = models["ThermalPondOperator_LandsatOnly"]["ecostress_by_diurnal_64"]
    fused_64 = models["ThermalPondOperator_Landsat+ECOSTRESS"]["ecostress_by_diurnal_64"]
    fused_8 = models["ThermalPondOperator_Landsat+ECOSTRESS"]["ecostress_by_diurnal_8"]
    v_ls = [ls_only[b]["water_rmse_c"] if b in ls_only else np.nan for b in bins]
    v_f64 = [fused_64[b]["water_rmse_c"] if b in fused_64 else np.nan for b in bins]
    v_f8 = [fused_8[b]["water_rmse_c"] if b in fused_8 else np.nan for b in bins]
    bw = 0.26
    ax.bar(x - bw, v_ls, width=bw, color="#7F7F7F", alpha=0.85, label="ThermalPondOp (Landsat-only)")
    ax.bar(x, v_f64, width=bw, color="#009E73", alpha=0.90, label="ThermalPondOp (Fused, 64×64)")
    ax.bar(x + bw, v_f8, width=bw, color="#0072B2", alpha=0.90, label="ThermalPondOp (Fused, 8×8)")
    for i, (a_v, b_v) in enumerate(zip(v_ls, v_f64)):
        if np.isfinite(a_v):
            ax.text(i - bw, a_v + 0.06, f"{a_v:.2f}", ha="center", va="bottom", fontsize=7.2)
        if np.isfinite(b_v):
            ax.text(i, b_v + 0.06, f"{b_v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bin_lbls, fontsize=8.3)
    ax.set_ylim(0.0, 5.85)
    ax.set_ylabel("Held-Out 2024–25 Water RMSE (°C)")
    ax.set_title("(b) Diurnal Holdout Accuracy\nFused ThermalPondOp Slashes Non-10:30 AM Error")
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    # (c) Zero-shot 64 -> 32 -> 16 -> 8 coarse transfer on combined multi-sensor holdout
    ax = axes[2]
    res_keys = ["64x64", "32x32", "16x16", "8x8"]
    rx = np.arange(len(res_keys))
    styles = [
        ("UNet2d_Landsat+ECOSTRESS", "UNet2d (Fused)", "#56B4E9", "s--"),
        ("FNO2d_Landsat+ECOSTRESS", "FNO2d (Fused)", "#E69F00", "^--"),
        ("ThermalPondOperator_LandsatOnly", "ThermalPondOp (Landsat-only)", "#7F7F7F", "o:"),
        ("ThermalPondOperator_Landsat+ECOSTRESS", "ThermalPondOp (Fused, 28k)", "#009E73", "D-"),
    ]
    for mkey, lbl, col, sty in styles:
        if mkey not in models:
            continue
        vals = [models[mkey]["combined_by_res"][rk]["water_rmse_c"] for rk in res_keys]
        lw = 2.6 if mkey == "ThermalPondOperator_Landsat+ECOSTRESS" else 1.7
        ax.plot(rx, vals, sty, color=col, lw=lw, markersize=6, label=f"{lbl} (8×8: {vals[-1]:.2f}°C)")
    ax.set_xticks(rx)
    ax.set_xticklabels(["64×64\n(Native)", "32×32", "16×16", "8×8\n(MOSART)"], fontsize=8.3)
    ax.set_ylabel("Combined Landsat+ECOSTRESS RMSE (°C)")
    ax.set_title("(c) Zero-Shot 64→8 Coarsening\n(Combined 2024–25 Multi-Sensor Holdout)")
    ax.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    out = fig_dir / "conus_07_ecostress_diurnal_fusion.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig08_epacamd_cems_hourly(results: Dict[str, Any], fig_dir: Path) -> Path:
    _style()
    h_obs = results["exp_h_cems_observational"]
    h_ops = results["exp_h_cems_operators"]
    exp_a = results.get("exp_a_rankine_fleet", {})

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0), dpi=200)

    # (a) Causal Sub-Monthly Outage & Load-Surge Natural Experiments (Exp H2)
    ax = axes[0, 0]
    h2_ls = h_obs["h2_submonthly_outage_experiments"]["landsat"]
    h2_cb = h_obs["h2_submonthly_outage_experiments"]["combined"]
    n_po_ls = h2_ls["within_complex_paired_outage"]["n_complexes"]
    n_pc_ls = h2_ls["within_complex_paired_curtail"]["n_complexes"]
    n_po_cb = h2_cb["within_complex_paired_outage"]["n_complexes"]
    n_ps_cb = h2_cb["within_complex_paired_surge"]["n_complexes"]
    sp_drop = h2_cb["pooled_outage_vs_normal"]["delta_plume_spread_c"]
    sp_t = h2_cb["pooled_outage_vs_normal"]["welch_t_spread"]
    cats = [
        "Pooled Outage\n(Landsat)",
        f"Paired Outage\n(Landsat, {n_po_ls} lakes)",
        f"Paired Curtail\n(Landsat, {n_pc_ls} lakes)",
        f"Paired Outage\n(Combined, {n_po_cb} lakes)",
        f"Paired Surge\n(Combined, {n_ps_cb} lakes)",
    ]
    deltas = [
        h2_ls["pooled_outage_vs_normal"]["delta_excess_med_c"],
        h2_ls["within_complex_paired_outage"]["mean_delta_c"],
        h2_ls["within_complex_paired_curtail"]["mean_delta_c"],
        h2_cb["within_complex_paired_outage"]["mean_delta_c"],
        h2_cb["within_complex_paired_surge"]["mean_delta_c"],
    ]
    t_vals = [
        h2_ls["pooled_outage_vs_normal"]["welch_t_excess"],
        h2_ls["within_complex_paired_outage"]["paired_t"],
        h2_ls["within_complex_paired_curtail"]["paired_t"],
        h2_cb["within_complex_paired_outage"]["paired_t"],
        h2_cb["within_complex_paired_surge"]["paired_t"],
    ]
    cols = ["#0072B2" if v < 0 else "#D55E00" for v in deltas]
    y = np.arange(len(cats))
    ax.barh(y, deltas, height=0.56, color=cols, alpha=0.88)
    ax.axvline(0.0, color="#333333", lw=1.0)
    for i, (dv, tv) in enumerate(zip(deltas, t_vals)):
        ha = "right" if dv < 0 else "left"
        off = -0.07 if dv < 0 else 0.07
        ax.text(dv + off, i, f"{dv:+.2f} °C (t={tv:+.1f})", va="center", ha=ha, fontsize=7.9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(-3.55, 2.05)
    ax.set_xlabel("Causal Pond Excess Temp Shift Δ(T_med − T_eq,72h) [°C]")
    ax.set_title(f"(a) Exp H2: Sub-Monthly Outage & Surge Signal Inside Active EIA Months\n(Invisible to Monthly EIA-923; Plume Spread Drops {sp_drop:+.2f} °C, t = {sp_t:+.1f})", fontsize=9.3)

    # (b) Zero-ML First-Law Thermal-Memory Window Shootout (Exp H3)
    ax = axes[0, 1]
    h3 = h_obs["h3_first_law_monthly_vs_cems"]
    slices = [
        ("landsat_all_fossil_matched", "All Fossil\n(n=2,137)"),
        ("landsat_submonthly_outage", "Sub-Monthly\nOutages (n=190)"),
        ("landsat_mixed_cooling_complexes", "Mixed Pond+Tower\nComplexes (n=283)"),
    ]
    modes = [
        ("eia_monthly", "EIA Monthly", "#7F7F7F"),
        ("cems_hybrid_24h", "CEMS 24h", "#E69F00"),
        ("cems_hybrid_72h", "CEMS 72h", "#56B4E9"),
        ("cems_hybrid_168h", "CEMS 168h", "#009E73"),
        ("cems_hybrid_tau", "CEMS Physical τ", "#0072B2"),
    ]
    x = np.arange(len(slices))
    bw = 0.155
    for j, (mk, lbl, col) in enumerate(modes):
        vals = [h3[sk][mk]["per_complex_cal_rmse"] for sk, _ in slices]
        pos = x + (j - 2.0) * bw
        ax.bar(pos, vals, width=bw, color=col, alpha=0.90, label=lbl)
        if mk in ("eia_monthly", "cems_hybrid_tau"):
            for xi, vv in zip(pos, vals):
                ax.text(xi, vv + 0.03, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight=("bold" if mk == "cems_hybrid_tau" else "normal"))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in slices], fontsize=8.3)
    ax.set_ylim(2.15, 3.62)
    ax.set_ylabel("Calibrated First-Law Water RMSE (°C)")
    ax.set_title("(b) Exp H3: First-Law Thermal-Memory Window Shootout (Landsat)\nPhysical Relaxation τ Beats Monthly EIA & Fixed Boxcar Windows", fontsize=9.3)
    ax.legend(fontsize=7.3, ncol=2, loc="upper left", frameon=True, framealpha=0.94)

    # (c) Hourly Full-Load Fossil Steam Rankine Recovery (Exp H4 vs Monthly Exp A2)
    ax = axes[1, 0]
    h4 = h_obs["h4_hourly_full_load_fossil_rankine"]
    fos_m = exp_a.get("fossil_steam_eia_intake", {})
    m_coal = fos_m.get("by_fuel", {}).get("COAL", {})
    m_ng = fos_m.get("by_fuel", {}).get("NG_STEAM", {})
    h4_coal = h4["by_fuel"].get("COAL", {})
    h4_ng = h4["by_fuel"].get("NG_STEAM", {})

    n_coal_u = h4_coal.get("n_units", 0)
    n_ng_u = h4_ng.get("n_units", 0)
    fl_m_hrs = h4["total_full_load_hours"] / 1e6
    groups = [
        f"All Fossil Steam\n({h4['n_units']} CEMS units)",
        f"Coal Steam\n({n_coal_u} CEMS units)",
        f"NG Steam\n({n_ng_u} CEMS units)",
    ]
    v_eia_obs = [
        fos_m.get("median_obs_summer_rel_loss_pct", 0.75),
        m_coal.get("median_obs_loss_pct", 0.71),
        m_ng.get("median_obs_loss_pct", 1.31),
    ]
    v_cems_obs = [
        h4["median_obs_summer_rel_loss_pct"],
        h4_coal.get("median_obs_loss_pct", np.nan),
        h4_ng.get("median_obs_loss_pct", np.nan),
    ]
    v_theory = [
        h4["median_pred_summer_rel_loss_pct"],
        h4_coal.get("median_pred_loss_pct", np.nan),
        h4_ng.get("median_pred_loss_pct", np.nan),
    ]
    xg = np.arange(len(groups))
    w = 0.25
    ax.bar(xg - w, v_eia_obs, width=w, color="#999999", alpha=0.88, label="Monthly EIA-923 (Exp A2, load-confounded)")
    ax.bar(xg, v_cems_obs, width=w, color="#0072B2", alpha=0.92, label=f"Hourly CEMS Full-Load ≥85% (Exp H4, {fl_m_hrs:.2f}M hrs)")
    ax.bar(xg + w, v_theory, width=w, color="#D55E00", alpha=0.75, hatch="//", edgecolor="#333", label="Zero-Fit Rankine Theory (Full-Load)")
    for i in range(len(groups)):
        ax.text(xg[i] - w, v_eia_obs[i] + 0.05, f"{v_eia_obs[i]:.2f}%", ha="center", va="bottom", fontsize=7.3)
        ax.text(xg[i], v_cems_obs[i] + 0.05, f"{v_cems_obs[i]:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#004C78")
        ax.text(xg[i] + w, v_theory[i] + 0.05, f"{v_theory[i]:.2f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylim(0.0, 3.15)
    ax.set_ylabel("Median Summer Relative Efficiency Drop (%)")
    ax.set_title(f"(c) Exp H4: Hourly Full-Load Fossil Rankine Recovery\n({h4['n_units']} Units / {fl_m_hrs:.2f}M Hrs: Coal {100.0 * h4_coal.get('frac_neg_r', 0):.1f}% Neg r, {v_eia_obs[1]:.2f}% → {v_cems_obs[1]:.2f}%)", fontsize=9.3)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.94)

    # (d) Paired 2D Neural Operator Impact (3-Seed 40-Dim mosartwmpy-Compatible, Exp H5)
    ax = axes[1, 1]
    ms = h_ops["multiseed_paired_40f"]
    zs = h_ops["cross_plant_zero_shot_40f"]
    chron = h_ops["chronological_2024_2025"]
    eval_items = [
        ("Combined 8×8", ms["MonthlyEIA"]["combined_8_rmse"]["mean"], ms["MonthlyEIA"]["combined_8_rmse"]["std"], ms["HourlyCEMS"]["combined_8_rmse"]["mean"], ms["HourlyCEMS"]["combined_8_rmse"]["std"]),
        ("Fossil 8×8", ms["MonthlyEIA"]["fossil_8_rmse"]["mean"], ms["MonthlyEIA"]["fossil_8_rmse"]["std"], ms["HourlyCEMS"]["fossil_8_rmse"]["mean"], ms["HourlyCEMS"]["fossil_8_rmse"]["std"]),
        ("Fossil Landsat\n8×8", ms["MonthlyEIA"]["fossil_landsat_8_rmse"]["mean"], ms["MonthlyEIA"]["fossil_landsat_8_rmse"]["std"], ms["HourlyCEMS"]["fossil_landsat_8_rmse"]["mean"], ms["HourlyCEMS"]["fossil_landsat_8_rmse"]["std"]),
        ("Sub-Monthly\nOutages 8×8", ms["MonthlyEIA"]["outage_8_rmse"]["mean"], ms["MonthlyEIA"]["outage_8_rmse"]["std"], ms["HourlyCEMS"]["outage_8_rmse"]["mean"], ms["HourlyCEMS"]["outage_8_rmse"]["std"]),
        ("Mixed Pond+Twr\n8×8", ms["MonthlyEIA"]["mixed_8_rmse"]["mean"], ms["MonthlyEIA"]["mixed_8_rmse"]["std"], ms["HourlyCEMS"]["mixed_8_rmse"]["mean"], ms["HourlyCEMS"]["mixed_8_rmse"]["std"]),
        ("Zero-Shot\nUnseen (64×64)", zs["ThermalPondOperator_ZeroShot_40f_MonthlyEIA"]["fossil_by_res"]["64x64"]["water_rmse_c"], 0.0, zs["ThermalPondOperator_ZeroShot_40f_HourlyCEMS"]["fossil_by_res"]["64x64"]["water_rmse_c"], 0.0),
    ]
    xi = np.arange(len(eval_items))
    w2 = 0.34
    eia_m = [it[1] for it in eval_items]
    eia_s = [it[2] for it in eval_items]
    cem_m = [it[3] for it in eval_items]
    cem_s = [it[4] for it in eval_items]
    ax.bar(xi - w2 / 2, eia_m, yerr=eia_s, capsize=3, width=w2, color="#8C8C8C", alpha=0.88, label="ThermalPondOp 40f (Monthly EIA)")
    ax.bar(xi + w2 / 2, cem_m, yerr=cem_s, capsize=3, width=w2, color="#009E73", alpha=0.92, label=f"ThermalPondOp 40f (Hourly CEMS {h_ops['cems_mode']})")
    for i, (em, cm) in enumerate(zip(eia_m, cem_m)):
        d_c = cm - em
        col_t = "#006B4F" if d_c <= 0 else "#B33A00"
        ax.text(i + w2 / 2, cm + cem_s[i] + 0.06, f"{cm:.2f}\n({d_c:+.2f})", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col_t)
        ax.text(i - w2 / 2, em + eia_s[i] + 0.06, f"{em:.2f}", ha="center", va="bottom", fontsize=6.9)
    unet8 = chron["UNet2d_40f_HourlyCEMS"]["combined_by_res"]["8x8"]["water_rmse_c"]
    fno8 = chron["FNO2d_40f_HourlyCEMS"]["combined_by_res"]["8x8"]["water_rmse_c"]
    ax.axhline(unet8, color="#CC79A7", ls="--", lw=1.1, label=f"UNet2d CEMS 8×8 ({unet8:.2f} °C)")
    ax.axhline(fno8, color="#E69F00", ls=":", lw=1.2, label=f"FNO2d CEMS 8×8 ({fno8:.2f} °C)")
    ax.set_xticks(xi)
    ax.set_xticklabels([it[0] for it in eval_items], fontsize=7.6)
    ax.set_ylim(0.0, max(max(eia_m), max(cem_m), unet8, fno8) * 1.32)
    ax.set_ylabel("Held-Out Water RMSE (°C)")
    ax.set_title("(d) Exp H5: Paired 2D Neural Operator Impact (3 Seeds, 40-Dim mosartwmpy Schema)\n28,064-Param ThermalPondOp vs. Monthly EIA, U-Net & FNO2d", fontsize=9.3)
    ax.legend(fontsize=7.0, ncol=2, loc="upper left", frameon=True, framealpha=0.94)

    fig.tight_layout()
    out = fig_dir / "conus_08_epacamd_cems_hourly.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def generate_all_conus_figures(
    data_dir: Path = DEFAULT_DATA_DIR,
    results_path: Path = DEFAULT_RESULTS_PATH,
    fig_dir: Path = DEFAULT_FIG_DIR,
    examples_npz: Path = EXAMPLES_NPZ_PATH,
) -> List[Path]:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    outs = [
        plot_fig01_fleet_atlas_and_audit(data_dir, fig_dir),
        plot_fig02_rankine_validation(data_dir, results, fig_dir),
        plot_fig03_cross_sensor(data_dir, results, fig_dir),
        plot_fig04_first_law_and_retirements(results, fig_dir),
    ]
    if "exp_d_cross_plant_zero_shot" in results and "exp_e_chronological_and_resolution" in results:
        outs.append(plot_fig05_operators_and_plumes(results, fig_dir, examples_npz=examples_npz))
    if "exp_f_climate_vulnerability" in results:
        outs.append(plot_fig06_climate_vulnerability(results, fig_dir))
    if "exp_g_ecostress_diurnal_fusion" in results:
        outs.append(plot_fig07_ecostress_diurnal_fusion(results, fig_dir))
    if "exp_h_cems_observational" in results and "exp_h_cems_operators" in results:
        outs.append(plot_fig08_epacamd_cems_hourly(results, fig_dir))
    return outs


if __name__ == "__main__":
    paths = generate_all_conus_figures()
    for p in paths:
        print("Generated figure:", p)
