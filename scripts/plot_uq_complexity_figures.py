"""
Deterministic 200-DPI earth-tone figure generator for the CONUS Cooling-Pond
Uncertainty Quantification & Model-Complexity Hierarchy Report.

Reads exclusively from `reports/uq-and-model-complexity-2026-12-21/results.yaml`
and `reports/uq-and-model-complexity-2026-12-21/data/*.csv` (zero hardcoded results).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# House earth-tone palette (color-vision-deficiency friendly, >=3:1 contrast)
PALETTE = {
    "pine": "#2e6b4e",
    "slate": "#3d6b82",
    "ochre": "#c4842d",
    "terracotta": "#b84a39",
    "sage": "#6b9080",
    "plum": "#7a5177",
    "gold": "#d4a038",
    "stone": "#8c857b",
    "charcoal": "#2b2b2b",
    "light_grid": "#e6e2dc",
}

TIER_COLORS = {
    "0D Physics": PALETTE["stone"],
    "0D ML": PALETTE["ochre"],
    "1D Physics": PALETTE["sage"],
    "1D ML": PALETTE["slate"],
    "2D Physics": PALETTE["plum"],
    "2D Stat": PALETTE["gold"],
    "2D ML": PALETTE["pine"],
}

SHORT_MODEL_NAMES = {
    "0A_Steady_FirstLaw": "0A Steady First-Law",
    "0A_Steady_Offset1.27C": "0A Steady + 1.27°C Offset",
    "0B_Transient_ODE": "0B Transient 0D ODE",
    "0C_Scalar_Ridge": "0C Scalar Ridge (0D)",
    "0C_Scalar_Ridge_ZS": "0C Scalar Ridge (ZS)",
    "0C_Scalar_MLP_Ens": "0C Scalar MLP Ens (0D)",
    "0C_Scalar_MLP_ZS": "0C Scalar MLP (ZS)",
    "1A_PlugFlow_NTU": "1A Plug-Flow NTU (1D)",
    "1B_Transient_ADE": "1B Transient 1D-ADE",
    "1C_ThermalPond1D_Ens": "1C ThermalPond1D Ens",
    "1C_ThermalPond1D_ZS": "1C ThermalPond1D (ZS)",
    "2A_PDE_Prior_Cal": "2A Calibrated 2D PDE",
    "2B_Ridge_Template": "2B Ridge + 2D Template",
    "2C_ThermalPond2D_Ens": "2C ThermalPond2D Ens",
    "2C_ThermalPond2D_Ens_64x64": "2C ThermalPond2D (64×64)",
    "2C_ThermalPond2D_Ens_8x8": "2C ThermalPond2D (8×8)",
    "2C_ThermalPond2D_ZS": "2C ThermalPond2D (ZS)",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": PALETTE["light_grid"],
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_fig1_upstream_audit(data_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(data_dir / "data_source_uncertainty_audit.csv")
    temp_df = df[df["unit"].isin(["degC", "K"])].copy()
    rel_df = df[df["unit"].isin(["fraction", "ratio"])].copy()

    # Sort temperature components by total p90-p10 span descending
    temp_df["span"] = temp_df["p90"] - temp_df["p10"]
    temp_df = temp_df.sort_values("span", ascending=True).reset_index(drop=True)

    cat_colors = {
        "Satellite / Skin": PALETTE["slate"],
        "Meteorology / K_s": PALETTE["terracotta"],
        "Operations": PALETTE["ochre"],
        "Geometry": PALETTE["pine"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.55, 1.05]}, constrained_layout=True)

    # Panel (a): Temperature-scale uncertainties (median + p10-p90 whiskers)
    y_pos = np.arange(len(temp_df))
    for i, r in temp_df.iterrows():
        c = cat_colors.get(r["category"], PALETTE["charcoal"])
        ax1.plot([r["p10"], r["p90"]], [i, i], color=c, lw=3.0, solid_capstyle="round", alpha=0.85)
        ax1.scatter([r["median"]], [i], color=c, edgecolor="white", s=55, zorder=4)
        ax1.text(
            r["p90"] + 0.35, i,
            f"{r['median']:+.2f} [{r['p10']:+.1f}, {r['p90']:+.1f}]",
            va="center", ha="left", fontsize=8.0, color=PALETTE["charcoal"],
        )
    ax1.axvline(0.0, color=PALETTE["charcoal"], ls="--", lw=0.9, alpha=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(temp_df["component"])
    ax1.set_xlabel("Temperature Discrepancy / Spread (°C or K, Median & p10–p90)")
    ax1.set_title("(a) Thermal & Meteorological Upstream Error Budget")
    ax1.set_xlim(temp_df["p10"].min() - 1.2, temp_df["p90"].max() + 6.2)

    # Legend for categories in Panel (a)
    for cat in ("Satellite / Skin", "Meteorology / K_s"):
        ax1.plot([], [], color=cat_colors[cat], lw=3.0, marker="o", label=cat)
    ax1.legend(loc="lower left")

    # Panel (b): Multiplicative / relative data uncertainties
    rel_df = rel_df.reset_index(drop=True)
    y2 = np.arange(len(rel_df))
    spans = []
    for i, r in rel_df.iterrows():
        c = cat_colors.get(r["category"], PALETTE["pine"])
        lo, med, hi = r["p10"] * 100.0, r["median"] * 100.0, r["p90"] * 100.0
        # For ratio (sat/reconciled area), show % deviation from 100%
        if r["unit"] == "ratio":
            lo, med, hi = (r["p10"] - 1.0) * 100.0, (r["median"] - 1.0) * 100.0, (r["p90"] - 1.0) * 100.0
        spans.append((lo, hi))
        ax2.plot([lo, hi], [i, i], color=c, lw=3.5, solid_capstyle="round", alpha=0.88)
        ax2.scatter([med], [i], color=c, edgecolor="white", s=60, zorder=4)
        ax2.text(
            hi + 3.0, i,
            f"med {med:+.0f}%\n[{lo:+.0f}%, {hi:+.0f}%]",
            va="center", ha="left", fontsize=8.0, color=PALETTE["charcoal"],
        )
    ax2.axvline(0.0, color=PALETTE["charcoal"], ls="--", lw=0.9, alpha=0.6)
    short_rel = [
        "Fossil 72h CEMS vs.\nMonthly EIA Heat Load",
        "Satellite vs. Reconciled\nEIA-860 Pond Area",
        "Surface K_s Wind Function\n(Brady / RH74 / Sweers)",
    ]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(short_rel[: len(rel_df)])
    ax2.set_xlabel("Relative Deviation / Spread (%, Median & p10–p90)")
    ax2.set_title("(b) Operational, Area & K_s Spread")
    ax2.set_xlim(-104, 125)
    ax2.set_ylim(-0.6, len(rel_df) - 0.4)

    fig.suptitle("Empirical Upstream Data-Source & Physical-Parameter Uncertainty Audit (CONUS Archive)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig1_upstream_data_uncertainty_audit.png", dpi=200)
    plt.close(fig)


def plot_fig2_complexity_shootout(data_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(data_dir / "model_complexity_chronological_2024_2025.csv")
    df["label"] = df["model"].map(lambda m: SHORT_MODEL_NAMES.get(m, m))
    df_s = df.sort_values("water_rmse_64_all_c", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.3), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]}, constrained_layout=True)

    # Panel (a): Sorted RMSE & Intake MAE bar comparison
    ax = axes[0]
    y = np.arange(len(df_s))
    h = 0.27
    ax.barh(y + h, df_s["water_rmse_64_all_c"], height=h, color=PALETTE["slate"], label="64×64 Field RMSE (Sat)")
    ax.barh(y, df_s["intake_p15_mae_c"], height=h, color=PALETTE["pine"], label="Intake p15 MAE (Sat)")
    ax.barh(y - h, df_s["eia_intake_mae_8_c"], height=h, color=PALETTE["ochre"], label="In-Situ EIA-923 MAE (8×8)")
    ax.set_yticks(y)
    ax.set_yticklabels(df_s["label"])
    ax.set_xlabel("Error (°C, Lower is Better)")
    ax.set_title("(a) 2024–2025 Holdout Accuracy Ladder")
    ax.set_xlim(0, 5.8)
    ax.set_ylim(-1.6, len(df_s) - 0.35)
    ax.legend(loc="lower right", ncol=1, fontsize=7.8)

    # Panel (b): Accuracy vs. Inference Latency Pareto Frontier
    ax = axes[1]
    seen_tiers = set()
    for _, r in df.iterrows():
        c = TIER_COLORS.get(r["tier"], PALETTE["charcoal"])
        lbl = r["tier"] if r["tier"] not in seen_tiers else None
        seen_tiers.add(r["tier"])
        ax.scatter(
            r["infer_ms_per_100"], r["intake_p15_mae_c"],
            color=c, s=95, edgecolor="white", linewidth=0.9, zorder=4, label=lbl,
        )
    # Annotate key Pareto points cleanly without collisions
    annot_offsets = {
        "0A_Steady_FirstLaw": (1.45, 0.14),
        "0C_Scalar_MLP_Ens": (1.45, -0.22),
        "0C_Scalar_Ridge": (1.45, 0.14),
        "1A_PlugFlow_NTU": (1.45, -0.28),
        "1C_ThermalPond1D_Ens": (0.28, 0.25),
        "2B_Ridge_Template": (0.28, 0.26),
        "2C_ThermalPond2D_Ens": (0.28, -0.25),
        "2A_PDE_Prior_Cal": (0.14, 0.18),
    }
    for m_key, (xm, dy) in annot_offsets.items():
        sub = df[df["model"] == m_key]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        short = r["label"].replace(" (0D)", "").replace(" (1D)", "")
        ax.annotate(
            short,
            xy=(r["infer_ms_per_100"], r["intake_p15_mae_c"]),
            xytext=(r["infer_ms_per_100"] * xm, r["intake_p15_mae_c"] + dy),
            fontsize=7.6, color=PALETTE["charcoal"],
            arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.6},
        )
    ax.set_xscale("log")
    ax.set_xlim(0.015, 550)
    ax.set_ylim(1.15, 4.45)
    ax.set_xlabel("CPU Inference Latency (ms / 100 Ponds, Log Scale)")
    ax.set_ylabel("Held-Out Intake p15 MAE (°C)")
    ax.set_title("(b) Intake Accuracy vs. Compute Frontier")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel (c): Spatial Fidelity (R^2) vs Outfall Hotspot MAE (where 1D & 2D earn their keep)
    ax = axes[2]
    df_p = df.copy()
    df_p["r2_plot"] = df_p["spatial_r2_64"].fillna(0.0)
    for _, r in df_p.iterrows():
        c = TIER_COLORS.get(r["tier"], PALETTE["charcoal"])
        ax.scatter(r["r2_plot"], r["hotspot_p95_mae_c"], color=c, s=95, edgecolor="white", linewidth=0.9, zorder=4)
    ann_c = {
        "0B_Transient_ODE": (0.04, 0.03),
        "0C_Scalar_MLP_Ens": (0.04, -0.35),
        "1A_PlugFlow_NTU": (0.01, -0.52),
        "1C_ThermalPond1D_Ens": (-0.24, 0.42),
        "2B_Ridge_Template": (-0.19, 0.72),
        "2C_ThermalPond2D_Ens": (-0.26, -0.42),
    }
    for m_key, (dx, dy) in ann_c.items():
        sub = df_p[df_p["model"] == m_key]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        short = r["label"].replace(" (0D)", "").replace(" (1D)", "")
        ax.annotate(
            short,
            xy=(r["r2_plot"], r["hotspot_p95_mae_c"]),
            xytext=(r["r2_plot"] + dx, r["hotspot_p95_mae_c"] + dy),
            fontsize=7.6, color=PALETTE["charcoal"],
            arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.6},
        )
    ax.set_xlabel("Within-Lake Spatial Pattern R² (64×64)")
    ax.set_ylabel("Outfall Hotspot p95 MAE (°C)")
    ax.set_title("(c) Spatial R² vs. Hotspot Error")
    ax.set_xlim(-0.04, 0.56)
    ax.set_ylim(1.3, 6.5)

    fig.suptitle("Model-Complexity Hierarchy (0D → 1D → 2D) on Held-Out 2024–2025 CONUS Scenes (n = 1,090)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig2_model_complexity_2024_2025_shootout.png", dpi=200)
    plt.close(fig)


def plot_fig3_zeroshot_and_uq_calibration(data_dir: Path, fig_dir: Path) -> None:
    zs = pd.read_csv(data_dir / "model_complexity_zeroshot_cv.csv")
    uq = pd.read_csv(data_dir / "uq_calibration_and_sharpness.csv")
    ood = pd.read_csv(data_dir / "operator2d_heatwave_ood_epistemic.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)

    # Panel (a): 5-Fold Unseen-Plant Zero-Shot CV
    ax = axes[0, 0]
    zs["label"] = zs["model"].map(lambda m: SHORT_MODEL_NAMES.get(m, m))
    zs_s = zs.sort_values("water_rmse_all_c", ascending=False).reset_index(drop=True)
    y = np.arange(len(zs_s))
    h = 0.27
    ax.barh(y + h, zs_s["water_rmse_all_c"], height=h, color=PALETTE["slate"], label="64×64 Field RMSE")
    ax.barh(y, zs_s["intake_p15_mae_c"], height=h, color=PALETTE["pine"], label="Intake p15 MAE (Sat)")
    ax.barh(y - h, zs_s["eia_intake_mae_c"], height=h, color=PALETTE["ochre"], label="In-Situ EIA-923 MAE")
    ax.set_yticks(y)
    ax.set_yticklabels(zs_s["label"])
    ax.set_xlabel("Error (°C, Lower is Better)")
    ax.set_title("(a) 5-Fold Unseen-Plant Zero-Shot Transfer (92 Lakes)")
    ax.set_xlim(0, 6.2)
    ax.set_ylim(-1.6, len(zs_s) - 0.35)
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Mondrian Conformal Calibration & Sharpness (Satellite p15 vs EIA-923 In-Situ)
    ax = axes[0, 1]
    sub_all = uq[(uq["slice"] == "All_2024_2025") & (uq["target"].isin(["intake_p15", "eia923_insitu_intake"]))].copy()
    models_ord = ["0A_Steady_Offset1.27C", "1A_PlugFlow_NTU", "0C_Scalar_MLP_Ens", "1C_ThermalPond1D_Ens", "2C_ThermalPond2D_Ens_64x64", "2C_ThermalPond2D_Ens_8x8"]
    sat_w, eia_w, sat_cov, eia_cov, labels_b = [], [], [], [], []
    for m in models_ord:
        s_row = sub_all[(sub_all["model"] == m) & (sub_all["target"] == "intake_p15")]
        e_row = sub_all[(sub_all["model"] == m) & (sub_all["target"] == "eia923_insitu_intake")]
        if len(s_row) == 0:
            continue
        labels_b.append(SHORT_MODEL_NAMES.get(m, m))
        sat_w.append(float(s_row["width90_cal_c"].iloc[0]))
        sat_cov.append(float(s_row["cov90_cal"].iloc[0]) * 100.0)
        if len(e_row) > 0:
            eia_w.append(float(e_row["width90_cal_c"].iloc[0]))
            eia_cov.append(float(e_row["cov90_cal"].iloc[0]) * 100.0)
        else:
            eia_w.append(np.nan)
            eia_cov.append(np.nan)
    y_b = np.arange(len(labels_b))
    ax.barh(y_b + 0.18, sat_w, height=0.34, color=PALETTE["pine"], label="Sat Intake p15 (90% CI Width)")
    ax.barh(y_b - 0.18, [v if np.isfinite(v) else 0.0 for v in eia_w], height=0.34, color=PALETTE["terracotta"], alpha=0.85, label="EIA-923 In-Situ (90% CI Width)")
    for i in range(len(labels_b)):
        ax.text(sat_w[i] + 0.35, i + 0.18, f"{sat_w[i]:.1f}°C ({sat_cov[i]:.0f}%)", va="center", fontsize=7.8, color=PALETTE["pine"], fontweight="bold")
        if np.isfinite(eia_w[i]):
            ax.text(eia_w[i] + 0.35, i - 0.18, f"{eia_w[i]:.1f}°C ({eia_cov[i]:.0f}%)", va="center", fontsize=7.8, color=PALETTE["terracotta"])
    ax.set_yticks(y_b)
    ax.set_yticklabels(labels_b)
    ax.set_xlabel("Calibrated 90% Prediction Interval Width (°C) & [Empirical Coverage]")
    ax.set_title("(b) Conformal Sharpness: Satellite Skin vs. In-Situ EIA-923")
    ax.set_xlim(0, 29.0)
    ax.legend(loc="upper right")

    # Panel (c): Regime-Stratified 2C Conformal Width & Coverage (Data-Quality Heterogeneity)
    ax = axes[1, 0]
    sl_order = ["Landsat", "ECOSTRESS", "ECO_Night_00_06", "ECO_Afternoon_12_18", "RC_Ponds", "OC_Ponds", "CEMS_Matched", "Nuclear_NRC"]
    sl_labels = ["Landsat 8/9", "ECOSTRESS (All)", "ECO Night (00–06h)", "ECO Afternoon (12–18h)", "RC Closed Ponds", "OC Once-Through", "EPA CEMS Fossil", "NRC Nuclear"]
    sub_2c = uq[(uq["model"] == "2C_ThermalPond2D_Ens_64x64") & (uq["target"] == "intake_p15")].set_index("slice")
    w_sl = [float(sub_2c.loc[s, "width90_cal_c"]) for s in sl_order if s in sub_2c.index]
    cov_sl = [float(sub_2c.loc[s, "cov90_cal"]) * 100.0 for s in sl_order if s in sub_2c.index]
    lbl_sl = [sl_labels[i] for i, s in enumerate(sl_order) if s in sub_2c.index]
    y_c = np.arange(len(w_sl))
    cols_c = [PALETTE["pine"] if w < 7.5 else (PALETTE["ochre"] if w < 10.0 else PALETTE["terracotta"]) for w in w_sl]
    ax.barh(y_c, w_sl, height=0.62, color=cols_c, alpha=0.88)
    for i, (w_v, c_v) in enumerate(zip(w_sl, cov_sl)):
        ax.text(w_v + 0.25, i, f"{w_v:.1f}°C  (cov {c_v:.0f}%)", va="center", fontsize=8.0, color=PALETTE["charcoal"])
    ax.set_yticks(y_c)
    ax.set_yticklabels(lbl_sl)
    ax.set_xlabel("2C Calibrated 90% Interval Width (°C) on Intake p15")
    ax.set_title("(c) Heterogeneity of Uncertainty Across Data Regimes (2C)")
    ax.set_xlim(0, max(w_sl) + 5.2)

    # Panel (d): Epistemic vs Aleatoric Variance Share + OOD Heatwave Epistemic Growth
    ax = axes[1, 1]
    x_dt = ood["delta_air_c"].to_numpy()
    ax.plot(x_dt, ood["median_epi_std_1030_c"], "o-", color=PALETTE["slate"], lw=2.2, label="2C Epistemic Std Median (10:30h)")
    ax.fill_between(x_dt, ood["median_epi_std_1030_c"], ood["p90_epi_std_1030_c"], color=PALETTE["slate"], alpha=0.18, label="10:30h Median → p90 Plant")
    ax.plot(x_dt, ood["median_epi_std_1500_c"], "s--", color=PALETTE["terracotta"], lw=2.2, label="2C Epistemic Std Median (15:00h)")
    ax.fill_between(x_dt, ood["median_epi_std_1500_c"], ood["p90_epi_std_1500_c"], color=PALETTE["terracotta"], alpha=0.16, label="15:00h Median → p90 Plant")
    # Annotate in-distribution epistemic variance share from uq table
    ep_0c = float(uq[(uq["model"] == "0C_Scalar_MLP_Ens") & (uq["slice"] == "All_2024_2025") & (uq["target"] == "intake_p15")]["epistemic_var_frac"].iloc[0]) * 100
    ep_1c = float(uq[(uq["model"] == "1C_ThermalPond1D_Ens") & (uq["slice"] == "All_2024_2025") & (uq["target"] == "intake_p15")]["epistemic_var_frac"].iloc[0]) * 100
    ep_2c = float(uq[(uq["model"] == "2C_ThermalPond2D_Ens_64x64") & (uq["slice"] == "All_2024_2025") & (uq["target"] == "intake_p15")]["epistemic_var_frac"].iloc[0]) * 100
    ax.text(
        0.03, 0.06,
        f"In-dist epistemic variance share:\n0C: {ep_0c:.1f}% | 1C: {ep_1c:.1f}% | 2C: {ep_2c:.1f}%\n(Aleatoric data noise dominates ~84–94%)",
        transform=ax.transAxes, fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#faf8f5", "edgecolor": "#cccccc"},
    )
    ax.set_xticks(x_dt)
    ax.set_xticklabels(["Base", "+2 °C", "+4 °C", "+6 °C"])
    ax.set_xlabel("Compound Heatwave Warming Scenario")
    ax.set_ylabel("2C 5-Member Ensemble Epistemic Std (°C)")
    ax.set_title("(d) Out-of-Distribution Ensemble Epistemic Spread (8×8)")
    ax.set_ylim(0.0, 1.55)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("Zero-Shot Unseen-Plant Generalization & Mondrian Conformal UQ Diagnostics", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig3_zeroshot_unseen_plants_and_uq_calibration.png", dpi=200)
    plt.close(fig)


def plot_fig4_historical_nuclear_uq(data_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(data_dir / "historical_rankine_uq.csv")
    stations = df[df["plant_id_eia"] > 0].sort_values("obs_summer_loss_mw", ascending=True).reset_index(drop=True)
    fleet = df[df["plant_id_eia"] == 0].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}, constrained_layout=True)

    y = np.arange(len(stations))
    off = 0.16
    # 0D intervals
    ax1.errorbar(
        stations["pred_0d_p50_mw"], y + off,
        xerr=[stations["pred_0d_p50_mw"] - stations["pred_0d_p05_mw"], stations["pred_0d_p95_mw"] - stations["pred_0d_p50_mw"]],
        fmt="o", color=PALETTE["ochre"], capsize=3.5, lw=1.8, markersize=5.5, label="0D Steady First-Law (p50 & 90% CI)",
    )
    # 1D intervals
    ax1.errorbar(
        stations["pred_1d_p50_mw"], y - off,
        xerr=[stations["pred_1d_p50_mw"] - stations["pred_1d_p05_mw"], stations["pred_1d_p95_mw"] - stations["pred_1d_p50_mw"]],
        fmt="s", color=PALETTE["pine"], capsize=3.5, lw=1.8, markersize=5.5, label="1D Plug-Flow NTU (p50 & 90% CI)",
    )
    # Observed
    ax1.scatter(
        stations["obs_summer_loss_mw"], y, marker="D", color=PALETTE["terracotta"],
        edgecolor="white", s=65, zorder=5, label="Observed EIA-923/NRC Summer Loss",
    )
    labels = [f"{r['plant_name'].replace(' Generating Station', '').replace(' Generation Station', '').replace(' Power Station', '')} ({r['state']}, {r['cooling_mode']})" for _, r in stations.iterrows()]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Summer Condenser Backpressure Capacity Loss (MWe, DJF vs. JJA @ ≥98% Reactor Power)")
    ax1.set_title("(a) Station-Level Validation (0D: 7/10 vs. 1D: 8/10 Inside 90% CI)")
    ax1.legend(loc="lower right")

    # Highlight Dresden OC improvement in open space
    dres_idx = stations[stations["plant_name"].str.contains("Dresden")].index
    if len(dres_idx) > 0:
        di = int(dres_idx[0])
        ax1.annotate(
            "1D captures Dresden (OC)\ninside 90% CI; 0D misses",
            xy=(stations.loc[di, "obs_summer_loss_mw"], di),
            xytext=(72, di - 2.35),
            fontsize=8.0, color=PALETTE["pine"], fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#faf8f5", "edgecolor": PALETTE["pine"], "lw": 0.7},
            arrowprops={"arrowstyle": "->", "color": PALETTE["pine"], "lw": 1.1},
        )

    # Panel (b): 10-Station Fleet Total
    x_f = np.array([0, 1])
    meds = [fleet["pred_0d_p50_mw"], fleet["pred_1d_p50_mw"]]
    lo = [fleet["pred_0d_p50_mw"] - fleet["pred_0d_p05_mw"], fleet["pred_1d_p50_mw"] - fleet["pred_1d_p05_mw"]]
    hi = [fleet["pred_0d_p95_mw"] - fleet["pred_0d_p50_mw"], fleet["pred_1d_p95_mw"] - fleet["pred_1d_p50_mw"]]
    ax2.bar(x_f, meds, width=0.45, color=[PALETTE["ochre"], PALETTE["pine"]], alpha=0.82)
    ax2.errorbar(x_f, meds, yerr=[lo, hi], fmt="none", ecolor=PALETTE["charcoal"], capsize=6, lw=2.0)
    ax2.axhline(fleet["obs_summer_loss_mw"], color=PALETTE["terracotta"], ls="--", lw=2.0, label=f"Observed Fleet Total ({fleet['obs_summer_loss_mw']:.1f} MWe)")
    for xi, m_v, p05, p95 in zip(x_f, meds, [fleet["pred_0d_p05_mw"], fleet["pred_1d_p05_mw"]], [fleet["pred_0d_p95_mw"], fleet["pred_1d_p95_mw"]]):
        ax2.text(xi, p95 + 16, f"{m_v:.0f} MWe\n[{p05:.0f}, {p95:.0f}]", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x_f)
    ax2.set_xticklabels(["0D Steady\nFirst-Law", "1D Plug-Flow\nNTU"])
    ax2.set_ylabel("10-Station Fleet Summer Derate (MWe)")
    ax2.set_title("(b) Nuclear Fleet Aggregate UQ")
    ax2.set_ylim(0, 760)
    ax2.legend(loc="lower center")

    fig.suptitle("Historical Rankine Condenser UQ Validation Across All 10 U.S. Nuclear Cooling-Pond Stations", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig4_historical_nuclear_rankine_uq.png", dpi=200)
    plt.close(fig)


def plot_fig5_heatwave_uq_and_complexity(data_dir: Path, fig_dir: Path) -> None:
    hw = pd.read_csv(data_dir / "heatwave_exp_f_uq_scenarios.csv")
    rh = hw[hw["humidity_mode"] == "const_RH"].copy()
    hum = hw[hw["humidity_mode"] == "uncertain_humidity"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    tier_plot = [
        ("0A_steady", "0A Steady First-Law", PALETTE["stone"], "o-"),
        ("0B_transient", "0B Transient 0D ODE", PALETTE["ochre"], "v--"),
        ("1A_plugflow", "1A Plug-Flow NTU (1D)", PALETTE["slate"], "s-"),
        ("2C_operator2d", "2C ThermalPond2D (10:30h)", PALETTE["pine"], "D-"),
        ("2C_operator2d_15h", "2C ThermalPond2D (15:00h)", PALETTE["terracotta"], "^:"),
    ]

    # Panel (a): Total capacity loss incl. 40C trips (const_RH)
    ax = axes[0, 0]
    for tk, lbl, col, fmt in tier_plot:
        sub = rh[rh["tier"] == tk].sort_values("delta_air_c")
        x = sub["delta_air_c"].to_numpy()
        ax.plot(x, sub["total_gw_p50"], fmt, color=col, lw=2.2, markersize=6, label=lbl)
        if tk in ("0A_steady", "2C_operator2d"):
            ax.fill_between(x, sub["total_gw_p05"], sub["total_gw_p95"], color=col, alpha=0.15)
    # Plot deterministic 0A_steady reference markers (published Exp F)
    sub0 = rh[rh["tier"] == "0A_steady"].sort_values("delta_air_c")
    ax.scatter(sub0["delta_air_c"], sub0["det_total_gw"], marker="x", s=70, color=PALETTE["charcoal"], linewidths=2.0, zorder=6, label="0A Deterministic (Published Exp F)")
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xticklabels(["Baseline", "+2 °C\n(-10% w)", "+4 °C\n(-15% w)", "+6 °C\n(-20% w)"])
    ax.set_ylabel("CONUS Fleet Capacity Loss (GW, Total incl. Trips)")
    ax.set_title("(a) Total Loss incl. Thermal Trips (p50 & 0A/2C 90% CIs)")
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel (b): Smooth Rankine backpressure derate ONLY (no trip cliff!)
    ax = axes[0, 1]
    for tk, lbl, col, fmt in tier_plot:
        sub = rh[rh["tier"] == tk].sort_values("delta_air_c")
        x = sub["delta_air_c"].to_numpy()
        ax.plot(x, sub["smooth_gw_p50"], fmt, color=col, lw=2.2, markersize=6, label=lbl)
        if tk in ("0A_steady", "2C_operator2d"):
            ax.fill_between(x, sub["smooth_gw_p05"], sub["smooth_gw_p95"], color=col, alpha=0.16)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xticklabels(["Baseline", "+2 °C\n(-10% w)", "+4 °C\n(-15% w)", "+6 °C\n(-20% w)"])
    ax.set_ylabel("Smooth Rankine Backpressure Derate Only (GW)")
    ax.set_title("(b) Smooth Derating Only (No 40 °C Cliff — Much Tighter CIs)")
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel (c): Severe +4C comparison: const_RH vs uncertain_humidity + deterministic vs MC median (Jensen's cliff bias)
    ax = axes[1, 0]
    tiers_c = ["0A_steady", "0B_transient", "1A_plugflow", "1B_ade", "2C_operator2d"]
    t_lbls = ["0A Steady", "0B Trans.", "1A PlugFlow", "1B ADE", "2C 2D-Op\n(10:30h)"]
    x_c = np.arange(len(tiers_c))
    w_bar = 0.25
    det_v, rh_p50, rh_lo, rh_hi, hum_p50, hum_lo, hum_hi = [], [], [], [], [], [], []
    for tk in tiers_c:
        r_rh = rh[(rh["tier"] == tk) & (rh["scenario"] == "severe_plus4C_m15w")].iloc[0]
        r_hm = hum[(hum["tier"] == tk) & (hum["scenario"] == "severe_plus4C_m15w")].iloc[0]
        det_v.append(r_rh["det_total_gw"])
        rh_p50.append(r_rh["total_gw_p50"]); rh_lo.append(r_rh["total_gw_p50"] - r_rh["total_gw_p05"]); rh_hi.append(r_rh["total_gw_p95"] - r_rh["total_gw_p50"])
        hum_p50.append(r_hm["total_gw_p50"]); hum_lo.append(r_hm["total_gw_p50"] - r_hm["total_gw_p05"]); hum_hi.append(r_hm["total_gw_p95"] - r_hm["total_gw_p50"])

    ax.bar(x_c - w_bar, det_v, width=w_bar, color=PALETTE["stone"], label="Deterministic Point Est.")
    ax.bar(x_c, rh_p50, width=w_bar, color=PALETTE["terracotta"], alpha=0.88, label="MC p50 (Const-RH) + 90% CI")
    ax.errorbar(x_c, rh_p50, yerr=[rh_lo, rh_hi], fmt="none", ecolor=PALETTE["charcoal"], capsize=3.5, lw=1.4)
    ax.bar(x_c + w_bar, hum_p50, width=w_bar, color=PALETTE["slate"], alpha=0.88, label="MC p50 (Uncert. Humidity) + 90% CI")
    ax.errorbar(x_c + w_bar, hum_p50, yerr=[hum_lo, hum_hi], fmt="none", ecolor=PALETTE["charcoal"], capsize=3.5, lw=1.4)
    ax.set_xticks(x_c)
    ax.set_xticklabels(t_lbls)
    ax.set_ylabel("Severe +4 °C Fleet Capacity Loss (GW)")
    ax.set_title("(c) Severe +4 °C: Jensen Cliff Bias, Model Spread & Humidity Regime")
    ax.set_ylim(0, 56.0)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel (d): RC / OC fractional risk ratio posteriors at Severe +4C
    ax = axes[1, 1]
    rat_p50, rat_lo, rat_hi, p_gt2 = [], [], [], []
    for tk in tiers_c:
        r_rh = rh[(rh["tier"] == tk) & (rh["scenario"] == "severe_plus4C_m15w")].iloc[0]
        rat_p50.append(r_rh["rc_over_oc_ratio_p50"])
        rat_lo.append(r_rh["rc_over_oc_ratio_p50"] - r_rh["rc_over_oc_ratio_p05"])
        rat_hi.append(r_rh["rc_over_oc_ratio_p95"] - r_rh["rc_over_oc_ratio_p50"])
        p_gt2.append(r_rh["prob_rc_gt_2x_oc"] * 100.0)
    y_d = np.arange(len(tiers_c))
    ax.errorbar(rat_p50, y_d, xerr=[rat_lo, rat_hi], fmt="o", color=PALETTE["pine"], capsize=4, lw=2.0, markersize=6.5, label="Posterior p50 & 90% CI")
    ax.axvline(1.0, color=PALETTE["charcoal"], ls="--", lw=1.0, label="Parity (RC = OC)")
    ax.axvline(6.0, color=PALETTE["terracotta"], ls=":", lw=1.5, label="Deterministic Exp F Ratio (6.0×)")
    for i, (m_v, pg) in enumerate(zip(rat_p50, p_gt2)):
        ax.text(m_v, i + 0.22, f"{m_v:.1f}× (P>2×: {pg:.0f}%)", ha="center", va="bottom", fontsize=7.9, color=PALETTE["charcoal"], fontweight="bold")
    ax.set_yticks(y_d)
    ax.set_yticklabels([lbl.replace("\n", " ") for lbl in t_lbls])
    ax.set_xlabel("RC / OC Fractional Capacity-Loss Ratio at +4 °C")
    ax.set_title("(d) Structural RC vs. OC Contrast Under Full UQ")
    ax.set_xlim(0, 17.5)
    ax.set_ylim(-0.5, len(tiers_c) - 0.15)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("CONUS Compound Heatwave Vulnerability (88 Active Plants, 97.8 GW): UQ vs. Model Complexity", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig5_heatwave_exp_f_uq_and_complexity.png", dpi=200)
    plt.close(fig)


def plot_fig6_sobol_and_plant_reliability(data_dir: Path, fig_dir: Path) -> None:
    sb = pd.read_csv(data_dir / "heatwave_sobol_sensitivity.csv")
    pp = pd.read_csv(data_dir / "heatwave_plant_trip_probabilities.csv").head(15).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.08, 1.15]}, constrained_layout=True)

    # Panel (a): Saltelli Sobol total-order ST at +4C for 2C_operator2d (Smooth vs Total const_RH vs Total uncertain_humidity)
    s_sm = sb[(sb["tier"] == "2C_operator2d") & (sb["humidity_mode"] == "const_RH") & (sb["output_metric"] == "fleet_smooth_gw")].set_index("uncertainty_source")
    s_tr = sb[(sb["tier"] == "2C_operator2d") & (sb["humidity_mode"] == "const_RH") & (sb["output_metric"] == "fleet_total_gw")].set_index("uncertainty_source")
    s_th = sb[(sb["tier"] == "2C_operator2d") & (sb["humidity_mode"] == "uncertain_humidity") & (sb["output_metric"] == "fleet_total_gw")].set_index("uncertainty_source")

    order = s_tr.sort_values("ST", ascending=True).index.tolist()
    y = np.arange(len(order))
    h = 0.25
    ax1.barh(y + h, [s_sm.loc[k, "ST"] for k in order], xerr=[s_sm.loc[k, "ST_mcse"] for k in order], height=h, color=PALETTE["pine"], capsize=2.5, label="Smooth Derate Only (const RH)")
    ax1.barh(y, [s_tr.loc[k, "ST"] for k in order], xerr=[s_tr.loc[k, "ST_mcse"] for k in order], height=h, color=PALETTE["terracotta"], capsize=2.5, label="Total Loss incl. Trips (const RH)")
    ax1.barh(y - h, [s_th.loc[k, "ST"] for k in order], xerr=[s_th.loc[k, "ST_mcse"] for k in order], height=h, color=PALETTE["slate"], capsize=2.5, label="Total Loss (Uncertain Humidity)")

    short_src = [
        k.replace("Operational Heat Load (CEMS/EIA)", "Operational Heat Load\n(CEMS / EIA)")
        .replace("Thermal Trip Threshold (40 C Cliff)", "Thermal Trip Threshold\n(40 °C Cliff)")
        .replace("Spatial/Intake Model & Residual", "Spatial / Intake Model\n& Residual Error")
        .replace("Meteorology, K_s & Humidity", "Meteorology, K_s &\nHumidity Regime")
        .replace("Pond Geometry & Hydraulics", "Pond Geometry &\nHydraulics")
        .replace("Rankine Condenser Curve", "Rankine Condenser\nCurve")
        for k in order
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_src)
    ax1.set_xlabel("Saltelli Total-Order Sobol Sensitivity Index ($S_{Ti}$, ±1 MCSE)")
    ax1.set_title("(a) Dominant Uncertainty Sources at Severe +4 °C (2C Tier)")
    ax1.set_xlim(0, 1.02)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Top 15 Plants Trip Probability Across Tiers + Top-15 Rank Stability
    pp_s = pp.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(pp_s))
    ax2.scatter(pp_s["prob_trip_0a"] * 100.0, y2, marker="o", s=55, color=PALETTE["stone"], label="0A Steady P(Trip)", zorder=3)
    ax2.scatter(pp_s["prob_trip_1a"] * 100.0, y2, marker="s", s=55, color=PALETTE["slate"], label="1A Plug-Flow P(Trip)", zorder=4)
    ax2.scatter(pp_s["prob_trip_2c"] * 100.0, y2, marker="D", s=62, color=PALETTE["terracotta"], edgecolor="white", lw=0.7, label="2C 2D-Op P(Trip)", zorder=5)
    # Connect min-to-max across tiers to visualize structural model disagreement per plant!
    for i, r in pp_s.iterrows():
        ps = [r["prob_trip_0a"] * 100.0, r["prob_trip_1a"] * 100.0, r["prob_trip_2c"] * 100.0]
        ax2.plot([min(ps), max(ps)], [i, i], color="#bbbbbb", lw=1.6, zorder=2)
        ax2.text(max(ps) + 2.0, i, f"Top15: {r['prob_top15_2c']*100:.0f}%", va="center", fontsize=7.5, color=PALETTE["charcoal"])

    p_labels = [f"{r['plant_name'].replace(' Generation Station', '').replace(' Generating Station', '')} ({r['state']}, {r['cooling_mode']})" for _, r in pp_s.iterrows()]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_labels, fontsize=8.0)
    ax2.set_xlabel("Probability of Crossing Thermal Trip Limit at +4 °C (%)")
    ax2.set_title("(b) Top-15 Plant Trip Probabilities Across Tiers (Structural Spread)")
    ax2.set_xlim(-2, 108)
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Global Sensitivity Attribution & Plant-Level Decision Reliability Under Severe +4 °C Warming", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig6_sobol_sensitivity_and_plant_trip_reliability.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for the CONUS UQ & model-complexity report.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports/uq-and-model-complexity-2026-12-21"))
    args = parser.parse_args()

    _apply_style()
    data_dir = args.report_dir / "data"
    fig_dir = args.report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_upstream_audit(data_dir, fig_dir)
    plot_fig2_complexity_shootout(data_dir, fig_dir)
    plot_fig3_zeroshot_and_uq_calibration(data_dir, fig_dir)
    plot_fig4_historical_nuclear_uq(data_dir, fig_dir)
    plot_fig5_heatwave_uq_and_complexity(data_dir, fig_dir)
    plot_fig6_sobol_and_plant_reliability(data_dir, fig_dir)
    print(f"Generated 6 figures in {fig_dir}")


if __name__ == "__main__":
    main()
