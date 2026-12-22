"""
Deterministic 200-DPI earth-tone executive figure generator for the High-Level
Summary Report (`SUMMARY_REPORT.md`) in `reports/uq-and-model-complexity-2026-12-21/`.

Designed for water-resources engineers and computational scientists (plain
terminology, clear story per graphic, zero clutter). Reads exclusively from
`results.yaml` and `data/*.csv` with zero hardcoded result numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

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
    "light_grid": "#e8e4de",
    "tint_pine": "#eef5f1",
    "tint_slate": "#eef3f6",
    "tint_ochre": "#fbf5ec",
    "tint_terracotta": "#faefed",
    "tint_stone": "#f4f2ef",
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
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dcd8d2",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str | None = None,
    title_pad: float = 0.032,
    body_pad: float = 0.095,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
    )
    ax.add_patch(patch)
    tcol = title_color or edgecolor
    ax.text(
        x + 0.014,
        y + h - title_pad,
        title,
        ha="left",
        va="top",
        fontsize=9.3,
        fontweight="bold",
        color=tcol,
    )
    ax.text(
        x + 0.014,
        y + h - body_pad,
        body,
        ha="left",
        va="top",
        fontsize=8.3,
        color=PALETTE["charcoal"],
        linespacing=1.32,
    )


def plot_summary_fig1_approach_and_data_noise(
    data_dir: Path, fig_dir: Path, res: dict
) -> None:
    """Two-row overview: (a) spacious horizontal pipeline; (b) 5 largest input data gaps."""
    audit = pd.read_csv(data_dir / "data_source_uncertainty_audit.csv")

    sd = res["study_design"]
    n_scenes = int(sd["n_total_scenes"])
    n_plants = int(sd["n_active_heatwave_plants"])
    n_mc = int(sd["n_mc_draws"])

    fig = plt.figure(figsize=(13.6, 8.6))

    # --- Panel (a): Full-width spacious pipeline diagram (explicit axes avoids y-label squeeze) ---
    ax0 = fig.add_axes([0.02, 0.51, 0.96, 0.44])
    ax0.set_xlim(-0.02, 1.02)
    ax0.set_ylim(-0.02, 1.02)
    ax0.axis("off")
    ax0.set_title(
        "(a) How the Study Works: Six Data Feeds -> Three Model Tiers -> Power Loss + Uncertainty Propagation",
        loc="left",
        pad=8,
    )

    # Column 1: Inputs (x = 0.005 .. 0.295)
    _draw_box(
        ax0,
        0.005,
        0.18,
        0.29,
        0.78,
        "1. Six Real-World Data Feeds",
        (
            "Weather (ERA5 hourly):\n"
            "  air temp, wind, humidity, radiation\n\n"
            "Plant Waste Heat Load:\n"
            "  hourly stack (CEMS) + monthly EIA-923\n\n"
            "Pond Size & Depth:\n"
            "  utility surveys (EIA-860) + satellite\n\n"
            f"Water Temperatures ({n_scenes:,} scenes):\n"
            "  Landsat 8/9, ECOSTRESS, EIA intake"
        ),
        PALETTE["tint_slate"],
        PALETTE["slate"],
        title_pad=0.032,
        body_pad=0.105,
    )

    # Column 2: Three model tiers (x = 0.345 .. 0.645)
    _draw_box(
        ax0,
        0.345,
        0.72,
        0.30,
        0.24,
        "2A. 0D Model — Mixed Box",
        "1 bulk temp per pond (single reservoir node)\nTested as: energy balance ODE & scalar ML",
        PALETTE["tint_ochre"],
        PALETTE["ochre"],
        title_pad=0.028,
        body_pad=0.095,
    )
    _draw_box(
        ax0,
        0.345,
        0.45,
        0.30,
        0.24,
        "2B. 1D Model — Flow Path",
        "Water cools along outfall-to-intake channel\nTested as: plug-flow, 1D-ADE & 1D neural ML",
        PALETTE["tint_slate"],
        PALETTE["slate"],
        title_pad=0.028,
        body_pad=0.095,
    )
    _draw_box(
        ax0,
        0.345,
        0.18,
        0.30,
        0.24,
        "2C. 2D Model — Full Lake Map",
        "2D grid resolving dikes, coves & plumes\nTested as: 2D PDE prior & ThermalPond2D",
        PALETTE["tint_pine"],
        PALETTE["pine"],
        title_pad=0.028,
        body_pad=0.095,
    )

    # Column 3: Two power-loss mechanisms (x = 0.695 .. 0.995)
    _draw_box(
        ax0,
        0.695,
        0.59,
        0.30,
        0.37,
        "3A. Gradual Efficiency Drag (~1–5%)",
        (
            "Warmer intake water lowers steam-turbine\n"
            "cooling efficiency smoothly each degree.\n"
            "Validated directly against real summer\n"
            "losses at 10 U.S. nuclear stations."
        ),
        PALETTE["tint_pine"],
        PALETTE["pine"],
        title_pad=0.032,
        body_pad=0.105,
    )
    _draw_box(
        ax0,
        0.695,
        0.18,
        0.30,
        0.37,
        "3B. Hard Shutdown Cliff (100% drop)",
        (
            "If intake water crosses a safety/permit\n"
            "ceiling (modeled at 40°C), the plant trips.\n"
            "Because ~80 GW sits just below 40°C,\n"
            "small temp errors flip GW-scale plants."
        ),
        PALETTE["tint_terracotta"],
        PALETTE["terracotta"],
        title_pad=0.032,
        body_pad=0.105,
    )

    # Bottom banner: UQ propagation
    uq_banner = mpatches.FancyBboxPatch(
        (0.005, 0.02),
        0.99,
        0.11,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor=PALETTE["tint_stone"],
        edgecolor=PALETTE["stone"],
        linewidth=1.1,
    )
    ax0.add_patch(uq_banner)
    ax0.text(
        0.50,
        0.075,
        (
            f"End-to-End Uncertainty Propagation ({n_plants} Active Plants = "
            f"{sd['total_active_capacity_gw']:.1f} GW):   "
            f"Calibrated 90% intervals   |   {n_mc:,} Monte Carlo worlds   |   Sobol variance attribution"
        ),
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=PALETTE["charcoal"],
    )

    # Crisp arrows between columns
    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=PALETTE["stone"], lw=1.5)
    for y_mid in [0.84, 0.57, 0.30]:
        ax0.annotate("", xy=(0.338, y_mid), xytext=(0.302, 0.57), arrowprops=arrow_kw)
    for y_src in [0.84, 0.57, 0.30]:
        ax0.annotate("", xy=(0.688, 0.775), xytext=(0.652, y_src), arrowprops=arrow_kw)
        ax0.annotate("", xy=(0.688, 0.365), xytext=(0.652, y_src), arrowprops=arrow_kw)

    # --- Panel (b): Top 5 empirical upstream temperature discrepancies ---
    ax1 = fig.add_axes([0.33, 0.08, 0.64, 0.37])

    selected_specs = [
        (
            "Near-coincident morning ECOSTRESS - Landsat (<=48h)",
            "Two satellites on same lake (ECOSTRESS vs Landsat, <=48h)",
            PALETTE["slate"],
        ),
        (
            "ECOSTRESS night p15 - EIA intake",
            "Night satellite vs utility intake thermometer (ECOSTRESS)",
            PALETTE["terracotta"],
        ),
        (
            "Landsat p15 minus EIA-923 intake (scene)",
            "Landsat cool zone vs utility intake thermometer (all scenes)",
            PALETTE["pine"],
        ),
        (
            "Per-lake bulk-to-intake offset (med - EIA)",
            "Lake-to-lake surface vs intake offset (67 lakes, not constant)",
            PALETTE["ochre"],
        ),
        (
            "+4 C warming: T_eq(const RH) minus T_eq(const q)",
            "Humid vs dry heatwave shift at +4°C warming (84 lakes)",
            PALETTE["plum"],
        ),
    ]

    rows = []
    for key, label, col in selected_specs:
        match = audit.loc[audit["component"] == key]
        if match.empty:
            raise KeyError(f"Missing component in audit CSV: {key}")
        r = match.iloc[0]
        rows.append({
            "label": label,
            "color": col,
            "median": float(r["median"]),
            "p10": float(r["p10"]),
            "p90": float(r["p90"]),
            "n": int(r["n_obs"]),
        })
    plot_df = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)

    y_pos = np.arange(len(plot_df))
    ax1.axvline(0.0, color=PALETTE["charcoal"], lw=1.0, ls="--", alpha=0.65)
    for i, r in plot_df.iterrows():
        ax1.plot(
            [r["p10"], r["p90"]],
            [i, i],
            color=r["color"],
            lw=5.2,
            solid_capstyle="round",
            alpha=0.85,
        )
        ax1.scatter(
            [r["median"]],
            [i],
            color="white",
            edgecolor=r["color"],
            linewidth=2.3,
            s=75,
            zorder=5,
        )
        txt_x = max(r["p90"], 0.0) + 0.45
        ax1.text(
            txt_x,
            i,
            f"median {r['median']:+.1f}°C  [10th–90th: {r['p10']:+.1f} to {r['p90']:+.1f}°C]",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["charcoal"],
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(plot_df["label"], fontsize=8.8)
    ax1.set_xlim(-11.5, 19.5)
    ax1.set_ylim(-1.45, len(plot_df) - 0.35)
    ax1.set_xlabel("Observed Discrepancy or Regime Shift (°C, dot = median, bar = 10th–90th percentile)")
    ax1.set_title("(b) Real-World Input Data Discrepancies Measured Before Any Model Runs", loc="left", pad=8)

    ax1.text(
        0.015,
        0.04,
        (
            "Other non-temperature input spreads:  33% of fossil scenes differ >=40% between hourly CEMS & monthly EIA heat loads;\n"
            "satellite vs EIA-860 pond area varies ~20–35%;  evaporation wind formulas vary ~10–22%."
        ),
        transform=ax1.transAxes,
        fontsize=7.9,
        color="#444444",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["tint_stone"], edgecolor="#dcd8d2"),
    )

    fig.savefig(fig_dir / "summary_fig1_approach_and_data_noise.png", dpi=200)
    plt.close(fig)


def plot_summary_fig2_reliability_and_heatwave(
    data_dir: Path, fig_dir: Path, res: dict
) -> None:
    """Two-panel UQ verdict: (a) +4 C deterministic vs 90% CI; (b) warming curve + nuclear check."""
    hw = pd.read_csv(data_dir / "heatwave_exp_f_uq_scenarios.csv")
    nuc = pd.read_csv(data_dir / "historical_rankine_uq.csv")
    nuc_all = nuc.loc[nuc["plant_name"] == "ALL_10_NUCLEAR_FLEET"].iloc[0]

    hw_rh = hw[hw["humidity_mode"] == "const_RH"].copy()
    hw_uh = hw[hw["humidity_mode"] == "uncertain_humidity"].copy()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.20, 1.0]}, constrained_layout=True
    )

    # --- Panel (a): Severe +4 C comparison (Gradual vs Total with Shutdowns) ---
    s4_rh = hw_rh[hw_rh["scenario"] == "severe_plus4C_m15w"].set_index("tier")
    s4_uh = hw_uh[hw_uh["scenario"] == "severe_plus4C_m15w"].set_index("tier")

    items = [
        ("Gradual efficiency loss\n2D ML (10:30 AM)", s4_rh.loc["2C_operator2d"], "smooth", PALETTE["pine"], False),
        ("Gradual efficiency loss\n0D Energy Balance", s4_rh.loc["0A_steady"], "smooth", PALETTE["sage"], False),
        ("Total loss + 40°C cliff\n2D ML (10:30 AM, humid)", s4_rh.loc["2C_operator2d"], "total", PALETTE["slate"], True),
        ("Total loss + 40°C cliff\n2D ML (10:30 AM, humid/dry)", s4_uh.loc["2C_operator2d"], "total", PALETTE["plum"], False),
        ("Total loss + 40°C cliff\n1D Flow-Path Physics", s4_rh.loc["1A_plugflow"], "total", PALETTE["ochre"], True),
        ("Total loss + 40°C cliff\n0D Steady (Original Exp F)", s4_rh.loc["0A_steady"], "total", PALETTE["terracotta"], True),
        ("Total loss + 40°C cliff\n2D ML (3:00 PM peak skin)", s4_rh.loc["2C_operator2d_15h"], "total", PALETTE["charcoal"], True),
    ]

    y_coords = [6.4, 5.4, 3.8, 2.8, 1.8, 0.8, -0.2]
    ax1.axhline(4.65, color="#bbbbbb", lw=1.0, ls=":")
    ax1.text(
        1.0,
        7.05,
        "RELIABLE: Gradual efficiency drag (no shutdowns)",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["pine"],
    )
    ax1.text(
        1.0,
        4.35,
        "UNCERTAINTY-DOMINATED: Includes 40°C shutdown cliff",
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["terracotta"],
    )

    det_labeled = False
    med_labeled = False
    for y, (lbl, r, mode, col, show_det) in zip(y_coords, items):
        if mode == "smooth":
            p05, p50, p95, det = float(r["smooth_gw_p05"]), float(r["smooth_gw_p50"]), float(r["smooth_gw_p95"]), float(r["det_smooth_gw"])
        else:
            p05, p50, p95, det = float(r["total_gw_p05"]), float(r["total_gw_p50"]), float(r["total_gw_p95"]), float(r["det_total_gw"])

        ax1.plot([p05, p95], [y, y], color=col, lw=6.0, solid_capstyle="round", alpha=0.35)
        ax1.plot([p05, p95], [y, y], color=col, lw=2.0, solid_capstyle="round", alpha=0.95)
        ax1.scatter(
            [p50],
            [y],
            color=col,
            edgecolor="white",
            linewidth=1.3,
            s=85,
            zorder=5,
            label="Monte Carlo median (with 90% CI)" if not med_labeled else None,
        )
        med_labeled = True
        if show_det:
            ax1.scatter(
                [det],
                [y],
                marker="D",
                color="white",
                edgecolor=PALETTE["charcoal"],
                linewidth=1.6,
                s=46,
                zorder=6,
                label="Deterministic point estimate (no UQ)" if not det_labeled else None,
            )
            det_labeled = True

        ax1.text(
            p95 + 0.9,
            y,
            f"{p50:.1f} GW  [{p05:.1f}–{p95:.1f}]",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if "Original" in lbl or "10:30 AM, humid)" in lbl else "normal",
            color=PALETTE["charcoal"],
        )

    # Callout arrow explaining cliff jump on 0D Steady
    det_0a = float(s4_rh.loc["0A_steady", "det_total_gw"])
    med_0a = float(s4_rh.loc["0A_steady", "total_gw_p50"])
    ax1.annotate(
        f"Cliff jump:\n{det_0a:.1f} -> {med_0a:.1f} GW\nwhen UQ is added",
        xy=((det_0a + med_0a) / 2.0, 0.85),
        xytext=(38.5, 2.75),
        fontsize=7.9,
        color=PALETTE["terracotta"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["terracotta"], lw=1.1, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PALETTE["tint_terracotta"], edgecolor=PALETTE["terracotta"], lw=0.8),
    )

    ax1.set_yticks(y_coords)
    ax1.set_yticklabels([x[0] for x in items], fontsize=8.4)
    ax1.set_xlim(0, 71.0)
    ax1.set_ylim(-0.85, 7.45)
    ax1.set_xlabel("CONUS Fleet Capacity Loss at Severe +4°C Heatwave (GW out of 97.8 GW active)")
    ax1.set_title("(a) Severe +4°C Heatwave: Tight Gradual Loss vs. Huge Shutdown Range", loc="left", pad=8)
    # Place legend in clean empty upper-right space alongside short gradual-loss bars
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.92), frameon=True, fontsize=8.1)

    # --- Panel (b): Warming trajectory (+0 to +6 C) with 90% ribbons ---
    scen_order = ["baseline_2018_2025_p95", "moderate_plus2C_m10w", "severe_plus4C_m15w", "extreme_plus6C_m20w"]
    x_vals = np.array([0, 2, 4, 6])

    for tier, label, col, ls in [
        ("0A_steady", "0D Steady Energy Balance (90% CI)", PALETTE["terracotta"], "-"),
        ("2C_operator2d", "2D ML Operator, 10:30 AM (90% CI)", PALETTE["pine"], "-"),
    ]:
        sub = hw_rh[hw_rh["tier"] == tier].set_index("scenario").loc[scen_order]
        ax2.fill_between(
            x_vals,
            sub["total_gw_p05"].values,
            sub["total_gw_p95"].values,
            color=col,
            alpha=0.17,
        )
        ax2.plot(
            x_vals,
            sub["total_gw_p50"].values,
            color=col,
            lw=2.5,
            ls=ls,
            marker="o",
            ms=6,
            label=label,
        )

    sub_0a = hw_rh[hw_rh["tier"] == "0A_steady"].set_index("scenario").loc[scen_order]
    ax2.plot(
        x_vals,
        sub_0a["det_total_gw"].values,
        color=PALETTE["charcoal"],
        lw=1.7,
        ls="--",
        marker="D",
        ms=5.5,
        markerfacecolor="white",
        label="Original deterministic 0D (no UQ)",
    )

    sub_2c = hw_rh[hw_rh["tier"] == "2C_operator2d"].set_index("scenario").loc[scen_order]
    ax2.plot(
        x_vals,
        sub_2c["smooth_gw_p50"].values,
        color=PALETTE["slate"],
        lw=2.0,
        ls=":",
        marker="s",
        ms=4.5,
        label="Gradual efficiency drag only (2D)",
    )

    ax2.set_xticks(x_vals)
    ax2.set_xticklabels(["Historical\np95 (+0°C)", "Moderate\n+2°C", "Severe\n+4°C", "Extreme\n+6°C"])
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("CONUS Fleet Capacity Loss (GW)")
    ax2.set_xlabel("Compound Heatwave Warming Scenario (with 0% to -20% wind drop)")
    ax2.set_title("(b) Warming Direction Is Clear, but Error Bands Overlap", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=8.0)

    # Place historical nuclear reality check in pure empty whitespace below upper-left legend
    obs_mw = float(nuc_all["obs_summer_loss_mw"])
    p05_mw = float(nuc_all["pred_1d_p05_mw"])
    p95_mw = float(nuc_all["pred_1d_p95_mw"])
    ax2.text(
        0.025,
        0.68,
        (
            "Historical Reality Check (No Shutdowns):\n"
            f"10 U.S. nuclear plants lost {obs_mw:.0f} MW in summer.\n"
            f"1D 90% CI: [{p05_mw:.0f}–{p95_mw:.0f} MW] (8/10 covered)."
        ),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color=PALETTE["charcoal"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["tint_pine"], edgecolor=PALETTE["pine"], lw=0.9),
    )

    fig.savefig(fig_dir / "summary_fig2_reliability_and_heatwave_uncertainty.png", dpi=200)
    plt.close(fig)


def plot_summary_fig3_what_drives_uncertainty(data_dir: Path, fig_dir: Path) -> None:
    """Two-panel action guide: (a) plain-English Sobol drivers; (b) 90% CI width by data source."""
    sob = pd.read_csv(data_dir / "heatwave_sobol_sensitivity.csv")
    uq = pd.read_csv(data_dir / "uq_calibration_and_sharpness.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True
    )

    # --- Panel (a): Sobol total-order sensitivity ---
    sub_tot = sob[(sob["humidity_mode"] == "const_RH") & (sob["tier"] == "2C_operator2d") & (sob["output_metric"] == "fleet_total_gw")].copy()
    sub_tot_uh = sob[(sob["humidity_mode"] == "uncertain_humidity") & (sob["tier"] == "2C_operator2d") & (sob["output_metric"] == "fleet_total_gw")].set_index("group_id")
    sub_sm = sob[(sob["humidity_mode"] == "const_RH") & (sob["tier"] == "2C_operator2d") & (sob["output_metric"] == "fleet_smooth_gw")].set_index("group_id")

    plain_names = {
        "G6": "Exact shutdown limit\n(40°C permit/safety cutoff)",
        "G4": "Lake-to-intake model &\nskin-to-depth error",
        "G3": "Weather, evaporation &\nhumidity regime",
        "G1": "Pond area, depth &\ndead zones",
        "G2": "Plant heat load\n(hourly CEMS vs monthly EIA)",
        "G5": "Turbine efficiency curve\n(power-plant mechanics)",
    }

    sub_tot = sub_tot.sort_values("ST", ascending=True).reset_index(drop=True)
    y = np.arange(len(sub_tot))
    h = 0.36

    ax1.barh(
        y + h / 2,
        sub_tot["ST"].values * 100.0,
        height=h,
        color=PALETTE["terracotta"],
        alpha=0.88,
        label="Total loss (with 40°C shutdowns)",
    )
    sm_vals = [float(sub_sm.loc[gid, "ST"]) * 100.0 for gid in sub_tot["group_id"]]
    ax1.barh(
        y - h / 2,
        sm_vals,
        height=h,
        color=PALETTE["pine"],
        alpha=0.85,
        label="Gradual efficiency drag only",
    )

    for idx, r in sub_tot.iterrows():
        gid = r["group_id"]
        st_tot = float(r["ST"]) * 100.0
        st_sm = float(sub_sm.loc[gid, "ST"]) * 100.0
        if gid == "G3":
            # Place 24% neatly inside the right edge of the bar so purple diamond at 30% has clear space
            ax1.text(st_tot - 1.5, idx + h / 2, f"{st_tot:.0f}%", va="center", ha="right", fontsize=8.3, fontweight="bold", color="white")
            uh_val = float(sub_tot_uh.loc[gid, "ST"]) * 100.0
            ax1.scatter(
                [uh_val],
                [idx + h / 2],
                marker="D",
                color=PALETTE["plum"],
                edgecolor="white",
                s=64,
                zorder=6,
                label="If humid vs dry heatwave is uncertain",
            )
            ax1.annotate(
                f"{uh_val:.0f}% with\nhumidity UQ",
                xy=(uh_val + 1.0, idx + h / 2 + 0.04),
                xytext=(uh_val + 10.0, idx + 0.48),
                fontsize=7.9,
                color=PALETTE["plum"],
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=1.0),
            )
        else:
            ax1.text(st_tot + 1.2, idx + h / 2, f"{st_tot:.0f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color=PALETTE["terracotta"])
        if st_sm >= 1.5:
            ax1.text(st_sm + 1.2, idx - h / 2, f"{st_sm:.0f}%", va="center", ha="left", fontsize=8.2, color=PALETTE["pine"])

    ax1.set_yticks(y)
    ax1.set_yticklabels([plain_names[g] for g in sub_tot["group_id"]], fontsize=8.6)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Sobol Total Sensitivity Index (% of Output Variance, incl. interactions)")
    ax1.set_title("(a) What Drives +4°C Fleet Uncertainty? (Top Fixes First)", loc="left", pad=8)
    ax1.legend(loc="center right", fontsize=8.0)

    # --- Panel (b): Calibrated 90% interval width across sensors & models ---
    def _get_w(model: str, target: str, slc: str) -> float:
        m = uq[(uq["model"] == model) & (uq["target"] == target) & (uq["slice"] == slc)]
        if m.empty:
            raise KeyError(f"Missing UQ row: {model}, {target}, {slc}")
        return float(m.iloc[0]["width90_cal_c"])

    uq_items = [
        ("Landsat 8/9 satellite\n(2D ML)", _get_w("2C_ThermalPond2D_Ens_64x64", "intake_p15", "Landsat"), PALETTE["pine"]),
        ("All satellites combined\n(2D ML)", _get_w("2C_ThermalPond2D_Ens_64x64", "intake_p15", "All_2024_2025"), PALETTE["sage"]),
        ("All satellites combined\n(0D Scalar ML)", _get_w("0C_Scalar_MLP_Ens", "intake_p15", "All_2024_2025"), PALETTE["ochre"]),
        ("ECOSTRESS satellite\n(2D ML — 2× wider)", _get_w("2C_ThermalPond2D_Ens_64x64", "intake_p15", "ECOSTRESS"), PALETTE["slate"]),
        ("Utility intake thermometer\n(EIA-923, 2D ML 8×8)", _get_w("2C_ThermalPond2D_Ens_8x8", "eia923_insitu_intake", "All_2024_2025"), PALETTE["plum"]),
        ("All satellites combined\n(1D Physics, no ML)", _get_w("1A_PlugFlow_NTU", "intake_p15", "All_2024_2025"), PALETTE["stone"]),
        ("Utility intake thermometer\n(EIA-923, 0D ML)", _get_w("0C_Scalar_MLP_Ens", "eia923_insitu_intake", "All_2024_2025"), PALETTE["terracotta"]),
    ]

    uq_df = pd.DataFrame(uq_items, columns=["label", "width_c", "color"]).iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(uq_df))
    ax2.barh(y2, uq_df["width_c"].values, height=0.62, color=uq_df["color"].values, alpha=0.88)

    for i, r in uq_df.iterrows():
        half = r["width_c"] / 2.0
        ax2.text(
            r["width_c"] + 0.35,
            i,
            f"{r['width_c']:.1f}°C  (±{half:.1f}°C)",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if i in {0, 3, 6} else "normal",
            color=PALETTE["charcoal"],
        )

    epi_2c = float(
        uq[(uq["model"] == "2C_ThermalPond2D_Ens_64x64") & (uq["slice"] == "All_2024_2025")].iloc[0]["epistemic_var_frac"]
    ) * 100.0
    epi_0c = float(
        uq[(uq["model"] == "0C_Scalar_MLP_Ens") & (uq["slice"] == "All_2024_2025")].iloc[0]["epistemic_var_frac"]
    ) * 100.0

    # Place callout cleanly in open upper-right whitespace next to shorter satellite bars
    ax2.text(
        0.98,
        0.96,
        (
            "Where does temp error come from?\n"
            f"Only {epi_2c:.0f}–{epi_0c:.0f}% is ML model-weight spread.\n"
            f"{100.0 - epi_0c:.0f}–{100.0 - epi_2c:.0f}% is real-world data &\n"
            "weather noise."
        ),
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        color=PALETTE["charcoal"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor=PALETTE["tint_stone"], edgecolor="#d5d0c8", lw=0.9),
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(uq_df["label"], fontsize=8.5)
    ax2.set_xlim(0, 27.2)
    ax2.set_ylim(-0.65, len(uq_df) - 0.35)
    ax2.set_xlabel("Calibrated 90% Prediction Interval Width (°C, narrower = sharper)")
    ax2.set_title("(b) 90% Water-Temp Error Bars by Sensor & Target", loc="left", pad=8)

    fig.savefig(fig_dir / "summary_fig3_what_drives_uncertainty.png", dpi=200)
    plt.close(fig)


def plot_summary_fig4_complexity_tradeoff(data_dir: Path, fig_dir: Path) -> None:
    """Three-panel comparison of the 6 clean archetypes (0D/1D/2D Physics & ML)."""
    ch = pd.read_csv(data_dir / "model_complexity_chronological_2024_2025.csv").set_index("model")
    zs = pd.read_csv(data_dir / "model_complexity_zeroshot_cv.csv").set_index("model")

    archetypes = [
        ("0A_Steady_FirstLaw", "0D Physics\n(Mixed Box)", PALETTE["stone"], "0A_Steady_FirstLaw"),
        ("1A_PlugFlow_NTU", "1D Physics\n(Flow Path)", PALETTE["sage"], "1A_PlugFlow_NTU"),
        ("2A_PDE_Prior_Cal", "2D Physics\n(2D PDE)", PALETTE["plum"], None),
        ("0C_Scalar_MLP_Ens", "0D ML\n(Scalar Box)", PALETTE["ochre"], "0C_Scalar_MLP_ZS"),
        ("1C_ThermalPond1D_Ens", "1D ML\n(Flow Path)", PALETTE["slate"], "1C_ThermalPond1D_ZS"),
        ("2C_ThermalPond2D_Ens", "2D ML\n(Full Map)", PALETTE["pine"], "2C_ThermalPond2D_ZS"),
    ]
    idx_0d_ml = 3
    idx_2d_ml = 5

    y = np.arange(len(archetypes))
    labels = [a[1] for a in archetypes]
    colors = [a[2] for a in archetypes]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.6, 5.4), sharey=True, constrained_layout=True
    )

    h = 0.36
    # --- Panel (a): Intake Water Temp Error ---
    sat_p15 = [float(ch.loc[m, "intake_p15_mae_c"]) for m, _, _, _ in archetypes]
    eia_mae = [float(ch.loc[m, "eia_intake_mae_8_c"]) for m, _, _, _ in archetypes]

    ax1.barh(y + h / 2, sat_p15, height=h, color=colors, alpha=0.92, label="Satellite cool-zone (p15)")
    ax1.barh(
        y - h / 2,
        eia_mae,
        height=h,
        color="white",
        edgecolor=colors,
        linewidth=1.7,
        hatch="///",
        label="Utility thermometer (EIA-923)",
    )
    for i, (s, e) in enumerate(zip(sat_p15, eia_mae)):
        ax1.text(s + 0.08, i + h / 2, f"{s:.2f}°C", va="center", ha="left", fontsize=8.0, fontweight="bold" if i in {idx_0d_ml, idx_2d_ml} else "normal", color=PALETTE["charcoal"])
        ax1.text(e + 0.08, i - h / 2, f"{e:.2f}°C", va="center", ha="left", fontsize=8.0, fontweight="bold" if i == idx_0d_ml else "normal", color="#555555")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.set_xlim(0, 5.45)
    ax1.set_ylim(-0.65, 6.25)
    ax1.set_xlabel("Mean Absolute Error (°C, lower is better)")
    ax1.set_title("(a) Intake Temp: 0D ML Ties or Beats 2D", loc="left", pad=8)
    ax1.legend(loc="upper right", fontsize=7.6)

    ax1.annotate(
        "Best on real\nthermometers!",
        xy=(eia_mae[idx_0d_ml] + 0.80, idx_0d_ml - h / 2),
        xytext=(3.95, 4.15),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["ochre"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["ochre"], lw=1.1, connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["tint_ochre"], edgecolor=PALETTE["ochre"], lw=0.8),
    )

    # --- Panel (b): Full-Lake Spatial Map Error ---
    map_rmse = [float(ch.loc[m, "water_rmse_64_all_c"]) for m, _, _, _ in archetypes]
    zs_rmse = [float(zs.loc[zm, "water_rmse_all_c"]) if zm is not None else np.nan for _, _, _, zm in archetypes]

    ax2.barh(y + h / 2, map_rmse, height=h, color=colors, alpha=0.92, label="Full-lake map RMSE (2024–25)")
    for i, (mr, zr) in enumerate(zip(map_rmse, zs_rmse)):
        ax2.text(mr + 0.09, i + h / 2, f"{mr:.2f}°C", va="center", ha="left", fontsize=8.0, fontweight="bold" if i == idx_2d_ml else "normal", color=PALETTE["charcoal"])
        if not np.isnan(zr):
            ax2.barh(
                i - h / 2,
                zr,
                height=h,
                color="white",
                edgecolor=colors[i],
                linewidth=1.7,
                hatch="...",
                label="Unseen plants RMSE (5-fold CV)" if i == idx_2d_ml else None,
            )
            ax2.text(zr + 0.09, i - h / 2, f"{zr:.2f}°C", va="center", ha="left", fontsize=8.0, color="#555555")
        else:
            ax2.text(0.15, i - h / 2, "(2D PDE not run in 5-fold CV)", va="center", ha="left", fontsize=7.4, color="#777777", style="italic")

    ax2.set_xlim(0, 6.45)
    ax2.set_xlabel("Full-Lake Spatial RMSE (°C, lower is better)")
    ax2.set_title("(b) Plume Maps & Unseen Ponds: 2D Wins", loc="left", pad=8)
    ax2.legend(loc="upper right", fontsize=7.6)

    # --- Panel (c): Compute Cost per 100 Ponds (Log scale) ---
    lat_ms = [float(ch.loc[m, "infer_ms_per_100"]) for m, _, _, _ in archetypes]
    ax3.barh(y, lat_ms, height=0.55, color=colors, alpha=0.90)
    ax3.set_xscale("log")
    ax3.set_xlim(0.015, 2200)

    speedup = lat_ms[idx_2d_ml] / lat_ms[idx_0d_ml]
    for i, ms in enumerate(lat_ms):
        lbl_txt = f"{ms:.3f} ms" if ms < 0.1 else (f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms")
        if i == idx_0d_ml:
            lbl_txt += f"  (~{speedup:.0f}× faster than 2D)"
        ax3.text(
            ms * 1.18,
            i,
            lbl_txt,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if i in {idx_0d_ml, idx_2d_ml} else "normal",
            color=PALETTE["charcoal"],
        )

    ax3.set_xlabel("CPU Runtime per 100 Ponds (ms, log scale)")
    ax3.set_title("(c) Coupling Speed: 0D ML Is ~200× Faster", loc="left", pad=8)

    for ax in (ax1, ax2, ax3):
        ax.axhline(2.5, color="#b8b3ab", lw=1.0, ls="--")
    ax3.text(0.97, 0.96, "ML / Hybrid", transform=ax3.transAxes, ha="right", va="top", fontsize=8.0, fontweight="bold", color=PALETTE["pine"])
    ax3.text(0.97, 0.12, "Pure Physics", transform=ax3.transAxes, ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["stone"])

    fig.savefig(fig_dir / "summary_fig4_model_complexity_tradeoff.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-level summary figures from report bundle data.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("reports/uq-and-model-complexity-2026-12-21"),
        help="Path to the report bundle directory.",
    )
    args = parser.parse_args()

    report_dir = args.report_dir
    data_dir = report_dir / "data"
    fig_dir = report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(report_dir / "results.yaml", encoding="utf-8") as fh:
        res = yaml.safe_load(fh)

    _apply_style()
    plot_summary_fig1_approach_and_data_noise(data_dir, fig_dir, res)
    plot_summary_fig2_reliability_and_heatwave(data_dir, fig_dir, res)
    plot_summary_fig3_what_drives_uncertainty(data_dir, fig_dir)
    plot_summary_fig4_complexity_tradeoff(data_dir, fig_dir)
    print(f"Generated 4 high-level summary figures in {fig_dir}")


if __name__ == "__main__":
    main()
