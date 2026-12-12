from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path("data/conus_cooling_ponds")
DEFAULT_FIG_DIR = Path("docs/figures")

FUEL_COLORS = {
    "COAL": "#4E5D6C",
    "NUC": "#D55E00",
    "NGCC": "#0072B2",
    "NG_STEAM": "#009E73",
    "SOLAR_CSP": "#E69F00",
}
FUEL_LABELS = {
    "COAL": "Coal Steam",
    "NUC": "Nuclear",
    "NGCC": "NGCC",
    "NG_STEAM": "NG Steam",
    "SOLAR_CSP": "Solar CSP",
}


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })


def plot_fig01_fleet_atlas_and_audit(data_dir: Path, fig_dir: Path) -> Path:
    _style()
    pc = pd.read_csv(data_dir / "plant_catalog.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv")
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    ov["year"] = pd.to_datetime(ov["datetime_utc"], utc=True).dt.year

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)

    # (a) CONUS Fleet Map
    ax = axes[0, 0]
    for fuel, col in FUEL_COLORS.items():
        sub = pc[pc["primary_fuel_group"] == fuel]
        if len(sub) == 0:
            continue
        act_rc = sub[(sub["fleet_tier"] != "tier3_retired_2018_2025") & (~sub["is_once_through_pond"])]
        act_oc = sub[(sub["fleet_tier"] != "tier3_retired_2018_2025") & (sub["is_once_through_pond"])]
        ret = sub[sub["fleet_tier"] == "tier3_retired_2018_2025"]
        if len(act_rc):
            ax.scatter(act_rc["longitude"], act_rc["latitude"], s=act_rc["summer_capacity_mw"] * 0.085 + 18,
                       c=col, marker="o", alpha=0.84, edgecolors="k", linewidths=0.5, label=FUEL_LABELS[fuel])
        if len(act_oc):
            ax.scatter(act_oc["longitude"], act_oc["latitude"], s=act_oc["summer_capacity_mw"] * 0.085 + 18,
                       c=col, marker="D", alpha=0.84, edgecolors="k", linewidths=0.5)
        if len(ret):
            ax.scatter(ret["longitude"], ret["latitude"], s=ret["summer_capacity_mw"] * 0.085 + 22,
                       facecolors="none", edgecolors=col, marker="^", linewidths=1.3)
    # Annotate key landmarks cleanly without touching legend
    ann = {
        "Braidwood Generation Station": ("Braidwood/LaSalle (IL)", (-3.5, 3.0)),
        "South Texas Project": ("South Texas (TX)", (2.5, -0.7)),
        "Turkey Point": ("Turkey Point (FL)", (-11.5, -0.8)),
        "Roxboro": ("Roxboro (NC)", (1.6, 0.9)),
        "Boardman": ("Boardman (OR, Ret.)", (1.2, -2.0)),
        "Four Corners": ("Four Corners (NM)", (-2.8, 2.2)),
    }
    for pname, (lbl, (dx, dy)) in ann.items():
        r = pc[pc["plant_name_eia"] == pname]
        if len(r):
            lon, lat = float(r["longitude"].iloc[0]), float(r["latitude"].iloc[0])
            ax.annotate(lbl, (lon, lat), xytext=(lon + dx, lat + dy), fontsize=7.5,
                        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7))
    ax.set_xlim(-124, -69)
    ax.set_ylim(24, 49)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) CONUS Cooling-Pond Fleet (99 Plants / 94 Complexes / 104.6 GW)")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, markerscale=0.75, title="○ RC  ◇ OC  △ Retired", title_fontsize=7.3)

    # (b) Capacity by Climate Region & Fuel
    ax = axes[0, 1]
    piv = pc.pivot_table(index="climate_region", columns="primary_fuel_group", values="summer_capacity_mw", aggfunc="sum", fill_value=0.0) / 1e3
    piv = piv.loc[piv.sum(axis=1).sort_values().index]
    left = np.zeros(len(piv))
    for fuel in ["COAL", "NUC", "NGCC", "NG_STEAM", "SOLAR_CSP"]:
        if fuel not in piv.columns:
            continue
        vals = piv[fuel].to_numpy()
        ax.barh(piv.index, vals, left=left, color=FUEL_COLORS[fuel], label=FUEL_LABELS[fuel], edgecolor="white", linewidth=0.4)
        left += vals
    for i, tot in enumerate(left):
        ax.text(tot + 0.7, i, f"{tot:.1f} GW", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlim(0, left.max() * 1.18)
    ax.set_xlabel("Installed Summer Capacity (GW)")
    ax.set_title("(b) Capacity by Climate Region & Primary Fuel (104.6 GW)")
    ax.legend(loc="lower right", frameon=True)

    # (c) EIA-860 Area Duplication Audit
    ax = axes[1, 0]
    aud = cx[cx["eia_pond_area_sum_acres"].notna() & (cx["eia_pond_area_sum_acres"] > 1) & (cx["sat_water_area_acres"] > 1)].copy()
    styles = {
        "consistent_with_eia860": ("#009E73", "o", "Consistent w/ EIA-860 (n=41)"),
        "multi_unit_duplicated_in_eia860": ("#D55E00", "s", "EIA-860 Multi-Unit Duplicated (n=23)"),
        "multi_unit_split_in_eia860": ("#0072B2", "^", "EIA-860 Multi-Unit Split (n=3)"),
        "open_reservoir_or_bay": ("#CC79A7", "D", "Open Reservoir / Bay (n=18)"),
    }
    for st, (col, mk, lbl) in styles.items():
        sub = aud[aud["eia_area_audit_status"] == st]
        if len(sub):
            ax.scatter(sub["sat_water_area_acres"], sub["eia_pond_area_sum_acres"], c=col, marker=mk, s=42, alpha=0.85, edgecolors="k", linewidths=0.4, label=lbl)
    other = aud[~aud["eia_area_audit_status"].isin(styles.keys())]
    if len(other):
        ax.scatter(other["sat_water_area_acres"], other["eia_pond_area_sum_acres"], c="#999999", marker="x", s=34, label="Other / Partial")
    lims = [3, 4.5e4]
    ax.plot(lims, lims, "k--", lw=1.0, label="1:1 Agreement")
    audit_ann = {
        "W A Parish": (0.14, 1.45),
        "Gibson": (1.55, 1.35),
        "Roxboro": (0.12, 0.85),
        "Braidwood Generation Station": (0.15, 1.60),
    }
    for pname, (mx, my) in audit_ann.items():
        r = aud[aud["rep_plant_name"] == pname]
        if len(r):
            x, y = float(r["sat_water_area_acres"].iloc[0]), float(r["eia_pond_area_sum_acres"].iloc[0])
            ax.annotate(pname.replace(" Generation Station", ""), (x, y), xytext=(x * mx, y * my), fontsize=7.5,
                        arrowprops=dict(arrowstyle="-", color="#444", lw=0.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Landsat Verified Open-Water Area (acres)")
    ax.set_ylabel("Naive Summed EIA-860 Pond Area (acres)")
    ax.set_title("(c) Satellite Audit Exposes 23 Multi-Unit Area Duplications")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # (d) Archived Landsat Scene Balance 2018-2025
    ax = axes[1, 1]
    ov["is_oc_bool"] = ov["is_once_through_pond"].fillna(0).astype(bool)
    yr_piv = ov.groupby(["year", "is_oc_bool"]).size().unstack(fill_value=0)
    yrs = yr_piv.index.to_numpy()
    rc_v = yr_piv[False].to_numpy() if False in yr_piv.columns else np.zeros(len(yrs), dtype=int)
    oc_v = yr_piv[True].to_numpy() if True in yr_piv.columns else np.zeros(len(yrs), dtype=int)
    ax.bar(yrs, rc_v, color="#0072B2", label=f"Recirculating Pond (RC, n={rc_v.sum()})", edgecolor="white")
    ax.bar(yrs, oc_v, bottom=rc_v, color="#E69F00", label=f"Once-Through Pond (OC, n={oc_v.sum()})", edgecolor="white")
    for y, tot in zip(yrs, rc_v + oc_v):
        ax.text(y, tot + 6, str(int(tot)), ha="center", fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, max(int((rc_v + oc_v).max()), 1) * 1.18)
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Accepted Landsat 8/9 Scenes (64×64 UTM)")
    ax.set_title("(d) 2018–2025 Landsat Archive (2,603 Scenes / 93 Complexes)")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout(pad=1.6)
    out = fig_dir / "conus_01_fleet_atlas_and_area_audit.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig02_rankine_validation(data_dir: Path, results: Dict[str, Any], fig_dir: Path) -> Path:
    _style()
    exp_a = results["exp_a_rankine_fleet"]
    fl_df = pd.DataFrame(exp_a["nuclear_all10_first_law"]["stations"]).sort_values("obs_summer_loss_mw")
    eia_map = {r["plant_id_eia"]: r for r in exp_a["nuclear_eia_intake"]["stations"]}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=200)

    # (a) All 10 U.S. Nuclear Stations Summer MWe Loss
    ax = axes[0]
    y = np.arange(len(fl_df))
    h = 0.27
    labels = [f"{r['plant_name'].replace(' Generating Station','').replace(' Generation Station','').replace(' Power Station','')} ({r['state']})" for _, r in fl_df.iterrows()]
    eia_preds = [eia_map[int(r["plant_id_eia"])]["pred_summer_loss_mw"] if int(r["plant_id_eia"]) in eia_map else 0.0 for _, r in fl_df.iterrows()]
    ax.barh(y + h, fl_df["obs_summer_loss_mw"], height=h, color="#222222", label="Observed (EIA-923/NRC)")
    ax.barh(y, fl_df["pred_summer_loss_mw"], height=h, color="#D55E00", label="Zero-Fit First-Law Rankine")
    ax.barh(y - h, eia_preds, height=h, color="#56B4E9", label="Raw EIA-923 Intake Rankine")
    for idx, (_, r) in enumerate(fl_df.iterrows()):
        if int(r["plant_id_eia"]) not in eia_map:
            ax.text(2.0, idx - h, "no EIA intake", va="center", fontsize=7.0, color="#0072B2", style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.set_xlabel("Summer Full-Power Output Loss (MWe)")
    ax.set_title("(a) All 10 U.S. Nuclear Pond Stations\n(463 MW Obs vs 404 MW First-Law)")
    ax.legend(loc="lower right", fontsize=7.5)

    # (b) Pooled Nuclear First-Law Curve vs 677 Station-Months
    ax = axes[1]
    ops = pd.read_csv(data_dir / "eia923_monthly_operations.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")
    era_m = pd.read_csv(data_dir / "era5_monthly_climatology.csv")
    from thermal.conus_fleet import solve_first_law_pond_equilibrium_general
    from thermal.thermodynamics import RankineCondenserModel
    import torch
    nuc = ops[ops["is_nuclear"] & (ops["nrc_power_pct"] >= 98.0) & ops["mw_nuclear_norm_100pct"].notna()].merge(
        era_m[["pond_complex_id", "report_date", "AirTemp_C", "T_eq_C", "K_s_W_m2_K", "Wind_ms"]], on=["pond_complex_id", "report_date"], how="left"
    )
    xs, ys, cs = [], [], []
    for pid, g in nuc.groupby("plant_id_eia"):
        cm = cx.loc[g["pond_complex_id"].iloc[0]]
        t_fl, _ = solve_first_law_pond_equilibrium_general(
            g["AirTemp_C"].to_numpy(), g["T_eq_C"].to_numpy(), g["K_s_W_m2_K"].to_numpy(),
            g["Wind_ms"].to_numpy(), g["q_reject_condenser_mwth"].fillna(0.0).to_numpy(),
            float(cm["reconciled_pond_area_m2"]), bool(cm["is_once_through_pond"]),
            float(cm["mean_withdraw_gpm"]), float(cm["mean_discharge_gpm"]),
            float(cm["river_flush_fraction"]), bool(cm["has_helper_tower"]),
        )
        t_in = t_fl - 2.0
        q25 = np.quantile(t_in, 0.25)
        mw_ref = float(np.median(g["mw_nuclear_norm_100pct"].to_numpy()[t_in <= q25]))
        xs.extend(t_in.tolist())
        ys.extend(((g["mw_nuclear_norm_100pct"].to_numpy() / mw_ref - 1.0) * 100.0).tolist())
        cs.extend([1 if str(g["state"].iloc[0]) in ("TX", "FL", "SC") else 0] * len(g))
    xs, ys, cs = np.array(xs), np.array(ys), np.array(cs)
    ax.scatter(xs[cs == 0], ys[cs == 0], s=14, alpha=0.45, color="#0072B2", label="Midwest / Plains (IL, KS)")
    ax.scatter(xs[cs == 1], ys[cs == 1], s=14, alpha=0.45, color="#D55E00", label="South / Southeast (TX, SC, FL)")
    t_grid = np.linspace(0, 38, 120)
    rm = RankineCondenserModel(design_temp=20.0, base_efficiency=0.33)
    p_grid = rm.condenser_pressure_inhg(torch.as_tensor(t_grid, dtype=torch.float32))
    pen = -rm.pressure_penalty_percent(p_grid).numpy()
    ax.plot(t_grid, pen, "k-", lw=2.2, label="Zero-Fit Rankine Theory")
    ax.set_ylim(-6.5, 2.5)
    ax.set_xlabel("First-Law Modeled Intake Temp (°C)")
    ax.set_ylabel("Relative Full-Power Output Change (%)")
    ax.set_title(f"(b) 677 Full-Power Nuclear Months\n(Pooled r = {exp_a['nuclear_all10_first_law']['pooled_rel_pct_metrics']['r']:.2f})")
    ax.legend(loc="lower left", fontsize=7.6)

    # (c) Fossil Steam Fleet (34 plants, 1,897 months)
    ax = axes[2]
    fos = pd.DataFrame(exp_a["fossil_steam_eia_intake"]["plants"])
    bins = np.linspace(-0.8, 0.6, 15)
    ax.hist(fos["pearson_r_temp_eff"], bins=bins, color="#009E73", edgecolor="white", alpha=0.85)
    ax.axvline(0.0, color="k", ls="--", lw=1.1)
    ax.axvline(fos["pearson_r_temp_eff"].median(), color="#D55E00", ls="-", lw=2.0,
               label=f"Median r = {fos['pearson_r_temp_eff'].median():.2f}\n({100*(fos['pearson_r_temp_eff']<0).mean():.0f}% negative)")
    ax.set_xlabel("Within-Plant Corr(Intake Temp, Efficiency)")
    ax.set_ylabel("Number of Fossil Steam Plants")
    ax.set_title(f"(c) 34 CONUS Fossil Steam Plants\n(Summer drop −{fos['obs_summer_rel_loss_pct'].median():.2f}% vs −{fos['pred_summer_rel_loss_pct'].median():.2f}% theory)")
    ax.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    out = fig_dir / "conus_02_rankine_nuclear_and_fossil_validation.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig03_cross_sensor(data_dir: Path, results: Dict[str, Any], fig_dir: Path) -> Path:
    _style()
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    in_df = ov[ov["eia_intake_avg_c"].notna()].copy()
    exp_b = results["exp_b_cross_sensor"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=200)

    # (a) Pooled Scatter
    ax = axes[0]
    oc_mask = in_df["is_once_through_pond"].fillna(0).astype(bool)
    rc = in_df[~oc_mask]
    oc = in_df[oc_mask]
    ax.scatter(rc["eia_intake_avg_c"], rc["water_p15_c"], s=14, alpha=0.45, color="#0072B2", label=f"RC Ponds (n={len(rc)})")
    ax.scatter(oc["eia_intake_avg_c"], oc["water_p15_c"], s=14, alpha=0.45, color="#E69F00", label=f"OC Ponds (n={len(oc)})")
    ax.plot([0, 40], [0, 40], "k--", lw=1.1, label="1:1 Line")
    ax.fill_between([0, 40], [-3, 37], [3, 43], color="gray", alpha=0.12, label="±3 °C Band")
    p15 = exp_b["pooled_p15_vs_intake"]
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 42)
    ax.set_xlabel("EIA-923 Monthly Avg Intake Temp (°C)")
    ax.set_ylabel("Landsat 8/9 Cool-End p15 Skin Temp (°C)")
    ax.set_title(f"(a) 1,654 Scenes / 67 Complexes\n(r = {p15['r']:.3f}, MAE = {p15['mae']:.2f} °C, bias = {p15['bias']:+.2f} °C)")
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Per-Complex Correlation Histogram
    ax = axes[1]
    pcx = pd.DataFrame(exp_b["per_complex"])
    ax.hist(pcx["r"].dropna(), bins=np.linspace(0.45, 1.0, 18), color="#0072B2", edgecolor="white", alpha=0.85)
    med_r = float(pcx["r"].median())
    ax.axvline(med_r, color="#D55E00", lw=2.2, label=f"Median r = {med_r:.3f}\nMedian MAE = {pcx['mae_c'].median():.2f} °C")
    ax.set_xlabel("Per-Complex Pearson r (Landsat p15 vs EIA-923)")
    ax.set_ylabel("Number of Cooling-Pond Complexes")
    ax.set_title(f"(b) Per-Complex Agreement (n = {len(pcx)} Complexes ≥5 Scenes)")
    ax.legend(loc="upper left", fontsize=8.2)

    # (c) Physical Drivers of Skin-Intake Bias & Plume Spread
    ax = axes[2]
    drv = exp_b["drivers_by_flux_quartile"]
    qs = ["Q1_low", "Q2_mod", "Q3_high", "Q4_vhigh"]
    q_lbls = ["Q1\n(Lowest)", "Q2\n(Mod)", "Q3\n(High)", "Q4\n(Highest)"]
    biases = [drv[q]["skin_minus_intake_bias_c"] for q in qs]
    spreads = [drv[q]["median_plume_spread_c"] for q in qs]
    x = np.arange(len(qs))
    ax.bar(x - 0.18, spreads, width=0.36, color="#D55E00", label="Plume Spread p95−p15 (°C)")
    ax.bar(x + 0.18, biases, width=0.36, color="#009E73", label="Skin−Intake Bias p15−EIA (°C)")
    ax.axhline(0.0, color="k", lw=0.8)
    for i, (sp, bi) in enumerate(zip(spreads, biases)):
        ax.text(i - 0.18, sp + 0.15, f"{sp:.1f}", ha="center", fontsize=7.8)
        ax.text(i + 0.18, bi + (0.15 if bi >= 0 else -0.45), f"{bi:+.1f}", ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(q_lbls)
    ax.set_xlabel("Effective Pond Heat-Flux Quartile")
    ax.set_ylabel("Temperature Difference (°C)")
    ax.set_title("(c) Heat-Flux Drivers of Plume Spread & Skin Bias")
    ax.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    out = fig_dir / "conus_03_cross_sensor_landsat_vs_eia923.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig04_first_law_and_retirements(results: Dict[str, Any], fig_dir: Path) -> Path:
    _style()
    c1 = results["exp_c_first_law_and_retirements"]["first_law_conus"]
    c2 = results["exp_c_first_law_and_retirements"]["tier3_retirement_experiments"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=200)

    # (a) First-Law RMSE across slices
    ax = axes[0]
    slices = [
        ("All 93\nComplexes", c1["overall_93_complexes"]),
        ("23 EIA-Dup\nComplexes", c1["duplicated_23_complexes_audit_impact"]),
        ("RC Ponds\n(Closed)", c1["by_cooling_mode"]["RC_recirculating"]),
        ("OC Ponds\n(Flushed)", c1["by_cooling_mode"]["OC_once_through"]),
    ]
    x = np.arange(len(slices))
    w = 0.26
    teq_v = [s[1]["ambient_teq_72h"]["rmse"] for s in slices]
    unr_v = [s[1]["first_law_unreconciled_eia_sum"]["rmse"] for s in slices]
    rec_v = [s[1]["first_law_reconciled"]["rmse"] for s in slices]
    ax.bar(x - w, teq_v, width=w, color="#999999", label="Ambient T_eq (No Heat)")
    ax.bar(x, unr_v, width=w, color="#E69F00", label="First-Law (Raw EIA Sum)")
    ax.bar(x + w, rec_v, width=w, color="#0072B2", label="First-Law (Reconciled Area)")
    for i in range(len(slices)):
        ax.text(i - w, teq_v[i] + 0.12, f"{teq_v[i]:.2f}", ha="center", fontsize=7.2)
        ax.text(i + w, rec_v[i] + 0.12, f"{rec_v[i]:.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in slices], fontsize=8.3)
    ax.set_ylim(0, max(teq_v) * 1.18)
    ax.set_ylabel("Water Median Temp RMSE (°C)")
    ax.set_title("(a) Zero-ML First-Law Physics (2,603 Scenes)")
    ax.legend(loc="upper right", fontsize=7.5)

    # (b) Tier 3 ON->OFF Excess Temp Drop
    ax = axes[1]
    rdf = pd.DataFrame(c2["complexes"]).sort_values("delta_excess_med_c")
    y = np.arange(len(rdf))
    lbls = [f"{r['rep_plant_name']} ({r['state']})\n[{r['n_on']} ON / {r['n_off']} OFF]" for _, r in rdf.iterrows()]
    ax.barh(y + 0.18, rdf["on_excess_med_c"], height=0.34, color="#D55E00", label="Operating (Q ≥ 50 MWth)")
    ax.barh(y - 0.18, rdf["off_excess_med_c"], height=0.34, color="#56B4E9", label="Retired (Q < 10 MWth)")
    for i, (_, r) in enumerate(rdf.iterrows()):
        ax.text(max(r["on_excess_med_c"], r["off_excess_med_c"]) + 0.15, i, f"−{r['delta_excess_med_c']:.2f} °C", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.8)
    ax.set_xlim(0, rdf["on_excess_med_c"].max() * 1.38)
    ax.set_xlabel("Pond Excess Temp above Ambient (T_med − T_eq, °C)")
    ax.set_title(f"(b) 6 Retired Plants: 6/6 Cooled Immediately\n(Pooled Δ = −{c2['pooled_delta_excess_med_c']:.2f} °C, Welch t = {c2['pooled_welch_t_excess']:.2f})")
    ax.legend(loc="center right", fontsize=7.5)

    # (c) Plume Spread Collapse Upon Retirement
    ax = axes[2]
    ax.barh(y + 0.18, rdf["on_plume_spread_c"], height=0.34, color="#CC79A7", label="Operating Plume Spread")
    ax.barh(y - 0.18, rdf["off_plume_spread_c"], height=0.34, color="#009E73", label="Retired Ambient Spread")
    for i, (_, r) in enumerate(rdf.iterrows()):
        ax.text(max(r["on_plume_spread_c"], r["off_plume_spread_c"]) + 0.15, i, f"−{r['delta_plume_spread_c']:.2f} °C", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['rep_plant_name']} ({r['state']})" for _, r in rdf.iterrows()], fontsize=8.0)
    ax.set_xlim(0, max(rdf["on_plume_spread_c"].max(), rdf["off_plume_spread_c"].max()) * 1.28)
    ax.set_xlabel("Within-Lake Spatial Spread (p95 − p15, °C)")
    ax.set_title(f"(c) Spatial Plume Collapse Post-Shutdown\n(6/6 Narrowed, Pooled Δ = −{c2['pooled_delta_plume_spread_c']:.2f} °C)")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    out = fig_dir / "conus_04_first_law_and_retirement_experiments.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
