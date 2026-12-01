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
        ("GeoThermalOperator_CONUS_ZeroShot", "GeoThermalOp (CONUS Zero-Shot)", "#0072B2"),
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
        ("GeoThermalOperator_NoPhi", "GeoThermalOp (No Geodesic φ)", "#D55E00", "--", "v"),
        ("GeoThermalOperator_CONUS_SimToReal", "GeoThermalOp (+φ, Multi-Res)", "#0072B2", "-", "o"),
    ]
    for k, lbl, col, ls, mk in styles_e:
        if k not in models_e:
            continue
        vals = [models_e[k]["metrics_by_res"][rk]["water_rmse_c"] for rk in res_keys]
        lw = 2.6 if k == "GeoThermalOperator_CONUS_SimToReal" else 1.7
        ax_e.plot(res_x, vals, color=col, ls=ls, marker=mk, lw=lw, ms=5.5, label=lbl)
    ax_e.set_xticks(res_x)
    ax_e.set_xticklabels(["64×64\n(Native)", "32×32\n(2× Coarse)", "16×16\n(4× Coarse)", "8×8\n(MOSART-WM)"])
    ax_e.set_ylim(1.55, 4.65)
    ax_e.set_ylabel("2024–2025 Held-Out Water RMSE (°C)")
    ax_e.set_title(f"(b) Exp E: 2024–2025 Resolution Transfer ({exp_e['n_test_scenes_2024_2025']} Scenes / {exp_e['n_complexes']} Lakes)", fontsize=9.8)
    ax_e.legend(loc="upper center", fontsize=7.2, ncol=2, frameon=True, framealpha=0.95)

    # Bottom 2 rows: 4 Iconic Held-Out 2024-2025 CONUS Lake Plumes (Obs on row 1, GeoThermalOp Pred on row 2)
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
            ax2.set_title(f"GeoThermalOp Pred (RMSE={rmse:.2f} °C)", fontsize=8.4)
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
    return outs


if __name__ == "__main__":
    paths = generate_all_conus_figures()
    for p in paths:
        print("Generated figure:", p)
