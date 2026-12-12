from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from thermal.conus_fleet import ACRES_TO_M2, solve_first_law_pond_equilibrium_general
from thermal.thermodynamics import EdingerSurfaceHeatExchange, RankineCondenserModel

DEFAULT_DATA_DIR = Path("data/conus_cooling_ponds")
DEFAULT_RAW_DIR = Path("data/archive/raw")
DEFAULT_RESULTS_PATH = DEFAULT_DATA_DIR / "conus_study_results.json"


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    m = np.isfinite(yt) & np.isfinite(yp)
    if m.sum() == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r": float("nan"), "r2": float("nan")}
    err = yp[m] - yt[m]
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt[m] - np.mean(yt[m])) ** 2))
    return {
        "n": int(m.sum()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r": _safe_corr(yt[m], yp[m]),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else float("nan"),
    }


def _welch_t(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    se = np.sqrt(np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y))
    return float((np.mean(x) - np.mean(y)) / max(se, 1e-9))


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def merge_study_results(patch: Dict[str, Any], out_path: Path = DEFAULT_RESULTS_PATH) -> Dict[str, Any]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    current: Dict[str, Any] = {}
    if out_path.exists():
        current = json.loads(out_path.read_text(encoding="utf-8"))
    current.update(_sanitize_json(patch))
    out_path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    return current


def _relative_rankine_factor(model: RankineCondenserModel, t_c: np.ndarray, t_ref_c: float) -> np.ndarray:
    p_t = model.condenser_pressure_inhg(torch.as_tensor(t_c, dtype=torch.float32))
    p_ref = model.condenser_pressure_inhg(torch.tensor(float(t_ref_c), dtype=torch.float32))
    pen_t = model.pressure_penalty_fraction(p_t).numpy()
    pen_ref = float(model.pressure_penalty_fraction(p_ref).item())
    return (1.0 - pen_t) / max(1.0 - pen_ref, 0.5)


def run_exp_a_rankine_fleet(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    ops = pd.read_csv(data_dir / "eia923_monthly_operations.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")
    era_m = pd.read_csv(data_dir / "era5_monthly_climatology.csv")
    thermo_nuc = RankineCondenserModel(design_temp=20.0, base_efficiency=0.33, condenser_temp_rise_c=10.0, terminal_temp_diff_c=3.0)

    nuc = ops[ops["is_nuclear"] & (ops["nrc_power_pct"] >= 98.0) & ops["mw_nuclear_norm_100pct"].notna()].copy()
    nuc = nuc.merge(era_m[["pond_complex_id", "report_date", "AirTemp_C", "T_eq_C", "K_s_W_m2_K", "Wind_ms"]], on=["pond_complex_id", "report_date"], how="left")

    station_rows_eia: List[Dict[str, Any]] = []
    station_rows_fl: List[Dict[str, Any]] = []
    pooled_eia_obs, pooled_eia_pred, pooled_fl_obs, pooled_fl_pred = [], [], [], []

    for pid, g in nuc.groupby("plant_id_eia"):
        g = g.sort_values("report_date").copy()
        cid = str(g["pond_complex_id"].iloc[0])
        cmeta = cx.loc[cid]
        t_fl, _ = solve_first_law_pond_equilibrium_general(
            g["AirTemp_C"].to_numpy(), g["T_eq_C"].to_numpy(), g["K_s_W_m2_K"].to_numpy(),
            g["Wind_ms"].to_numpy(), g["q_reject_condenser_mwth"].fillna(0.0).to_numpy(),
            float(cmeta["reconciled_pond_area_m2"]), bool(cmeta["is_once_through_pond"]),
            float(cmeta["mean_withdraw_gpm"]), float(cmeta["mean_discharge_gpm"]),
            float(cmeta["river_flush_fraction"]), bool(cmeta["has_helper_tower"]),
        )
        g["t_first_law_intake_c"] = t_fl - 2.0  # cool-end intake below bulk pond mean

        for mode, tcol, out_list, p_obs, p_pred in [
            ("eia_intake", "eia_intake_avg_c", station_rows_eia, pooled_eia_obs, pooled_eia_pred),
            ("first_law_era5", "t_first_law_intake_c", station_rows_fl, pooled_fl_obs, pooled_fl_pred),
        ]:
            sub = g[g[tcol].notna()].copy()
            if len(sub) < 10:
                continue
            q25 = float(sub[tcol].quantile(0.25))
            q75 = float(sub[tcol].quantile(0.75))
            cool = sub[sub[tcol] <= q25]
            hot = sub[sub[tcol] >= q75]
            t_ref = float(cool[tcol].median())
            mw_ref = float(cool["mw_nuclear_norm_100pct"].median())
            rel = _relative_rankine_factor(thermo_nuc, sub[tcol].to_numpy(), t_ref)
            mw_pred = mw_ref * rel
            mw_obs = sub["mw_nuclear_norm_100pct"].to_numpy()
            m = _reg_metrics(mw_obs, mw_pred)
            obs_loss = float(mw_ref - hot["mw_nuclear_norm_100pct"].median())
            pred_loss = float(mw_ref - np.median(mw_pred[sub[tcol].to_numpy() >= q75]))
            out_list.append({
                "plant_id_eia": int(pid), "plant_name": str(sub["plant_name_eia"].iloc[0]),
                "state": str(sub["state"].iloc[0]), "pond_complex_id": cid, "temp_source": mode,
                "n_full_power_months": int(len(sub)), "t_ref_c": t_ref,
                "t_min_c": float(sub[tcol].min()), "t_max_c": float(sub[tcol].max()),
                "mw_ref_cold": mw_ref, "obs_summer_loss_mw": obs_loss, "pred_summer_loss_mw": pred_loss,
                "obs_summer_loss_pct": 100.0 * obs_loss / mw_ref, "pred_summer_loss_pct": 100.0 * pred_loss / mw_ref,
                "rmse_mw": m["rmse"], "mae_mw": m["mae"], "pearson_r": m["r"],
            })
            p_obs.extend(((mw_obs - mw_ref) / mw_ref * 100.0).tolist())
            p_pred.extend(((mw_pred - mw_ref) / mw_ref * 100.0).tolist())

    # A2: CONUS Fossil Steam fleet (directly measured efficiency vs EIA-923 intake temperature)
    thermo_fos = RankineCondenserModel(design_temp=20.0, base_efficiency=0.36, condenser_temp_rise_c=10.0, terminal_temp_diff_c=3.0)
    fos = ops[(~ops["is_nuclear"]) & ops["primary_fuel_group"].isin(["COAL", "NG_STEAM", "OIL_OTHER"])].copy()
    fos = fos[fos["observed_fossil_st_eff"].between(0.15, 0.50) & fos["eia_intake_avg_c"].notna() & (fos["capacity_factor"] >= 0.35)]
    fos_rows: List[Dict[str, Any]] = []
    fos_obs_all, fos_pred_all = [], []
    for pid, g in fos.groupby("plant_id_eia"):
        if len(g) < 12 or (g["eia_intake_avg_c"].max() - g["eia_intake_avg_c"].min()) < 10.0:
            continue
        q25 = float(g["eia_intake_avg_c"].quantile(0.25))
        q75 = float(g["eia_intake_avg_c"].quantile(0.75))
        cool, hot = g[g["eia_intake_avg_c"] <= q25], g[g["eia_intake_avg_c"] >= q75]
        t_ref = float(cool["eia_intake_avg_c"].median())
        eff_ref = float(cool["observed_fossil_st_eff"].median())
        rel_pred = _relative_rankine_factor(thermo_fos, g["eia_intake_avg_c"].to_numpy(), t_ref) - 1.0
        rel_obs = g["observed_fossil_st_eff"].to_numpy() / eff_ref - 1.0
        fos_rows.append({
            "plant_id_eia": int(pid), "plant_name": str(g["plant_name_eia"].iloc[0]),
            "state": str(g["state"].iloc[0]), "fuel_group": str(g["primary_fuel_group"].iloc[0]),
            "n_months": int(len(g)), "mean_cf": float(g["capacity_factor"].mean()),
            "eff_ref_cold": eff_ref,
            "obs_summer_rel_loss_pct": float((1.0 - hot["observed_fossil_st_eff"].median() / eff_ref) * 100.0),
            "pred_summer_rel_loss_pct": float(-np.median(rel_pred[g["eia_intake_avg_c"].to_numpy() >= q75]) * 100.0),
            "pearson_r_temp_eff": _safe_corr(g["eia_intake_avg_c"].to_numpy(), g["observed_fossil_st_eff"].to_numpy()),
        })
        fos_obs_all.extend((rel_obs * 100.0).tolist())
        fos_pred_all.extend((rel_pred * 100.0).tolist())

    fos_df = pd.DataFrame(fos_rows)
    return {
        "nuclear_eia_intake": {
            "n_stations": len(station_rows_eia),
            "total_full_power_months": int(sum(r["n_full_power_months"] for r in station_rows_eia)),
            "total_obs_summer_loss_mw": float(sum(r["obs_summer_loss_mw"] for r in station_rows_eia)),
            "total_pred_summer_loss_mw": float(sum(r["pred_summer_loss_mw"] for r in station_rows_eia)),
            "pooled_rel_pct_metrics": _reg_metrics(np.array(pooled_eia_obs), np.array(pooled_eia_pred)),
            "stations": sorted(station_rows_eia, key=lambda r: -r["mw_ref_cold"]),
        },
        "nuclear_all10_first_law": {
            "n_stations": len(station_rows_fl),
            "total_full_power_months": int(sum(r["n_full_power_months"] for r in station_rows_fl)),
            "total_obs_summer_loss_mw": float(sum(r["obs_summer_loss_mw"] for r in station_rows_fl)),
            "total_pred_summer_loss_mw": float(sum(r["pred_summer_loss_mw"] for r in station_rows_fl)),
            "pooled_rel_pct_metrics": _reg_metrics(np.array(pooled_fl_obs), np.array(pooled_fl_pred)),
            "stations": sorted(station_rows_fl, key=lambda r: -r["mw_ref_cold"]),
        },
        "fossil_steam_eia_intake": {
            "n_plants": int(len(fos_df)),
            "total_plant_months": int(fos_df["n_months"].sum()) if len(fos_df) else 0,
            "median_obs_summer_rel_loss_pct": float(fos_df["obs_summer_rel_loss_pct"].median()) if len(fos_df) else float("nan"),
            "median_pred_summer_rel_loss_pct": float(fos_df["pred_summer_rel_loss_pct"].median()) if len(fos_df) else float("nan"),
            "frac_negative_temp_eff_corr": float((fos_df["pearson_r_temp_eff"] < 0).mean()) if len(fos_df) else float("nan"),
            "pooled_rel_pct_metrics": _reg_metrics(np.array(fos_obs_all), np.array(fos_pred_all)),
            "by_fuel": fos_df.groupby("fuel_group").agg(
                n_plants=("plant_id_eia", "count"),
                median_obs_loss_pct=("obs_summer_rel_loss_pct", "median"),
                median_pred_loss_pct=("pred_summer_rel_loss_pct", "median"),
                median_r=("pearson_r_temp_eff", "median"),
            ).to_dict(orient="index") if len(fos_df) else {},
            "plants": fos_rows,
        },
    }


def run_exp_b_cross_sensor(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    ov["plume_spread_c"] = ov["water_p95_c"] - ov["water_p15_c"]
    in_df = ov[ov["eia_intake_avg_c"].notna()].copy()
    in_df["skin_minus_intake_c"] = in_df["water_p15_c"] - in_df["eia_intake_avg_c"]
    in_df["med_minus_intake_c"] = in_df["water_median_c"] - in_df["eia_intake_avg_c"]
    di_df = ov[ov["eia_disch_avg_c"].notna()].copy()

    per_cx = []
    for cid, g in in_df.groupby("pond_complex_id"):
        if len(g) < 5:
            continue
        m_p15 = _reg_metrics(g["eia_intake_avg_c"].to_numpy(), g["water_p15_c"].to_numpy())
        per_cx.append({
            "pond_complex_id": str(cid), "rep_plant_name": str(g["rep_plant_name"].iloc[0]),
            "state": str(g["state"].iloc[0]), "is_once_through_pond": bool(g["is_once_through_pond"].iloc[0]),
            "n_scenes": int(len(g)), "r": m_p15["r"], "mae_c": m_p15["mae"], "rmse_c": m_p15["rmse"],
            "bias_c": m_p15["bias"], "median_plume_spread_c": float(g["plume_spread_c"].median()),
        })
    per_cx_df = pd.DataFrame(per_cx)

    def _group_bias(df: pd.DataFrame, col: str) -> Dict[str, Any]:
        out = {}
        for k, g in df.groupby(col):
            m = _reg_metrics(g["eia_intake_avg_c"].to_numpy(), g["water_p15_c"].to_numpy())
            out[str(k)] = {
                "n_scenes": int(len(g)), "n_complexes": int(g["pond_complex_id"].nunique()),
                "skin_minus_intake_bias_c": m["bias"], "mae_c": m["mae"], "rmse_c": m["rmse"],
                "r": m["r"], "median_plume_spread_c": float(g["plume_spread_c"].median()),
            }
        return out

    in_df["cooling_mode"] = np.where(in_df["is_once_through_pond"], "OC_once_through", "RC_recirculating")
    in_df["depth_bucket"] = np.where(in_df["pond_depth_m"] >= 4.0, "deep_ge_4m", "shallow_lt_4m")
    in_df["flux_quartile"] = pd.qcut(in_df["effective_pond_flux_w_m2"].rank(method="first"), 4, labels=["Q1_low", "Q2_mod", "Q3_high", "Q4_vhigh"]).astype(str)

    return {
        "n_intake_scenes": int(len(in_df)),
        "n_intake_complexes": int(in_df["pond_complex_id"].nunique()),
        "n_disch_scenes": int(len(di_df)),
        "n_disch_complexes": int(di_df["pond_complex_id"].nunique()),
        "pooled_p15_vs_intake": _reg_metrics(in_df["eia_intake_avg_c"].to_numpy(), in_df["water_p15_c"].to_numpy()),
        "pooled_median_vs_intake": _reg_metrics(in_df["eia_intake_avg_c"].to_numpy(), in_df["water_median_c"].to_numpy()),
        "pooled_p95_vs_discharge": _reg_metrics(di_df["eia_disch_avg_c"].to_numpy(), di_df["water_p95_c"].to_numpy()),
        "pooled_median_vs_discharge": _reg_metrics(di_df["eia_disch_avg_c"].to_numpy(), di_df["water_median_c"].to_numpy()),
        "per_complex_summary": {
            "n_complexes_ge5": int(len(per_cx_df)),
            "median_r": float(per_cx_df["r"].median()),
            "median_mae_c": float(per_cx_df["mae_c"].median()),
            "median_bias_c": float(per_cx_df["bias_c"].median()),
            "iqr_r": [float(per_cx_df["r"].quantile(0.25)), float(per_cx_df["r"].quantile(0.75))],
        },
        "drivers_by_cooling_mode": _group_bias(in_df, "cooling_mode"),
        "drivers_by_depth": _group_bias(in_df, "depth_bucket"),
        "drivers_by_flux_quartile": _group_bias(in_df, "flux_quartile"),
        "drivers_by_climate_region": _group_bias(in_df, "climate_region"),
        "per_complex": per_cx,
    }


def run_exp_c_first_law_and_retirements(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")

    # Recompute naive unreconciled First-Law using raw EIA-860 summed pond area
    t_unrec = np.empty(len(ov), dtype=np.float32)
    audit_col = []
    for cid, idxs in ov.groupby("pond_complex_id").groups.items():
        cmeta = cx.loc[cid]
        sub = ov.loc[idxs]
        sum_ac = float(cmeta["eia_pond_area_sum_acres"]) if pd.notna(cmeta["eia_pond_area_sum_acres"]) and float(cmeta["eia_pond_area_sum_acres"]) > 0 else float(cmeta["reconciled_pond_area_acres"])
        t_u, _ = solve_first_law_pond_equilibrium_general(
            sub["AirTemp_72h_C"].to_numpy(), sub["T_eq_72h_C"].to_numpy(), sub["K_s_72h"].to_numpy(),
            sub["Wind_24h_ms"].to_numpy(), sub["q_reject_effective_mwth"].to_numpy(),
            sum_ac * ACRES_TO_M2, bool(cmeta["is_once_through_pond"]),
            float(cmeta["mean_withdraw_gpm"]), float(cmeta["mean_discharge_gpm"]),
            float(cmeta["river_flush_fraction"]), bool(cmeta["has_helper_tower"]),
        )
        t_unrec[idxs] = t_u
    ov["first_law_unreconciled_c"] = t_unrec
    ov["eia_area_audit_status"] = ov["pond_complex_id"].map(cx["eia_area_audit_status"])
    ov["cooling_mode"] = np.where(ov["is_once_through_pond"], "OC_once_through", "RC_recirculating")

    def _eval_slice(df: pd.DataFrame) -> Dict[str, Any]:
        y = df["water_median_c"].to_numpy()
        return {
            "n_scenes": int(len(df)),
            "n_complexes": int(df["pond_complex_id"].nunique()),
            "ambient_teq_72h": _reg_metrics(y, df["T_eq_72h_C"].to_numpy()),
            "first_law_reconciled": _reg_metrics(y, df["first_law_t_lake_c"].to_numpy()),
            "first_law_unreconciled_eia_sum": _reg_metrics(y, df["first_law_unreconciled_c"].to_numpy()),
        }

    dup_df = ov[ov["eia_area_audit_status"] == "multi_unit_duplicated_in_eia860"]
    c1 = {
        "overall_93_complexes": _eval_slice(ov),
        "duplicated_23_complexes_audit_impact": _eval_slice(dup_df),
        "by_cooling_mode": {str(k): _eval_slice(g) for k, g in ov.groupby("cooling_mode")},
        "by_fuel_group": {str(k): _eval_slice(g) for k, g in ov.groupby("primary_fuel_group")},
        "by_climate_region": {str(k): _eval_slice(g) for k, g in ov.groupby("climate_region")},
    }

    # C2: Tier 3 retired plants ON -> OFF natural experiments
    t3 = ov[ov["fleet_tier"] == "tier3_retired_2018_2025"].copy()
    t3["excess_med_c"] = t3["water_median_c"] - t3["T_eq_72h_C"]
    t3["excess_p95_c"] = t3["water_p95_c"] - t3["T_eq_72h_C"]
    t3["plume_spread_c"] = t3["water_p95_c"] - t3["water_p15_c"]
    t3["fl_excess_c"] = t3["first_law_t_lake_c"] - t3["T_eq_72h_C"]

    ret_rows = []
    on_all, off_all, on_sp_all, off_sp_all = [], [], [], []
    for cid, g in t3.groupby("pond_complex_id"):
        on_g = g[g["q_reject_effective_mwth"] >= 50.0]
        off_g = g[g["q_reject_effective_mwth"] < 10.0]
        if len(on_g) < 2 or len(off_g) < 2:
            continue
        on_all.extend(on_g["excess_med_c"].tolist())
        off_all.extend(off_g["excess_med_c"].tolist())
        on_sp_all.extend(on_g["plume_spread_c"].tolist())
        off_sp_all.extend(off_g["plume_spread_c"].tolist())
        ret_rows.append({
            "pond_complex_id": str(cid), "rep_plant_name": str(g["rep_plant_name"].iloc[0]),
            "state": str(g["state"].iloc[0]), "fuel_group": str(g["primary_fuel_group"].iloc[0]),
            "n_on": int(len(on_g)), "n_off": int(len(off_g)),
            "mean_q_on_mwth": float(on_g["q_reject_effective_mwth"].mean()),
            "on_excess_med_c": float(on_g["excess_med_c"].mean()),
            "off_excess_med_c": float(off_g["excess_med_c"].mean()),
            "delta_excess_med_c": float(on_g["excess_med_c"].mean() - off_g["excess_med_c"].mean()),
            "on_fl_pred_excess_c": float(on_g["fl_excess_c"].mean()),
            "on_plume_spread_c": float(on_g["plume_spread_c"].mean()),
            "off_plume_spread_c": float(off_g["plume_spread_c"].mean()),
            "delta_plume_spread_c": float(on_g["plume_spread_c"].mean() - off_g["plume_spread_c"].mean()),
            "welch_t_excess": _welch_t(on_g["excess_med_c"].to_numpy(), off_g["excess_med_c"].to_numpy()),
        })

    c2 = {
        "n_paired_retired_complexes": len(ret_rows),
        "pooled_n_on": len(on_all), "pooled_n_off": len(off_all),
        "pooled_on_excess_med_c": float(np.mean(on_all)),
        "pooled_off_excess_med_c": float(np.mean(off_all)),
        "pooled_delta_excess_med_c": float(np.mean(on_all) - np.mean(off_all)),
        "pooled_welch_t_excess": _welch_t(np.array(on_all), np.array(off_all)),
        "pooled_on_plume_spread_c": float(np.mean(on_sp_all)),
        "pooled_off_plume_spread_c": float(np.mean(off_sp_all)),
        "pooled_delta_plume_spread_c": float(np.mean(on_sp_all) - np.mean(off_sp_all)),
        "pooled_welch_t_spread": _welch_t(np.array(on_sp_all), np.array(off_sp_all)),
        "complexes": sorted(ret_rows, key=lambda r: -r["delta_excess_med_c"]),
    }
    return {"first_law_conus": c1, "tier3_retirement_experiments": c2}


def run_exp_f_climate_vulnerability(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Dict[str, Any]:
    pc = pd.read_csv(data_dir / "plant_catalog.csv")
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")
    ops = pd.read_csv(data_dir / "eia923_monthly_operations.csv")
    ov = pd.read_csv(data_dir / "overpass_matched_dataset.csv")

    # Empirical cool-end intake offset relative to bulk pond median (measured from CONUS matched scenes)
    matched = ov[ov["eia_intake_avg_c"].notna()]
    emp_intake_offset_c = float(np.clip(np.median(matched["water_median_c"] - matched["eia_intake_avg_c"]), 0.5, 4.0))

    active = pc[pc["fleet_tier"].isin(["tier1_primary_active", "tier2_extended_active"])].copy()
    q95_eia = ops.groupby("plant_id_eia")["q_reject_condenser_mwth"].quantile(0.95)
    active["q_peak_mwth"] = active["plant_id_eia"].map(q95_eia)
    # Physical fallback for Solana CSP or missing heat-rejection rows
    miss = active["q_peak_mwth"].isna() | (active["q_peak_mwth"] <= 1.0)
    active.loc[miss, "q_peak_mwth"] = active.loc[miss, "summer_capacity_mw"] * (1.0 / 0.35 - 1.0)

    # Physical cooling-duty allocation:
    # - Primary tower plants (cooling_type_1 in {RI, RN}) reject heat via evaporative cooling tower (WetBulb + 7 C approach)
    #   rather than their small 7-93 acre holding/blowdown ponds.
    # - Hybrid pond+tower plants (cooling_type_1 == RC and cooling_type_2 in {RI, RN, RF}) reject ~50% heat via pond, 50% tower.
    active["is_primary_tower"] = active["cooling_type_1"].isin(["RI", "RN", "RF"])
    active["is_hybrid_pond_tower"] = (~active["is_primary_tower"]) & active["cooling_type_2"].isin(["RI", "RN", "RF"])
    active["q_pond_peak_mwth"] = np.where(
        active["is_primary_tower"], 0.0,
        np.where(active["is_hybrid_pond_tower"], 0.50 * active["q_peak_mwth"], active["q_peak_mwth"]),
    )
    # Sum active pond heat rejection per complex so shared lakes reflect full combined pond thermal load
    cx_q_peak = active.groupby("pond_complex_id")["q_pond_peak_mwth"].sum().to_dict()

    # Extract 2018-2025 JJA 72-hr rolling heatwave (p95 of T_eq_C) & summer mean meteorology per complex
    jja_met: Dict[str, Dict[str, float]] = {}
    era_dir = raw_dir / "era5_hourly"
    for cid in active["pond_complex_id"].unique():
        df = pd.read_parquet(era_dir / f"{cid}_era5_hourly_2018_2025.parquet")
        jja = df[df.index.month.isin([6, 7, 8])][["AirTemp_C", "RH_pct", "Wind_ms", "Shortwave_Wm2", "T_eq_C"]].rolling(72, min_periods=24).mean().dropna()
        idx_p95 = (jja["T_eq_C"] - jja["T_eq_C"].quantile(0.95)).abs().idxmin()
        row = jja.loc[idx_p95]
        jja_met[cid] = {
            "air_p95": float(row["AirTemp_C"]), "rh_p95": float(row["RH_pct"]),
            "wind_p95": float(row["Wind_ms"]), "sw_p95": float(row["Shortwave_Wm2"]),
            "teq_p95": float(row["T_eq_C"]), "air_mean": float(jja["AirTemp_C"].mean()),
        }

    scenarios = [
        ("baseline_2018_2025_p95", 0.0, 1.00),
        ("moderate_plus2C_m10w", 2.0, 0.90),
        ("severe_plus4C_m15w", 4.0, 0.85),
        ("extreme_plus6C_m20w", 6.0, 0.80),
    ]
    thermo = RankineCondenserModel(design_temp=20.0, base_efficiency=0.35, condenser_temp_rise_c=10.0, terminal_temp_diff_c=3.0, trip_temp=40.0)

    scen_out: Dict[str, Any] = {}
    plant_records_severe: List[Dict[str, Any]] = []

    for sname, dt_air, w_mult in scenarios:
        rows = []
        for _, p in active.iterrows():
            cid = str(p["pond_complex_id"])
            cmeta = cx.loc[cid]
            met = jja_met[cid]
            air_s = met["air_p95"] + dt_air
            wind_s = max(0.5, met["wind_p95"] * w_mult)
            surf = EdingerSurfaceHeatExchange.compute(air_s, met["rh_p95"], wind_s, met["sw_p95"])
            t_eq_s = float(surf.equilibrium_temp_c.item())
            t_wb_s = float(surf.wet_bulb_c.item())
            k_s_s = float(surf.exchange_coeff_w_m2_k.item())
            if bool(p["is_primary_tower"]):
                # Evaporative cooling tower intake = wet-bulb + 7 C design approach
                t_bulk = t_wb_s + 7.0
                t_intake = t_bulk
                cmode = "Tower_aux_pond"
            else:
                # For open-water once-through lakes where EIA reported a tiny basin typo, use larger of reconciled & satellite area
                area_m2 = float(cmeta["reconciled_pond_area_m2"])
                if str(p["cooling_type_1"]) in ("ON", "OC") and pd.notna(cmeta["sat_water_area_acres"]):
                    area_m2 = max(area_m2, float(cmeta["sat_water_area_acres"]) * ACRES_TO_M2)
                is_oc = bool(cmeta["is_once_through_pond"]) or str(p["cooling_type_1"]) == "ON"
                t_bulk_arr, _ = solve_first_law_pond_equilibrium_general(
                    np.array([air_s]), np.array([t_eq_s]), np.array([k_s_s]), np.array([wind_s]),
                    np.array([cx_q_peak[cid]]), area_m2, is_oc,
                    float(cmeta["mean_withdraw_gpm"]), float(cmeta["mean_discharge_gpm"]),
                    float(cmeta["river_flush_fraction"]),
                    bool(cmeta["has_helper_tower"]) or bool(p["is_hybrid_pond_tower"]),
                )
                t_bulk = float(t_bulk_arr[0])
                t_intake = max(t_bulk - emp_intake_offset_c, t_eq_s)
                cmode = "OC_once_through" if is_oc else "RC_recirculating"
            cap = float(p["summer_capacity_mw"])
            steam_frac = 0.35 if str(p["primary_fuel_group"]) == "NGCC" else 1.0
            disp = thermo.dispatch_and_heat_rejection(t_intake, target_mw=cap * steam_frac, fixed_thermal_input=True)
            derate_mw = float(disp["derate_mw"].item())
            tripped = bool(disp["tripped"].item())
            if tripped:
                derate_mw = cap
            rows.append({
                "plant_id_eia": int(p["plant_id_eia"]), "plant_name": str(p["plant_name_eia"]),
                "state": str(p["state"]), "climate_region": str(p["climate_region"]),
                "primary_fuel_group": str(p["primary_fuel_group"]), "pond_complex_id": cid,
                "cooling_mode": cmode,
                "summer_capacity_mw": cap, "t_eq_c": t_eq_s, "t_pond_bulk_c": t_bulk, "t_intake_c": t_intake,
                "derate_mw": derate_mw, "derate_pct": 100.0 * derate_mw / max(cap, 1.0), "tripped_40c": tripped,
            })
        sdf = pd.DataFrame(rows)
        if sname == "severe_plus4C_m15w":
            plant_records_severe = rows
        scen_out[sname] = {
            "delta_air_c": dt_air, "wind_multiplier": w_mult,
            "total_active_gw": float(sdf["summer_capacity_mw"].sum() / 1e3),
            "total_derate_gw": float(sdf["derate_mw"].sum() / 1e3),
            "fleet_derate_pct": float(100.0 * sdf["derate_mw"].sum() / sdf["summer_capacity_mw"].sum()),
            "n_plants_intake_ge_32c": int((sdf["t_intake_c"] >= 32.0).sum()),
            "gw_intake_ge_32c": float(sdf.loc[sdf["t_intake_c"] >= 32.0, "summer_capacity_mw"].sum() / 1e3),
            "n_plants_intake_ge_35c": int((sdf["t_intake_c"] >= 35.0).sum()),
            "gw_intake_ge_35c": float(sdf.loc[sdf["t_intake_c"] >= 35.0, "summer_capacity_mw"].sum() / 1e3),
            "n_plants_tripped_40c": int(sdf["tripped_40c"].sum()),
            "gw_tripped_40c": float(sdf.loc[sdf["tripped_40c"], "summer_capacity_mw"].sum() / 1e3),
            "mean_t_intake_c": float(sdf["t_intake_c"].mean()),
            "p90_t_intake_c": float(sdf["t_intake_c"].quantile(0.90)),
            "by_climate_region": sdf.groupby("climate_region").agg(
                n_plants=("plant_id_eia", "count"), cap_gw=("summer_capacity_mw", lambda s: s.sum() / 1e3),
                derate_gw=("derate_mw", lambda s: s.sum() / 1e3), mean_t_intake_c=("t_intake_c", "mean"),
                n_ge_35c=("t_intake_c", lambda s: int((s >= 35.0).sum())),
            ).to_dict(orient="index"),
            "by_fuel_group": sdf.groupby("primary_fuel_group").agg(
                n_plants=("plant_id_eia", "count"), cap_gw=("summer_capacity_mw", lambda s: s.sum() / 1e3),
                derate_gw=("derate_mw", lambda s: s.sum() / 1e3), mean_t_intake_c=("t_intake_c", "mean"),
            ).to_dict(orient="index"),
            "by_cooling_mode": sdf.groupby("cooling_mode").agg(
                n_plants=("plant_id_eia", "count"), cap_gw=("summer_capacity_mw", lambda s: s.sum() / 1e3),
                derate_gw=("derate_mw", lambda s: s.sum() / 1e3), mean_t_intake_c=("t_intake_c", "mean"),
            ).to_dict(orient="index"),
        }

    top15 = sorted(plant_records_severe, key=lambda r: (-r["derate_mw"], -r["t_intake_c"]))[:15]
    return {
        "n_active_plants": int(len(active)),
        "total_active_capacity_gw": float(active["summer_capacity_mw"].sum() / 1e3),
        "empirical_bulk_minus_intake_offset_c": emp_intake_offset_c,
        "scenarios": scen_out,
        "top15_vulnerable_severe_plus4C": top15,
        "all_plants_severe_plus4C": plant_records_severe,
    }


def run_exp_h_cems_observational(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Dict[str, Any]:
    """
    Exp H (Parts H1-H4): Quantitative Observational & Physical Audit of Hourly EPA CAMD CEMS
    Fossil Heat Input across the CONUS Cooling-Pond Fleet:
      - H1: Coverage, unit-to-pond audit, and monthly CEMS-vs-EIA-923 cross-validation.
      - H2: Causal sub-monthly fossil outage & load-surge natural experiments within active EIA months.
      - H3: Zero-ML First-Law Ryan-Harleman accuracy shootout (Monthly EIA vs Hourly CEMS windows).
      - H4: Hourly full-load fossil steam Rankine validation (isolating condenser backpressure from
            partial-load heat-rate confounding seen in monthly EIA-923 Exp A2).
    """
    data_dir = Path(data_dir)
    raw_dir = Path(raw_dir)
    cems_ov_path = data_dir / "cems_overpass_hourly_features.csv"
    cov_path = data_dir / "cems_complex_coverage.csv"
    umap_path = data_dir / "cems_unit_pond_mapping.csv"
    if not cems_ov_path.exists():
        raise FileNotFoundError(f"CEMS overpass features not found: {cems_ov_path}. Run `thermal-conus-fleet --stage cems`.")

    cems_ov = pd.read_csv(cems_ov_path)
    cov = pd.read_csv(cov_path)
    umap = pd.read_csv(umap_path)
    cx = pd.read_csv(data_dir / "pond_complexes.csv").set_index("pond_complex_id")

    # Merge satellite scene observations (Landsat + ECOSTRESS) onto CEMS overpass table
    ls = pd.read_csv(data_dir / "overpass_matched_dataset.csv")
    ls["sensor"] = "landsat"
    frames = [ls]
    eco_path = data_dir / "ecostress_overpass_matched.csv"
    if eco_path.exists():
        eco = pd.read_csv(eco_path)
        if len(eco) > 0:
            eco["sensor"] = "ecostress"
            frames.append(eco)
    sat = pd.concat(frames, ignore_index=True, sort=False)
    join_keys = ["sensor", "pond_complex_id", "item_id"]
    c_extra = [c for c in cems_ov.columns if c not in sat.columns or c in join_keys]
    df = sat.merge(cems_ov[c_extra].drop_duplicates(join_keys), on=join_keys, how="inner")
    df["cems_matched"] = df["cems_matched"].fillna(False).astype(bool)
    df["has_nuclear"] = df["has_nuclear"].fillna(False).astype(bool)
    df["is_mixed_cooling_complex"] = df["is_mixed_cooling_complex"].fillna(False).astype(bool)
    df["excess_med_c"] = df["water_median_c"] - df["T_eq_72h_C"]
    df["excess_p95_c"] = df["water_p95_c"] - df["T_eq_72h_C"]
    df["plume_spread_c"] = df["water_p95_c"] - df["water_p15_c"]
    df["cooling_mode"] = np.where(df["is_once_through_pond"], "OC_once_through", "RC_recirculating")

    # ------------------------------------------------------------------
    # H1: Coverage, Unit Audit & Monthly CEMS-vs-EIA-923 Cross-Validation
    # ------------------------------------------------------------------
    cov_arch = cov[cov["has_cems_archive"].astype(bool)]
    r_fuel_vals = cov_arch["monthly_fuel_r_cems_vs_eia"].dropna()
    r_q_vals = cov_arch["monthly_q_reject_r_cems_vs_eia"].dropna()

    def _match_breakdown(sub: pd.DataFrame) -> Dict[str, Any]:
        fos = sub[~sub["has_nuclear"]]
        m = fos[fos["cems_matched"]]
        return {
            "n_total_scenes": int(len(sub)),
            "n_fossil_scenes": int(len(fos)),
            "n_cems_matched": int(len(m)),
            "fossil_match_pct": float(100.0 * len(m) / max(len(fos), 1)),
            "n_submonthly_outage": int(m["cems_is_submonthly_outage_72h"].sum()),
            "n_submonthly_curtail": int(m["cems_is_submonthly_curtail_72h"].sum()),
            "n_submonthly_surge": int(m["cems_is_submonthly_surge_72h"].sum()),
            "n_high_divergence_40pct": int((m["cems_rel_divergence_72h"].abs() >= 0.40).sum()),
            "outage_pct_of_active_eia": float(
                100.0 * m["cems_is_submonthly_outage_72h"].sum() / max((m["q_reject_eia_monthly_mwth"] >= 50.0).sum(), 1)
            ),
        }

    by_fuel_h1: Dict[str, Any] = {}
    for fg, g in df[~df["has_nuclear"]].groupby("primary_fuel_group"):
        by_fuel_h1[str(fg)] = _match_breakdown(g)

    h1 = {
        "n_cems_plants_mapped": int(umap["plant_id_eia"].nunique()),
        "n_cems_complexes_archived": int(cov["has_cems_archive"].sum()),
        "n_cems_complexes_pond_linked": int((cov["n_cems_units_pond_linked"] > 0).sum()),
        "n_cems_units_total": int(len(umap)),
        "n_cems_units_pond_linked": int(umap["is_pond_linked"].sum()),
        "n_cems_units_gt_excluded": int((umap["unit_prime_mover_class"] == "GT_SIMPLE").sum()),
        "n_cems_units_tower_excluded": int(((~umap["is_pond_linked"]) & (umap["unit_prime_mover_class"] != "GT_SIMPLE")).sum()),
        "n_eia_epa_id_mismatches_resolved": int(
            umap[umap["plant_id_eia"] != umap["plant_id_epa"]]["plant_id_eia"].nunique()
        ),
        "n_mixed_cooling_complexes": int(umap.loc[umap["is_mixed_cooling_plant"].astype(bool), "pond_complex_id"].nunique()),
        "total_unit_hours_archived": int(cov["n_unit_hours"].sum()),
        "monthly_fuel_r_cems_vs_eia": {
            "n_complexes": int(len(r_fuel_vals)),
            "median_r": float(r_fuel_vals.median()) if len(r_fuel_vals) else float("nan"),
            "iqr_r": [float(r_fuel_vals.quantile(0.25)), float(r_fuel_vals.quantile(0.75))] if len(r_fuel_vals) else [],
            "frac_ge_090": float((r_fuel_vals >= 0.90).mean()) if len(r_fuel_vals) else float("nan"),
        },
        "monthly_q_reject_r_cems_vs_eia": {
            "n_complexes": int(len(r_q_vals)),
            "median_r": float(r_q_vals.median()) if len(r_q_vals) else float("nan"),
        },
        "overpass_matching": {
            "combined": _match_breakdown(df),
            "landsat": _match_breakdown(df[df["sensor"] == "landsat"]),
            "ecostress": _match_breakdown(df[df["sensor"] == "ecostress"]),
            "by_fuel_combined": by_fuel_h1,
        },
    }

    # ------------------------------------------------------------------
    # H2: Causal Sub-Monthly Outage & Surge Natural Experiment (Active EIA Months)
    # ------------------------------------------------------------------
    def _outage_experiment(sub: pd.DataFrame) -> Dict[str, Any]:
        act = sub[sub["cems_matched"] & (sub["q_reject_eia_monthly_mwth"] >= 50.0)].copy()
        out_g = act[act["cems_is_submonthly_outage_72h"].astype(bool)]
        curt_g = act[act["cems_is_submonthly_curtail_72h"].astype(bool)]
        norm_g = act[(act["cems_load_ratio_72h"] >= 0.70) & (act["cems_load_ratio_72h"] <= 1.50)]
        srg_g = act[act["cems_is_submonthly_surge_72h"].astype(bool)]

        # Strictly within-complex paired comparison (same lake, same active-month regime!)
        paired_out = []
        for cid, g in act.groupby("pond_complex_id"):
            go = g[g["cems_is_submonthly_outage_72h"].astype(bool)]
            gn = g[(g["cems_load_ratio_72h"] >= 0.70) & (g["cems_load_ratio_72h"] <= 1.50)]
            if len(go) >= 2 and len(gn) >= 2:
                paired_out.append({
                    "pond_complex_id": str(cid),
                    "rep_plant_name": str(g["rep_plant_name"].iloc[0]),
                    "state": str(g["state"].iloc[0]),
                    "fuel_group": str(g["primary_fuel_group"].iloc[0]),
                    "n_outage": int(len(go)),
                    "n_normal": int(len(gn)),
                    "normal_excess_med_c": float(gn["excess_med_c"].mean()),
                    "outage_excess_med_c": float(go["excess_med_c"].mean()),
                    "delta_outage_minus_normal_c": float(go["excess_med_c"].mean() - gn["excess_med_c"].mean()),
                    "delta_p95_minus_normal_c": float(go["excess_p95_c"].mean() - gn["excess_p95_c"].mean()),
                    "delta_spread_c": float(go["plume_spread_c"].mean() - gn["plume_spread_c"].mean()),
                })

        paired_curt = []
        for cid, g in act.groupby("pond_complex_id"):
            gc = g[g["cems_is_submonthly_curtail_72h"].astype(bool)]
            gn = g[(g["cems_load_ratio_72h"] >= 0.70) & (g["cems_load_ratio_72h"] <= 1.50)]
            if len(gc) >= 2 and len(gn) >= 2:
                paired_curt.append({
                    "pond_complex_id": str(cid),
                    "delta_curtail_minus_normal_c": float(gc["excess_med_c"].mean() - gn["excess_med_c"].mean()),
                    "delta_spread_c": float(gc["plume_spread_c"].mean() - gn["plume_spread_c"].mean()),
                })

        paired_srg = []
        for cid, g in act.groupby("pond_complex_id"):
            gs = g[g["cems_is_submonthly_surge_72h"].astype(bool)]
            gn = g[(g["cems_load_ratio_72h"] >= 0.70) & (g["cems_load_ratio_72h"] <= 1.50)]
            if len(gs) >= 2 and len(gn) >= 2:
                paired_srg.append({
                    "pond_complex_id": str(cid),
                    "delta_surge_minus_normal_c": float(gs["excess_med_c"].mean() - gn["excess_med_c"].mean()),
                    "delta_spread_c": float(gs["plume_spread_c"].mean() - gn["plume_spread_c"].mean()),
                })

        def _paired_summary(recs: List[Dict[str, Any]], key: str, expect_neg: bool = True) -> Dict[str, Any]:
            if not recs:
                return {"n_complexes": 0}
            vals = np.array([r[key] for r in recs], dtype=np.float64)
            se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else float("nan")
            t_stat = float(np.mean(vals) / max(se, 1e-9)) if np.isfinite(se) else float("nan")
            frac_dir = float((vals < 0).mean()) if expect_neg else float((vals > 0).mean())
            return {
                "n_complexes": int(len(vals)),
                "mean_delta_c": float(np.mean(vals)),
                "median_delta_c": float(np.median(vals)),
                "paired_t": t_stat,
                "frac_expected_sign": frac_dir,
            }

        return {
            "n_active_eia_fossil_scenes": int(len(act)),
            "pooled_outage_vs_normal": {
                "n_outage": int(len(out_g)),
                "n_normal": int(len(norm_g)),
                "normal_excess_med_c": float(norm_g["excess_med_c"].mean()) if len(norm_g) else float("nan"),
                "outage_excess_med_c": float(out_g["excess_med_c"].mean()) if len(out_g) else float("nan"),
                "delta_excess_med_c": float(out_g["excess_med_c"].mean() - norm_g["excess_med_c"].mean()) if (len(out_g) and len(norm_g)) else float("nan"),
                "welch_t_excess": _welch_t(out_g["excess_med_c"].to_numpy(), norm_g["excess_med_c"].to_numpy()),
                "normal_p95_excess_c": float(norm_g["excess_p95_c"].mean()) if len(norm_g) else float("nan"),
                "outage_p95_excess_c": float(out_g["excess_p95_c"].mean()) if len(out_g) else float("nan"),
                "delta_p95_excess_c": float(out_g["excess_p95_c"].mean() - norm_g["excess_p95_c"].mean()) if (len(out_g) and len(norm_g)) else float("nan"),
                "normal_plume_spread_c": float(norm_g["plume_spread_c"].mean()) if len(norm_g) else float("nan"),
                "outage_plume_spread_c": float(out_g["plume_spread_c"].mean()) if len(out_g) else float("nan"),
                "delta_plume_spread_c": float(out_g["plume_spread_c"].mean() - norm_g["plume_spread_c"].mean()) if (len(out_g) and len(norm_g)) else float("nan"),
                "welch_t_spread": _welch_t(out_g["plume_spread_c"].to_numpy(), norm_g["plume_spread_c"].to_numpy()),
            },
            "pooled_curtail_vs_normal": {
                "n_curtail": int(len(curt_g)),
                "delta_excess_med_c": float(curt_g["excess_med_c"].mean() - norm_g["excess_med_c"].mean()) if (len(curt_g) and len(norm_g)) else float("nan"),
                "welch_t_excess": _welch_t(curt_g["excess_med_c"].to_numpy(), norm_g["excess_med_c"].to_numpy()),
                "delta_plume_spread_c": float(curt_g["plume_spread_c"].mean() - norm_g["plume_spread_c"].mean()) if (len(curt_g) and len(norm_g)) else float("nan"),
            },
            "pooled_surge_vs_normal": {
                "n_surge": int(len(srg_g)),
                "surge_excess_med_c": float(srg_g["excess_med_c"].mean()) if len(srg_g) else float("nan"),
                "delta_excess_med_c": float(srg_g["excess_med_c"].mean() - norm_g["excess_med_c"].mean()) if (len(srg_g) and len(norm_g)) else float("nan"),
                "welch_t_excess": _welch_t(srg_g["excess_med_c"].to_numpy(), norm_g["excess_med_c"].to_numpy()),
                "delta_plume_spread_c": float(srg_g["plume_spread_c"].mean() - norm_g["plume_spread_c"].mean()) if (len(srg_g) and len(norm_g)) else float("nan"),
            },
            "within_complex_paired_outage": {
                **_paired_summary(paired_out, "delta_outage_minus_normal_c", expect_neg=True),
                "mean_delta_p95_c": float(np.mean([r["delta_p95_minus_normal_c"] for r in paired_out])) if paired_out else float("nan"),
                "mean_delta_spread_c": float(np.mean([r["delta_spread_c"] for r in paired_out])) if paired_out else float("nan"),
                "complexes": sorted(paired_out, key=lambda r: r["delta_outage_minus_normal_c"]),
            },
            "within_complex_paired_curtail": _paired_summary(paired_curt, "delta_curtail_minus_normal_c", expect_neg=True),
            "within_complex_paired_surge": _paired_summary(paired_srg, "delta_surge_minus_normal_c", expect_neg=False),
        }

    h2 = {
        "landsat": _outage_experiment(df[df["sensor"] == "landsat"]),
        "combined": _outage_experiment(df),
    }

    # ------------------------------------------------------------------
    # H3: Zero-ML First-Law Physics Shootout (Monthly EIA vs Hourly CEMS)
    # ------------------------------------------------------------------
    fl_variants = [
        ("ambient_teq_72h", "T_eq_72h_C"),
        ("eia_monthly", "first_law_t_lake_eia_monthly_c"),
        ("cems_direct_24h", "first_law_t_lake_cems_direct_24h_c"),
        ("cems_direct_72h", "first_law_t_lake_cems_direct_72h_c"),
        ("cems_direct_168h", "first_law_t_lake_cems_direct_168h_c"),
        ("cems_direct_tau", "first_law_t_lake_cems_direct_tau_c"),
        ("cems_scaled_72h", "first_law_t_lake_cems_scaled_72h_c"),
        ("cems_hybrid_24h", "first_law_t_lake_cems_hybrid_24h_c"),
        ("cems_hybrid_72h", "first_law_t_lake_cems_hybrid_72h_c"),
        ("cems_hybrid_168h", "first_law_t_lake_cems_hybrid_168h_c"),
        ("cems_hybrid_tau", "first_law_t_lake_cems_hybrid_tau_c"),
    ]

    def _eval_fl_slice(sub: pd.DataFrame) -> Dict[str, Any]:
        y = sub["water_median_c"].to_numpy(dtype=np.float64)
        out_s: Dict[str, Any] = {
            "n_scenes": int(len(sub)),
            "n_complexes": int(sub["pond_complex_id"].nunique()) if len(sub) else 0,
        }
        cids_arr = sub["pond_complex_id"].astype(str).to_numpy()
        for vname, col in fl_variants:
            if col in sub.columns:
                yp = sub[col].to_numpy(dtype=np.float64)
                m = _reg_metrics(y, yp)
                fin = np.isfinite(y) & np.isfinite(yp)
                if fin.sum() >= 3:
                    err = yp[fin] - y[fin]
                    m["centered_rmse"] = float(np.std(err))
                    # Per-complex mean-bias-removed RMSE (matches train-calibrated First-Law anchor)
                    err_s = pd.Series(err)
                    cx_means = err_s.groupby(cids_arr[fin]).transform("mean").to_numpy()
                    m["per_complex_cal_rmse"] = float(np.sqrt(np.mean((err - cx_means) ** 2)))
                out_s[vname] = m
        return out_s

    fos_m = df[df["cems_matched"]].copy()
    fos_ls = fos_m[fos_m["sensor"] == "landsat"]
    fos_eco = fos_m[fos_m["sensor"] == "ecostress"]

    h3 = {
        "landsat_all_fossil_matched": _eval_fl_slice(fos_ls),
        "ecostress_all_fossil_matched": _eval_fl_slice(fos_eco),
        "combined_all_fossil_matched": _eval_fl_slice(fos_m),
        "landsat_submonthly_outage": _eval_fl_slice(fos_ls[fos_ls["cems_is_submonthly_outage_72h"].astype(bool)]),
        "combined_submonthly_outage": _eval_fl_slice(fos_m[fos_m["cems_is_submonthly_outage_72h"].astype(bool)]),
        "landsat_high_divergence_40pct": _eval_fl_slice(fos_ls[fos_ls["cems_rel_divergence_72h"].abs() >= 0.40]),
        "combined_high_divergence_40pct": _eval_fl_slice(fos_m[fos_m["cems_rel_divergence_72h"].abs() >= 0.40]),
        "landsat_mixed_cooling_complexes": _eval_fl_slice(fos_ls[fos_ls["is_mixed_cooling_complex"]]),
        "combined_mixed_cooling_complexes": _eval_fl_slice(fos_m[fos_m["is_mixed_cooling_complex"]]),
        "landsat_by_fuel": {str(k): _eval_fl_slice(g) for k, g in fos_ls.groupby("primary_fuel_group")},
        "combined_by_fuel": {str(k): _eval_fl_slice(g) for k, g in fos_m.groupby("primary_fuel_group")},
        "landsat_by_cooling_mode": {str(k): _eval_fl_slice(g) for k, g in fos_ls.groupby("cooling_mode")},
    }
    # Determine empirically best CEMS First-Law mode on combined matched fossil scenes
    cems_candidates = [v for v, _ in fl_variants if v.startswith("cems_")]
    best_mode_key = min(
        cems_candidates,
        key=lambda k: h3["combined_all_fossil_matched"][k].get("centered_rmse", h3["combined_all_fossil_matched"][k]["rmse"]),
    )
    h3["best_cems_first_law_mode"] = best_mode_key.replace("cems_", "")

    # ------------------------------------------------------------------
    # H4: Hourly Full-Load Fossil Steam Rankine Validation
    # ------------------------------------------------------------------
    cems_dir = raw_dir / "epacems_hourly"
    era_dir = raw_dir / "era5_hourly"
    thermo_fos = RankineCondenserModel(
        design_temp=20.0, base_efficiency=0.36, condenser_temp_rise_c=10.0, terminal_temp_diff_c=3.0
    )
    unit_rankine_rows: List[Dict[str, Any]] = []
    pooled_obs_pct: List[float] = []
    pooled_pred_pct: List[float] = []

    for cid, cmeta in cx.iterrows():
        cid_s = str(cid)
        if bool(cmeta["has_nuclear"]):
            continue
        c_pq = cems_dir / f"{cid_s}_cems_hourly_2018_2025.parquet"
        e_pq = era_dir / f"{cid_s}_era5_hourly_2018_2025.parquet"
        if not (c_pq.exists() and e_pq.exists()):
            continue
        dfc = pd.read_parquet(c_pq)
        st_df = dfc[(dfc["unit_prime_mover_class"] == "ST") & (dfc["is_pond_linked"].astype(bool))].copy()
        if len(st_df) < 500:
            continue

        # Load complex hourly ERA5 rolling 72h meteorology
        era = pd.read_parquet(e_pq)
        if getattr(era.index, "tz", None) is not None:
            era.index = era.index.tz_convert("UTC").tz_localize(None)
        era = era.sort_index()
        era72 = pd.DataFrame(
            {
                "AirTemp_72h": era["AirTemp_C"].rolling(72, min_periods=12).mean(),
                "T_eq_72h": era["T_eq_C"].rolling(72, min_periods=12).mean(),
                "K_s_72h": era["K_s_W_m2_K"].rolling(72, min_periods=12).mean(),
                "Wind_24h": era["Wind_ms"].rolling(24, min_periods=6).mean(),
            },
            index=era.index,
        )

        # Complex-level 72h rolling condenser heat rejection for First-Law lake temp
        pond_all = dfc[dfc["is_pond_linked"].astype(bool)]
        q_h = pond_all.groupby("operating_datetime_utc")["q_reject_cems_mwth"].sum().sort_index()
        q_72 = q_h.reindex(era.index).fillna(0.0).rolling(72, min_periods=1).mean().to_numpy(dtype=np.float32)
        t_fl_h, _ = solve_first_law_pond_equilibrium_general(
            era72["AirTemp_72h"].bfill().to_numpy(dtype=np.float32),
            era72["T_eq_72h"].bfill().to_numpy(dtype=np.float32),
            era72["K_s_72h"].bfill().to_numpy(dtype=np.float32),
            era72["Wind_24h"].bfill().to_numpy(dtype=np.float32),
            q_72,
            float(cmeta["reconciled_pond_area_m2"]),
            bool(cmeta["is_once_through_pond"]),
            float(cmeta["mean_withdraw_gpm"]),
            float(cmeta["mean_discharge_gpm"]),
            float(cmeta["river_flush_fraction"]),
            bool(cmeta["has_helper_tower"]),
        )
        t_in_series = pd.Series(np.maximum(t_fl_h - 1.5, era72["T_eq_72h"].bfill().to_numpy(dtype=np.float32)), index=era.index)

        for (pid_u, uid_u), ug in st_df.groupby(["plant_id_eia", "emissions_unit_id_epa"]):
            ug = ug[
                (ug["operating_time_hours"] >= 0.99)
                & (ug["heat_mwth"] >= 50.0)
                & (ug["gross_load_mw"] >= 25.0)
            ].copy()
            if len(ug) < 400:
                continue
            p98 = float(ug["gross_load_mw"].quantile(0.98))
            if p98 < 40.0:
                continue
            # Strictly steady full-load hours (>= 85% of unit peak gross load)
            fl = ug[(ug["gross_load_mw"] >= 0.85 * p98) & (ug["gross_load_mw"] <= 1.05 * p98)].copy()
            fl["gross_eff"] = fl["gross_load_mw"] / fl["heat_mwth"]
            fl = fl[fl["gross_eff"].between(0.22, 0.46)]
            if len(fl) < 300:
                continue

            ts = pd.to_datetime(fl["operating_datetime_utc"]).dt.floor("h")
            fl["t_intake_fl_c"] = t_in_series.reindex(ts).to_numpy(dtype=np.float64)
            fl["date"] = ts.dt.normalize()
            fl = fl.dropna(subset=["t_intake_fl_c"])
            if len(fl) < 300 or (fl["t_intake_fl_c"].quantile(0.95) - fl["t_intake_fl_c"].quantile(0.05)) < 10.0:
                continue

            # Daily full-load averages eliminate sub-hourly boiler soot-blowing noise while preserving steady load
            daily = (
                fl.groupby("date")
                .agg(
                    n_fl_hours=("gross_eff", "count"),
                    gross_eff=("gross_eff", "mean"),
                    t_intake_fl_c=("t_intake_fl_c", "mean"),
                    mean_load_mw=("gross_load_mw", "mean"),
                )
                .reset_index()
            )
            daily = daily[daily["n_fl_hours"] >= 4]
            if len(daily) < 30:
                continue

            q25 = float(daily["t_intake_fl_c"].quantile(0.25))
            q75 = float(daily["t_intake_fl_c"].quantile(0.75))
            cool = daily[daily["t_intake_fl_c"] <= q25]
            hot = daily[daily["t_intake_fl_c"] >= q75]
            t_ref = float(cool["t_intake_fl_c"].median())
            eff_ref = float(cool["gross_eff"].median())
            rel_pred = _relative_rankine_factor(thermo_fos, daily["t_intake_fl_c"].to_numpy(), t_ref) - 1.0
            rel_obs = daily["gross_eff"].to_numpy() / eff_ref - 1.0

            obs_loss_pct = float((1.0 - hot["gross_eff"].median() / eff_ref) * 100.0)
            pred_loss_pct = float(-np.median(rel_pred[daily["t_intake_fl_c"].to_numpy() >= q75]) * 100.0)
            r_daily = _safe_corr(daily["t_intake_fl_c"].to_numpy(), daily["gross_eff"].to_numpy())
            r_hourly = _safe_corr(fl["t_intake_fl_c"].to_numpy(), fl["gross_eff"].to_numpy())

            unit_rankine_rows.append(
                {
                    "pond_complex_id": cid_s,
                    "plant_id_eia": int(pid_u),
                    "plant_name": str(cmeta["rep_plant_name"]),
                    "state": str(cmeta["state"]),
                    "fuel_group": str(cmeta["primary_fuel_group"]),
                    "is_once_through_pond": bool(cmeta["is_once_through_pond"]),
                    "unit_id": str(uid_u),
                    "p98_gross_mw": p98,
                    "n_full_load_hours": int(len(fl)),
                    "n_full_load_days": int(len(daily)),
                    "t_ref_c": t_ref,
                    "t_hot_med_c": float(hot["t_intake_fl_c"].median()),
                    "eff_ref_cold": eff_ref,
                    "obs_summer_rel_loss_pct": obs_loss_pct,
                    "pred_summer_rel_loss_pct": pred_loss_pct,
                    "pearson_r_daily_temp_eff": r_daily,
                    "pearson_r_hourly_temp_eff": r_hourly,
                }
            )
            pooled_obs_pct.extend((rel_obs * 100.0).tolist())
            pooled_pred_pct.extend((rel_pred * 100.0).tolist())

    ur_df = pd.DataFrame(unit_rankine_rows)
    h4 = {
        "n_units": int(len(ur_df)),
        "n_complexes": int(ur_df["pond_complex_id"].nunique()) if len(ur_df) else 0,
        "total_full_load_hours": int(ur_df["n_full_load_hours"].sum()) if len(ur_df) else 0,
        "total_full_load_days": int(ur_df["n_full_load_days"].sum()) if len(ur_df) else 0,
        "median_obs_summer_rel_loss_pct": float(ur_df["obs_summer_rel_loss_pct"].median()) if len(ur_df) else float("nan"),
        "median_pred_summer_rel_loss_pct": float(ur_df["pred_summer_rel_loss_pct"].median()) if len(ur_df) else float("nan"),
        "mean_obs_summer_rel_loss_pct": float(ur_df["obs_summer_rel_loss_pct"].mean()) if len(ur_df) else float("nan"),
        "mean_pred_summer_rel_loss_pct": float(ur_df["pred_summer_rel_loss_pct"].mean()) if len(ur_df) else float("nan"),
        "frac_negative_temp_eff_corr": float((ur_df["pearson_r_daily_temp_eff"] < 0).mean()) if len(ur_df) else float("nan"),
        "median_r_daily": float(ur_df["pearson_r_daily_temp_eff"].median()) if len(ur_df) else float("nan"),
        "median_r_hourly": float(ur_df["pearson_r_hourly_temp_eff"].median()) if len(ur_df) else float("nan"),
        "pooled_daily_rel_pct_metrics": _reg_metrics(np.array(pooled_obs_pct), np.array(pooled_pred_pct)),
        "by_fuel": (
            ur_df.groupby("fuel_group")
            .agg(
                n_units=("unit_id", "count"),
                median_obs_loss_pct=("obs_summer_rel_loss_pct", "median"),
                median_pred_loss_pct=("pred_summer_rel_loss_pct", "median"),
                median_r_daily=("pearson_r_daily_temp_eff", "median"),
                frac_neg_r=("pearson_r_daily_temp_eff", lambda s: float((s < 0).mean())),
            )
            .to_dict(orient="index")
            if len(ur_df)
            else {}
        ),
        "units": sorted(unit_rankine_rows, key=lambda r: r["pearson_r_daily_temp_eff"] if np.isfinite(r["pearson_r_daily_temp_eff"]) else 1.0),
    }

    return {
        "h1_coverage_and_audit": h1,
        "h2_submonthly_outage_experiments": h2,
        "h3_first_law_monthly_vs_cems": h3,
        "h4_hourly_full_load_fossil_rankine": h4,
    }


def run_all_observational(
    data_dir: Path = DEFAULT_DATA_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_path: Path = DEFAULT_RESULTS_PATH,
) -> Dict[str, Any]:
    res = {
        "exp_a_rankine_fleet": run_exp_a_rankine_fleet(data_dir),
        "exp_b_cross_sensor": run_exp_b_cross_sensor(data_dir),
        "exp_c_first_law_and_retirements": run_exp_c_first_law_and_retirements(data_dir),
        "exp_f_climate_vulnerability": run_exp_f_climate_vulnerability(data_dir, raw_dir),
    }
    if (Path(data_dir) / "cems_overpass_hourly_features.csv").exists():
        res["exp_h_cems_observational"] = run_exp_h_cems_observational(data_dir, raw_dir)
    return merge_study_results(res, out_path)


if __name__ == "__main__":
    out = run_all_observational()
    print("Saved Step 5 observational + climate results to", DEFAULT_RESULTS_PATH)
    print("Exp A nuclear (8 EIA):", out["exp_a_rankine_fleet"]["nuclear_eia_intake"]["total_obs_summer_loss_mw"], "obs vs", out["exp_a_rankine_fleet"]["nuclear_eia_intake"]["total_pred_summer_loss_mw"], "pred MW")
    print("Exp A nuclear (all 10 FL):", out["exp_a_rankine_fleet"]["nuclear_all10_first_law"]["total_obs_summer_loss_mw"], "obs vs", out["exp_a_rankine_fleet"]["nuclear_all10_first_law"]["total_pred_summer_loss_mw"], "pred MW")
    print("Exp B intake pooled r/MAE:", out["exp_b_cross_sensor"]["pooled_p15_vs_intake"]["r"], out["exp_b_cross_sensor"]["pooled_p15_vs_intake"]["mae"])
    print("Exp C1 First-Law RMSE (T_eq vs FL_rec vs FL_unrec):",
          out["exp_c_first_law_and_retirements"]["first_law_conus"]["overall_93_complexes"]["ambient_teq_72h"]["rmse"],
          out["exp_c_first_law_and_retirements"]["first_law_conus"]["overall_93_complexes"]["first_law_reconciled"]["rmse"],
          out["exp_c_first_law_and_retirements"]["first_law_conus"]["overall_93_complexes"]["first_law_unreconciled_eia_sum"]["rmse"])
    print("Exp C2 Tier3 ON->OFF delta excess (C):", out["exp_c_first_law_and_retirements"]["tier3_retirement_experiments"]["pooled_delta_excess_med_c"])
    for k, v in out["exp_f_climate_vulnerability"]["scenarios"].items():
        print(f"Exp F {k}: derate={v['total_derate_gw']:.2f} GW ({v['fleet_derate_pct']:.2f}%), >=35C={v['n_plants_intake_ge_35c']} ({v['gw_intake_ge_35c']:.1f} GW), trip40C={v['n_plants_tripped_40c']}")
