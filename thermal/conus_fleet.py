from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from pyproj import Transformer

from thermal.eia_data import (
    ACRE_FEET_TO_M3,
    ACRES_TO_M2,
    GPM_TO_M3_S,
    NRC_STATUS_URL_TMPL,
    PUDL_BASE_URL,
    PUDL_EIA_TABLES,
    US_NUCLEAR_POND_PLANT_MAP,
    f_to_c,
    fetch_nrc_daily_reactor_status,
    fetch_pudl_eia_tables,
)
from thermal.meteorology import (
    HOURLY_VARS,
    OPEN_METEO_ARCHIVE_URL,
    _add_edinger_columns,
    extract_overpass_meteorology_features,
)
from thermal.satellite_thermal import (
    MPCConfig,
    _bounds_latlon,
    _require_mpc_deps,
    _resolve_item_assets,
    extract_patch_for_item,
    item_covers_bounds,
    landsat_dn_to_celsius,
    qa_clear_and_water_masks,
    query_mpc_items,
    utm_epsg_from_latlon,
)
from thermal.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3, EdingerSurfaceHeatExchange

CURATED_DIR = Path("data/conus_cooling_ponds")
RAW_ARCHIVE_DIR = Path("data/archive/raw")
MMBTU_TO_MWH: float = 0.29307107

POND_CODES = frozenset({"RC", "OC", "HRC"})

STATE_TO_CLIMATE_REGION: Dict[str, str] = {
    # South / Gulf
    "TX": "South/Gulf",
    "LA": "South/Gulf",
    "OK": "South/Gulf",
    "AR": "South/Gulf",
    "MS": "South/Gulf",
    "KS": "Great Plains",
    # Southeast
    "FL": "Southeast",
    "NC": "Southeast",
    "SC": "Southeast",
    "VA": "Southeast",
    "GA": "Southeast",
    "AL": "Southeast",
    "TN": "Southeast",
    # Midwest / Ohio Valley
    "IL": "Midwest/Ohio Valley",
    "IN": "Midwest/Ohio Valley",
    "MI": "Midwest/Ohio Valley",
    "WI": "Midwest/Ohio Valley",
    "MN": "Midwest/Ohio Valley",
    "MO": "Midwest/Ohio Valley",
    "OH": "Midwest/Ohio Valley",
    "WV": "Midwest/Ohio Valley",
    "KY": "Midwest/Ohio Valley",
    "IA": "Midwest/Ohio Valley",
    # Great Plains
    "NE": "Great Plains",
    "ND": "Great Plains",
    "SD": "Great Plains",
    # Southwest / West
    "AZ": "Southwest/West",
    "NM": "Southwest/West",
    "NV": "Southwest/West",
    "CO": "Southwest/West",
    "UT": "Southwest/West",
    "CA": "Southwest/West",
    "OR": "Southwest/West",
    "WA": "Southwest/West",
    # Northeast
    "NH": "Northeast",
    "PA": "Northeast",
    "NY": "Northeast",
    "MA": "Northeast",
    "NJ": "Northeast",
    "MD": "Northeast",
}

ALLOWED_GRID_DX_M: Tuple[int, ...] = (30, 45, 60, 90, 120, 150, 180)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r1, r2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def cluster_pond_complexes(
    plant_df: pd.DataFrame,
    radius_km: float = 5.0,
) -> pd.Series:
    """
    Single-linkage spatial clustering of plants sharing the same physical cooling lake
    within `radius_km` (e.g. Calaveras Lake: J K Spruce + O W Sommers + J T Deely;
    Braunig Lake: V H Braunig + Arthur Von Rosenberg; Lake Bastrop: Sim Gideon + Lost Pines 1;
    Cedar Bayou: Cedar Bayou + Cedar Bayou 4).

    Ensures zero spatial leakage in cross-plant validation splits and exact combined
    thermal heat loading per physical water body.
    """
    n = len(plant_df)
    lats = plant_df["latitude"].to_numpy(dtype=np.float64)
    lons = plant_df["longitude"].to_numpy(dtype=np.float64)
    pids = plant_df["plant_id_eia"].to_numpy(dtype=np.int64)
    states = plant_df["state"].astype(str).to_numpy()

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if pids[ra] < pids[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n):
        if not (np.isfinite(lats[i]) and np.isfinite(lons[i])):
            continue
        for j in range(i + 1, n):
            if not (np.isfinite(lats[j]) and np.isfinite(lons[j])):
                continue
            if haversine_km(lats[i], lons[i], lats[j], lons[j]) <= radius_km:
                union(i, j)

    roots = [find(i) for i in range(n)]
    root_to_id: Dict[int, str] = {}
    for r in sorted(set(roots), key=lambda idx: (states[idx], int(pids[idx]))):
        root_to_id[r] = f"CPLX_{states[r]}_{int(pids[r]):05d}"
    return pd.Series([root_to_id[r] for r in roots], index=plant_df.index, name="pond_complex_id")


def _classify_fuel_group(energy_codes: Sequence[str], prime_movers: Sequence[str]) -> Tuple[str, str]:
    ec = [str(c).upper() for c in energy_codes if pd.notna(c)]
    pm = [str(p).upper() for p in prime_movers if pd.notna(p)]
    pm_mode = pd.Series(pm).mode().iloc[0] if pm else "ST"
    if "NUC" in ec:
        return "NUC", "ST"
    if any(c in ("BIT", "SUB", "LIG", "RC", "WC") for c in ec):
        return "COAL", "ST"
    if any(p in ("CA", "CT", "CS") for p in pm) and "NG" in ec:
        return "NGCC", "CA"
    if "NG" in ec:
        return "NG_STEAM", pm_mode
    if "SUN" in ec:
        return "SOLAR_CSP", pm_mode
    return "OIL_OTHER", pm_mode


def solve_first_law_pond_equilibrium_general(
    t_air_c: np.ndarray,
    t_eq_base_c: np.ndarray,
    k_s_base_w_m2_k: np.ndarray,
    wind_ms: np.ndarray,
    q_reject_mwth: np.ndarray,
    pond_area_m2: float,
    is_once_through_pond: bool,
    mean_withdraw_gpm: float,
    mean_discharge_gpm: float,
    river_flush_fraction: float,
    has_helper_tower: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generalized First-Law nonlinear Ryan-Harleman (1974) cooling-pond energy balance
    supporting ALL power plant fuel types (Nuclear, Coal, NGCC, Gas/Oil Steam) and
    both Recirculating (`RC`) and Once-Through (`OC`) cooling ponds with zero site-specific fitting.
    """
    t_air = torch.as_tensor(t_air_c, dtype=torch.float32)
    t_eq_base = torch.as_tensor(t_eq_base_c, dtype=torch.float32)
    k_s_base = torch.as_tensor(k_s_base_w_m2_k, dtype=torch.float32)
    wind = torch.as_tensor(wind_ms, dtype=torch.float32)
    q_reject_w = torch.clamp(torch.as_tensor(q_reject_mwth, dtype=torch.float32), min=0.0) * 1.0e6

    area = max(float(pond_area_m2), 5.0e4)
    q_w_m3s = max(float(mean_withdraw_gpm) * GPM_TO_M3_S, 0.5)
    q_d_m3s = max(float(mean_discharge_gpm) * GPM_TO_M3_S, 0.0)
    flush = float(np.clip(river_flush_fraction, 0.0, 0.98))
    ht_bonus = 1.20 if has_helper_tower else 1.0

    t_lake = t_eq_base + 4.0
    k_s_eff = k_s_base
    for _ in range(12):
        dt_warm = torch.clamp(t_lake - t_air, min=0.0)
        beta_lake = EdingerSurfaceHeatExchange.saturation_vapor_pressure_slope_hpa_per_c(t_lake)
        beta_amb = EdingerSurfaceHeatExchange.saturation_vapor_pressure_slope_hpa_per_c(t_air)
        f_w_hpa = EdingerSurfaceHeatExchange.brady_wind_function_w_m2_mmhg(wind) * 0.75006168
        f_buoy_hpa = 2.7 * torch.pow(dt_warm + 0.1, 1.0 / 3.0) * 0.75006168
        k_s_eff = (
            torch.clamp(
                k_s_base + (beta_lake - beta_amb) * f_w_hpa + (beta_lake + 0.35) * f_buoy_hpa,
                min=12.0,
                max=115.0,
            )
            * ht_bonus
        )

        if is_once_through_pond:
            c_river = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * max(q_w_m3s, 3.0)
            ntu = (k_s_eff * area) / c_river
            plug_mean_frac = (1.0 - torch.exp(-ntu)) / ntu.clamp_min(1e-4)
            dt_boost = torch.clamp(
                (q_reject_w / (c_river + k_s_eff * area)) * plug_mean_frac * (1.0 - 0.85 * flush),
                min=0.0,
                max=18.0,
            )
        else:
            c_blowdown = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_d_m3s
            total_sink_w_k = k_s_eff * area + c_blowdown
            dt_boost = torch.clamp(q_reject_w / total_sink_w_k, min=0.0, max=20.0)

        t_lake_new = torch.clamp(t_eq_base + dt_boost, min=0.5, max=46.0)
        t_lake = 0.5 * t_lake + 0.5 * t_lake_new

    return t_lake.numpy().astype(np.float32), k_s_eff.numpy().astype(np.float32)


def archive_eia_and_nrc(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    eia_cache_dir: str = "artifacts/eia_cache",
    start_year: int = 2018,
    end_year: int = 2025,
) -> Dict[str, Path]:
    """
    Stage 1: Archive verbatim PUDL EIA-860/923 Parquet tables & U.S. NRC daily reactor
    power files into `raw_dir`, and construct the complete, audited CONUS cooling-pond
    fleet catalog (`plant_catalog.csv`, `pond_complexes.csv`), monthly operational panel
    (`eia923_monthly_operations.csv`), and daily nuclear power table (`nrc_daily_reactor_power.csv`).
    """
    curated_dir.mkdir(parents=True, exist_ok=True)
    raw_pudl = raw_dir / "pudl_v2026.11.0"
    raw_nrc = raw_dir / "nrc_reactor_status"
    raw_pudl.mkdir(parents=True, exist_ok=True)
    raw_nrc.mkdir(parents=True, exist_ok=True)

    # Fetch/verify local cache then mirror verbatim to raw archive
    cache_paths = fetch_pudl_eia_tables(cache_dir=eia_cache_dir, tables=PUDL_EIA_TABLES)
    for tbl, src_path in cache_paths.items():
        dst = raw_pudl / tbl
        if not dst.exists() or dst.stat().st_size != src_path.stat().st_size:
            shutil.copy2(src_path, dst)

    nrc_df = fetch_nrc_daily_reactor_status(
        years=range(start_year, end_year + 1),
        cache_dir=str(Path(eia_cache_dir) / "nrc"),
    )
    for yr in range(start_year, end_year + 1):
        src_txt = Path(eia_cache_dir) / "nrc" / f"{yr}PowerStatus.txt"
        dst_txt = raw_nrc / f"{yr}PowerStatus.txt"
        if src_txt.exists() and (not dst_txt.exists() or dst_txt.stat().st_size != src_txt.stat().st_size):
            shutil.copy2(src_txt, dst_txt)

    # Load archived raw tables
    ce = pd.read_parquet(raw_pudl / "_core_eia860__cooling_equipment.parquet")
    ep = pd.read_parquet(raw_pudl / "core_eia__entity_plants.parquet")
    gens = pd.read_parquet(raw_pudl / "core_eia860__scd_generators.parquet")
    cs = pd.read_parquet(raw_pudl / "_core_eia923__monthly_cooling_system_information.parquet")
    gf = pd.read_parquet(raw_pudl / "core_eia923__monthly_generation_fuel.parquet")
    nuc = pd.read_parquet(raw_pudl / "core_eia923__monthly_generation_fuel_nuclear.parquet")

    for df in (ce, gens, cs, gf, nuc):
        df["report_date"] = pd.to_datetime(df["report_date"])

    # Determine mutually exclusive cooling-pond tiers across 2018-2025
    ce24 = ce[ce["report_date"] >= "2024-01-01"].copy()
    lat24 = ce24.sort_values("report_date").groupby(["plant_id_eia", "cooling_id_eia"]).last().reset_index()
    op24 = lat24[lat24["cooling_status_code"] == "OP"].copy()

    ce18 = ce[ce["report_date"] >= f"{start_year}-01-01"].copy()
    lat18 = ce18.sort_values("report_date").groupby(["plant_id_eia", "cooling_id_eia"]).last().reset_index()

    tier1_pids = set(op24[op24["cooling_type_1"].isin(POND_CODES)]["plant_id_eia"].unique())
    tier2a_pids = (
        set(
            op24[op24["cooling_type_2"].isin(POND_CODES) | (op24["pond_surface_area_acres"].fillna(0) >= 20.0)][
                "plant_id_eia"
            ].unique()
        )
        - tier1_pids
    )
    hist_large_pond_pids = set(ce[ce["pond_surface_area_acres"].fillna(0) >= 50.0]["plant_id_eia"].unique())
    op24_all_pids = set(op24["plant_id_eia"].unique())
    tier2b_pids = (hist_large_pond_pids & op24_all_pids) - tier1_pids - tier2a_pids

    # Plants that operated RC/OC/HRC during 2018-2024 but retired or converted off cooling ponds by 2025
    was_op_pond_18 = set(
        ce18[(ce18["cooling_status_code"] == "OP") & (ce18["cooling_type_1"].isin(POND_CODES))]["plant_id_eia"].unique()
    )
    tier3_pids = was_op_pond_18 - tier1_pids - tier2a_pids
    # Remove any overlap between tier2b (like Asheville, which switched from RC to RI in 2020) and tier3 -> put in tier3
    tier2_pids = (tier2a_pids | tier2b_pids) - tier3_pids

    all_pids = sorted(tier1_pids | tier2_pids | tier3_pids)

    # Filter generators & EIA-923 tables to cooling-pond universe
    g_sub = gens[(gens["plant_id_eia"].isin(all_pids)) & (gens["report_date"] >= f"{start_year}-01-01")].copy()
    cs_sub = cs[
        (cs["plant_id_eia"].isin(all_pids))
        & (cs["report_date"] >= f"{start_year}-01-01")
        & (cs["report_date"] <= f"{end_year}-12-31")
    ].copy()

    ep_map = ep.drop_duplicates("plant_id_eia").set_index("plant_id_eia")

    catalog_rows: List[Dict[str, object]] = []
    for pid in all_pids:
        if pid in tier1_pids:
            tier = "tier1_primary_active"
            sub_ce_all = op24[(op24["plant_id_eia"] == pid) & (op24["cooling_type_1"].isin(POND_CODES))]
        elif pid in tier2_pids:
            tier = "tier2_extended_active"
            sub_ce_all = op24[op24["plant_id_eia"] == pid]
        else:
            tier = "tier3_retired_2018_2025"
            sub_ce_all = lat18[(lat18["plant_id_eia"] == pid) & (lat18["cooling_type_1"].isin(POND_CODES))]
            if sub_ce_all.empty:
                sub_ce_all = lat18[lat18["plant_id_eia"] == pid]

        # Historical pond geometry fallback if latest year left area NaN (e.g., Kincaid / Mountain Creek)
        ce_hist_pid = ce[ce["plant_id_eia"] == pid].sort_values("report_date")
        area_vals = sub_ce_all["pond_surface_area_acres"].dropna()
        if area_vals.empty:
            area_vals = ce_hist_pid.groupby("cooling_id_eia")["pond_surface_area_acres"].last().dropna()
        vol_vals = sub_ce_all["pond_volume_acre_feet"].dropna()
        if vol_vals.empty:
            vol_vals = ce_hist_pid.groupby("cooling_id_eia")["pond_volume_acre_feet"].last().dropna()

        area_single_ac = float(area_vals.max()) if len(area_vals) else np.nan
        area_sum_ac = float(area_vals.sum()) if len(area_vals) else np.nan
        vol_single_acft = float(vol_vals.max()) if len(vol_vals) else np.nan
        vol_sum_acft = float(vol_vals.sum()) if len(vol_vals) else np.nan

        if np.isfinite(area_single_ac) and area_single_ac > 0 and np.isfinite(vol_single_acft) and vol_single_acft > 0:
            depth_m = float(np.clip((vol_single_acft * ACRE_FEET_TO_M3) / (area_single_ac * ACRES_TO_M2), 1.5, 18.0))
        else:
            depth_m = 3.5

        ct1_vals = [str(x) for x in sub_ce_all["cooling_type_1"].dropna().tolist()]
        ct2_vals = [str(x) for x in sub_ce_all["cooling_type_2"].dropna().tolist()]
        ct1 = next((c for c in ct1_vals if c in POND_CODES), ct1_vals[0] if ct1_vals else "RC")
        ct2 = ct2_vals[0] if ct2_vals else ""
        is_oc = bool(ct1 == "OC" or (ct1 not in POND_CODES and ct2 == "OC"))
        has_ht = bool("HT" in ct2_vals or "HT" in ct1_vals)

        # Plant metadata from entity_plants + cooling_equipment
        ep_row = ep_map.loc[pid] if pid in ep_map.index else None
        plant_name = (
            str(ep_row["plant_name_eia"])
            if (ep_row is not None and pd.notna(ep_row.get("plant_name_eia")))
            else str(sub_ce_all["plant_name_eia"].dropna().iloc[0])
        )
        state = (
            str(ep_row["state"])
            if (ep_row is not None and pd.notna(ep_row.get("state")))
            else str(sub_ce_all["state"].dropna().iloc[0])
        )
        county = (
            str(ep_row["county"])
            if (ep_row is not None and "county" in ep_row.index and pd.notna(ep_row.get("county")))
            else (str(sub_ce_all["county"].dropna().iloc[0]) if sub_ce_all["county"].notna().any() else "")
        )
        lat = float(ep_row["latitude"]) if (ep_row is not None and pd.notna(ep_row.get("latitude"))) else np.nan
        lon = float(ep_row["longitude"]) if (ep_row is not None and pd.notna(ep_row.get("longitude"))) else np.nan
        epsg = utm_epsg_from_latlon(lat, lon) if (np.isfinite(lat) and np.isfinite(lon)) else 32615

        # Generator capacity & fuel/prime-mover classification
        g_pid = g_sub[g_sub["plant_id_eia"] == pid].sort_values("report_date")
        if not g_pid.empty:
            if tier != "tier3_retired_2018_2025":
                g_lat = g_pid.groupby("generator_id").last().reset_index()
                g_use = g_lat[g_lat["operational_status"] == "existing"]
                if g_use.empty:
                    g_use = g_lat
            else:
                # Peak operating capacity during 2018-2024 before retirement
                g_ex = g_pid[g_pid["operational_status"] == "existing"]
                if not g_ex.empty:
                    yr_cap = g_ex.groupby("report_date")["summer_capacity_mw"].sum()
                    peak_dt = yr_cap.idxmax()
                    g_use = g_ex[g_ex["report_date"] == peak_dt]
                else:
                    g_use = g_pid.groupby("generator_id").last().reset_index()
            cap_mw = float(g_use["summer_capacity_mw"].fillna(g_use["capacity_mw"]).sum())
            fuel_grp, pm_grp = _classify_fuel_group(
                g_use["energy_source_code_1"].tolist(),
                g_use["prime_mover_code"].tolist(),
            )
        else:
            cap_mw = float(sub_ce_all["plant_summer_capacity_mw"].max())
            fuel_grp, pm_grp = "OIL_OTHER", "ST"

        if not np.isfinite(cap_mw) or cap_mw <= 0:
            ce_cap = sub_ce_all["plant_summer_capacity_mw"].dropna()
            cap_mw = float(ce_cap.max()) if len(ce_cap) else np.nan

        # Last operating year for retired/converted cooling ponds
        op_ce_years = ce18[
            (ce18["plant_id_eia"] == pid)
            & (ce18["cooling_status_code"] == "OP")
            & (ce18["cooling_type_1"].isin(POND_CODES))
        ]["report_date"].dt.year
        last_pond_op_year = int(op_ce_years.max()) if len(op_ce_years) else int(sub_ce_all["report_date"].dt.year.max())

        # EIA-923 Schedule 8D historical stats (2018-2025)
        cs_pid = cs_sub[cs_sub["plant_id_eia"] == pid]
        design_gpm = float(sub_ce_all["intake_rate_100pct_gallons_per_minute"].fillna(0.0).sum())
        mean_w = float(cs_pid["monthly_average_withdrawal_rate_gallons_per_minute"].mean()) if len(cs_pid) else np.nan
        mean_d = float(cs_pid["monthly_average_discharge_rate_gallons_per_minute"].mean()) if len(cs_pid) else np.nan
        mean_c = float(cs_pid["monthly_average_consumption_rate_gallons_per_minute"].mean()) if len(cs_pid) else np.nan
        eff_w = mean_w if (np.isfinite(mean_w) and mean_w > 0) else max(design_gpm, 1.0)
        eff_d = mean_d if (np.isfinite(mean_d) and mean_d >= 0) else 0.0
        flush_frac = float(np.clip(eff_d / max(eff_w, 1.0), 0.0, 1.0))

        in_c = f_to_c(cs_pid["monthly_average_intake_temperature_fahrenheit"].dropna())
        out_c = f_to_c(cs_pid["monthly_average_discharge_temperature_fahrenheit"].dropna())

        # Nuclear NRC metadata
        nuc_spec = US_NUCLEAR_POND_PLANT_MAP.get(int(pid))
        is_nuc = nuc_spec is not None or fuel_grp == "NUC"
        nrc_prefix = str(nuc_spec["nrc_prefix"]) if nuc_spec else ""
        licensed_mwth = float(nuc_spec["licensed_mwth_total"]) if nuc_spec else np.nan

        src_vals = sub_ce_all["cooling_water_source"].dropna()
        water_src = str(src_vals.iloc[0]) if len(src_vals) else ""
        latest_status = str(lat18[lat18["plant_id_eia"] == pid]["cooling_status_code"].iloc[-1]) if len(lat18[lat18["plant_id_eia"] == pid]) else "OP"

        catalog_rows.append(
            {
                "plant_id_eia": int(pid),
                "plant_name_eia": plant_name,
                "state": state,
                "county": county,
                "climate_region": STATE_TO_CLIMATE_REGION.get(state, "Other"),
                "latitude": lat,
                "longitude": lon,
                "utm_epsg": int(epsg),
                "fleet_tier": tier,
                "cooling_status_latest": latest_status,
                "last_pond_op_year": last_pond_op_year,
                "cooling_type_1": ct1,
                "cooling_type_2": ct2,
                "is_once_through_pond": is_oc,
                "has_helper_tower": has_ht,
                "n_cooling_systems": int(sub_ce_all["cooling_id_eia"].nunique()),
                "primary_fuel_group": fuel_grp,
                "primary_prime_mover": pm_grp,
                "is_nuclear": bool(is_nuc),
                "nrc_prefix": nrc_prefix,
                "licensed_mwth_total": licensed_mwth,
                "summer_capacity_mw": cap_mw,
                "eia_pond_area_single_acres": area_single_ac,
                "eia_pond_area_sum_acres": area_sum_ac,
                "eia_pond_vol_single_acft": vol_single_acft,
                "eia_pond_vol_sum_acft": vol_sum_acft,
                "eia_pond_depth_m": depth_m,
                "design_intake_gpm": design_gpm,
                "eia923_mean_withdraw_gpm": mean_w,
                "eia923_mean_discharge_gpm": mean_d,
                "eia923_mean_consume_gpm": mean_c,
                "river_flush_fraction": flush_frac,
                "eia923_n_intake_temp_months": int(len(in_c)),
                "eia923_n_disch_temp_months": int(len(out_c)),
                "eia923_intake_mean_c": float(in_c.mean()) if len(in_c) else np.nan,
                "eia923_intake_p95_c": float(np.percentile(in_c, 95)) if len(in_c) else np.nan,
                "eia923_disch_mean_c": float(out_c.mean()) if len(out_c) else np.nan,
                "cooling_water_source": water_src,
            }
        )

    cat_df = pd.DataFrame(catalog_rows).sort_values(
        ["fleet_tier", "summer_capacity_mw"], ascending=[True, False]
    ).reset_index(drop=True)
    cat_df["pond_complex_id"] = cluster_pond_complexes(cat_df, radius_km=5.0)

    # Build pond_complexes summary table (1 row per physical cooling lake)
    cplx_rows: List[Dict[str, object]] = []
    for cid, grp in cat_df.groupby("pond_complex_id", sort=True):
        # Pick primary representative plant (highest active capacity)
        grp_s = grp.sort_values(["fleet_tier", "summer_capacity_mw"], ascending=[True, False])
        rep = grp_s.iloc[0]
        active_grp = grp[grp["fleet_tier"] != "tier3_retired_2018_2025"]
        has_active = len(active_grp) > 0
        cplx_rows.append(
            {
                "pond_complex_id": cid,
                "rep_plant_id_eia": int(rep["plant_id_eia"]),
                "rep_plant_name": str(rep["plant_name_eia"]),
                "member_plant_ids": ";".join(str(int(x)) for x in grp_s["plant_id_eia"].tolist()),
                "member_plant_names": "; ".join(str(x) for x in grp_s["plant_name_eia"].tolist()),
                "n_member_plants": int(len(grp)),
                "state": str(rep["state"]),
                "climate_region": str(rep["climate_region"]),
                "plant_latitude": float(grp["latitude"].mean()),
                "plant_longitude": float(grp["longitude"].mean()),
                "utm_epsg": int(rep["utm_epsg"]),
                "fleet_tier": str(rep["fleet_tier"]),
                "has_active_plant": bool(has_active),
                "cooling_type_1": str(rep["cooling_type_1"]),
                "is_once_through_pond": bool(grp["is_once_through_pond"].any()),
                "has_helper_tower": bool(grp["has_helper_tower"].any()),
                "primary_fuel_group": str(rep["primary_fuel_group"]),
                "has_nuclear": bool(grp["is_nuclear"].any()),
                "total_active_capacity_mw": float(active_grp["summer_capacity_mw"].fillna(0.0).sum()),
                "total_all_capacity_mw": float(grp["summer_capacity_mw"].fillna(0.0).sum()),
                "eia_pond_area_single_acres": float(grp["eia_pond_area_single_acres"].max()),
                "eia_pond_area_sum_acres": float(grp["eia_pond_area_sum_acres"].max()),
                "eia_pond_depth_m": float(grp["eia_pond_depth_m"].median()),
                "mean_withdraw_gpm": float(grp["eia923_mean_withdraw_gpm"].fillna(0.0).sum()),
                "mean_discharge_gpm": float(grp["eia923_mean_discharge_gpm"].fillna(0.0).sum()),
                "river_flush_fraction": float(rep["river_flush_fraction"]),
                "cooling_water_source": str(rep["cooling_water_source"]),
            }
        )
    cplx_df = pd.DataFrame(cplx_rows).sort_values("total_all_capacity_mw", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Build NRC daily reactor power table for ALL 10 US nuclear cooling-pond stations
    # ------------------------------------------------------------------
    def _match_us_nuc_pid(unit_name: str) -> Optional[int]:
        u = str(unit_name).lower()
        for pid_k, spec in US_NUCLEAR_POND_PLANT_MAP.items():
            if str(spec["nrc_prefix"]).lower() in u:
                return int(pid_k)
        return None

    nrc_pond = nrc_df.copy()
    nrc_pond["plant_id_eia"] = nrc_pond["Unit"].map(_match_us_nuc_pid)
    nrc_pond = nrc_pond.dropna(subset=["plant_id_eia"]).copy()
    nrc_pond["plant_id_eia"] = nrc_pond["plant_id_eia"].astype(int)
    nrc_pond["short_name"] = nrc_pond["plant_id_eia"].map(lambda p: US_NUCLEAR_POND_PLANT_MAP[int(p)]["short_name"])
    nrc_pond = nrc_pond.sort_values(["plant_id_eia", "Unit", "date"]).reset_index(drop=True)

    nrc_monthly = (
        nrc_pond.assign(report_date=nrc_pond["date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["plant_id_eia", "report_date"])["power_pct"]
        .mean()
        .reset_index(name="nrc_power_pct")
    )

    # ------------------------------------------------------------------
    # Build unified 2018-2025 monthly operational table for ALL 99 cooling-pond plants
    # ------------------------------------------------------------------
    gf_sub = gf[
        (gf["plant_id_eia"].isin(all_pids))
        & (gf["report_date"] >= f"{start_year}-01-01")
        & (gf["report_date"] <= f"{end_year}-12-31")
    ].copy()
    nuc_sub = nuc[
        (nuc["plant_id_eia"].isin(all_pids))
        & (nuc["report_date"] >= f"{start_year}-01-01")
        & (nuc["report_date"] <= f"{end_year}-12-31")
    ].copy()

    # Prime-mover-resolved fossil generation & fuel
    gf_sub["pm"] = gf_sub["prime_mover_code"].astype(str).str.upper()
    gf_sub["mwh_st_fossil"] = np.where(gf_sub["pm"] == "ST", gf_sub["net_generation_mwh"].fillna(0.0), 0.0)
    gf_sub["fuel_mmbtu_st_fossil"] = np.where(
        gf_sub["pm"] == "ST", gf_sub["fuel_consumed_for_electricity_mmbtu"].fillna(0.0), 0.0
    )
    gf_sub["mwh_ca_steam"] = np.where(gf_sub["pm"] == "CA", gf_sub["net_generation_mwh"].fillna(0.0), 0.0)
    gf_sub["mwh_cs_cc"] = np.where(gf_sub["pm"] == "CS", gf_sub["net_generation_mwh"].fillna(0.0), 0.0)
    gf_sub["mwh_ct_other"] = np.where(
        ~gf_sub["pm"].isin(["ST", "CA", "CS"]), gf_sub["net_generation_mwh"].fillna(0.0), 0.0
    )
    gf_m = (
        gf_sub.groupby(["plant_id_eia", "report_date"])
        .agg(
            mwh_st_fossil=("mwh_st_fossil", "sum"),
            fuel_mmbtu_st_fossil=("fuel_mmbtu_st_fossil", "sum"),
            mwh_ca_steam=("mwh_ca_steam", "sum"),
            mwh_cs_cc=("mwh_cs_cc", "sum"),
            mwh_ct_other=("mwh_ct_other", "sum"),
            fuel_mmbtu_fossil_total=("fuel_consumed_for_electricity_mmbtu", "sum"),
        )
        .reset_index()
    )

    nuc_m = (
        nuc_sub.groupby(["plant_id_eia", "report_date"])
        .agg(
            mwh_nuclear=("net_generation_mwh", "sum"),
            fuel_mmbtu_nuclear=("fuel_consumed_for_electricity_mmbtu", "sum"),
        )
        .reset_index()
    )

    cs_m = (
        cs_sub.groupby(["plant_id_eia", "report_date"])
        .agg(
            eia_intake_avg_c=("monthly_average_intake_temperature_fahrenheit", lambda s: float(f_to_c(s.mean())) if s.notna().any() else np.nan),
            eia_intake_max_c=("monthly_maximum_intake_temperature_fahrenheit", lambda s: float(f_to_c(s.max())) if s.notna().any() else np.nan),
            eia_disch_avg_c=("monthly_average_discharge_temperature_fahrenheit", lambda s: float(f_to_c(s.mean())) if s.notna().any() else np.nan),
            eia_disch_max_c=("monthly_maximum_discharge_temperature_fahrenheit", lambda s: float(f_to_c(s.max())) if s.notna().any() else np.nan),
            eia_withdraw_gpm=("monthly_average_withdrawal_rate_gallons_per_minute", "sum"),
            eia_discharge_gpm=("monthly_average_discharge_rate_gallons_per_minute", "sum"),
            eia_consume_gpm=("monthly_average_consumption_rate_gallons_per_minute", "sum"),
        )
        .reset_index()
    )

    # Outer merge across all observed operational tables so every plant-month is preserved
    ops = gf_m.merge(nuc_m, on=["plant_id_eia", "report_date"], how="outer")
    ops = ops.merge(cs_m, on=["plant_id_eia", "report_date"], how="outer")
    ops = ops.merge(nrc_monthly, on=["plant_id_eia", "report_date"], how="left")

    for c in ("mwh_st_fossil", "fuel_mmbtu_st_fossil", "mwh_ca_steam", "mwh_cs_cc", "mwh_ct_other", "fuel_mmbtu_fossil_total", "mwh_nuclear", "fuel_mmbtu_nuclear"):
        ops[c] = ops[c].fillna(0.0)

    ops["hours_in_month"] = ops["report_date"].dt.days_in_month * 24.0
    ops["net_generation_mwh_total"] = (
        ops["mwh_nuclear"] + ops["mwh_st_fossil"] + ops["mwh_ca_steam"] + ops["mwh_cs_cc"] + ops["mwh_ct_other"]
    )
    ops["avg_net_mw_total"] = ops["net_generation_mwh_total"] / ops["hours_in_month"]
    ops["avg_net_mw_nuclear"] = ops["mwh_nuclear"] / ops["hours_in_month"]
    ops["avg_net_mw_st_fossil"] = ops["mwh_st_fossil"] / ops["hours_in_month"]
    ops["avg_net_mw_ca_steam"] = ops["mwh_ca_steam"] / ops["hours_in_month"]

    # Attach plant-level metadata needed for capacity factor & prime-mover heat rejection
    meta_join = cat_df[
        [
            "plant_id_eia",
            "plant_name_eia",
            "pond_complex_id",
            "state",
            "fleet_tier",
            "cooling_type_1",
            "is_once_through_pond",
            "primary_fuel_group",
            "is_nuclear",
            "licensed_mwth_total",
            "summer_capacity_mw",
        ]
    ]
    ops = ops.merge(meta_join, on="plant_id_eia", how="left")

    ops["capacity_factor"] = np.where(
        ops["summer_capacity_mw"] > 0,
        ops["avg_net_mw_total"] / ops["summer_capacity_mw"],
        np.nan,
    )

    # Observed fossil steam thermal efficiency (true measured fuel input vs electrical output!)
    fuel_mwth_st = (ops["fuel_mmbtu_st_fossil"] * MMBTU_TO_MWH) / ops["hours_in_month"]
    ops["fuel_mwth_st_fossil"] = fuel_mwth_st
    ops["observed_fossil_st_eff"] = np.where(
        (fuel_mwth_st > 10.0) & (ops["avg_net_mw_st_fossil"] > 5.0),
        ops["avg_net_mw_st_fossil"] / fuel_mwth_st,
        np.nan,
    )
    # Clip extreme reporting glitches (e.g., negative gen or fuel-accounting lag) cleanly to NaN for validation
    ops.loc[
        (ops["observed_fossil_st_eff"] < 0.15) | (ops["observed_fossil_st_eff"] > 0.50),
        "observed_fossil_st_eff",
    ] = np.nan

    # Observed nuclear normalized 100%-power output
    ops["mw_nuclear_norm_100pct"] = np.where(
        (ops["nrc_power_pct"].fillna(0.0) > 10.0) & (ops["avg_net_mw_nuclear"] > 10.0),
        ops["avg_net_mw_nuclear"] / (ops["nrc_power_pct"] / 100.0),
        np.nan,
    )

    # Prime-mover-exact condenser waste heat rejected to cooling pond [MWth]:
    #  - Nuclear: Q_core - P_elec (using licensed MWth * NRC % when available, else 2.0 * P_nuc)
    #  - Fossil Steam (ST): 0.88 * Q_fuel_ST - P_elec_ST (12% boiler flue-stack loss)
    #  - Combined-Cycle Steam bottoming (CA): 1.85 * P_elec_CA (steam condenser only; CT goes up HRSG stack!)
    #  - Combined-Cycle single-shaft (CS): 0.65 * P_elec_CS
    q_nuc_mwth = np.where(
        ops["nrc_power_pct"].notna() & ops["licensed_mwth_total"].notna(),
        np.maximum(0.0, ops["licensed_mwth_total"] * (ops["nrc_power_pct"] / 100.0) - ops["avg_net_mw_nuclear"]),
        np.maximum(0.0, 2.0 * ops["avg_net_mw_nuclear"]),
    )
    q_st_mwth = np.where(
        fuel_mwth_st > 1.0,
        np.maximum(0.0, 0.88 * fuel_mwth_st - ops["avg_net_mw_st_fossil"]),
        np.maximum(0.0, 1.85 * ops["avg_net_mw_st_fossil"]),
    )
    q_ca_mwth = np.maximum(0.0, 1.85 * ops["avg_net_mw_ca_steam"])
    q_cs_mwth = np.maximum(0.0, 0.65 * (ops["mwh_cs_cc"] / ops["hours_in_month"]))
    ops["q_reject_condenser_mwth"] = q_nuc_mwth + q_st_mwth + q_ca_mwth + q_cs_mwth

    ops = ops.sort_values(["plant_id_eia", "report_date"]).reset_index(drop=True)

    # Write curated git-tracked tables
    cat_path = curated_dir / "plant_catalog.csv"
    cplx_path = curated_dir / "pond_complexes.csv"
    ops_path = curated_dir / "eia923_monthly_operations.csv"
    nrc_path = curated_dir / "nrc_daily_reactor_power.csv"

    cat_df.to_csv(cat_path, index=False)
    cplx_df.to_csv(cplx_path, index=False)
    ops.to_csv(ops_path, index=False)
    nrc_pond.to_csv(nrc_path, index=False)

    print(
        f"[Stage 1 Complete] Archived {len(PUDL_EIA_TABLES)} PUDL tables + {end_year - start_year + 1} NRC files.\n"
        f"  Catalog: {len(cat_df)} plants ({len(tier1_pids)} Tier 1 primary active, "
        f"{len(tier2_pids)} Tier 2 extended active, {len(tier3_pids)} Tier 3 retired 2018-2025)\n"
        f"  Unique physical pond complexes: {len(cplx_df)} across {cat_df['state'].nunique()} states\n"
        f"  Monthly EIA-923 operations: {len(ops)} plant-months | NRC daily rows: {len(nrc_pond)}"
    )
    return {
        "plant_catalog": cat_path,
        "pond_complexes": cplx_path,
        "eia923_monthly_operations": ops_path,
        "nrc_daily_reactor_power": nrc_path,
    }


# ==============================================================================
# STAGE 2: Automated Landsat 8/9 Cooling-Pond Centroid & Geometry Discovery
# ==============================================================================
def _connected_components_bool(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Pure-NumPy 8-connected component labeling (no SciPy dependency)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur_label = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x] != 0:
                continue
            cur_label += 1
            q: deque[Tuple[int, int]] = deque([(y, x)])
            labels[y, x] = cur_label
            while q:
                cy, cx = q.popleft()
                y0, y1 = max(0, cy - 1), min(h, cy + 2)
                x0, x1 = max(0, cx - 1), min(w, cx + 2)
                for ny in range(y0, y1):
                    for nx in range(x0, x1):
                        if mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cur_label
                            q.append((ny, nx))
    return labels, cur_label


def _choose_grid_dx_m(span_m: float, patch_size: int = 64) -> int:
    """Pick smallest standard metric pixel spacing so `patch_size * dx_m` frames the pond."""
    target = max(span_m * 1.28, 1800.0)
    for dx in ALLOWED_GRID_DX_M:
        if patch_size * dx >= target:
            return dx
    return ALLOWED_GRID_DX_M[-1]


def _discover_single_complex(
    row: Dict[str, object],
    disc_dir: Path,
    patch_size: int = 64,
) -> Dict[str, object]:
    cid = str(row["pond_complex_id"])
    plant_lat = float(row["plant_latitude"])
    plant_lon = float(row["plant_longitude"])
    epsg = int(row["utm_epsg"])
    eia_single_ac = float(row["eia_pond_area_single_acres"]) if pd.notna(row["eia_pond_area_single_acres"]) else np.nan
    eia_sum_ac = float(row["eia_pond_area_sum_acres"]) if pd.notna(row["eia_pond_area_sum_acres"]) else np.nan

    meta_json = disc_dir / f"{cid}_discovery.json"
    if meta_json.exists():
        cached_d = json.loads(meta_json.read_text())
        if cached_d.get("discovery_status") == "verified":
            return cached_d

    # Wide discovery search window at 60m resolution
    eia_ref_m2 = (eia_single_ac * ACRES_TO_M2) if (np.isfinite(eia_single_ac) and eia_single_ac > 0) else 4.0e6
    search_radius_m = float(np.clip(max(4500.0, 1.9 * math.sqrt(eia_ref_m2)), 4500.0, 9600.0))
    disc_res_m = 60
    disc_px = int(round((2.0 * search_radius_m) / disc_res_m))
    disc_px = max(144, min(320, disc_px))

    pc, pystac_client, stackstac = _require_mpc_deps()
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    px_e, px_n = to_utm.transform(plant_lon, plant_lat)

    try:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=pc.sign_inplace,
        )
        bounds = _bounds_latlon(plant_lat, plant_lon, disc_px, disc_res_m, pad_pixels=2)
        search = catalog.search(
            collections=["landsat-c2-l2"],
            bbox=bounds,
            datetime="2019-01-01/2025-12-31",
            query={"eo:cloud_cover": {"lt": 20.0}, "platform": {"in": ["landsat-8", "landsat-9"]}},
        )
        items = list(search.items())
        # Filter out WRS-2 swath-edge grazing scenes before any COG network read!
        covered = [it for it in items if item_covers_bounds(it, bounds)]
        if len(covered) >= 3:
            items = covered
        # Prefer warm-season scenes (Apr-Oct) with lowest cloud cover; fallback to all seasons
        warm = [it for it in items if it.datetime is not None and 4 <= it.datetime.month <= 10]
        pool = warm if len(warm) >= 4 else items
        pool.sort(key=lambda it: float((it.properties or {}).get("eo:cloud_cover", 50.0)))
        if not pool:
            raise RuntimeError("No low-cloud Landsat 8/9 scenes found")

        water_acc = None
        temp_sum = None
        temp_cnt = None
        x_coords = None
        y_coords = None
        n_clear_scenes = 0

        for it in pool[:10]:
            if n_clear_scenes >= 3:
                break
            th, qa, gr, sw = _resolve_item_assets(it)
            if not th or not qa:
                continue
            assets = [th, qa] + ([gr, sw] if (gr and sw) else [])
            fr = None
            for attempt in range(2):
                try:
                    st = stackstac.stack(
                        [it],
                        assets=assets,
                        epsg=epsg,
                        resolution=disc_res_m,
                        bounds_latlon=bounds,
                        rescale=False,
                        chunksize=1024,
                    )
                    fr = st.isel(time=0).compute(scheduler="synchronous")
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(1.0)
            if fr is None:
                continue
            raw = fr.sel(band=th).values
            qa_v = fr.sel(band=qa).values
            temp_c = landsat_dn_to_celsius(raw, already_kelvin=False)
            clear_m, w_qa = qa_clear_and_water_masks(qa_v)
            if float(clear_m.mean()) < 0.72:
                continue
            if gr and sw:
                g = fr.sel(band=gr).values.astype(np.float32) * 0.0000275 - 0.2
                s = fr.sel(band=sw).values.astype(np.float32) * 0.0000275 - 0.2
                mndwi = (g - s) / np.where(np.abs(g + s) > 1e-5, g + s, np.nan)
                w_m = w_qa | (np.isfinite(mndwi) & (mndwi > 0.05))
            else:
                w_m = w_qa

            valid_w = w_m & clear_m & np.isfinite(temp_c)
            if x_coords is None:
                x_coords = fr.coords["x"].values.astype(np.float64)
                y_coords = fr.coords["y"].values.astype(np.float64)
                water_acc = np.zeros_like(valid_w, dtype=np.int32)
                temp_sum = np.zeros_like(temp_c, dtype=np.float64)
                temp_cnt = np.zeros_like(valid_w, dtype=np.int32)
            elif valid_w.shape != water_acc.shape:
                continue

            water_acc += valid_w.astype(np.int32)
            temp_sum += np.where(valid_w, temp_c, 0.0)
            temp_cnt += valid_w.astype(np.int32)
            n_clear_scenes += 1

        if water_acc is None or x_coords is None or y_coords is None or n_clear_scenes == 0:
            raise RuntimeError("Failed to compute discovery water mask")

        n_used = n_clear_scenes
        min_hits = 2 if n_used >= 2 else 1
        cons_water = water_acc >= min_hits
        mean_temp = np.where(temp_cnt > 0, temp_sum / np.maximum(temp_cnt, 1), np.nan)

        labels, n_comp = _connected_components_bool(cons_water)
        xx, yy = np.meshgrid(x_coords, y_coords)
        dist_m = np.hypot(xx - px_e, yy - px_n)

        # Evaluate connected water components near powerhouse (area >= 4 pixels = ~1.44 ha)
        best_score = -1e18
        best_cid = 0
        best_stats: Dict[str, float] = {}
        pixel_area_m2 = float(disc_res_m * disc_res_m)

        for comp_id in range(1, n_comp + 1):
            cm = labels == comp_id
            n_px = int(cm.sum())
            if n_px < 4:
                continue
            min_d = float(dist_m[cm].min())
            if min_d > 3800.0:
                continue
            area_m2 = n_px * pixel_area_m2
            area_ac = area_m2 / ACRES_TO_M2
            # Score balances proximity to powerhouse, reasonable size, and area consistency with EIA-860
            prox_score = -min_d / 250.0
            size_score = 1.4 * math.log10(max(area_ac, 1.0))
            if np.isfinite(eia_single_ac) and eia_single_ac > 10.0:
                log_ratio = min(
                    abs(math.log10(max(area_ac, 1.0) / eia_single_ac)),
                    abs(math.log10(max(area_ac, 1.0) / max(eia_sum_ac, eia_single_ac))),
                )
                area_match = -1.5 * log_ratio
            else:
                area_match = 0.0
            # Slight bonus if water is warmer than overall water median (active thermal plume!)
            comp_med_t = float(np.nanmedian(mean_temp[cm]))
            all_med_t = float(np.nanmedian(mean_temp[cons_water]))
            warm_bonus = 0.25 * max(-2.0, min(6.0, comp_med_t - all_med_t)) if np.isfinite(comp_med_t) and np.isfinite(all_med_t) else 0.0

            score = prox_score + size_score + area_match + warm_bonus
            if score > best_score:
                best_score = score
                best_cid = comp_id
                best_stats = {
                    "n_px": float(n_px),
                    "min_dist_m": min_d,
                    "area_m2": area_m2,
                    "area_acres": area_ac,
                }

        if best_cid == 0:
            # Fallback: use plant coordinates at 30m (e.g., narrow canal or small pond < 1.5 ha)
            rec_dx = _choose_grid_dx_m(math.sqrt(eia_ref_m2) * 1.4, patch_size=patch_size)
            res = {
                "pond_complex_id": cid,
                "discovery_status": "fallback_small_or_canal",
                "pond_center_lat": plant_lat,
                "pond_center_lon": plant_lon,
                "centroid_offset_km": 0.0,
                "min_shore_dist_m": float("nan"),
                "sat_water_area_km2": float(cons_water.sum() * pixel_area_m2 / 1e6),
                "sat_water_area_acres": float(cons_water.sum() * pixel_area_m2 / ACRES_TO_M2),
                "bbox_span_m": float("nan"),
                "recommended_dx_m": int(min(rec_dx, 60)),
                "eia_area_audit_status": "unverified_small_or_narrow",
                "discovery_scenes_used": int(n_used),
            }
        else:
            cm = labels == best_cid
            xs = xx[cm]
            ys = yy[cm]
            span_x = float(xs.max() - xs.min())
            span_y = float(ys.max() - ys.min())
            bbox_span = max(span_x, span_y)
            area_ac = best_stats["area_acres"]
            area_km2 = best_stats["area_m2"] / 1.0e6

            # Check if water body touches edge of wide discovery window or is huge (> 9 km across)
            touches_border = bool(cm[0, :].any() or cm[-1, :].any() or cm[:, 0].any() or cm[:, -1].any())
            if bbox_span > 9500.0 or touches_border:
                # Open reservoir / bay / river-connected lake: anchor patch on the near-plant
                # thermal plume footprint (pixels within 3.5 km of powerhouse) so we see the plume!
                near = cm & (dist_m <= 3600.0)
                if near.sum() < 12:
                    near = cm & (dist_m <= 5500.0)
                cx_e = float(xx[near].mean())
                cy_n = float(yy[near].mean())
                near_span = max(float(xx[near].max() - xx[near].min()), float(yy[near].max() - yy[near].min()))
                rec_dx = _choose_grid_dx_m(min(near_span, 7500.0), patch_size=patch_size)
                rec_dx = max(60, min(120, rec_dx))
            else:
                cx_e = float(xs.mean())
                cy_n = float(ys.mean())
                rec_dx = _choose_grid_dx_m(bbox_span, patch_size=patch_size)

            pond_lon, pond_lat = to_wgs.transform(cx_e, cy_n)
            offset_km = haversine_km(plant_lat, plant_lon, pond_lat, pond_lon)

            # Audit EIA-860 area vs satellite-observed water body area!
            is_open_giant = bool(
                area_ac > 15000.0
                or (touches_border and (not np.isfinite(eia_single_ac) or area_ac > 2.2 * max(eia_sum_ac, eia_single_ac)))
            )
            if is_open_giant:
                audit_status = "open_reservoir_or_bay"
            elif np.isfinite(eia_single_ac) and eia_single_ac > 0:
                ratio_single = area_ac / eia_single_ac
                ratio_sum = area_ac / max(eia_sum_ac, eia_single_ac)
                multi = np.isfinite(eia_sum_ac) and (eia_sum_ac > 1.35 * eia_single_ac)
                if multi:
                    if abs(math.log(max(ratio_single, 1e-3))) < abs(math.log(max(ratio_sum, 1e-3))):
                        audit_status = "multi_unit_duplicated_in_eia860"
                    else:
                        audit_status = "multi_unit_split_in_eia860"
                elif 0.45 <= ratio_single <= 2.2:
                    audit_status = "consistent_with_eia860"
                elif ratio_single > 2.2:
                    audit_status = "larger_shared_reservoir"
                else:
                    audit_status = "smaller_or_partial_water"
            else:
                audit_status = "no_eia860_area_reported"

            res = {
                "pond_complex_id": cid,
                "discovery_status": "verified",
                "pond_center_lat": round(float(pond_lat), 6),
                "pond_center_lon": round(float(pond_lon), 6),
                "centroid_offset_km": round(float(offset_km), 3),
                "min_shore_dist_m": round(float(best_stats["min_dist_m"]), 1),
                "sat_water_area_km2": round(float(area_km2), 3),
                "sat_water_area_acres": round(float(area_ac), 1),
                "bbox_span_m": round(float(bbox_span), 1),
                "recommended_dx_m": int(rec_dx),
                "eia_area_audit_status": audit_status,
                "discovery_scenes_used": int(n_used),
            }

            np.savez_compressed(
                disc_dir / f"{cid}_discovery_mask.npz",
                consensus_water=cons_water.astype(np.bool_),
                pond_component=cm.astype(np.bool_),
                mean_temp_c=np.nan_to_num(mean_temp, nan=-999.0).astype(np.float32),
                x_utm=x_coords,
                y_utm=y_coords,
            )

    except Exception as exc:
        res = {
            "pond_complex_id": cid,
            "discovery_status": f"error:{type(exc).__name__}",
            "pond_center_lat": plant_lat,
            "pond_center_lon": plant_lon,
            "centroid_offset_km": 0.0,
            "min_shore_dist_m": float("nan"),
            "sat_water_area_km2": float("nan"),
            "sat_water_area_acres": float("nan"),
            "bbox_span_m": float("nan"),
            "recommended_dx_m": 60,
            "eia_area_audit_status": "discovery_failed",
            "discovery_scenes_used": 0,
        }

    meta_json.write_text(json.dumps(res, indent=2))
    return res


def discover_conus_pond_geometries(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    max_workers: int = 6,
) -> pd.DataFrame:
    """
    Stage 2: Automatically discover and verify cooling-pond centroids, satellite water
    surface areas, EIA-860 area audit classifications, and optimal metric grid spacing
    `recommended_dx_m` for every physical cooling-pond complex across CONUS.
    """
    cplx_path = curated_dir / "pond_complexes.csv"
    cat_path = curated_dir / "plant_catalog.csv"
    cplx_df = pd.read_csv(cplx_path)
    cat_df = pd.read_csv(cat_path)

    disc_dir = raw_dir / "landsat_discovery"
    disc_dir.mkdir(parents=True, exist_ok=True)

    rows = cplx_df.to_dict(orient="records")
    results: List[Dict[str, object]] = []
    t0 = time.time()
    print(f"[Stage 2] Discovering satellite cooling-pond geometries for {len(rows)} CONUS complexes ({max_workers} workers)...")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_discover_single_complex, r, disc_dir): r["pond_complex_id"] for r in rows}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 15 == 0 or done == len(rows):
                v_cnt = sum(1 for x in results if x["discovery_status"] == "verified")
                print(f"  Progress: {done}/{len(rows)} complexes ({v_cnt} verified) in {time.time()-t0:.1f}s")

    disc_df = pd.DataFrame(results)
    drop_cols = [c for c in disc_df.columns if c != "pond_complex_id" and c in cplx_df.columns]
    cplx_upd = cplx_df.drop(columns=drop_cols).merge(disc_df, on="pond_complex_id", how="left")

    # Determine best reconciled pond area (m^2) using satellite audit!
    def _reconcile_area_acres(r: pd.Series) -> float:
        st = str(r.get("eia_area_audit_status", ""))
        e_single = float(r["eia_pond_area_single_acres"]) if pd.notna(r["eia_pond_area_single_acres"]) else np.nan
        e_sum = float(r["eia_pond_area_sum_acres"]) if pd.notna(r["eia_pond_area_sum_acres"]) else np.nan
        s_ac = float(r["sat_water_area_acres"]) if pd.notna(r["sat_water_area_acres"]) else np.nan
        if st == "multi_unit_split_in_eia860" and np.isfinite(e_sum) and e_sum > 0:
            return e_sum
        if st == "multi_unit_duplicated_in_eia860" and np.isfinite(e_single) and e_single > 0:
            return e_single
        if np.isfinite(e_single) and e_single > 0:
            return e_single
        if np.isfinite(s_ac) and s_ac > 0:
            return s_ac
        return 1000.0

    cplx_upd["reconciled_pond_area_acres"] = cplx_upd.apply(_reconcile_area_acres, axis=1)
    cplx_upd["reconciled_pond_area_m2"] = cplx_upd["reconciled_pond_area_acres"] * ACRES_TO_M2
    cplx_upd.to_csv(cplx_path, index=False)

    # Propagate discovery geometry columns onto plant_catalog.csv as well
    join_cols = [
        "pond_complex_id",
        "discovery_status",
        "pond_center_lat",
        "pond_center_lon",
        "centroid_offset_km",
        "sat_water_area_km2",
        "sat_water_area_acres",
        "eia_area_audit_status",
        "reconciled_pond_area_acres",
        "recommended_dx_m",
    ]
    drop_cat = [c for c in join_cols if c != "pond_complex_id" and c in cat_df.columns]
    cat_upd = cat_df.drop(columns=drop_cat).merge(cplx_upd[join_cols], on="pond_complex_id", how="left")
    cat_upd.to_csv(cat_path, index=False)

    print("[Stage 2 Complete] Discovery status breakdown:")
    print(cplx_upd["discovery_status"].value_counts().to_string())
    print("EIA-860 area audit breakdown:")
    print(cplx_upd["eia_area_audit_status"].value_counts().to_string())
    return cplx_upd


# ==============================================================================
# STAGE 3: Polite, Resumable Hourly ERA5 Archive (Open-Meteo, 2018-2025)
# ==============================================================================
def _fetch_era5_hourly_resumable(
    lat: float,
    lon: float,
    dst_parquet: Path,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    timeout: int = 75,
) -> pd.DataFrame:
    if dst_parquet.exists():
        return pd.read_parquet(dst_parquet)

    # 4-year chunks (only 2 HTTP calls per complex -> gentle on Open-Meteo rate limits)
    chunks = [
        (start_date, "2021-12-31"),
        ("2022-01-01", end_date),
    ]
    frames: List[pd.DataFrame] = []
    for c_start, c_end in chunks:
        params = {
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "start_date": c_start,
            "end_date": c_end,
            "hourly": ",".join(HOURLY_VARS),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        resp = None
        last_exc: Optional[Exception] = None
        for attempt in range(6):
            try:
                resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
                if resp.status_code == 429:
                    wait_s = min(90.0, 12.0 * (attempt + 1))
                    print(f"    [Open-Meteo 429] Sleeping {wait_s:.0f}s before retry...")
                    time.sleep(wait_s)
                    resp = None
                    continue
                resp.raise_for_status()
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(3.0 * (attempt + 1))
        if resp is None:
            raise RuntimeError(f"Open-Meteo failed for ({lat:.3f},{lon:.3f}) {c_start}..{c_end}: {last_exc}")
        hourly = resp.json().get("hourly", {})
        part = pd.DataFrame(
            {
                "AirTemp_C": hourly["temperature_2m"],
                "RH_pct": hourly["relative_humidity_2m"],
                "Shortwave_Wm2": hourly["shortwave_radiation"],
                "Wind_ms": hourly["wind_speed_10m"],
                "DewPoint_C": hourly["dew_point_2m"],
            },
            index=pd.to_datetime(hourly["time"], utc=False),
        )
        frames.append(part)
        time.sleep(1.5)

    df = pd.concat(frames, axis=0)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.interpolate(method="time", limit=6).bfill().ffill()
    df = _add_edinger_columns(df)
    for col in df.columns:
        df[col] = df[col].astype(np.float32)
    df.index.name = "timestamp_utc"
    df.to_parquet(dst_parquet)
    return df


def archive_conus_era5(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
) -> Path:
    """
    Stage 3: Archive hourly ERA5 meteorology (2018-2025) for every CONUS cooling-pond
    complex and compile `era5_monthly_climatology.csv`.
    """
    cplx_df = pd.read_csv(curated_dir / "pond_complexes.csv")
    era_dir = raw_dir / "era5_hourly"
    era_dir.mkdir(parents=True, exist_ok=True)

    monthly_frames: List[pd.DataFrame] = []
    t0 = time.time()
    print(f"[Stage 3] Archiving 2018-2025 hourly ERA5 meteorology for {len(cplx_df)} pond complexes...")

    for i, r in cplx_df.iterrows():
        cid = str(r["pond_complex_id"])
        lat = float(r["pond_center_lat"]) if pd.notna(r.get("pond_center_lat")) else float(r["plant_latitude"])
        lon = float(r["pond_center_lon"]) if pd.notna(r.get("pond_center_lon")) else float(r["plant_longitude"])
        dst = era_dir / f"{cid}_era5_hourly_{start_date[:4]}_{end_date[:4]}.parquet"
        df_h = _fetch_era5_hourly_resumable(lat, lon, dst, start_date=start_date, end_date=end_date)

        # Monthly climatology summary
        df_m = df_h.resample("MS").mean()
        df_m["AirTemp_max_C"] = df_h["AirTemp_C"].resample("MS").max()
        df_m["T_eq_p95_C"] = df_h["T_eq_C"].resample("MS").quantile(0.95)
        df_m["pond_complex_id"] = cid
        df_m["report_date"] = df_m.index
        monthly_frames.append(df_m.reset_index(drop=True))

        if (i + 1) % 15 == 0 or (i + 1) == len(cplx_df):
            print(f"  ERA5 progress: {i+1}/{len(cplx_df)} complexes ({time.time()-t0:.1f}s)")

    clim_df = pd.concat(monthly_frames, ignore_index=True)
    cols = ["pond_complex_id", "report_date"] + [c for c in clim_df.columns if c not in ("pond_complex_id", "report_date")]
    clim_df = clim_df[cols].sort_values(["pond_complex_id", "report_date"]).reset_index(drop=True)
    out_path = curated_dir / "era5_monthly_climatology.csv"
    clim_df.to_csv(out_path, index=False)
    print(f"[Stage 3 Complete] Saved {len(clim_df)} monthly ERA5 rows to {out_path}")
    return out_path


# ==============================================================================
# STAGE 4: Stratified Multi-Year Landsat 8/9 Archive (2018-2025) & Forcing Match
# ==============================================================================
def _extract_complex_landsat_scenes(
    row: Dict[str, object],
    scenes_root: Path,
    max_scenes: int = 32,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
) -> List[Dict[str, object]]:
    cid = str(row["pond_complex_id"])
    lat = float(row["pond_center_lat"]) if pd.notna(row.get("pond_center_lat")) else float(row["plant_latitude"])
    lon = float(row["pond_center_lon"]) if pd.notna(row.get("pond_center_lon")) else float(row["plant_longitude"])
    dx_m = int(row["recommended_dx_m"]) if pd.notna(row.get("recommended_dx_m")) else 60
    epsg = int(row["utm_epsg"])

    c_dir = scenes_root / cid
    c_dir.mkdir(parents=True, exist_ok=True)
    cat_cache = c_dir / "_scene_index.json"
    if cat_cache.exists():
        return json.loads(cat_cache.read_text())

    cfg = MPCConfig(
        lat=lat,
        lon=lon,
        start_date=start_date,
        end_date=end_date,
        cloud_cover_max=20.0,
        resolution_m=dx_m,
        patch_size=64,
        epsg=epsg,
        max_scenes=max_scenes,
        min_water_fraction=0.03,
        cache_dir=str(c_dir),
    )

    records: List[Dict[str, object]] = []
    try:
        items = query_mpc_items(cfg, stratified=True)
    except Exception as exc:
        records.append(
            {
                "pond_complex_id": cid,
                "item_id": "QUERY_ERROR",
                "datetime_utc": "",
                "platform": "",
                "cloud_cover": float("nan"),
                "utm_epsg": epsg,
                "dx_m": dx_m,
                "accepted": False,
                "reason": f"query_error:{type(exc).__name__}",
                "water_fraction": 0.0,
                "water_pixels": 0,
                "water_p15_c": float("nan"),
                "water_median_c": float("nan"),
                "water_mean_c": float("nan"),
                "water_p95_c": float("nan"),
                "water_std_c": float("nan"),
                "npz_relpath": "",
                "stac_self_href": "",
            }
        )
        return records

    for it in items:
        item_id = str(getattr(it, "id", "unknown"))
        dt = getattr(it, "datetime", None)
        dt_iso = dt.isoformat() if dt is not None else ""
        props = getattr(it, "properties", {}) or {}
        platform = str(props.get("platform", ""))
        cc = float(props.get("eo:cloud_cover", np.nan))
        self_href = next((lk.href for lk in getattr(it, "links", []) if getattr(lk, "rel", "") == "self"), "")
        npz_path = c_dir / f"{item_id}.npz"

        if npz_path.exists():
            d = np.load(npz_path, allow_pickle=False)
            temp_c = d["temp_c"].astype(np.float32)
            water_m = d["water_mask"].astype(bool)
            vals = temp_c[water_m]
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": item_id,
                    "datetime_utc": dt_iso,
                    "platform": platform,
                    "cloud_cover": cc,
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": True,
                    "reason": "cached",
                    "water_fraction": float(water_m.mean()),
                    "water_pixels": int(water_m.sum()),
                    "water_p15_c": float(np.percentile(vals, 15)),
                    "water_median_c": float(np.median(vals)),
                    "water_mean_c": float(np.mean(vals)),
                    "water_p95_c": float(np.percentile(vals, 95)),
                    "water_std_c": float(np.std(vals)),
                    "npz_relpath": str(npz_path.relative_to(scenes_root.parent)),
                    "stac_self_href": self_href,
                }
            )
            continue

        try:
            bundle, reason = extract_patch_for_item(cfg, it)
        except Exception as exc:
            bundle, reason = None, f"extract_error:{type(exc).__name__}"

        if bundle is not None:
            temp_c = bundle["temp_c"]
            water_m = bundle["water_mask"].astype(bool)
            vals = temp_c[water_m]
            np.savez_compressed(
                npz_path,
                temp_c=temp_c,
                water_mask=water_m,
                clear_mask=bundle["clear_mask"].astype(np.bool_),
                mndwi=bundle["mndwi"].astype(np.float32),
                dt_iso=np.array(dt_iso),
                platform=np.array(platform),
                cloud_cover=np.array(cc, dtype=np.float32),
                dx_m=np.array(dx_m, dtype=np.int32),
                utm_epsg=np.array(epsg, dtype=np.int32),
            )
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": item_id,
                    "datetime_utc": dt_iso,
                    "platform": platform,
                    "cloud_cover": cc,
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": True,
                    "reason": "ok",
                    "water_fraction": float(water_m.mean()),
                    "water_pixels": int(water_m.sum()),
                    "water_p15_c": float(np.percentile(vals, 15)),
                    "water_median_c": float(np.median(vals)),
                    "water_mean_c": float(np.mean(vals)),
                    "water_p95_c": float(np.percentile(vals, 95)),
                    "water_std_c": float(np.std(vals)),
                    "npz_relpath": str(npz_path.relative_to(scenes_root.parent)),
                    "stac_self_href": self_href,
                }
            )
        else:
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": item_id,
                    "datetime_utc": dt_iso,
                    "platform": platform,
                    "cloud_cover": cc,
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": False,
                    "reason": reason,
                    "water_fraction": 0.0,
                    "water_pixels": 0,
                    "water_p15_c": float("nan"),
                    "water_median_c": float("nan"),
                    "water_mean_c": float("nan"),
                    "water_p95_c": float("nan"),
                    "water_std_c": float("nan"),
                    "npz_relpath": "",
                    "stac_self_href": self_href,
                }
            )

    cat_cache.write_text(json.dumps(records, indent=2))
    return records


def archive_conus_landsat_and_match(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    max_scenes_per_complex: int = 32,
    max_workers: int = 4,
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    extract_only: bool = False,
) -> Tuple[Path, Optional[Path]]:
    """
    Stage 4: Extract stratified 2018-2025 Landsat 8/9 Collection 2 L2 thermal scenes
    across ALL CONUS cooling-pond complexes, archive calibrated 64x64 UTM patches, and
    build `landsat_scene_catalog.csv` + `overpass_matched_dataset.csv` with exact ERA5,
    EIA-860/923, NRC daily reactor power, and First-Law Ryan-Harleman equilibrium temps.
    """
    cplx_df = pd.read_csv(curated_dir / "pond_complexes.csv")
    ops_df = pd.read_csv(curated_dir / "eia923_monthly_operations.csv", parse_dates=["report_date"])
    nrc_df = pd.read_csv(curated_dir / "nrc_daily_reactor_power.csv", parse_dates=["date"])

    scenes_root = raw_dir / "landsat_scenes"
    scenes_root.mkdir(parents=True, exist_ok=True)

    rows = cplx_df.to_dict(orient="records")
    all_records: List[Dict[str, object]] = []
    t0 = time.time()
    print(
        f"[Stage 4] Extracting stratified 2018-2025 Landsat 8/9 scenes (<= {max_scenes_per_complex}/complex) "
        f"for {len(rows)} CONUS pond complexes ({max_workers} workers)..."
    )
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                _extract_complex_landsat_scenes,
                r,
                scenes_root,
                max_scenes_per_complex,
                start_date,
                end_date,
            ): r["pond_complex_id"]
            for r in rows
        }
        done = 0
        for fut in as_completed(futs):
            recs = fut.result()
            all_records.extend(recs)
            done += 1
            if done % 10 == 0 or done == len(rows):
                acc_n = sum(1 for x in all_records if x["accepted"])
                print(
                    f"  Landsat progress: {done}/{len(rows)} complexes | "
                    f"accepted={acc_n}/{len(all_records)} scenes ({time.time()-t0:.1f}s)"
                )

    scene_cat = pd.DataFrame(all_records).sort_values(["pond_complex_id", "datetime_utc"]).reset_index(drop=True)
    scene_cat_path = curated_dir / "landsat_scene_catalog.csv"
    scene_cat.to_csv(scene_cat_path, index=False)
    if extract_only:
        acc_n = int(scene_cat["accepted"].sum())
        print(f"[Stage 4a Complete] Extracted {acc_n}/{len(scene_cat)} Landsat 8/9 scenes -> {scene_cat_path}")
        return scene_cat_path, None

    # ------------------------------------------------------------------
    # Match every accepted scene with ERA5 meteorology + complex EIA/NRC ops + First-Law physics!
    # ------------------------------------------------------------------
    acc_df = scene_cat[scene_cat["accepted"]].copy()
    acc_df["dt_utc"] = pd.to_datetime(acc_df["datetime_utc"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    acc_df["report_month"] = acc_df["dt_utc"].dt.to_period("M").dt.to_timestamp()

    # Aggregate monthly operations at pond-complex level (summing co-located power plants!)
    cplx_ops = (
        ops_df.groupby(["pond_complex_id", "report_date"])
        .agg(
            complex_net_mw=("avg_net_mw_total", "sum"),
            complex_q_reject_mwth=("q_reject_condenser_mwth", "sum"),
            complex_withdraw_gpm=("eia_withdraw_gpm", "sum"),
            complex_discharge_gpm=("eia_discharge_gpm", "sum"),
            eia_intake_avg_c=("eia_intake_avg_c", "mean"),
            eia_disch_avg_c=("eia_disch_avg_c", "mean"),
            nrc_power_pct_monthly=("nrc_power_pct", "mean"),
        )
        .reset_index()
    )

    # Pre-index daily NRC 3-day & 7-day rolling reactor power per pond complex
    pid_to_cplx = dict(zip(ops_df["plant_id_eia"], ops_df["pond_complex_id"]))
    nrc_df["pond_complex_id"] = nrc_df["plant_id_eia"].map(pid_to_cplx)
    nrc_cplx_daily: Dict[str, Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]] = {}
    for cid, grp in nrc_df.dropna(subset=["pond_complex_id"]).groupby("pond_complex_id"):
        s = grp.groupby("date")["power_pct"].mean().sort_index().asfreq("1D").ffill().bfill()
        r3 = s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32) / 100.0
        r7 = s.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32) / 100.0
        nrc_cplx_daily[str(cid)] = (s.index, r3, r7)

    era_dir = raw_dir / "era5_hourly"
    cplx_meta = cplx_df.set_index("pond_complex_id")

    matched_parts: List[pd.DataFrame] = []
    for cid, grp in acc_df.groupby("pond_complex_id", sort=True):
        cid_s = str(cid)
        era_path = era_dir / f"{cid_s}_era5_hourly_{start_date[:4]}_{end_date[:4]}.parquet"
        if not era_path.exists():
            continue
        met_h = pd.read_parquet(era_path)
        ts_list = grp["dt_utc"].tolist()
        met_feat = extract_overpass_meteorology_features(met_h, ts_list).reset_index(drop=True)

        part = grp.reset_index(drop=True).copy()
        part = pd.concat([part, met_feat], axis=1)

        # Merge monthly complex ops
        c_ops = cplx_ops[cplx_ops["pond_complex_id"] == cid_s].drop(columns=["pond_complex_id"])
        part = part.merge(c_ops, left_on="report_month", right_on="report_date", how="left").drop(columns=["report_date"])

        meta_r = cplx_meta.loc[cid_s]
        area_m2 = float(meta_r["reconciled_pond_area_m2"])
        depth_m = float(meta_r["eia_pond_depth_m"])
        is_oc = bool(meta_r["is_once_through_pond"])
        has_ht = bool(meta_r["has_helper_tower"])
        mean_w = float(meta_r["mean_withdraw_gpm"])
        mean_d = float(meta_r["mean_discharge_gpm"])
        flush_f = float(meta_r["river_flush_fraction"])
        tot_cap = float(meta_r["total_all_capacity_mw"])

        # Refine nuclear complex heat load using exact NRC 3-day daily reactor power!
        if cid_s in nrc_cplx_daily:
            n_idx, r3, r7 = nrc_cplx_daily[cid_s]
            pos = np.clip(n_idx.searchsorted(part["dt_utc"].dt.normalize()), 0, len(n_idx) - 1)
            p3 = r3[pos]
            p7 = r7[pos]
            part["nrc_power_3d_frac"] = p3
            part["nrc_power_7d_frac"] = p7
            # Sum licensed MWth for nuclear plants in this complex
            member_ids = [int(x) for x in str(meta_r["member_plant_ids"]).split(";")]
            lic_mwth = sum(
                float(US_NUCLEAR_POND_PLANT_MAP[m]["licensed_mwth_total"])
                for m in member_ids
                if m in US_NUCLEAR_POND_PLANT_MAP
            )
            q_nuc_3d = lic_mwth * 0.67 * p3
            # Add any non-nuclear monthly reject heat if mixed plant (e.g. Turkey Point CCGT)
            part["q_reject_effective_mwth"] = np.where(
                np.isfinite(q_nuc_3d) & (lic_mwth > 0),
                q_nuc_3d,
                part["complex_q_reject_mwth"].fillna(0.0),
            )
        else:
            part["nrc_power_3d_frac"] = np.nan
            part["nrc_power_7d_frac"] = np.nan
            part["q_reject_effective_mwth"] = part["complex_q_reject_mwth"].fillna(0.0)

        # Effective surface heat flux [W/m^2]
        raw_flux = (part["q_reject_effective_mwth"].to_numpy(dtype=np.float32) * 1.0e6) / max(area_m2, 5.0e4)
        eff_flux = raw_flux * (1.0 - 0.65 * flush_f)
        part["pond_area_km2"] = area_m2 / 1.0e6
        part["pond_depth_m"] = depth_m
        part["is_once_through_pond"] = float(is_oc)
        part["has_helper_tower"] = float(has_ht)
        part["river_flush_fraction"] = flush_f
        part["total_complex_capacity_mw"] = tot_cap
        part["actual_heat_flux_w_m2"] = raw_flux
        part["effective_pond_flux_w_m2"] = eff_flux
        part["primary_fuel_group"] = str(meta_r["primary_fuel_group"])
        part["fleet_tier"] = str(meta_r["fleet_tier"])
        part["state"] = str(meta_r["state"])
        part["climate_region"] = str(meta_r["climate_region"])
        part["cooling_type_1"] = str(meta_r["cooling_type_1"])
        part["rep_plant_name"] = str(meta_r["rep_plant_name"])
        part["rep_plant_id_eia"] = int(meta_r["rep_plant_id_eia"])

        # Zero-ML First-Law Ryan-Harleman equilibrium water temperature
        t_fl, k_eff = solve_first_law_pond_equilibrium_general(
            t_air_c=part["AirTemp_72h_C"].to_numpy(dtype=np.float32),
            t_eq_base_c=part["T_eq_72h_C"].to_numpy(dtype=np.float32),
            k_s_base_w_m2_k=part["K_s_72h"].to_numpy(dtype=np.float32),
            wind_ms=part["Wind_24h_ms"].to_numpy(dtype=np.float32),
            q_reject_mwth=part["q_reject_effective_mwth"].to_numpy(dtype=np.float32),
            pond_area_m2=area_m2,
            is_once_through_pond=is_oc,
            mean_withdraw_gpm=mean_w,
            mean_discharge_gpm=mean_d,
            river_flush_fraction=flush_f,
            has_helper_tower=has_ht,
        )
        part["first_law_t_lake_c"] = t_fl
        part["first_law_k_s_eff_w_m2_k"] = k_eff
        matched_parts.append(part)

    matched_df = pd.concat(matched_parts, ignore_index=True)
    matched_path = curated_dir / "overpass_matched_dataset.csv"
    matched_df.to_csv(matched_path, index=False)

    # Update pond_complexes.csv with exact accepted scene counts
    sc_cnts = acc_df.groupby("pond_complex_id").agg(
        n_landsat_scenes=("item_id", "count"),
        landsat_first_year=("dt_utc", lambda s: int(s.dt.year.min())),
        landsat_last_year=("dt_utc", lambda s: int(s.dt.year.max())),
        landsat_mean_water_frac=("water_fraction", "mean"),
    ).reset_index()
    drop_sc = [c for c in sc_cnts.columns if c != "pond_complex_id" and c in cplx_df.columns]
    cplx_df = cplx_df.drop(columns=drop_sc).merge(sc_cnts, on="pond_complex_id", how="left")
    cplx_df["n_landsat_scenes"] = cplx_df["n_landsat_scenes"].fillna(0).astype(int)
    cplx_df.to_csv(curated_dir / "pond_complexes.csv", index=False)

    print(
        f"[Stage 4 Complete] Archived {len(acc_df)} accepted Landsat 8/9 scenes across "
        f"{acc_df['pond_complex_id'].nunique()} CONUS pond complexes!\n"
        f"  Scene catalog: {scene_cat_path}\n"
        f"  Overpass matched dataset: {matched_path} ({len(matched_df)} rows)"
    )
    return scene_cat_path, matched_path


# ==============================================================================
# STAGE 5: Complete FAIR Provenance Manifest, Checksums & Data Dictionary
# ==============================================================================
def write_provenance_and_dictionary(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
) -> Tuple[Path, Path, Path]:
    """
    Stage 5: Compute cryptographic SHA-256 manifests for all raw archived sources and
    curated study datasets, and generate `DATA_PROVENANCE.json`, `DATA_DICTIONARY.md`,
    and `README.md` under `curated_dir`.
    """
    now_utc = datetime.now(timezone.utc).isoformat()

    curated_files: List[Dict[str, object]] = []
    for p in sorted(curated_dir.glob("*.csv")):
        df_head = pd.read_csv(p, nrows=5)
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            n_rows = max(0, sum(1 for _ in fh) - 1)
        curated_files.append(
            {
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "row_count": n_rows,
                "columns": list(df_head.columns),
                "sha256": sha256_file(p),
            }
        )

    raw_inventory: Dict[str, object] = {}
    # Hash every raw PUDL, NRC, ERA5, and EPA CEMS file explicitly; summarize satellite patches per complex
    raw_explicit_dirs = ["pudl_v2026.11.0", "nrc_reactor_status", "era5_hourly"]
    if (raw_dir / "epacems_hourly").exists():
        raw_explicit_dirs.append("epacems_hourly")
    for sub_name in raw_explicit_dirs:
        sub_p = raw_dir / sub_name
        entries = []
        if sub_p.exists():
            for fp in sorted(sub_p.iterdir()):
                if fp.is_file():
                    entries.append(
                        {
                            "filename": fp.name,
                            "size_bytes": fp.stat().st_size,
                            "sha256": sha256_file(fp),
                        }
                    )
        raw_inventory[sub_name] = {
            "file_count": len(entries),
            "total_bytes": sum(e["size_bytes"] for e in entries),
            "files": entries,
        }

    # Discovery, Landsat, & ECOSTRESS patches: record counts, bytes, and aggregate SHA-256 of scene hashes
    patch_dirs = ["landsat_discovery", "landsat_scenes"]
    if (raw_dir / "ecostress_scenes").exists():
        patch_dirs.append("ecostress_scenes")
    for sub_name in patch_dirs:
        sub_p = raw_dir / sub_name
        all_files = sorted(
            fp for fp in sub_p.rglob("*") if fp.is_file() and not fp.name.endswith(".tmp")
        ) if sub_p.exists() else []
        total_b = sum(fp.stat().st_size for fp in all_files)
        # Deterministic tree hash across every archived patch
        tree_h = hashlib.sha256()
        for fp in all_files:
            rel = str(fp.relative_to(sub_p))
            tree_h.update(f"{rel}:{sha256_file(fp)}\n".encode("utf-8"))
        raw_inventory[sub_name] = {
            "file_count": len(all_files),
            "total_bytes": total_b,
            "tree_sha256": tree_h.hexdigest(),
        }

    cat_df = pd.read_csv(curated_dir / "plant_catalog.csv") if (curated_dir / "plant_catalog.csv").exists() else pd.DataFrame()
    cplx_df = pd.read_csv(curated_dir / "pond_complexes.csv") if (curated_dir / "pond_complexes.csv").exists() else pd.DataFrame()
    sc_df = pd.read_csv(curated_dir / "landsat_scene_catalog.csv") if (curated_dir / "landsat_scene_catalog.csv").exists() else pd.DataFrame()
    eco_sc_df = pd.read_csv(curated_dir / "ecostress_scene_catalog.csv") if (curated_dir / "ecostress_scene_catalog.csv").exists() else pd.DataFrame()
    cems_cov_df = pd.read_csv(curated_dir / "cems_complex_coverage.csv") if (curated_dir / "cems_complex_coverage.csv").exists() else pd.DataFrame()
    cems_ov_df = pd.read_csv(curated_dir / "cems_overpass_hourly_features.csv") if (curated_dir / "cems_overpass_hourly_features.csv").exists() else pd.DataFrame()

    primary_sources: List[Dict[str, object]] = [
        {
            "id": "eia860_eia923_pudl",
            "name": "U.S. EIA Form 860 & Form 923 via Catalyst Cooperative PUDL Archive",
            "version": "v2026.11.0",
            "base_url": PUDL_BASE_URL,
            "tables": list(PUDL_EIA_TABLES),
            "license": "CC-BY-4.0 (PUDL) / U.S. Public Domain (EIA)",
        },
        {
            "id": "nrc_reactor_status",
            "name": "U.S. Nuclear Regulatory Commission Daily Power Reactor Status Reports",
            "years": list(range(2018, 2026)),
            "url_template": NRC_STATUS_URL_TMPL,
            "license": "U.S. Public Domain (NRC)",
        },
        {
            "id": "landsat_c2_l2_mpc",
            "name": "USGS/NASA Landsat 8 & 9 Collection 2 Level-2 Surface Temperature & Optical Bands",
            "stac_api": "https://planetarycomputer.microsoft.com/api/stac/v1",
            "collection": "landsat-c2-l2",
            "platforms": ["landsat-8", "landsat-9"],
            "assets": ["lwir11", "qa_pixel", "green", "swir16"],
            "calibration": "Single-scaled Collection 2 ST_B10 DN * 0.00341802 + 149.0 - 273.15 (rescale=False)",
            "qa_rules": "QA_PIXEL Bits 0-5 excluded; water = QA Bit 7 OR MNDWI > 0.05; clear_frac >= 0.70; water_frac >= 0.03; T_water in [-5, 65] degC",
            "projection": "Auto-selected WGS84 UTM zone EPSG per complex; 64x64 patches at complex-adaptive dx_m in {30,45,60,90,120,150,180} m",
            "sampling": "Stratified across (year, quarter) buckets (2018-2025), cloud_cover < 20%, lowest cloud first",
        },
        {
            "id": "open_meteo_era5",
            "name": "ECMWF ERA5 Reanalysis Hourly Meteorology via Open-Meteo Historical Archive API",
            "api_url": OPEN_METEO_ARCHIVE_URL,
            "variables": list(HOURLY_VARS),
            "derived_physics": ["WetBulb_C (Stull 2011)", "K_s_W_m2_K & T_eq_C (Edinger/Brady 1968-69)"],
            "license": "CC-BY-4.0 / Copernicus C3S ERA5",
        },
    ]
    if len(eco_sc_df) > 0:
        primary_sources.append(
            {
                "id": "ecostress_c2_l2t_lpdaac",
                "name": "NASA/JPL ECOSTRESS Collection 2 Level-2 Tiled Land Surface Temperature & Emissivity (ECO_L2T_LSTE v002)",
                "cmr_api": "https://cmr.earthdata.nasa.gov/search/granules.umm_json",
                "short_name": "ECO_L2T_LSTE",
                "version": "002",
                "doi": "10.5067/ECOSTRESS/ECO_L2T_LSTE.002",
                "assets": ["LST", "cloud", "QC", "LST_err"],
                "calibration": "Collection 2 TES LST float32 Kelvin - 273.15 (native 70 m UTM COG)",
                "qa_rules": "cloud == 0; mandatory QC bits 0-1 <= 1; LST_err <= 4.0 K; consensus Landsat water coverage >= 0.70; T_water in [-5, 65] degC; T_med >= 0.5 C; std <= 12 C; cirrus cold floor T_med >= T_eq_72h - 4.0 C",
                "projection": "Reprojected onto exact per-complex Landsat 64x64 UTM grid (same EPSG, dx_m, and pixel origin)",
                "sampling": "Diurnal-stratified across 4 local-solar-time bins (00-06, 06-12, 12-18, 18-24h), 4 quarters, and 2018-2023 train / 2024-2025 holdout splits",
                "license": "NASA Open Data / Earthdata Login",
            }
        )
    if len(cems_cov_df) > 0:
        primary_sources.append(
            {
                "id": "epacamd_cems_hourly_pudl",
                "name": "U.S. EPA Clean Air Markets Division (CAMD) Hourly Continuous Emissions Monitoring System (CEMS) via Catalyst Cooperative PUDL",
                "version": "v2026.11.0",
                "base_url": PUDL_BASE_URL,
                "tables": [
                    "core_epacems__hourly_emissions.parquet",
                    "core_epa__assn_eia_epacamd.parquet",
                ],
                "variables": [
                    "operating_datetime_utc",
                    "operating_time_hours",
                    "gross_load_mw",
                    "heat_content_mmbtu",
                    "steam_load_lbs",
                ],
                "qa_rules": "Crosswalked via core_epa__assn_eia_epacamd + EIA-860 boiler-cooling linkage; simple-cycle GT peakers and tower-only units on mixed pond+tower plants excluded from pond heat load; strictly causal rolling windows (1h, 24h, 72h, 168h, pond-specific tau)",
                "license": "CC-BY-4.0 (PUDL) / U.S. Public Domain (EPA CAMD)",
            }
        )

    fleet_summary: Dict[str, object] = {
        "total_plants": int(len(cat_df)),
        "tier1_primary_active": int((cat_df["fleet_tier"] == "tier1_primary_active").sum()) if len(cat_df) else 0,
        "tier2_extended_active": int((cat_df["fleet_tier"] == "tier2_extended_active").sum()) if len(cat_df) else 0,
        "tier3_retired_2018_2025": int((cat_df["fleet_tier"] == "tier3_retired_2018_2025").sum()) if len(cat_df) else 0,
        "unique_pond_complexes": int(len(cplx_df)),
        "states_covered": sorted(cat_df["state"].dropna().unique().tolist()) if len(cat_df) else [],
        "accepted_landsat_scenes": int(sc_df["accepted"].sum()) if len(sc_df) else 0,
        "queried_landsat_scenes": int(len(sc_df)),
    }
    if len(eco_sc_df) > 0:
        fleet_summary["accepted_ecostress_scenes"] = int(eco_sc_df["accepted"].sum())
        fleet_summary["queried_ecostress_scenes"] = int(len(eco_sc_df))
    if len(cems_cov_df) > 0:
        fleet_summary["cems_archived_complexes"] = int(cems_cov_df["has_cems_archive"].sum())
        fleet_summary["cems_pond_linked_complexes"] = int((cems_cov_df["n_cems_units_pond_linked"] > 0).sum())
        fleet_summary["cems_total_unit_hours"] = int(cems_cov_df["n_unit_hours"].sum())
    if len(cems_ov_df) > 0:
        fleet_summary["cems_matched_overpass_scenes"] = int(cems_ov_df["cems_matched"].sum())
        fleet_summary["cems_submonthly_outage_scenes"] = int(cems_ov_df["cems_is_submonthly_outage_72h"].sum())

    schema_ver = "1.2.0" if len(cems_cov_df) > 0 else ("1.1.0" if len(eco_sc_df) > 0 else "1.0.0")
    provenance = {
        "schema_version": schema_ver,
        "created_utc": now_utc,
        "study_title": "CONUS Thermoelectric Power Plant Cooling-Pond Thermal Dynamics & Condenser Efficiency Archive",
        "spatial_coverage": "Contiguous United States (CONUS)",
        "temporal_coverage": {"start_date": "2018-01-01", "end_date": "2025-12-31"},
        "fleet_summary": fleet_summary,
        "primary_data_sources": primary_sources,
        "curated_datasets": curated_files,
        "raw_archive_inventory": raw_inventory,
    }

    prov_path = curated_dir / "DATA_PROVENANCE.json"
    prov_path.write_text(json.dumps(provenance, indent=2))

    # Data Dictionary
    dict_md = """# Data Dictionary — CONUS Power Plant Cooling-Pond Archive

All curated CSV datasets live in `data/conus_cooling_ponds/` (git-tracked) and are paired with verbatim raw data files archived in `data/archive/raw/` (cryptographically checksummed in [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json)).

## 1. `plant_catalog.csv`
Complete EIA-860/923 + Landsat-verified catalog of CONUS thermoelectric power plants operating cooling ponds (`2018–2025`).

| Column | Units / Format | Description |
|---|---|---|
| `plant_id_eia` | integer | Official EIA ORISPL plant identifier |
| `pond_complex_id` | string | Spatial cluster ID (`<= 5 km` Haversine) grouping co-located plants sharing one physical cooling lake |
| `fleet_tier` | enum | `tier1_primary_active` (`OP` `RC`/`OC`/`HRC`), `tier2_extended_active` (secondary pond or reported pond area), `tier3_retired_2018_2025` (operated `RC`/`OC` during 2018–2024 before retiring/converting) |
| `cooling_type_1`, `cooling_type_2` | EIA code | `RC` recirculating pond, `OC` once-through w/ pond, `HT` helper tower, `ON`/`RI`/`RN` other |
| `is_once_through_pond`, `has_helper_tower` | boolean | Derived cooling technology flags |
| `primary_fuel_group` | enum | `NUC`, `COAL`, `NGCC`, `NG_STEAM`, `OIL_OTHER`, `SOLAR_CSP` |
| `summer_capacity_mw` | MWe | Verified plant summer generating capacity from EIA-860 `scd_generators` |
| `licensed_mwth_total` | MWth | Official NRC licensed core thermal power (all 10 U.S. nuclear cooling-pond stations) |
| `eia_pond_area_single_acres`, `eia_pond_area_sum_acres` | acres | Single cooling-ID max vs. summed EIA-860 pond surface area (separates duplicated vs. split multi-unit reporting) |
| `eia_pond_depth_m` | m | Mean depth derived from EIA-860 pond volume / surface area (clamped `[1.5, 18.0]`) |
| `river_flush_fraction` | fraction `[0,1]` | EIA-923 mean `discharge_gpm / withdraw_gpm` (high for `OC` river-flushed ponds, low for `RC` closed ponds) |
| `pond_center_lat`, `pond_center_lon` | WGS84 deg | Automated Landsat 8/9 verified cooling-pond water centroid |
| `sat_water_area_km2`, `sat_water_area_acres` | km², acres | Satellite-measured open-water area of the connected cooling-pond component in local UTM |
| `eia_area_audit_status` | enum | Automated cross-check of EIA-860 vs. satellite area (`multi_unit_duplicated_in_eia860`, `multi_unit_split_in_eia860`, `consistent_with_eia860`, `open_reservoir_or_bay`, etc.) |
| `reconciled_pond_area_acres` | acres | Audit-reconciled physical cooling-pond area used in First-Law heat balances |
| `recommended_dx_m` | m | Adaptive UTM pixel spacing (`30–180 m`) framing the cooling pond cleanly in a `64×64` tensor |

## 2. `pond_complexes.csv`
Physical-water-body-level aggregation (1 row per unique cooling pond/lake, summing capacities and flows of co-located power plants). Used as the **strict group key** for zero-leakage cross-plant validation splits.

## 3. `eia923_monthly_operations.csv`
Monthly (`2018-01` to `2025-12`) plant operational panel combining EIA-923 Generation & Fuel (`ST`, `CA`, `CT`, `CS`, nuclear), Schedule 8D intake/discharge temperatures (°C) & flows (GPM), and monthly NRC `%` reactor power.
- `observed_fossil_st_eff`: Directly measured fossil steam thermal efficiency `MWh_ST / (MMBtu_ST * 0.29307107)`.
- `mw_nuclear_norm_100pct`: Nuclear average electrical output normalized by NRC reactor thermal power fraction.
- `q_reject_condenser_mwth`: Prime-mover-exact condenser heat rejected to cooling water (`Q_core - P_nuc` for nuclear, `0.88*Q_fuel - P_st` for fossil steam, `1.85*P_ca` for CCGT steam bottoming cycle).

## 4. `nrc_daily_reactor_power.csv`
Daily U.S. NRC `%` licensed core thermal power (`2018–2025`) for all 10 U.S. commercial nuclear stations operating cooling ponds (16 reactor units).

## 5. `era5_monthly_climatology.csv`
Monthly (`2018–2025`) ERA5 reanalysis meteorology (`AirTemp_C`, `RH_pct`, `Shortwave_Wm2`, `Wind_ms`, `DewPoint_C`) and Edinger surface heat exchange (`WetBulb_C`, `K_s_W_m2_K`, `T_eq_C`) per cooling-pond complex.

## 6. `landsat_scene_catalog.csv`
Complete STAC manifest of every queried Landsat 8/9 Collection 2 L2 scene (`item_id`, `datetime_utc`, `platform`, `cloud_cover`, `utm_epsg`, `dx_m`, `accepted`, `reason`, `water_fraction`, `water_p15_c`, `water_median_c`, `water_mean_c`, `water_p95_c`, `water_std_c`, `npz_relpath`, `stac_self_href`).

## 7. `overpass_matched_dataset.csv`
Analysis-ready scene-level table pairing every accepted Landsat 8/9 thermal scene with:
- Instantaneous, 24h, 72h, and 168h rolling ERA5 & Edinger forcing (`T_eq`, `K_s`, `AirTemp`, `WetBulb`, `Shortwave`, `Wind`, `doy_sin/cos`)
- Complex-aggregated operational heat rejection (`q_reject_effective_mwth`, using NRC 3-day daily power for nuclear complexes and EIA-923 prime-mover heat balance for fossil/CCGT complexes)
- Zero-ML First-Law Ryan–Harleman equilibrium water temperature (`first_law_t_lake_c`)
- Monthly EIA-923 Schedule 8D in-situ intake & discharge temperatures (`eia_intake_avg_c`, `eia_disch_avg_c`) strictly for cross-sensor validation.

## 8. `ecostress_scene_catalog.csv` & `ecostress_overpass_matched.csv`
Diurnal 70 m NASA/JPL ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002) archive co-registered pixel-for-pixel onto each complex's exact Landsat `64×64` UTM grid (`2018–2025`):
- `local_solar_hour` (`[0, 24)`) and `diurnal_bin` (`night_00_06`, `morning_06_12`, `afternoon_12_18`, `evening_18_24`)
- `qa_water_coverage` (fraction of Landsat consensus lake pixels passing ECOSTRESS clear-sky `cloud == 0`, mandatory `QC` bits `0–1 <= 1`, and `LST_err <= 4.0 K`) and `lst_err_med_k`
- Identical ERA5, EIA-860/923, NRC, and First-Law Ryan–Harleman columns as `overpass_matched_dataset.csv` for seamless multi-sensor diurnal fusion in `ThermalPondOperator`.

## 9. `cems_unit_pond_mapping.csv`, `cems_complex_coverage.csv` & `cems_overpass_hourly_features.csv`
Hourly U.S. EPA CAMD CEMS fossil unit heat input & gross load archive (`2018–2025`, Catalyst Cooperative PUDL `v2026.11.0/core_epacems__hourly_emissions.parquet` + `core_epa__assn_eia_epacamd.parquet`), linked through EIA-860 boiler-to-cooling associations:
- `cems_unit_pond_mapping.csv`: Audited mapping of every EPA CAMD emissions unit (`ST`, `NGCC`, `GT_SIMPLE`) to its EIA plant, cooling-pond complex, and cooling system (`is_pond_linked` excludes simple-cycle `GT` peakers and tower-only units on mixed pond+tower stations).
- `cems_complex_coverage.csv`: Per-complex CEMS unit counts, archived unit-hours, and monthly CEMS-vs-EIA-923 fuel & condenser heat reconciliation correlation.
- `cems_overpass_hourly_features.csv`: Strictly causal (`t <= t_overpass`) CEMS heat input (`MWth`), gross load (`MWe`), operating fraction, condenser heat rejection across `1h / 24h / 72h / 168h` and pond-specific thermal-inertia `tau` windows, sub-monthly outage/curtailment/surge indicators, and updated Zero-ML First-Law Ryan–Harleman equilibrium temperatures for all Landsat + ECOSTRESS scenes.
"""
    dict_path = curated_dir / "DATA_DICTIONARY.md"
    dict_path.write_text(dict_md)

    # Archive README
    fs = provenance["fleet_summary"]
    total_raw_mb = sum(
        v.get("total_bytes", 0) for v in raw_inventory.values() if isinstance(v, dict)
    ) / 1.0e6
    eco_line = ""
    if fs.get("accepted_ecostress_scenes", 0):
        eco_line = (
            f"\n- **ECOSTRESS Diurnal Thermal Imagery:** **{fs['accepted_ecostress_scenes']} calibrated 70 m UTM diurnal scenes** "
            f"accepted (from {fs['queried_ecostress_scenes']} diurnal-stratified `ECO_L2T_LSTE` v002 candidates across all 4 local-solar-time windows)."
        )
    cems_line = ""
    if fs.get("cems_archived_complexes", 0):
        cems_line = (
            f"\n- **EPA CAMD Hourly CEMS Fossil Operations:** **{fs['cems_total_unit_hours']:,} hourly unit records** "
            f"across **{fs['cems_archived_complexes']} cooling-pond complexes** (`{fs.get('cems_matched_overpass_scenes', 0)}` fossil satellite overpasses matched, "
            f"`{fs.get('cems_submonthly_outage_scenes', 0)}` sub-monthly outage scenes identified)."
        )
    readme_md = f"""# CONUS Power Plant Cooling-Pond Thermal Archive

- **Created (UTC):** `{now_utc}`
- **Coverage:** {fs['total_plants']} CONUS thermoelectric plants ({fs['tier1_primary_active']} Tier 1 primary active, {fs['tier2_extended_active']} Tier 2 extended active, {fs['tier3_retired_2018_2025']} Tier 3 retired during 2018–2025) across **{fs['unique_pond_complexes']} physical cooling-pond complexes** in **{len(fs['states_covered'])} U.S. states** (`2018–2025`).
- **Landsat 8/9 Thermal Imagery:** **{fs['accepted_landsat_scenes']} calibrated UTM thermal scenes** accepted (from {fs['queried_landsat_scenes']} stratified low-cloud queries).{eco_line}{cems_line}
- **Local Raw Source Archive:** `data/archive/raw/` ({total_raw_mb:.1f} MB verbatim PUDL Parquet, NRC daily status files, hourly ERA5 & EPA CAMD CEMS Parquet, and calibrated 64×64 Landsat/ECOSTRESS `.npz` patches — git-ignored, cryptographically verified via SHA-256 in [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json)).

## Reproducing or Re-Hydrating the Full Archive

```bash
python -m thermal.conus_fleet --stage all
```

Individual stages (`eia`, `discover`, `era5`, `landsat`, `ecostress`, `cems`, `manifest`) are crash-safe and resumable.
See [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) for schema details and [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json) for full source URLs, versions, QA thresholds, and SHA-256 checksums.
"""
    readme_path = curated_dir / "README.md"
    readme_path.write_text(readme_md)

    print(
        f"[Stage 5 Complete] Wrote FAIR provenance manifest ({prov_path}), "
        f"data dictionary ({dict_path}), and README ({readme_path}). Raw archive = {total_raw_mb:.1f} MB."
    )
    return prov_path, dict_path, readme_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build & archive the full CONUS cooling-pond dataset.")
    parser.add_argument(
        "--stage",
        choices=["eia", "discover", "era5", "landsat_extract", "landsat", "ecostress", "cems", "manifest", "all"],
        default="all",
    )
    parser.add_argument("--max-scenes", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    if args.stage in ("eia", "all"):
        archive_eia_and_nrc()
    if args.stage in ("discover", "all"):
        discover_conus_pond_geometries(max_workers=args.workers)
    if args.stage in ("era5", "all"):
        archive_conus_era5()
    if args.stage == "landsat_extract":
        archive_conus_landsat_and_match(
            max_scenes_per_complex=args.max_scenes, max_workers=args.workers, extract_only=True
        )
    if args.stage in ("landsat", "all"):
        archive_conus_landsat_and_match(max_scenes_per_complex=args.max_scenes, max_workers=args.workers)
    if args.stage == "ecostress":
        from thermal.ecostress import archive_conus_ecostress_and_match

        archive_conus_ecostress_and_match(max_workers=max(args.workers, 8))
    if args.stage == "cems":
        from thermal.cems import archive_conus_epacems_hourly, match_cems_to_conus_overpasses

        archive_conus_epacems_hourly(max_workers=max(args.workers, 8))
        match_cems_to_conus_overpasses()
    if args.stage in ("manifest", "all"):
        write_provenance_and_dictionary()


if __name__ == "__main__":
    main()
