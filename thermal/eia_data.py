from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

PUDL_BASE_URL = "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/v2026.11.0"
NRC_STATUS_URL_TMPL = (
    "https://www.nrc.gov/reading-rm/doc-collections/event-status/reactor-status/{year}/{year}PowerStatus.txt"
)

PUDL_EIA_TABLES: Tuple[str, ...] = (
    "_core_eia860__cooling_equipment.parquet",
    "_core_eia923__monthly_cooling_system_information.parquet",
    "core_eia923__monthly_generation_fuel_nuclear.parquet",
    "core_eia923__monthly_generation_fuel.parquet",
    "core_eia860__scd_plants.parquet",
    "core_eia__entity_plants.parquet",
    "core_eia860__scd_generators.parquet",
    "core_eia__codes_cooling_system_types.parquet",
    "core_eia860__assn_boiler_cooling.parquet",
    "core_eia860__assn_boiler_generator.parquet",
)

# Canonical EIA ORISPL plant IDs and NRC unit prefixes for the Illinois nuclear cooling lakes
ILLINOIS_PLANT_EIA_MAP: Dict[str, Dict[str, object]] = {
    "Braidwood": {"plant_id_eia": 6022, "nrc_prefix": "Braidwood", "licensed_mwth_total": 7290.0},
    "LaSalle": {"plant_id_eia": 6026, "nrc_prefix": "LaSalle", "licensed_mwth_total": 7092.0},
    "Dresden": {"plant_id_eia": 869, "nrc_prefix": "Dresden", "licensed_mwth_total": 5914.0},
    "Clinton": {"plant_id_eia": 204, "nrc_prefix": "Clinton", "licensed_mwth_total": 3473.0},
}

# Complete U.S. nuclear cooling-pond fleet (all 10 active CONUS nuclear cooling-pond stations)
US_NUCLEAR_POND_PLANT_MAP: Dict[int, Dict[str, object]] = {
    6022: {"short_name": "Braidwood", "nrc_prefix": "Braidwood", "licensed_mwth_total": 7290.0, "n_units": 2},
    6026: {"short_name": "LaSalle", "nrc_prefix": "LaSalle", "licensed_mwth_total": 7092.0, "n_units": 2},
    869: {"short_name": "Dresden", "nrc_prefix": "Dresden", "licensed_mwth_total": 5914.0, "n_units": 2},
    204: {"short_name": "Clinton", "nrc_prefix": "Clinton", "licensed_mwth_total": 3473.0, "n_units": 1},
    6251: {"short_name": "South Texas Project", "nrc_prefix": "South Texas", "licensed_mwth_total": 7706.0, "n_units": 2},
    6145: {"short_name": "Comanche Peak", "nrc_prefix": "Comanche Peak", "licensed_mwth_total": 7224.0, "n_units": 2},
    210: {"short_name": "Wolf Creek", "nrc_prefix": "Wolf Creek", "licensed_mwth_total": 3565.0, "n_units": 1},
    6127: {"short_name": "V C Summer", "nrc_prefix": "Summer", "licensed_mwth_total": 2900.0, "n_units": 1},
    3251: {"short_name": "H B Robinson", "nrc_prefix": "Robinson", "licensed_mwth_total": 2339.0, "n_units": 1},
    621: {"short_name": "Turkey Point", "nrc_prefix": "Turkey Point", "licensed_mwth_total": 5288.0, "n_units": 2},
}

ACRES_TO_M2: float = 4046.8564224
ACRE_FEET_TO_M3: float = 1233.4818375475
GPM_TO_M3_S: float = 6.30901964e-5


@dataclass(frozen=True)
class PlantCoolingMetadata:
    plant_id_eia: int
    plant_name: str
    state: str
    cooling_type_1: str
    cooling_type_2: str
    is_once_through_pond: bool
    summer_capacity_mw: float
    pond_area_m2: float
    pond_volume_m3: float
    pond_mean_depth_m: float
    design_intake_gpm: float
    mean_withdraw_gpm: float
    mean_discharge_gpm: float
    mean_consume_gpm: float
    river_flush_fraction: float  # discharge_gpm / withdraw_gpm (high for OC helper, low for RC closed pond)
    rated_heat_flux_w_m2: float  # estimated full-load waste heat flux over pond surface


def f_to_c(temp_f: pd.Series | np.ndarray | float):
    return (temp_f - 32.0) * (5.0 / 9.0)


def fetch_pudl_eia_tables(
    cache_dir: str = "artifacts/eia_cache",
    tables: Sequence[str] = PUDL_EIA_TABLES,
    timeout: int = 90,
) -> Dict[str, Path]:
    """
    Download and locally cache cleaned U.S. EIA-860 & EIA-923 Parquet tables
    from Catalyst Cooperative's official PUDL AWS Open Data archive.
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for tbl in tables:
        dst = cache_root / tbl
        if not dst.exists():
            resp = requests.get(f"{PUDL_BASE_URL}/{tbl}", timeout=timeout)
            resp.raise_for_status()
            dst.write_bytes(resp.content)
        paths[tbl] = dst
    return paths


def fetch_nrc_daily_reactor_status(
    years: Sequence[int] = range(2018, 2026),
    cache_dir: str = "artifacts/eia_cache/nrc",
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Download and cache U.S. NRC daily nuclear reactor power status (`0-100%`
    licensed core thermal power) for all U.S. commercial nuclear units.
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []
    for yr in years:
        p = cache_root / f"{yr}PowerStatus.txt"
        if not p.exists():
            resp = requests.get(NRC_STATUS_URL_TMPL.format(year=yr), timeout=timeout)
            if resp.ok and len(resp.content) > 100:
                p.write_bytes(resp.content)
        if p.exists():
            df = pd.read_csv(p, sep="|")
            frames.append(df)

    if not frames:
        raise RuntimeError("No NRC daily reactor power status files could be loaded.")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["ReportDt"], format="mixed")
    out["power_pct"] = pd.to_numeric(out["Power"], errors="coerce").clip(0.0, 105.0)
    out = out.dropna(subset=["date", "Unit", "power_pct"]).sort_values(["Unit", "date"])
    return out[["date", "Unit", "power_pct"]].reset_index(drop=True)


def load_conus_cooling_pond_catalog(
    cache_dir: str = "artifacts/eia_cache",
) -> pd.DataFrame:
    """
    Return the full catalog of active CONUS thermoelectric plants operating
    recirculating (`RC`) or once-through (`OC`) cooling ponds from EIA-860.
    """
    paths = fetch_pudl_eia_tables(
        cache_dir=cache_dir,
        tables=("_core_eia860__cooling_equipment.parquet", "core_eia__entity_plants.parquet"),
    )
    ce = pd.read_parquet(paths["_core_eia860__cooling_equipment.parquet"])
    ce["report_date"] = pd.to_datetime(ce["report_date"])
    lat = ce.sort_values("report_date").groupby(["plant_id_eia", "cooling_id_eia"]).last().reset_index()
    active_ponds = lat[
        lat["cooling_type_1"].isin(["RC", "OC", "HRC"]) & (lat["cooling_status_code"] == "OP")
    ].copy()

    # Aggregate multi-unit cooling systems per plant
    agg = (
        active_ponds.groupby("plant_id_eia")
        .agg(
            plant_name_eia=("plant_name_eia", "first"),
            state=("state", "first"),
            county=("county", "first"),
            cooling_type_1=("cooling_type_1", "first"),
            cooling_type_2=("cooling_type_2", "first"),
            n_cooling_systems=("cooling_id_eia", "nunique"),
            plant_summer_capacity_mw=("plant_summer_capacity_mw", "max"),
            pond_surface_area_acres=("pond_surface_area_acres", "sum"),
            pond_volume_acre_feet=("pond_volume_acre_feet", "sum"),
            intake_rate_100pct_gpm=("intake_rate_100pct_gallons_per_minute", "sum"),
            cooling_water_source=("cooling_water_source", "first"),
        )
        .reset_index()
    )

    # Attach plant coordinates from core_eia__entity_plants
    ep = pd.read_parquet(paths["core_eia__entity_plants.parquet"])
    coord_cols = [c for c in ("plant_id_eia", "latitude", "longitude") if c in ep.columns]
    if len(coord_cols) > 1:
        agg = agg.merge(ep[coord_cols].drop_duplicates("plant_id_eia"), on="plant_id_eia", how="left")
    return agg.sort_values("plant_summer_capacity_mw", ascending=False).reset_index(drop=True)


def get_plant_cooling_metadata(
    plant_id_eia: int,
    cache_dir: str = "artifacts/eia_cache",
    start_year: int = 2018,
) -> PlantCoolingMetadata:
    """
    Extract verified EIA-860 static equipment parameters + EIA-923 historical
    mean withdrawal/discharge/consumption rates for a given plant_id_eia.
    """
    paths = fetch_pudl_eia_tables(
        cache_dir=cache_dir,
        tables=(
            "_core_eia860__cooling_equipment.parquet",
            "_core_eia923__monthly_cooling_system_information.parquet",
        ),
    )
    ce = pd.read_parquet(paths["_core_eia860__cooling_equipment.parquet"])
    ce["report_date"] = pd.to_datetime(ce["report_date"])
    sub_ce = ce[ce["plant_id_eia"] == plant_id_eia].sort_values("report_date")
    if sub_ce.empty:
        raise ValueError(f"plant_id_eia={plant_id_eia} not found in EIA-860 cooling equipment.")
    lat = sub_ce.groupby("cooling_id_eia").last().reset_index()

    ct1 = str(lat["cooling_type_1"].iloc[0] or "RC")
    ct2 = str(lat["cooling_type_2"].iloc[0]) if pd.notna(lat["cooling_type_2"].iloc[0]) else ""
    summer_mw = float(lat["plant_summer_capacity_mw"].max())
    # Sum pond area & volume across unit records (EIA-860 splits shared ponds per cooling ID)
    area_acres = float(lat["pond_surface_area_acres"].fillna(0.0).sum())
    vol_acft = float(lat["pond_volume_acre_feet"].fillna(0.0).sum())
    area_m2 = max(area_acres * ACRES_TO_M2, 1.0e5)
    vol_m3 = max(vol_acft * ACRE_FEET_TO_M3, area_m2 * 2.5)
    depth_m = float(np.clip(vol_m3 / area_m2, 1.5, 15.0))
    design_gpm = float(lat["intake_rate_100pct_gallons_per_minute"].fillna(0.0).sum())

    # EIA-923 Schedule 8D historical cooling water rates
    cs = pd.read_parquet(paths["_core_eia923__monthly_cooling_system_information.parquet"])
    cs["report_date"] = pd.to_datetime(cs["report_date"])
    sub_cs = cs[(cs["plant_id_eia"] == plant_id_eia) & (cs["report_date"] >= f"{start_year}-01-01")]
    mean_w = float(sub_cs["monthly_average_withdrawal_rate_gallons_per_minute"].mean()) if len(sub_cs) else design_gpm
    mean_d = float(sub_cs["monthly_average_discharge_rate_gallons_per_minute"].mean()) if len(sub_cs) else 0.0
    mean_c = float(sub_cs["monthly_average_consumption_rate_gallons_per_minute"].mean()) if len(sub_cs) else 0.0
    if not np.isfinite(mean_w) or mean_w <= 0:
        mean_w = max(design_gpm, 1.0)
    mean_d = 0.0 if not np.isfinite(mean_d) else mean_d
    mean_c = 0.0 if not np.isfinite(mean_c) else mean_c

    flush_frac = float(np.clip(mean_d / max(mean_w, 1.0), 0.0, 1.0))
    # Approximate full-load waste heat rejection (~2.0 * electrical MW for ~33% efficiency nuclear plant)
    q_reject_w = summer_mw * 2.0e6
    heat_flux_w_m2 = float(q_reject_w / area_m2)

    return PlantCoolingMetadata(
        plant_id_eia=int(plant_id_eia),
        plant_name=str(lat["plant_name_eia"].iloc[0]),
        state=str(lat["state"].iloc[0]),
        cooling_type_1=ct1,
        cooling_type_2=ct2,
        is_once_through_pond=(ct1 == "OC"),
        summer_capacity_mw=summer_mw,
        pond_area_m2=area_m2,
        pond_volume_m3=vol_m3,
        pond_mean_depth_m=depth_m,
        design_intake_gpm=design_gpm,
        mean_withdraw_gpm=mean_w,
        mean_discharge_gpm=mean_d,
        mean_consume_gpm=mean_c,
        river_flush_fraction=flush_frac,
        rated_heat_flux_w_m2=heat_flux_w_m2,
    )


def load_illinois_nuclear_operational_monthly(
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    cache_dir: str = "artifacts/eia_cache",
) -> pd.DataFrame:
    """
    Build the integrated monthly operational dataset (2018-2025) for all 4 Illinois
    nuclear cooling-lake stations (Braidwood, LaSalle, Dresden, Clinton) combining:
      - EIA-923 monthly net electrical generation (MWh -> avg MWe)
      - EIA-923 Schedule 8D measured intake/discharge water temps (degC) & flow rates (GPM)
      - U.S. NRC daily reactor thermal power aggregated monthly (%)
      - EIA-860 static cooling system metadata (OC vs RC, pond area, depth, flush fraction)
    """
    paths = fetch_pudl_eia_tables(cache_dir=cache_dir)
    nrc = fetch_nrc_daily_reactor_status(cache_dir=str(Path(cache_dir) / "nrc"))

    pids = [int(v["plant_id_eia"]) for v in ILLINOIS_PLANT_EIA_MAP.values()]
    pid_to_name = {int(v["plant_id_eia"]): k for k, v in ILLINOIS_PLANT_EIA_MAP.items()}
    pid_to_mwth = {int(v["plant_id_eia"]): float(v["licensed_mwth_total"]) for v in ILLINOIS_PLANT_EIA_MAP.values()}

    # NRC daily -> monthly mean thermal power fraction
    def _match_pid(unit_name: str) -> Optional[int]:
        for name, spec in ILLINOIS_PLANT_EIA_MAP.items():
            if str(spec["nrc_prefix"]).lower() in str(unit_name).lower():
                return int(spec["plant_id_eia"])
        return None

    nrc_il = nrc.copy()
    nrc_il["plant_id_eia"] = nrc_il["Unit"].map(_match_pid)
    nrc_il = nrc_il.dropna(subset=["plant_id_eia"])
    nrc_il["plant_id_eia"] = nrc_il["plant_id_eia"].astype(int)
    nrc_il["report_date"] = nrc_il["date"].dt.to_period("M").dt.to_timestamp()
    nrc_m = (
        nrc_il.groupby(["plant_id_eia", "report_date"])["power_pct"]
        .mean()
        .reset_index(name="nrc_power_pct")
    )

    # EIA-923 monthly nuclear net generation
    nuc = pd.read_parquet(paths["core_eia923__monthly_generation_fuel_nuclear.parquet"])
    nuc["report_date"] = pd.to_datetime(nuc["report_date"])
    nuc_m = (
        nuc[(nuc["plant_id_eia"].isin(pids)) & (nuc["report_date"] >= start_date) & (nuc["report_date"] <= end_date)]
        .groupby(["plant_id_eia", "report_date"])
        .agg(
            net_generation_mwh=("net_generation_mwh", "sum"),
            fuel_consumed_mmbtu=("fuel_consumed_for_electricity_mmbtu", "sum"),
        )
        .reset_index()
    )

    # EIA-923 Schedule 8D monthly cooling system operations
    cs = pd.read_parquet(paths["_core_eia923__monthly_cooling_system_information.parquet"])
    cs["report_date"] = pd.to_datetime(cs["report_date"])
    cs_sub = cs[
        (cs["plant_id_eia"].isin(pids)) & (cs["report_date"] >= start_date) & (cs["report_date"] <= end_date)
    ].copy()
    cs_m = (
        cs_sub.groupby(["plant_id_eia", "report_date"])
        .agg(
            eia_intake_avg_c=("monthly_average_intake_temperature_fahrenheit", lambda s: float(f_to_c(s.mean()))),
            eia_intake_max_c=("monthly_maximum_intake_temperature_fahrenheit", lambda s: float(f_to_c(s.max()))),
            eia_disch_avg_c=("monthly_average_discharge_temperature_fahrenheit", lambda s: float(f_to_c(s.mean()))),
            eia_disch_max_c=("monthly_maximum_discharge_temperature_fahrenheit", lambda s: float(f_to_c(s.max()))),
            eia_withdraw_gpm=("monthly_average_withdrawal_rate_gallons_per_minute", "mean"),
            eia_discharge_gpm=("monthly_average_discharge_rate_gallons_per_minute", "mean"),
            eia_consume_gpm=("monthly_average_consumption_rate_gallons_per_minute", "mean"),
        )
        .reset_index()
    )

    merged = nuc_m.merge(nrc_m, on=["plant_id_eia", "report_date"], how="inner").merge(
        cs_m, on=["plant_id_eia", "report_date"], how="inner"
    )
    merged["lake_name"] = merged["plant_id_eia"].map(pid_to_name)
    merged["licensed_mwth"] = merged["plant_id_eia"].map(pid_to_mwth)
    merged["hours_in_month"] = merged["report_date"].dt.days_in_month * 24.0
    merged["avg_net_mw"] = merged["net_generation_mwh"] / merged["hours_in_month"]
    merged["thermal_input_mwth_est"] = merged["licensed_mwth"] * (merged["nrc_power_pct"] / 100.0)
    merged["observed_eff"] = np.where(
        merged["thermal_input_mwth_est"] > 50.0,
        merged["avg_net_mw"] / merged["thermal_input_mwth_est"],
        np.nan,
    )
    merged["mw_normalized_100pct"] = np.where(
        merged["nrc_power_pct"] > 10.0,
        merged["avg_net_mw"] / (merged["nrc_power_pct"] / 100.0),
        np.nan,
    )

    # Attach static EIA-860 cooling metadata per plant
    meta_rows = []
    for pid in pids:
        m = get_plant_cooling_metadata(pid, cache_dir=cache_dir)
        meta_rows.append(
            {
                "plant_id_eia": pid,
                "cooling_type_1": m.cooling_type_1,
                "is_once_through_pond": float(m.is_once_through_pond),
                "pond_area_m2": m.pond_area_m2,
                "pond_mean_depth_m": m.pond_mean_depth_m,
                "river_flush_fraction": m.river_flush_fraction,
                "rated_heat_flux_w_m2": m.rated_heat_flux_w_m2,
            }
        )
    merged = merged.merge(pd.DataFrame(meta_rows), on="plant_id_eia", how="left")
    return merged.sort_values(["plant_id_eia", "report_date"]).reset_index(drop=True)


def match_plant_ops_to_overpass_timestamps(
    lake_name: str,
    timestamps: Sequence[pd.Timestamp],
    cache_dir: str = "artifacts/eia_cache",
) -> Tuple[pd.DataFrame, PlantCoolingMetadata]:
    """
    Match exact daily + rolling 72h NRC reactor thermal power (%) AND EIA-860/923
    plant cooling metadata to any sequence of Landsat overpass timestamps!

    Notice: Uses ONLY NRC daily reactor power + static EIA-860 metadata (cooling type,
    pond area, depth, flush fraction, rated heat flux) — strictly available operationally
    WITHOUT leaking measured EIA-923 intake water temperatures as model inputs!
    Also attaches EIA-923 monthly intake/discharge temps separately for validation only.
    """
    if lake_name not in ILLINOIS_PLANT_EIA_MAP:
        raise ValueError(f"Unknown lake_name={lake_name}; expected one of {list(ILLINOIS_PLANT_EIA_MAP)}")
    spec = ILLINOIS_PLANT_EIA_MAP[lake_name]
    pid = int(spec["plant_id_eia"])
    prefix = str(spec["nrc_prefix"])
    licensed_mwth = float(spec["licensed_mwth_total"])

    meta = get_plant_cooling_metadata(pid, cache_dir=cache_dir)
    nrc = fetch_nrc_daily_reactor_status(cache_dir=str(Path(cache_dir) / "nrc"))
    nrc_p = nrc[nrc["Unit"].str.contains(prefix, case=False, na=False)].copy()
    daily_pwr = nrc_p.groupby("date")["power_pct"].mean().sort_index()
    daily_pwr = daily_pwr.asfreq("1D").ffill().bfill()
    roll_3d = daily_pwr.rolling(3, min_periods=1).mean()
    roll_7d = daily_pwr.rolling(7, min_periods=1).mean()

    # Load monthly EIA-923 cooling temps strictly for cross-sensor validation (NOT model input)
    paths = fetch_pudl_eia_tables(
        cache_dir=cache_dir, tables=("_core_eia923__monthly_cooling_system_information.parquet",)
    )
    cs = pd.read_parquet(paths["_core_eia923__monthly_cooling_system_information.parquet"])
    cs["report_date"] = pd.to_datetime(cs["report_date"])
    cs_p = (
        cs[cs["plant_id_eia"] == pid]
        .groupby("report_date")
        .agg(
            eia_intake_avg_c=("monthly_average_intake_temperature_fahrenheit", lambda s: float(f_to_c(s.mean()))),
            eia_disch_avg_c=("monthly_average_discharge_temperature_fahrenheit", lambda s: float(f_to_c(s.mean()))),
            eia_discharge_gpm=("monthly_average_discharge_rate_gallons_per_minute", "mean"),
        )
        .sort_index()
    )

    rows = []
    idx = daily_pwr.index
    for ts in timestamps:
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        day = t.normalize()
        pos = int(np.clip(idx.searchsorted(day), 0, len(idx) - 1))
        p_inst = float(daily_pwr.iloc[pos]) / 100.0
        p_3d = float(roll_3d.iloc[pos]) / 100.0
        p_7d = float(roll_7d.iloc[pos]) / 100.0

        # Actual waste-heat flux on pond surface [W/m^2]:
        # Accounts for actual reactor thermal load (NRC) AND fraction retained in pond (1 - flush)
        q_reject_w = licensed_mwth * 0.67 * p_3d * 1.0e6
        actual_flux_w_m2 = q_reject_w / meta.pond_area_m2
        effective_pond_flux_w_m2 = actual_flux_w_m2 * (1.0 - 0.65 * meta.river_flush_fraction)

        mon = day.to_period("M").to_timestamp()
        eia_in = float(cs_p.loc[mon, "eia_intake_avg_c"]) if mon in cs_p.index else np.nan
        eia_out = float(cs_p.loc[mon, "eia_disch_avg_c"]) if mon in cs_p.index else np.nan

        rows.append(
            {
                "nrc_power_frac": p_inst,
                "nrc_power_3d_frac": p_3d,
                "nrc_power_7d_frac": p_7d,
                "is_once_through_pond": float(meta.is_once_through_pond),
                "river_flush_fraction": meta.river_flush_fraction,
                "pond_area_km2": meta.pond_area_m2 / 1.0e6,
                "pond_depth_m": meta.pond_mean_depth_m,
                "actual_heat_flux_w_m2": actual_flux_w_m2,
                "effective_pond_flux_w_m2": effective_pond_flux_w_m2,
                "eia_intake_avg_c_val_only": eia_in,
                "eia_disch_avg_c_val_only": eia_out,
            }
        )

    out_df = pd.DataFrame(
        rows,
        index=pd.DatetimeIndex(
            [
                pd.Timestamp(t).tz_localize(None)
                if pd.Timestamp(t).tzinfo is None
                else pd.Timestamp(t).tz_convert("UTC").tz_localize(None)
                for t in timestamps
            ]
        ),
    )
    return out_df, meta
