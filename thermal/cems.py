from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import requests

from thermal.conus_fleet import (
    CURATED_DIR,
    MMBTU_TO_MWH,
    POND_CODES,
    RAW_ARCHIVE_DIR,
    solve_first_law_pond_equilibrium_general,
)
from thermal.eia_data import GPM_TO_M3_S, PUDL_BASE_URL
from thermal.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3

PUDL_S3_BUCKET = "pudl.catalyst.coop"
PUDL_S3_REGION = "us-west-2"
PUDL_VERSION = "v2026.11.0"
PUDL_EPACEMS_S3_PATH = f"{PUDL_S3_BUCKET}/{PUDL_VERSION}/core_epacems__hourly_emissions.parquet"
PUDL_EPA_CROSSWALK_TABLE = "core_epa__assn_eia_epacamd.parquet"

# Prime-mover condenser heat rejection ratios:
#   - Fossil steam (ST): Q_rej = 0.88 * Q_fuel - 0.94 * P_gross (12% boiler stack loss, ~6% aux power)
#   - NGCC (CT+CA/CS): Bottoming steam condenser rejects ~0.305 * Q_fuel_total
#     (derived from 1.85 * P_CA, P_CA ~= 0.33 * P_CC, P_CC ~= 0.50 * Q_fuel -> 0.305 * Q_fuel)
NGCC_CONDENSER_REJECT_FRAC: float = 0.305
ST_DEFAULT_REJECT_FRAC: float = 0.55

CEMS_PARQUET_COLUMNS: Tuple[str, ...] = (
    "plant_id_eia",
    "plant_id_epa",
    "emissions_unit_id_epa",
    "operating_datetime_utc",
    "operating_time_hours",
    "gross_load_mw",
    "heat_content_mmbtu",
    "steam_load_lbs",
)


def fetch_pudl_epa_crosswalk(
    raw_dir: Path = RAW_ARCHIVE_DIR,
    timeout: int = 60,
) -> Path:
    """Download and cache Catalyst Cooperative PUDL EIA-to-EPA CAMD crosswalk Parquet."""
    dst = Path(raw_dir) / f"pudl_{PUDL_VERSION}" / PUDL_EPA_CROSSWALK_TABLE
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        resp = requests.get(f"{PUDL_BASE_URL}/{PUDL_EPA_CROSSWALK_TABLE}", timeout=timeout)
        resp.raise_for_status()
        dst.write_bytes(resp.content)
    return dst


def classify_cems_unit_prime_mover(prime_movers: Sequence[str]) -> str:
    """
    Classify an EPA CAMD emissions unit from its linked EIA-860 generator prime movers:
      - 'NGCC': combined-cycle (contains CA, CT, CS, or CC)
      - 'ST': conventional steam boiler (contains ST without NGCC codes)
      - 'GT_SIMPLE': simple-cycle combustion turbine / IC peaker (exhausts to air; 0 pond heat)
      - 'OTHER': unmapped or auxiliary unit
    """
    pms = {str(p).upper().strip() for p in prime_movers if pd.notna(p) and str(p).strip()}
    if not pms:
        return "OTHER"
    if pms & {"CA", "CT", "CS", "CC"}:
        return "NGCC"
    if "ST" in pms:
        return "ST"
    if pms <= {"GT", "IC", "PV", "BA", "WT"}:
        return "GT_SIMPLE"
    return "OTHER"


def compute_unit_condenser_reject_mwth(
    heat_content_mmbtu: np.ndarray,
    gross_load_mw: np.ndarray,
    unit_prime_mover_class: str,
    is_pond_linked: bool,
) -> np.ndarray:
    """
    Convert hourly EPA CAMD CEMS unit fuel input (`heat_content_mmbtu`, 1-hour total)
    and gross electrical load (`gross_load_mw`) into condenser waste heat rejected to
    the cooling pond [MWth].

    Physics:
      - Non-pond-linked units (cooling-tower boilers on mixed plants, simple-cycle GT peakers): 0 MWth.
      - Fossil steam (`ST`): `0.88 * Q_fuel_MWth - 0.94 * P_gross_MW` (12% boiler flue-stack loss,
        ~6% auxiliary power; bounded to `[0.25, 0.78] * Q_fuel_MWth` when gross load is reported,
        and `0.55 * Q_fuel_MWth` when heat input > 0 during zero-load warm-up/missing gross).
      - Combined-cycle (`NGCC`): `0.305 * Q_fuel_MWth` (steam bottoming condenser only; gas-turbine
        shaft work & HRSG stack exhaust do not enter the cooling pond).
    """
    heat_mmbtu = np.nan_to_num(np.asarray(heat_content_mmbtu, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    heat_mwth = np.maximum(heat_mmbtu, 0.0) * MMBTU_TO_MWH
    if (not is_pond_linked) or unit_prime_mover_class == "GT_SIMPLE":
        return np.zeros(heat_mwth.shape, dtype=np.float32)

    if unit_prime_mover_class == "NGCC":
        return (NGCC_CONDENSER_REJECT_FRAC * heat_mwth).astype(np.float32)

    gross = np.nan_to_num(np.asarray(gross_load_mw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    gross = np.maximum(gross, 0.0)
    has_load = (heat_mwth > 1.0) & (gross > 0.5)
    q_raw = np.maximum(0.0, 0.88 * heat_mwth - 0.94 * gross)
    q_bounded = np.clip(q_raw, 0.25 * heat_mwth, 0.78 * heat_mwth)
    q_st = np.where(has_load, q_bounded, ST_DEFAULT_REJECT_FRAC * heat_mwth)
    q_st = np.where(heat_mwth > 0.1, q_st, 0.0)
    return q_st.astype(np.float32)


def build_cems_unit_pond_table(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
) -> pd.DataFrame:
    """
    Build the audited unit-level mapping from EPA CAMD `(plant_id_epa, emissions_unit_id_epa)`
    to EIA-860 `(plant_id_eia, pond_complex_id, boiler_id, generator_id, prime_mover, cooling_type)`.

    Explicitly identifies:
      1. EIA != EPA plant ID crosswalk pairs (e.g., 58215->2709, 58697->2713, 7512->3612).
      2. Simple-cycle `GT` peaker units (`is_pond_linked = False`, zero pond condenser heat).
      3. Mixed pond + cooling-tower plants (e.g., W A Parish WAP1-6 OC vs WAP7-8 RI,
         Roxboro 1-3 OC vs 4 RI, Martin PMR1-4 RC vs PMR8 RI, Victor J Daniel 1-2 RC vs 3-4 RI,
         Turkey Point nuclear canal vs Unit 5 RI tower) using EIA-860 `assn_boiler_cooling`.
    """
    cat = pd.read_csv(Path(curated_dir) / "plant_catalog.csv")
    pids = set(cat["plant_id_eia"].astype(int).tolist())
    raw_pudl = Path(raw_dir) / f"pudl_{PUDL_VERSION}"
    xwalk_path = fetch_pudl_epa_crosswalk(raw_dir=raw_dir)

    xw = pd.read_parquet(xwalk_path)
    xw = xw[xw["plant_id_eia"].isin(pids)].copy()
    xw["plant_id_eia"] = xw["plant_id_eia"].astype(int)
    xw["plant_id_epa"] = xw["plant_id_epa"].astype(int)
    xw["emissions_unit_id_epa"] = xw["emissions_unit_id_epa"].astype(str).str.strip()

    ce = pd.read_parquet(raw_pudl / "_core_eia860__cooling_equipment.parquet")
    bc = pd.read_parquet(raw_pudl / "core_eia860__assn_boiler_cooling.parquet")
    bg = pd.read_parquet(raw_pudl / "core_eia860__assn_boiler_generator.parquet")
    gens = pd.read_parquet(raw_pudl / "core_eia860__scd_generators.parquet")

    for d in (ce, bc, bg, gens):
        d["report_date"] = pd.to_datetime(d["report_date"])

    ce_sub = ce[(ce["plant_id_eia"].isin(pids)) & (ce["report_date"] >= "2018-01-01")].sort_values("report_date")
    ce_lat = ce_sub.groupby(["plant_id_eia", "cooling_id_eia"]).last().reset_index()

    # Determine which cooling IDs at each plant are pond-cooled vs tower-only
    ce_lat["cid_is_pond"] = (
        ce_lat["cooling_type_1"].isin(POND_CODES) | ce_lat["cooling_type_2"].isin(POND_CODES)
    )
    plant_has_pond_cid = ce_lat.groupby("plant_id_eia")["cid_is_pond"].any().to_dict()
    plant_has_nonpond_cid = ce_lat.groupby("plant_id_eia")["cid_is_pond"].apply(lambda s: (~s).any()).to_dict()

    bc_sub = bc[(bc["plant_id_eia"].isin(pids)) & (bc["report_date"] >= "2018-01-01")].drop_duplicates(
        ["plant_id_eia", "boiler_id", "cooling_id_eia"]
    )
    bc_sub["boiler_id_str"] = bc_sub["boiler_id"].astype(str).str.strip()
    bc_c = bc_sub.merge(
        ce_lat[["plant_id_eia", "cooling_id_eia", "cooling_type_1", "cooling_type_2", "cid_is_pond"]],
        on=["plant_id_eia", "cooling_id_eia"],
        how="left",
    )

    # Map (plant_id_eia, boiler_id) -> set of cooling types & pond flag
    boiler_cool: Dict[Tuple[int, str], Tuple[List[str], bool]] = {}
    for (pid, bid), grp in bc_c.groupby(["plant_id_eia", "boiler_id_str"]):
        cts = sorted({str(x) for x in grp["cooling_type_1"].dropna().tolist()})
        is_p = bool(grp["cid_is_pond"].fillna(False).any())
        boiler_cool[(int(pid), str(bid))] = (cts, is_p)

    # Map (plant_id_eia, generator_id) -> linked boiler_ids (bridges NGCC CT->CA->boiler->cooling!)
    bg_sub = bg[(bg["plant_id_eia"].isin(pids)) & (bg["report_date"] >= "2018-01-01")].drop_duplicates(
        ["plant_id_eia", "boiler_id", "generator_id"]
    )
    gen_to_boilers: Dict[Tuple[int, str], set] = {}
    for _, r in bg_sub.iterrows():
        key = (int(r["plant_id_eia"]), str(r["generator_id"]).strip())
        gen_to_boilers.setdefault(key, set()).add(str(r["boiler_id"]).strip())

    # Latest generator prime mover per (plant_id_eia, generator_id)
    g_sub = gens[(gens["plant_id_eia"].isin(pids)) & (gens["report_date"] >= "2018-01-01")].sort_values("report_date")
    g_lat = g_sub.groupby(["plant_id_eia", "generator_id"]).last().reset_index()
    gen_pm: Dict[Tuple[int, str], str] = {
        (int(r["plant_id_eia"]), str(r["generator_id"]).strip()): str(r["prime_mover_code"]).upper()
        for _, r in g_lat.iterrows()
        if pd.notna(r["prime_mover_code"])
    }

    cat_map = cat.set_index("plant_id_eia")
    rows: List[Dict[str, Any]] = []
    for (pid_eia, pid_epa, uid), grp in xw.groupby(["plant_id_eia", "plant_id_epa", "emissions_unit_id_epa"]):
        pid_i = int(pid_eia)
        epa_i = int(pid_epa)
        uid_s = str(uid)
        cmeta = cat_map.loc[pid_i]

        gen_ids = sorted({str(g).strip() for g in grp["generator_id"].dropna().tolist() if str(g).strip()})
        boiler_ids = {str(b).strip() for b in grp["boiler_id"].dropna().tolist() if str(b).strip()}
        for gid in gen_ids:
            boiler_ids |= gen_to_boilers.get((pid_i, gid), set())

        pms = [gen_pm[(pid_i, gid)] for gid in gen_ids if (pid_i, gid) in gen_pm]
        pm_class = classify_cems_unit_prime_mover(pms)
        if pm_class == "OTHER":
            # Fallback to plant fuel group when generator link is missing
            pfg = str(cmeta["primary_fuel_group"])
            if pfg == "NGCC":
                pm_class = "NGCC"
            elif pfg in ("COAL", "NG_STEAM", "OIL_OTHER"):
                pm_class = "ST"

        # Resolve unit cooling types from boiler->cooling linkage
        unit_cts: List[str] = []
        unit_has_pond = False
        unit_has_cool_link = False
        for bid in sorted(boiler_ids):
            if (pid_i, bid) in boiler_cool:
                cts, is_p = boiler_cool[(pid_i, bid)]
                unit_cts.extend(cts)
                unit_has_pond = unit_has_pond or is_p
                unit_has_cool_link = True

        # Check direct emissions_unit_id match in boiler_cool if crosswalk boiler_id was empty
        if not unit_has_cool_link and (pid_i, uid_s) in boiler_cool:
            cts, is_p = boiler_cool[(pid_i, uid_s)]
            unit_cts.extend(cts)
            unit_has_pond = unit_has_pond or is_p
            unit_has_cool_link = True

        unit_cts_uniq = sorted(set(unit_cts))
        is_mixed_plant = bool(plant_has_pond_cid.get(pid_i, False) and plant_has_nonpond_cid.get(pid_i, False))
        is_nuclear_plant = bool(cmeta["is_nuclear"])

        if pm_class == "GT_SIMPLE":
            is_pond_linked = False
        elif is_nuclear_plant:
            # Nuclear complexes (e.g., Turkey Point, H B Robinson) use NRC daily reactor power
            # for their nuclear units; only co-located fossil units explicitly on the pond (not RI towers!)
            # should be marked pond-linked.
            is_pond_linked = bool(unit_has_cool_link and unit_has_pond)
        elif is_mixed_plant and unit_has_cool_link:
            # On mixed pond + cooling-tower fossil plants (W A Parish, Roxboro, Martin, Daniel, etc.),
            # include ONLY boilers/CCGT trains physically connected to the cooling pond!
            is_pond_linked = bool(unit_has_pond)
        else:
            # Pure-pond plant or Tier 2 auxiliary-pond plant (all units share the same cooling setup)
            is_pond_linked = True

        rows.append(
            {
                "plant_id_eia": pid_i,
                "plant_id_epa": epa_i,
                "emissions_unit_id_epa": uid_s,
                "pond_complex_id": str(cmeta["pond_complex_id"]),
                "plant_name_eia": str(cmeta["plant_name_eia"]),
                "state": str(cmeta["state"]),
                "fleet_tier": str(cmeta["fleet_tier"]),
                "primary_fuel_group": str(cmeta["primary_fuel_group"]),
                "is_nuclear_plant": is_nuclear_plant,
                "is_mixed_cooling_plant": is_mixed_plant,
                "boiler_ids": ";".join(sorted(boiler_ids)),
                "generator_ids": ";".join(gen_ids),
                "prime_movers": ";".join(sorted(set(pms))),
                "unit_prime_mover_class": pm_class,
                "unit_cooling_types": ";".join(unit_cts_uniq),
                "unit_has_cooling_link": unit_has_cool_link,
                "is_pond_linked": is_pond_linked,
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["pond_complex_id", "plant_id_eia", "emissions_unit_id_epa"]).reset_index(
        drop=True
    )
    return out_df


def _read_cems_rg_batch(
    rg_indices: List[int],
    target_eia_arr: pa.Array,
    target_epa_arr: pa.Array,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> Optional[pd.DataFrame]:
    """Read a batch of row groups from PUDL S3 EPA CEMS Parquet and filter in Arrow C++."""
    s3 = pafs.S3FileSystem(anonymous=True, region=PUDL_S3_REGION)
    last_exc: Optional[Exception] = None
    for attempt in range(4):
        try:
            pf = pq.ParquetFile(PUDL_EPACEMS_S3_PATH, filesystem=s3)
            tbl = pf.read_row_groups(rg_indices, columns=list(CEMS_PARQUET_COLUMNS))
            m_eia = pc.is_in(tbl["plant_id_eia"], value_set=target_eia_arr)
            m_epa = pc.is_in(tbl["plant_id_epa"], value_set=target_epa_arr)
            mask = pc.or_kleene(m_eia, m_epa)
            sub = tbl.filter(mask)
            if sub.num_rows == 0:
                return None
            df = sub.to_pandas()
            dt = pd.to_datetime(df["operating_datetime_utc"])
            keep = (dt >= start_ts) & (dt <= end_ts)
            if not keep.any():
                return None
            return df.loc[keep].reset_index(drop=True)
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed reading CEMS row groups {rg_indices[:3]}...: {last_exc}")


def archive_conus_epacems_hourly(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    start_year: int = 2018,
    end_year: int = 2025,
    max_workers: int = 8,
    batch_size: int = 24,
    force_refresh: bool = False,
) -> Tuple[Path, Path]:
    """
    Archive 2018-2025 hourly EPA CAMD CEMS unit heat input & gross load records
    from Catalyst Cooperative PUDL `v2026.11.0/core_epacems__hourly_emissions.parquet`
    for all CONUS cooling-pond plants, saving compressed per-complex Parquet archives
    under `raw_dir/epacems_hourly/` plus curated unit mapping and coverage summaries.
    """
    curated_dir = Path(curated_dir)
    raw_dir = Path(raw_dir)
    cems_dir = raw_dir / "epacems_hourly"
    cems_dir.mkdir(parents=True, exist_ok=True)

    unit_df = build_cems_unit_pond_table(curated_dir=curated_dir, raw_dir=raw_dir)
    unit_map_path = curated_dir / "cems_unit_pond_mapping.csv"
    unit_df.to_csv(unit_map_path, index=False)

    cat = pd.read_csv(curated_dir / "plant_catalog.csv")
    ops = pd.read_csv(curated_dir / "eia923_monthly_operations.csv", parse_dates=["report_date"])

    # Include all non-nuclear plants + nuclear plants in crosswalk (e.g., Turkey Point, Robinson)
    target_eia_ids = sorted(set(cat["plant_id_eia"].astype(int).tolist()))
    epa_to_eia = dict(zip(unit_df["plant_id_epa"].astype(int), unit_df["plant_id_eia"].astype(int)))
    target_epa_ids = sorted(set(unit_df["plant_id_epa"].astype(int).tolist()) | set(target_eia_ids))
    pid_to_cplx = dict(zip(cat["plant_id_eia"].astype(int), cat["pond_complex_id"].astype(str)))
    pid_to_fuel = dict(zip(cat["plant_id_eia"].astype(int), cat["primary_fuel_group"].astype(str)))
    pid_to_nuc = dict(zip(cat["plant_id_eia"].astype(int), cat["is_nuclear"].astype(bool)))

    expected_cids = sorted(unit_df["pond_complex_id"].unique().tolist())
    existing_parquets = [
        cems_dir / f"{cid}_cems_hourly_{start_year}_{end_year}.parquet"
        for cid in expected_cids
        if (cems_dir / f"{cid}_cems_hourly_{start_year}_{end_year}.parquet").exists()
    ]

    if force_refresh or len(existing_parquets) < int(0.85 * len(expected_cids)):
        t0 = time.time()
        print(
            f"[CEMS Stage] Scanning PUDL {PUDL_VERSION} EPA CAMD CEMS ({start_year}-{end_year}) "
            f"for {len(target_eia_ids)} EIA / {len(target_epa_ids)} EPA plant IDs across {len(expected_cids)} complexes...",
            flush=True,
        )
        s3 = pafs.S3FileSystem(anonymous=True, region=PUDL_S3_REGION)
        pf = pq.ParquetFile(PUDL_EPACEMS_S3_PATH, filesystem=s3)
        col_names = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
        i_yr = col_names.index("year")
        i_eia = col_names.index("plant_id_eia")
        i_epa = col_names.index("plant_id_epa")

        # Include year - 1 boundary row groups (UTC offsets put Dec 31 2017 / Jan 1 2026 in adjacent RGs)
        eia_set = set(target_eia_ids)
        epa_set = set(target_epa_ids)
        matched_rgs: List[int] = []
        for i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(i)
            y_st = rg.column(i_yr).statistics
            if y_st.max < start_year or y_st.min > end_year + 1:
                continue
            eia_st = rg.column(i_eia).statistics
            epa_st = rg.column(i_epa).statistics
            has_eia = (
                any(eia_st.min <= p <= eia_st.max for p in eia_set)
                if (eia_st is not None and eia_st.has_min_max)
                else True
            )
            has_epa = (
                any(epa_st.min <= p <= epa_st.max for p in epa_set)
                if (epa_st is not None and epa_st.has_min_max)
                else True
            )
            if has_eia or has_epa:
                matched_rgs.append(i)

        batches = [matched_rgs[k : k + batch_size] for k in range(0, len(matched_rgs), batch_size)]
        print(
            f"  Matched {len(matched_rgs)}/{pf.num_row_groups} Parquet row groups -> "
            f"{len(batches)} batches ({max_workers} workers)...",
            flush=True,
        )

        target_eia_arr = pa.array(target_eia_ids, type=pa.int64())
        target_epa_arr = pa.array(target_epa_ids, type=pa.int64())
        start_ts = pd.Timestamp(f"{start_year - 1}-12-24 00:00:00")
        end_ts = pd.Timestamp(f"{end_year}-12-31 23:59:59")

        parts: List[pd.DataFrame] = []
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_read_cems_rg_batch, b, target_eia_arr, target_epa_arr, start_ts, end_ts)
                for b in batches
            ]
            for fut in as_completed(futs):
                df_b = fut.result()
                if df_b is not None and len(df_b) > 0:
                    parts.append(df_b)
                done += 1
                if done % 15 == 0 or done == len(batches):
                    n_rows = sum(len(x) for x in parts)
                    print(
                        f"  CEMS S3 scan progress: {done}/{len(batches)} batches | "
                        f"{n_rows:,} unit-hours ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

        if not parts:
            raise RuntimeError("No EPA CEMS records retrieved from PUDL S3 archive.")
        raw_all = pd.concat(parts, ignore_index=True)

        # Resolve canonical EIA plant ID strictly via (plant_id_epa, emissions_unit_id_epa) crosswalk
        # so multi-plant EPA ORISPL collisions (e.g., J. Lamar Stall CTG-6A/6B sharing EPA ID 1416
        # with Arsenal Hill, or H F Lee peakers 10-14 sharing EPA ID 2709 with Lee CC 58215) are
        # never misattributed to our cooling-pond plants!
        raw_all["plant_id_epa"] = pd.to_numeric(raw_all["plant_id_epa"], errors="coerce").astype("Int64")
        raw_all["plant_id_eia_raw"] = pd.to_numeric(raw_all["plant_id_eia"], errors="coerce").astype("Int64")
        raw_all["emissions_unit_id_epa"] = raw_all["emissions_unit_id_epa"].astype(str).str.strip()

        u_meta = unit_df[
            ["plant_id_eia", "plant_id_epa", "emissions_unit_id_epa", "unit_prime_mover_class", "is_pond_linked"]
        ].drop_duplicates(["plant_id_epa", "emissions_unit_id_epa"])
        raw_all = raw_all.drop(columns=["plant_id_eia"]).merge(
            u_meta, on=["plant_id_epa", "emissions_unit_id_epa"], how="inner"
        )
        raw_all["plant_id_eia"] = raw_all["plant_id_eia"].astype(int)
        raw_all["pond_complex_id"] = raw_all["plant_id_eia"].map(pid_to_cplx)
        raw_all["is_pond_linked"] = raw_all["is_pond_linked"].astype(bool)

        # Compute hourly fuel MWth & unit-level pond condenser heat rejection [MWth]
        raw_all["heat_mwth"] = (
            np.maximum(pd.to_numeric(raw_all["heat_content_mmbtu"], errors="coerce").fillna(0.0).to_numpy(), 0.0)
            * MMBTU_TO_MWH
        ).astype(np.float32)

        q_rej = np.zeros(len(raw_all), dtype=np.float32)
        for (pm_cls, is_pl), idxs in raw_all.groupby(["unit_prime_mover_class", "is_pond_linked"]).groups.items():
            idx_a = np.asarray(list(idxs), dtype=np.int64)
            q_rej[idx_a] = compute_unit_condenser_reject_mwth(
                raw_all["heat_content_mmbtu"].to_numpy()[idx_a],
                raw_all["gross_load_mw"].to_numpy()[idx_a],
                str(pm_cls),
                bool(is_pl),
            )
        raw_all["q_reject_cems_mwth"] = q_rej

        keep_cols = [
            "operating_datetime_utc",
            "plant_id_eia",
            "plant_id_epa",
            "emissions_unit_id_epa",
            "unit_prime_mover_class",
            "is_pond_linked",
            "operating_time_hours",
            "gross_load_mw",
            "heat_content_mmbtu",
            "steam_load_lbs",
            "heat_mwth",
            "q_reject_cems_mwth",
        ]
        raw_all["operating_datetime_utc"] = pd.to_datetime(raw_all["operating_datetime_utc"])
        for col in ("operating_time_hours", "gross_load_mw", "heat_content_mmbtu", "steam_load_lbs"):
            raw_all[col] = pd.to_numeric(raw_all[col], errors="coerce").astype(np.float32)

        n_saved = 0
        for cid, grp in raw_all.groupby("pond_complex_id", sort=True):
            g_out = (
                grp[keep_cols]
                .drop_duplicates(["operating_datetime_utc", "plant_id_eia", "emissions_unit_id_epa"])
                .sort_values(["operating_datetime_utc", "plant_id_eia", "emissions_unit_id_epa"])
                .reset_index(drop=True)
            )
            dst_p = cems_dir / f"{cid}_cems_hourly_{start_year}_{end_year}.parquet"
            g_out.to_parquet(dst_p, index=False, compression="snappy")
            n_saved += 1
        print(
            f"[CEMS Stage] Archived {len(raw_all):,} hourly unit records across {n_saved} pond complexes "
            f"in {time.time() - t0:.1f}s -> {cems_dir}",
            flush=True,
        )

    # Compile audited coverage & EIA-923 monthly reconciliation summary per complex
    cplx = pd.read_csv(curated_dir / "pond_complexes.csv")
    cplx_ops = (
        ops.groupby(["pond_complex_id", "report_date"])
        .agg(
            eia_fuel_mmbtu_total=("fuel_mmbtu_fossil_total", "sum"),
            eia_net_mwh=("net_generation_mwh_total", "sum"),
            eia_q_reject_mwth=("q_reject_condenser_mwth", "sum"),
        )
        .reset_index()
    )

    cov_rows: List[Dict[str, Any]] = []
    for _, cr in cplx.iterrows():
        cid = str(cr["pond_complex_id"])
        pq_path = cems_dir / f"{cid}_cems_hourly_{start_year}_{end_year}.parquet"
        if not pq_path.exists():
            cov_rows.append(
                {
                    "pond_complex_id": cid,
                    "rep_plant_name": str(cr["rep_plant_name"]),
                    "state": str(cr["state"]),
                    "primary_fuel_group": str(cr["primary_fuel_group"]),
                    "has_nuclear": bool(cr["has_nuclear"]),
                    "has_cems_archive": False,
                    "n_cems_units_total": 0,
                    "n_cems_units_pond_linked": 0,
                    "n_unit_hours": 0,
                    "n_active_pond_hours": 0,
                    "first_cems_utc": "",
                    "last_cems_utc": "",
                    "n_months_overlap_eia": 0,
                    "monthly_fuel_r_cems_vs_eia": np.nan,
                    "monthly_q_reject_r_cems_vs_eia": np.nan,
                    "median_q_ratio_cems_to_eia": np.nan,
                }
            )
            continue

        df_c = pd.read_parquet(pq_path)
        df_c = df_c[
            (df_c["operating_datetime_utc"] >= f"{start_year}-01-01")
            & (df_c["operating_datetime_utc"] <= f"{end_year}-12-31 23:59:59")
        ].copy()
        n_units_tot = int(df_c[["plant_id_eia", "emissions_unit_id_epa"]].drop_duplicates().shape[0])
        pond_df = df_c[df_c["is_pond_linked"]].copy()
        n_units_pond = int(pond_df[["plant_id_eia", "emissions_unit_id_epa"]].drop_duplicates().shape[0])

        # Monthly reconciliation against EIA-923 (all units for total fuel; pond units for condenser heat)
        df_c["report_date"] = df_c["operating_datetime_utc"].dt.to_period("M").dt.to_timestamp()
        c_m_all = (
            df_c.groupby("report_date")
            .agg(cems_fuel_mmbtu=("heat_content_mmbtu", "sum"))
            .reset_index()
        )
        if len(pond_df) > 0:
            pond_h = pond_df.groupby("operating_datetime_utc")["q_reject_cems_mwth"].sum()
            n_act_h = int((pond_h > 1.0).sum())
            c_m_q = (
                pond_h.resample("MS")
                .mean()
                .rename("cems_q_reject_mwth")
                .reset_index()
                .rename(columns={"operating_datetime_utc": "report_date"})
            )
        else:
            n_act_h = 0
            c_m_q = pd.DataFrame(columns=["report_date", "cems_q_reject_mwth"])

        e_sub = cplx_ops[cplx_ops["pond_complex_id"] == cid]
        m_cmp = e_sub.merge(c_m_all, on="report_date", how="inner").merge(c_m_q, on="report_date", how="left")
        r_fuel = float("nan")
        r_q = float("nan")
        med_q_ratio = float("nan")
        if len(m_cmp) >= 6:
            xf = m_cmp["eia_fuel_mmbtu_total"].to_numpy(dtype=np.float64)
            yf = m_cmp["cems_fuel_mmbtu"].to_numpy(dtype=np.float64)
            if np.std(xf) > 1e-6 and np.std(yf) > 1e-6:
                r_fuel = float(np.corrcoef(xf, yf)[0, 1])
            xq = m_cmp["eia_q_reject_mwth"].to_numpy(dtype=np.float64)
            yq = pd.to_numeric(m_cmp["cems_q_reject_mwth"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if np.std(xq) > 1e-6 and np.std(yq) > 1e-6:
                r_q = float(np.corrcoef(xq, yq)[0, 1])
            act = (xq > 25.0) & (yq > 5.0)
            if act.sum() >= 3:
                med_q_ratio = float(np.median(yq[act] / xq[act]))

        cov_rows.append(
            {
                "pond_complex_id": cid,
                "rep_plant_name": str(cr["rep_plant_name"]),
                "state": str(cr["state"]),
                "primary_fuel_group": str(cr["primary_fuel_group"]),
                "has_nuclear": bool(cr["has_nuclear"]),
                "has_cems_archive": True,
                "n_cems_units_total": n_units_tot,
                "n_cems_units_pond_linked": n_units_pond,
                "n_unit_hours": int(len(df_c)),
                "n_active_pond_hours": n_act_h,
                "first_cems_utc": str(df_c["operating_datetime_utc"].min()) if len(df_c) else "",
                "last_cems_utc": str(df_c["operating_datetime_utc"].max()) if len(df_c) else "",
                "n_months_overlap_eia": int(len(m_cmp)),
                "monthly_fuel_r_cems_vs_eia": r_fuel,
                "monthly_q_reject_r_cems_vs_eia": r_q,
                "median_q_ratio_cems_to_eia": med_q_ratio,
            }
        )

    cov_df = pd.DataFrame(cov_rows)
    cov_path = curated_dir / "cems_complex_coverage.csv"
    cov_df.to_csv(cov_path, index=False)
    print(
        f"[CEMS Coverage] {int(cov_df['has_cems_archive'].sum())}/{len(cov_df)} complexes archived | "
        f"{int((cov_df['n_cems_units_pond_linked'] > 0).sum())} with pond-linked CEMS units | "
        f"median CEMS-vs-EIA monthly fuel r = {cov_df['monthly_fuel_r_cems_vs_eia'].median():.4f}",
        flush=True,
    )
    return unit_map_path, cov_path


def compute_pond_thermal_tau_hours(
    pond_area_m2: float,
    pond_depth_m: float,
    k_s_w_m2_k: float = 35.0,
    mean_withdraw_gpm: float = 0.0,
    mean_discharge_gpm: float = 0.0,
    is_once_through_pond: bool = False,
) -> float:
    """
    Physical cooling-pond thermal relaxation timescale tau [hours]:
      tau = (rho * cp * D * A) / (K_s * A + rho * cp * Q_flush)
    Clamped to `[12.0, 168.0]` hours to reflect short OC flushing vs deep RC reservoirs.
    """
    area = max(float(pond_area_m2), 5.0e4)
    depth = float(np.clip(pond_depth_m, 1.5, 18.0))
    ks = float(np.clip(k_s_w_m2_k, 15.0, 100.0))
    q_flush_m3s = (
        max(float(mean_withdraw_gpm) * GPM_TO_M3_S, 0.5)
        if is_once_through_pond
        else max(float(mean_discharge_gpm) * GPM_TO_M3_S, 0.0)
    )
    cap_j_k = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * depth * area
    sink_w_k = ks * area + RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_flush_m3s
    tau_h = (cap_j_k / max(sink_w_k, 1.0)) / 3600.0
    return float(np.clip(tau_h, 12.0, 168.0))


def compute_causal_cems_overpass_features(
    hourly_pond_df: pd.DataFrame,
    overpass_timestamps_utc: Sequence[pd.Timestamp],
    pond_tau_hours: float = 72.0,
) -> pd.DataFrame:
    """
    Extract strictly CAUSAL (t <= t_overpass; zero future leakage) hourly EPA CAMD CEMS
    features for a sequence of satellite overpass timestamps at a single cooling-pond complex.

    Expects `hourly_pond_df` to contain pond-linked unit records with columns:
      `operating_datetime_utc`, `heat_mwth`, `q_reject_cems_mwth`, `gross_load_mw`,
      `operating_time_hours`.
    """
    n = len(overpass_timestamps_utc)
    empty_cols = [
        "cems_reported_72h",
        "cems_obs_frac_72h",
        "cems_heat_mwth_inst",
        "cems_heat_mwth_24h",
        "cems_heat_mwth_72h",
        "cems_heat_mwth_168h",
        "cems_heat_mwth_tau",
        "cems_q_reject_direct_inst",
        "cems_q_reject_direct_24h",
        "cems_q_reject_direct_72h",
        "cems_q_reject_direct_168h",
        "cems_q_reject_direct_tau",
        "cems_gross_mw_24h",
        "cems_gross_mw_72h",
        "cems_op_frac_24h",
        "cems_op_frac_72h",
        "cems_monthly_heat_mwth",
        "cems_monthly_q_reject_direct_mwth",
        "cems_load_ratio_24h",
        "cems_load_ratio_72h",
        "cems_load_ratio_168h",
        "cems_load_ratio_tau",
    ]
    if n == 0 or hourly_pond_df.empty:
        out = pd.DataFrame({c: np.full(n, np.nan, dtype=np.float32) for c in empty_cols})
        out["cems_reported_72h"] = False
        return out

    df = hourly_pond_df.copy()
    dt = pd.to_datetime(df["operating_datetime_utc"])
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    df["ts_h"] = dt.dt.floor("h")

    # Aggregate pond-linked units to complex hourly totals (sum heat/load/Q_rej; mean operating frac)
    agg_h = (
        df.groupby("ts_h")
        .agg(
            heat_mwth=("heat_mwth", "sum"),
            q_reject=("q_reject_cems_mwth", "sum"),
            gross_mw=("gross_load_mw", "sum"),
            op_frac=("operating_time_hours", "mean"),
        )
        .sort_index()
    )
    agg_h["reported"] = 1.0

    # Calendar-month means of CEMS hourly totals (only over hours in the complex's archive)
    agg_month = agg_h.copy()
    agg_month["month"] = agg_month.index.to_period("M").to_timestamp()
    month_stats = (
        agg_month.groupby("month")
        .agg(
            m_heat=("heat_mwth", "mean"),
            m_q=("q_reject", "mean"),
            m_hours=("reported", "sum"),
        )
        .to_dict(orient="index")
    )

    # Normalize query timestamps to naive UTC floored to hour
    q_ts = []
    for ts in overpass_timestamps_utc:
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        q_ts.append(t.floor("h"))

    # Build a dense 1-hour grid covering all query lookbacks (strictly causal)
    t_min = min(agg_h.index.min(), min(q_ts) - pd.Timedelta(hours=168))
    t_max = max(agg_h.index.max(), max(q_ts))
    full_idx = pd.date_range(t_min, t_max, freq="1h")
    dense = agg_h.reindex(full_idx)
    rep_arr = dense["reported"].fillna(0.0).to_numpy(dtype=np.float64)
    heat_arr = dense["heat_mwth"].fillna(0.0).to_numpy(dtype=np.float64)
    q_arr = dense["q_reject"].fillna(0.0).to_numpy(dtype=np.float64)
    gross_arr = dense["gross_mw"].fillna(0.0).to_numpy(dtype=np.float64)
    op_arr = dense["op_frac"].fillna(0.0).to_numpy(dtype=np.float64)

    # Precompute causal exponential thermal-memory kernel over 168 hours [lag 0 .. 167]
    tau = float(np.clip(pond_tau_hours, 12.0, 168.0))
    lags = np.arange(168, dtype=np.float64)
    w_exp = np.exp(-lags / tau)
    w_exp /= w_exp.sum()

    t0_epoch = int(full_idx[0].value // 3_600_000_000_000)
    n_grid = len(full_idx)

    rows: List[Dict[str, Any]] = []
    for t in q_ts:
        idx = int(t.value // 3_600_000_000_000) - t0_epoch
        idx = max(0, min(n_grid - 1, idx))

        def _win_mean(arr: np.ndarray, width: int) -> float:
            lo = max(0, idx - width + 1)
            return float(np.mean(arr[lo : idx + 1]))

        obs_72 = _win_mean(rep_arr, 72)
        reported_72 = bool(obs_72 >= 0.25)

        # Strictly causal exponential-tau weighted mean (reverse slice so lag 0 = idx, lag k = idx - k)
        lo168 = max(0, idx - 167)
        seg_len = idx - lo168 + 1
        w_seg = w_exp[:seg_len]
        w_seg = w_seg / w_seg.sum()
        heat_seg = heat_arr[lo168 : idx + 1][::-1]
        q_seg = q_arr[lo168 : idx + 1][::-1]
        heat_tau = float(np.dot(heat_seg, w_seg))
        q_tau = float(np.dot(q_seg, w_seg))

        h_inst = float(heat_arr[idx])
        h_24 = _win_mean(heat_arr, 24)
        h_72 = _win_mean(heat_arr, 72)
        h_168 = _win_mean(heat_arr, 168)

        q_inst = float(q_arr[idx])
        q_24 = _win_mean(q_arr, 24)
        q_72 = _win_mean(q_arr, 72)
        q_168 = _win_mean(q_arr, 168)

        g_24 = _win_mean(gross_arr, 24)
        g_72 = _win_mean(gross_arr, 72)
        op_24 = _win_mean(op_arr, 24)
        op_72 = _win_mean(op_arr, 72)

        mon_key = t.to_period("M").to_timestamp()
        ms = month_stats.get(mon_key)
        m_heat = float(ms["m_heat"]) if (ms is not None and ms["m_hours"] >= 24) else np.nan
        m_q = float(ms["m_q"]) if (ms is not None and ms["m_hours"] >= 24) else np.nan

        def _ratio(val: float, denom: float) -> float:
            if not np.isfinite(denom) or denom < 1.0:
                return 0.0 if val < 1.0 else np.nan
            return float(np.clip(val / denom, 0.0, 12.0))

        rows.append(
            {
                "cems_reported_72h": reported_72,
                "cems_obs_frac_72h": float(obs_72),
                "cems_heat_mwth_inst": h_inst if reported_72 else np.nan,
                "cems_heat_mwth_24h": h_24 if reported_72 else np.nan,
                "cems_heat_mwth_72h": h_72 if reported_72 else np.nan,
                "cems_heat_mwth_168h": h_168 if reported_72 else np.nan,
                "cems_heat_mwth_tau": heat_tau if reported_72 else np.nan,
                "cems_q_reject_direct_inst": q_inst if reported_72 else np.nan,
                "cems_q_reject_direct_24h": q_24 if reported_72 else np.nan,
                "cems_q_reject_direct_72h": q_72 if reported_72 else np.nan,
                "cems_q_reject_direct_168h": q_168 if reported_72 else np.nan,
                "cems_q_reject_direct_tau": q_tau if reported_72 else np.nan,
                "cems_gross_mw_24h": g_24 if reported_72 else np.nan,
                "cems_gross_mw_72h": g_72 if reported_72 else np.nan,
                "cems_op_frac_24h": op_24 if reported_72 else np.nan,
                "cems_op_frac_72h": op_72 if reported_72 else np.nan,
                "cems_monthly_heat_mwth": m_heat,
                "cems_monthly_q_reject_direct_mwth": m_q,
                "cems_load_ratio_24h": _ratio(q_24, m_q) if reported_72 else np.nan,
                "cems_load_ratio_72h": _ratio(q_72, m_q) if reported_72 else np.nan,
                "cems_load_ratio_168h": _ratio(q_168, m_q) if reported_72 else np.nan,
                "cems_load_ratio_tau": _ratio(q_tau, m_q) if reported_72 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def match_cems_to_conus_overpasses(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    start_year: int = 2018,
    end_year: int = 2025,
) -> Path:
    """
    Pair every accepted Landsat 8/9 and ECOSTRESS Collection 2 overpass scene in the
    CONUS archive with strictly causal hourly EPA CAMD CEMS heat input, condenser heat
    rejection across thermal-memory windows (`1h`, `24h`, `72h`, `168h`, pond-specific `tau`),
    sub-monthly outage/surge indicators, and updated Zero-ML First-Law Ryan-Harleman
    equilibrium water temperatures.

    Writes `curated_dir / "cems_overpass_hourly_features.csv"` keyed by
    `(sensor, pond_complex_id, item_id)`.
    """
    curated_dir = Path(curated_dir)
    raw_dir = Path(raw_dir)
    cems_dir = raw_dir / "epacems_hourly"

    cplx = pd.read_csv(curated_dir / "pond_complexes.csv").set_index("pond_complex_id")
    ls = pd.read_csv(curated_dir / "overpass_matched_dataset.csv")
    ls["sensor"] = "landsat"
    frames = [ls]
    eco_path = curated_dir / "ecostress_overpass_matched.csv"
    if eco_path.exists():
        eco = pd.read_csv(eco_path)
        if len(eco) > 0:
            eco["sensor"] = "ecostress"
            frames.append(eco)
    all_ov = pd.concat(frames, ignore_index=True, sort=False)

    unit_map_path = curated_dir / "cems_unit_pond_mapping.csv"
    mixed_cids: set = set()
    if unit_map_path.exists():
        um = pd.read_csv(unit_map_path)
        mixed_cids = set(um.loc[um["is_mixed_cooling_plant"].astype(bool), "pond_complex_id"].astype(str).tolist())

    out_parts: List[pd.DataFrame] = []
    for cid, grp in all_ov.groupby("pond_complex_id", sort=True):
        cid_s = str(cid)
        cmeta = cplx.loc[cid_s]
        area_m2 = float(cmeta["reconciled_pond_area_m2"])
        depth_m = float(cmeta["eia_pond_depth_m"])
        is_oc = bool(cmeta["is_once_through_pond"])
        has_ht = bool(cmeta["has_helper_tower"])
        mean_w = float(cmeta["mean_withdraw_gpm"])
        mean_d = float(cmeta["mean_discharge_gpm"])
        flush_f = float(cmeta["river_flush_fraction"])
        has_nuc = bool(cmeta["has_nuclear"])
        tau_h = compute_pond_thermal_tau_hours(
            pond_area_m2=area_m2,
            pond_depth_m=depth_m,
            k_s_w_m2_k=float(grp["K_s_72h"].median()) if grp["K_s_72h"].notna().any() else 35.0,
            mean_withdraw_gpm=mean_w,
            mean_discharge_gpm=mean_d,
            is_once_through_pond=is_oc,
        )

        g = grp.reset_index(drop=True)
        pq_path = cems_dir / f"{cid_s}_cems_hourly_{start_year}_{end_year}.parquet"
        is_chp_steam_host = False
        if (not has_nuc) and pq_path.exists():
            df_c = pd.read_parquet(pq_path)
            pond_c = df_c[df_c["is_pond_linked"]].copy()
            # Detect industrial CHP process-steam hosts (report steam_load_lbs with little/no gross_load_mw,
            # e.g., paper mills like Pixelle Spring Grove) where total CEMS boiler fuel includes non-electric
            # process steam already stripped out by EIA-923 `fuel_consumed_for_electricity_mmbtu`.
            if len(pond_c) > 0:
                has_steam = float(pond_c["steam_load_lbs"].notna().mean()) > 0.25
                has_gross = float(pond_c["gross_load_mw"].notna().mean()) > 0.25
                is_chp_steam_host = bool(has_steam and (not has_gross))
            ts_list = pd.to_datetime(g["datetime_utc"], format="ISO8601", utc=True).tolist()
            cfeat = compute_causal_cems_overpass_features(pond_c, ts_list, pond_tau_hours=tau_h)
        else:
            cfeat = compute_causal_cems_overpass_features(pd.DataFrame(), g["datetime_utc"].tolist(), pond_tau_hours=tau_h)

        part = pd.DataFrame(
            {
                "sensor": g["sensor"].astype(str),
                "pond_complex_id": cid_s,
                "item_id": g["item_id"].astype(str),
                "datetime_utc": g["datetime_utc"].astype(str),
                "primary_fuel_group": str(cmeta["primary_fuel_group"]),
                "has_nuclear": has_nuc,
                "is_mixed_cooling_complex": cid_s in mixed_cids,
                "pond_tau_hours": float(tau_h),
                "q_reject_eia_monthly_mwth": g["q_reject_effective_mwth"].to_numpy(dtype=np.float32),
                "first_law_t_lake_eia_monthly_c": g["first_law_t_lake_c"].to_numpy(dtype=np.float32),
            }
        )
        part = pd.concat([part, cfeat], axis=1)

        # Determine whether CEMS applies to this scene:
        #   - Fossil complex with reported CEMS hours in the 72h window, OR
        #   - Retired fossil complex after its final CEMS reporting date when EIA monthly is also ~0.
        q_eia = part["q_reject_eia_monthly_mwth"].fillna(0.0).to_numpy(dtype=np.float32)
        rep72 = part["cems_reported_72h"].astype(bool).to_numpy()
        cems_matched = (~has_nuc) & rep72
        part["cems_matched"] = cems_matched

        # EIA-reconciled monthly-conserving scaled CEMS (preserves EIA-923 monthly mean on pure-pond sites)
        # while direct pond-unit CEMS also strips out co-located cooling-tower boilers on mixed sites.
        for win, col_dir, col_rat in (
            ("24h", "cems_q_reject_direct_24h", "cems_load_ratio_24h"),
            ("72h", "cems_q_reject_direct_72h", "cems_load_ratio_72h"),
            ("168h", "cems_q_reject_direct_168h", "cems_load_ratio_168h"),
            ("tau", "cems_q_reject_direct_tau", "cems_load_ratio_tau"),
        ):
            q_dir = part[col_dir].to_numpy(dtype=np.float32)
            rat = part[col_rat].to_numpy(dtype=np.float32)
            # Monthly-conserving scaled CEMS when EIA monthly > 1 MWth and ratio finite; fallback to direct
            q_sc = np.where(
                cems_matched & np.isfinite(rat) & (q_eia > 1.0),
                q_eia * rat,
                np.where(cems_matched & np.isfinite(q_dir), q_dir, q_eia),
            ).astype(np.float32)
            # On mixed pond+tower utility complexes (e.g., W A Parish, Roxboro, Martin, Daniel, Cholla),
            # direct pond-unit CEMS strips out cooling-tower boilers; on industrial CHP steam hosts (like
            # Pixelle Spring Grove) or pure-pond complexes, monthly-conserving scaled CEMS preserves
            # exact EIA-923 electric-only condenser allocation!
            use_direct_for_hybrid = (cid_s in mixed_cids) and (not is_chp_steam_host)
            q_hybrid = np.where(
                cems_matched & use_direct_for_hybrid & np.isfinite(q_dir),
                q_dir,
                q_sc,
            ).astype(np.float32)
            q_eff_dir = np.where(cems_matched & np.isfinite(q_dir), q_dir, q_eia).astype(np.float32)

            part[f"q_reject_cems_direct_{win}_mwth"] = q_eff_dir
            part[f"q_reject_cems_scaled_{win}_mwth"] = q_sc
            part[f"q_reject_cems_hybrid_{win}_mwth"] = q_hybrid

        # Sub-monthly outage / curtailment / surge flags (strictly comparing hourly CEMS vs monthly EIA)
        q_c72 = part["q_reject_cems_hybrid_72h_mwth"].to_numpy(dtype=np.float32)
        rat72 = part["cems_load_ratio_72h"].to_numpy(dtype=np.float32)
        part["cems_is_submonthly_outage_72h"] = (
            cems_matched & (q_eia >= 50.0) & ((rat72 < 0.15) | (q_c72 < 10.0))
        )
        part["cems_is_submonthly_curtail_72h"] = (
            cems_matched & (q_eia >= 50.0) & (rat72 < 0.50)
        )
        part["cems_is_submonthly_surge_72h"] = (
            cems_matched & (q_eia >= 20.0) & (rat72 > 1.50)
        )
        part["cems_rel_divergence_72h"] = np.where(
            cems_matched,
            (q_c72 - q_eia) / np.maximum(q_eia, 50.0),
            0.0,
        ).astype(np.float32)

        # Recompute First-Law Ryan-Harleman equilibrium lake temperature for each CEMS variant
        t_air = g["AirTemp_72h_C"].to_numpy(dtype=np.float32)
        t_eq = g["T_eq_72h_C"].to_numpy(dtype=np.float32)
        k_s = g["K_s_72h"].to_numpy(dtype=np.float32)
        wind = g["Wind_24h_ms"].to_numpy(dtype=np.float32)

        for tag, q_col in (
            ("direct_24h", "q_reject_cems_direct_24h_mwth"),
            ("direct_72h", "q_reject_cems_direct_72h_mwth"),
            ("direct_168h", "q_reject_cems_direct_168h_mwth"),
            ("direct_tau", "q_reject_cems_direct_tau_mwth"),
            ("scaled_72h", "q_reject_cems_scaled_72h_mwth"),
            ("hybrid_24h", "q_reject_cems_hybrid_24h_mwth"),
            ("hybrid_72h", "q_reject_cems_hybrid_72h_mwth"),
            ("hybrid_168h", "q_reject_cems_hybrid_168h_mwth"),
            ("hybrid_tau", "q_reject_cems_hybrid_tau_mwth"),
        ):
            t_fl, k_eff = solve_first_law_pond_equilibrium_general(
                t_air_c=t_air,
                t_eq_base_c=t_eq,
                k_s_base_w_m2_k=k_s,
                wind_ms=wind,
                q_reject_mwth=part[q_col].to_numpy(dtype=np.float32),
                pond_area_m2=area_m2,
                is_once_through_pond=is_oc,
                mean_withdraw_gpm=mean_w,
                mean_discharge_gpm=mean_d,
                river_flush_fraction=flush_f,
                has_helper_tower=has_ht,
            )
            part[f"first_law_t_lake_cems_{tag}_c"] = t_fl
            if tag in ("hybrid_72h", "hybrid_tau", "direct_72h"):
                part[f"first_law_k_s_eff_cems_{tag}"] = k_eff

        out_parts.append(part)

    out_df = pd.concat(out_parts, ignore_index=True)
    out_path = curated_dir / "cems_overpass_hourly_features.csv"
    out_df.to_csv(out_path, index=False)

    n_matched = int(out_df["cems_matched"].sum())
    n_fos = int((~out_df["has_nuclear"]).sum())
    n_out = int(out_df["cems_is_submonthly_outage_72h"].sum())
    n_curt = int(out_df["cems_is_submonthly_curtail_72h"].sum())
    n_srg = int(out_df["cems_is_submonthly_surge_72h"].sum())
    print(
        f"[CEMS Overpass Match] Matched {n_matched}/{n_fos} fossil scenes ({100.0 * n_matched / max(n_fos, 1):.1f}%) "
        f"across {len(out_df)} total Landsat+ECOSTRESS scenes.\n"
        f"  Sub-monthly outages (<15% load in active EIA month): {n_out} scenes\n"
        f"  Sub-monthly deep curtailments (<50% load):           {n_curt} scenes\n"
        f"  Sub-monthly surges (>150% of monthly mean):          {n_srg} scenes\n"
        f"  Saved: {out_path}",
        flush=True,
    )
    return out_path
