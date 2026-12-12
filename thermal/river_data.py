from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from thermal.meteorology import fetch_era5_meteorology

USGS_IV_URL = "https://waterservices.usgs.gov/nwis/iv/"
USGS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"


@dataclass(frozen=True)
class RiverSiteSpec:
    name: str
    site_id: str
    lat: float
    lon: float
    has_temp: bool
    has_discharge: bool
    river_km_from_confluence: float
    role: str


# Verified active USGS gauges across the Upper Illinois River thermal cascade
ILLINOIS_RIVER_SITES: Dict[str, RiverSiteSpec] = {
    "Kankakee": RiverSiteSpec(
        name="Kankakee",
        site_id="05527500",
        lat=41.3463,
        lon=-88.1867,
        has_temp=True,
        has_discharge=True,
        river_km_from_confluence=-9.0,
        role="upstream_tributary_cold",
    ),
    "DesPlaines": RiverSiteSpec(
        name="DesPlaines",
        site_id="05537980",
        lat=41.5365,
        lon=-88.0837,
        has_temp=True,
        has_discharge=True,
        river_km_from_confluence=-24.0,
        role="upstream_tributary_urban",
    ),
    "DesPlaines_Channahon": RiverSiteSpec(
        name="DesPlaines_Channahon",
        site_id="05539670",
        lat=41.4144,
        lon=-88.2144,
        has_temp=True,
        has_discharge=False,
        river_km_from_confluence=-4.0,
        role="upstream_confluence_control",
    ),
    "Seneca": RiverSiteSpec(
        name="Seneca",
        site_id="05543010",
        lat=41.2999,
        lon=-88.6142,
        has_temp=True,
        has_discharge=False,
        river_km_from_confluence=31.0,
        role="downstream_post_dresden_temp",
    ),
    "Marseilles": RiverSiteSpec(
        name="Marseilles",
        site_id="05543500",
        lat=41.3267,
        lon=-88.7186,
        has_temp=False,
        has_discharge=True,
        river_km_from_confluence=42.0,
        role="downstream_mainstem_flow",
    ),
    "StarvedRock": RiverSiteSpec(
        name="StarvedRock",
        site_id="05553700",
        lat=41.3248,
        lon=-88.9840,
        has_temp=True,
        has_discharge=False,
        river_km_from_confluence=63.0,
        role="downstream_post_lasalle_temp",
    ),
    "Henry": RiverSiteSpec(
        name="Henry",
        site_id="05558300",
        lat=41.1073,
        lon=-89.3562,
        has_temp=True,
        has_discharge=True,
        river_km_from_confluence=108.0,
        role="downstream_farfield_temp_flow",
    ),
}


@dataclass
class AlignmentReport:
    rows_raw: int
    rows_aligned: int
    start: str
    end: str
    per_column_raw_coverage: Dict[str, float]
    per_column_final_coverage: Dict[str, float]
    dropped_rows: int


def deduplicate_usgs_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Safely map USGS NWIS parameter columns to canonical names ('Temp_C',
    'Discharge_cfs', 'AirTemp_C') without creating duplicate column names when
    a gauge reports multiple depth sensors (e.g., 00010 and 00010_btm).
    """
    selected: Dict[str, pd.Series] = {}
    targets = [
        ("Temp_C", "00010"),
        ("Discharge_cfs", "00060"),
        ("AirTemp_C", "00020"),
    ]
    for canonical, code in targets:
        candidates = [
            c
            for c in df.columns
            if code in str(c) and "cd" not in str(c).lower() and str(c) != "site_no"
        ]
        if not candidates:
            continue
        # Prefer exact/surface channel over bottom/secondary sensor; fall back by coverage
        def _rank(col_name: str) -> Tuple[int, float]:
            lower = str(col_name).lower()
            is_exact = 0 if lower == code else (1 if "btm" not in lower else 2)
            non_null = float(pd.to_numeric(df[col_name], errors="coerce").notna().mean())
            return (is_exact, -non_null)

        best_col = sorted(candidates, key=_rank)[0]
        series = pd.to_numeric(df[best_col], errors="coerce")
        # USGS sentinel missing value is -999999
        series = series.where(series > -900000.0)
        selected[canonical] = series

    return pd.DataFrame(selected, index=df.index)


def _parse_usgs_json_timeseries(payload: dict) -> Dict[str, pd.DataFrame]:
    """Parse USGS WaterServices JSON into per-site dataframes."""
    by_site: Dict[str, Dict[str, pd.Series]] = {}
    ts_list = payload.get("value", {}).get("timeSeries", [])
    for ts in ts_list:
        site_id = ts["sourceInfo"]["siteCode"][0]["value"]
        var_code = ts["variable"]["variableCode"][0]["value"]
        method_desc = ""
        if ts.get("values") and ts["values"][0].get("method"):
            method_desc = ts["values"][0]["method"][0].get("methodDescription", "")
        col_key = f"{var_code}_{method_desc}" if method_desc else var_code

        raw_vals = ts.get("values", [{}])[0].get("value", [])
        if not raw_vals:
            continue
        times = []
        nums = []
        for entry in raw_vals:
            val_str = entry.get("value", "")
            if val_str in ("", "-999999", None):
                continue
            try:
                v = float(val_str)
            except ValueError:
                continue
            if v <= -900000.0:
                continue
            times.append(entry["dateTime"])
            nums.append(v)
        if not times:
            continue
        dt_index = pd.to_datetime(times, utc=True).tz_convert("UTC").tz_localize(None)
        s = pd.Series(nums, index=dt_index, name=col_key)
        s = s[~s.index.duplicated(keep="first")].sort_index()
        by_site.setdefault(site_id, {})[col_key] = s

    result: Dict[str, pd.DataFrame] = {}
    for site_id, series_map in by_site.items():
        raw_df = pd.DataFrame(series_map).sort_index()
        result[site_id] = deduplicate_usgs_columns(raw_df)
    return result


def fetch_usgs_sites_json(
    site_ids: Sequence[str],
    start_date: str,
    end_date: str,
    service: str = "dv",
    parameter_codes: Sequence[str] = ("00060", "00010"),
    cache_dir: str = "artifacts/usgs_cache",
    use_cache: bool = True,
    timeout: int = 60,
) -> Dict[str, pd.DataFrame]:
    """
    Fast batched USGS NWIS JSON fetcher for multiple sites with disk caching.
    Supports 'dv' (daily means, statCd=00003) and 'iv' (instantaneous values, chunked
    yearly to prevent server timeouts).
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    key_raw = f"{','.join(sorted(site_ids))}_{start_date}_{end_date}_{service}_{','.join(parameter_codes)}_v1"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:12]
    site_dfs: Dict[str, pd.DataFrame] = {}

    if use_cache:
        all_cached = True
        for sid in site_ids:
            p = cache_root / f"usgs_{service}_{sid}_{start_date}_{end_date}_{digest}.csv"
            if p.exists():
                site_dfs[sid] = pd.read_csv(p, index_col=0, parse_dates=True)
            else:
                all_cached = False
                break
        if all_cached:
            return site_dfs

    url = USGS_DV_URL if service == "dv" else USGS_IV_URL
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    # Chunk IV requests into 90-day spans; DV can fetch full multi-year range at once
    step_days = 90 if service == "iv" else 3650
    merged_parts: Dict[str, List[pd.DataFrame]] = {sid: [] for sid in site_ids}

    cur = start_ts
    while cur <= end_ts:
        chunk_end = min(cur + pd.Timedelta(days=step_days - 1), end_ts)
        if service == "iv":
            print(f"    Fetching USGS iv {cur.date()}..{chunk_end.date()} ({len(site_ids)} sites)...", flush=True)
        params = {
            "sites": ",".join(site_ids),
            "parameterCd": ",".join(parameter_codes),
            "startDT": cur.strftime("%Y-%m-%d"),
            "endDT": chunk_end.strftime("%Y-%m-%d"),
            "format": "json",
        }
        if service == "dv":
            params["statCd"] = "00003"
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        parsed = _parse_usgs_json_timeseries(resp.json())
        for sid, df in parsed.items():
            merged_parts.setdefault(sid, []).append(df)
        cur = chunk_end + pd.Timedelta(days=1)

    out: Dict[str, pd.DataFrame] = {}
    for sid in site_ids:
        parts = merged_parts.get(sid, [])
        if not parts:
            out[sid] = pd.DataFrame()
        else:
            df = pd.concat(parts, axis=0)
            df = df[~df.index.duplicated(keep="first")].sort_index()
            out[sid] = df
        if use_cache:
            p = cache_root / f"usgs_{service}_{sid}_{start_date}_{end_date}_{digest}.csv"
            out[sid].to_csv(p)
    return out


def build_illinois_cascade_dataset(
    start_date: str = "2020-01-01",
    end_date: str = "2025-04-01",
    service: str = "dv",
    include_downstream_cascade: bool = True,
    include_meteorology: bool = True,
    max_interp_gap: int = 3,
    min_column_coverage: float = 0.65,
    cache_dir: str = "artifacts/usgs_cache",
    met_cache_dir: str = "artifacts/met_cache",
) -> Tuple[pd.DataFrame, AlignmentReport]:
    """
    Build a clean, aligned, meteorology-enriched dataframe for the Upper Illinois
    River thermal cascade:
      Upstream:  Kankakee (05527500 T,Q) + DesPlaines (05537980 T,Q)
      Reach 1:   Seneca (05543010 T, below Dresden) + Marseilles (05543500 Q)
      Reach 2*:  StarvedRock (05553700 T, below LaSalle) [when include_downstream_cascade]
      Reach 3*:  Henry (05558300 T, Q) [when include_downstream_cascade]
      Met*:      Open-Meteo ERA5 at Dresden/Morris midpoint (T_air, RH, SW, Wind, T_wb, K_s, T_eq)
    """
    site_names = ["Kankakee", "DesPlaines", "Seneca", "Marseilles"]
    if include_downstream_cascade:
        site_names = [
            "Kankakee",
            "DesPlaines",
            "DesPlaines_Channahon",
            "Seneca",
            "Marseilles",
            "StarvedRock",
            "Henry",
        ]

    site_ids = [ILLINOIS_RIVER_SITES[name].site_id for name in site_names]
    raw_by_id = fetch_usgs_sites_json(
        site_ids=site_ids,
        start_date=start_date,
        end_date=end_date,
        service=service,
        cache_dir=cache_dir,
        use_cache=True,
    )

    resample_rule = "1D" if service == "dv" else "1h"
    cols_to_concat: List[pd.DataFrame] = []
    # Core required sensors (other downstream channels are included whenever published for that service)
    core_required = {
        "Kankakee": ("Temp_C", "Discharge_cfs"),
        "DesPlaines": ("Temp_C", "Discharge_cfs"),
        "Seneca": ("Temp_C",),
        "Marseilles": ("Discharge_cfs",),
    }

    for name in site_names:
        spec = ILLINOIS_RIVER_SITES[name]
        sdf = raw_by_id.get(spec.site_id, pd.DataFrame())
        if sdf.empty:
            if name in core_required:
                raise ValueError(f"USGS returned no data for {name} ({spec.site_id}) in {start_date}..{end_date}")
            continue
        keep = {}
        req_for_site = core_required.get(name, ())
        if spec.has_temp:
            if "Temp_C" in sdf.columns and float(sdf["Temp_C"].notna().mean()) > 0.1:
                keep["Temp_C"] = f"{name}_Temp_C"
            elif "Temp_C" in req_for_site:
                raise ValueError(f"Site {name} ({spec.site_id}) missing required Temp_C.")
        if spec.has_discharge:
            if "Discharge_cfs" in sdf.columns and float(sdf["Discharge_cfs"].notna().mean()) > 0.1:
                keep["Discharge_cfs"] = f"{name}_Discharge_cfs"
            elif "Discharge_cfs" in req_for_site:
                raise ValueError(f"Site {name} ({spec.site_id}) missing required Discharge_cfs.")
        if not keep:
            continue
        part = sdf[list(keep.keys())].rename(columns=keep)
        part = part.resample(resample_rule).mean()
        cols_to_concat.append(part)

    merged = pd.concat(cols_to_concat, axis=1).sort_index()
    # Restrict to overlap start where all requested gauges have begun reporting
    first_valid = max(merged[c].first_valid_index() for c in merged.columns)
    last_valid = min(merged[c].last_valid_index() for c in merged.columns)
    merged = merged.loc[first_valid:last_valid]
    raw_rows = len(merged)

    raw_cov = {c: float(merged[c].notna().mean()) for c in merged.columns}
    for col, cov in raw_cov.items():
        if cov < min_column_coverage:
            raise ValueError(
                f"Column {col} raw coverage {cov:.2f} below threshold {min_column_coverage:.2f}."
            )

    # Strict bounded interpolation (inside gaps only; never bridges long outages)
    merged = merged.interpolate(method="time", limit=max_interp_gap, limit_area="inside")

    if include_meteorology:
        met = fetch_era5_meteorology(
            lat=41.33,
            lon=-88.55,
            start_date=str(merged.index.min().date()),
            end_date=str(merged.index.max().date()),
            freq=resample_rule,
            cache_dir=met_cache_dir,
            use_cache=True,
        )
        met = met.reindex(merged.index).interpolate(method="time", limit=max_interp_gap)
        merged = pd.concat([merged, met], axis=1)

    # Add convenient physical derived features (flow-weighted upstream confluence mix)
    q_k = merged["Kankakee_Discharge_cfs"].clip(lower=1.0)
    q_d = merged["DesPlaines_Discharge_cfs"].clip(lower=1.0)
    merged["Confluence_Mix_Temp_C"] = (
        q_k * merged["Kankakee_Temp_C"] + q_d * merged["DesPlaines_Temp_C"]
    ) / (q_k + q_d)
    merged["Confluence_Flow_cfs"] = q_k + q_d

    aligned = merged.dropna()
    if aligned.empty:
        raise ValueError("Illinois cascade alignment yielded zero valid rows after bounded interpolation.")

    final_cov = {c: float(aligned[c].notna().mean()) for c in aligned.columns}
    report = AlignmentReport(
        rows_raw=raw_rows,
        rows_aligned=len(aligned),
        start=str(aligned.index.min()),
        end=str(aligned.index.max()),
        per_column_raw_coverage=raw_cov,
        per_column_final_coverage=final_cov,
        dropped_rows=max(raw_rows - len(aligned), 0),
    )
    return aligned, report


@dataclass
class ChronologicalSplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def chronological_split_with_gap(
    n_samples: int,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    gap: int = 0,
) -> ChronologicalSplitIndices:
    """
    Leak-free chronological train / val / test split with explicit buffer gaps
    of size `gap` between consecutive partitions so sliding windows never overlap.
    """
    if n_samples < 6:
        raise ValueError(f"Need at least 6 samples for 3-way split, got {n_samples}.")
    if train_frac <= 0 or val_frac <= 0 or (train_frac + val_frac) >= 1.0:
        raise ValueError("Require train_frac > 0, val_frac > 0, train_frac + val_frac < 1.")

    n_train = max(1, int(n_samples * train_frac))
    val_start = n_train + gap
    n_val = max(1, int(n_samples * val_frac))
    val_end = val_start + n_val
    test_start = val_end + gap
    if test_start >= n_samples:
        # Shrink gap proportionally if dataset is tiny while keeping >= 1 test sample
        eff_gap = max(0, (n_samples - 3) // 6)
        n_train = max(1, int((n_samples - 2 * eff_gap) * train_frac))
        val_start = n_train + eff_gap
        n_val = max(1, int((n_samples - 2 * eff_gap) * val_frac))
        val_end = min(val_start + n_val, n_samples - 1 - eff_gap)
        test_start = val_end + eff_gap

    return ChronologicalSplitIndices(
        train=np.arange(0, n_train, dtype=np.int64),
        val=np.arange(val_start, val_end, dtype=np.int64),
        test=np.arange(test_start, n_samples, dtype=np.int64),
    )
