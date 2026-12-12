from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer

from thermal.conus_fleet import (
    CURATED_DIR,
    RAW_ARCHIVE_DIR,
    solve_first_law_pond_equilibrium_general,
)
from thermal.eia_data import US_NUCLEAR_POND_PLANT_MAP
from thermal.meteorology import extract_overpass_meteorology_features
from thermal.satellite_thermal import _bounds_latlon

CMR_GRANULES_UMM_URL = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
ECOSTRESS_SHORT_NAME = "ECO_L2T_LSTE"
ECOSTRESS_VERSION = "002"
ECOSTRESS_DOI = "10.5067/ECOSTRESS/ECO_L2T_LSTE.002"

DIURNAL_BIN_LABELS: Tuple[str, ...] = (
    "night_00_06",
    "morning_06_12",
    "afternoon_12_18",
    "evening_18_24",
)


def compute_local_solar_hour(dt_utc: pd.Timestamp, lon_deg: float) -> float:
    """Compute approximate local solar time in [0, 24) hours from UTC timestamp and longitude."""
    ts = pd.Timestamp(dt_utc)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    utc_hour = float(ts.hour) + float(ts.minute) / 60.0 + float(ts.second) / 3600.0
    return float((utc_hour + float(lon_deg) / 15.0) % 24.0)


def diurnal_bin_from_solar_hour(solar_hour: float) -> str:
    """Map local solar hour in [0, 24) to one of four 6-hour diurnal bins."""
    h = float(solar_hour) % 24.0
    if h < 6.0:
        return "night_00_06"
    if h < 12.0:
        return "morning_06_12"
    if h < 18.0:
        return "afternoon_12_18"
    return "evening_18_24"


def landsat_patch_utm_transform(
    lat: float,
    lon: float,
    utm_epsg: int,
    dx_m: int,
    patch_size: int = 64,
    pad_pixels: int = 4,
):
    """
    Replicate the exact UTM grid origin (west, north) produced by
    `stackstac.stack(..., bounds_latlon=_bounds_latlon(...), resolution=dx_m)` + `_center_crop(64)`
    so ECOSTRESS 64x64 patches are pixel-aligned with archived Landsat 64x64 patches.
    """
    from rasterio.transform import from_origin

    bounds_ll = _bounds_latlon(lat, lon, patch_size, dx_m, pad_pixels=pad_pixels)
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{int(utm_epsg)}", always_xy=True)
    xs, ys = tf.transform(
        [bounds_ll[0], bounds_ll[2], bounds_ll[0], bounds_ll[2]],
        [bounds_ll[1], bounds_ll[1], bounds_ll[3], bounds_ll[3]],
    )
    minx, maxx = float(min(xs)), float(max(xs))
    miny, maxy = float(min(ys)), float(max(ys))
    res = float(dx_m)
    s_minx = math.floor(minx / res) * res
    s_maxx = math.ceil(maxx / res) * res
    s_miny = math.floor(miny / res) * res
    s_maxy = math.ceil(maxy / res) * res
    w = int(round((s_maxx - s_minx) / res))
    h = int(round((s_maxy - s_miny) / res))
    x0 = max(0, (w - patch_size) // 2)
    y0 = max(0, (h - patch_size) // 2)
    west = s_minx + x0 * res
    north = s_maxy - y0 * res
    return from_origin(west, north, res, res)


def ecostress_kelvin_to_celsius(raw_lst: np.ndarray) -> np.ndarray:
    """Convert ECOSTRESS Collection 2 float32 LST (Kelvin) to Celsius with physical bounds [-40, 80] C."""
    arr = np.asarray(raw_lst, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 180.0) & (arr < 400.0)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        c = arr[valid] - 273.15
        ok = (c >= -40.0) & (c <= 80.0)
        vals = np.where(ok, c, np.nan).astype(np.float32)
        out[valid] = vals
    return out


def decode_ecostress_c2_qa(
    cloud: np.ndarray,
    qc: np.ndarray,
    lst_err: Optional[np.ndarray] = None,
    max_lst_err_k: float = 4.0,
) -> np.ndarray:
    """
    Decode ECOSTRESS Collection 2 `ECO_L2T_LSTE` clear-sky & quality mask:
      - `cloud == 0`: clear sky (dedicated Collection 2 cloud mask layer)
      - `(qc & 0x3) <= 1`: mandatory QA bits 0-1 indicate pixel produced by TES
        (00 = best quality, 01 = nominal quality; 10/11 = not produced / bad)
      - `lst_err <= max_lst_err_k` (if provided): filters high-uncertainty retrievals.
    """
    cld_arr = np.asarray(cloud)
    qc_arr = np.asarray(qc)
    clear_cld = (cld_arr == 0)
    # Guard against nodata sentinel (65535 has bits 0-1 == 3 -> automatically rejected)
    qc_u16 = np.where(np.isfinite(qc_arr), qc_arr, 65535).astype(np.uint16)
    good_qc = (qc_u16 & np.uint16(0x3)) <= np.uint16(1)
    mask = clear_cld & good_qc
    if lst_err is not None:
        err_arr = np.asarray(lst_err, dtype=np.float32)
        mask = mask & np.isfinite(err_arr) & (err_arr >= 0.0) & (err_arr <= float(max_lst_err_k))
    return mask


def parse_cmr_granule_record(item: Dict[str, Any], lon_deg: float) -> Optional[Dict[str, Any]]:
    """Extract normalized metadata and HTTPS COG URLs from a CMR UMM-JSON granule entry."""
    umm = item.get("umm", {})
    gid = str(umm.get("GranuleUR", ""))
    if not gid:
        return None
    temp_ext = umm.get("TemporalExtent", {}).get("RangeDateTime", {})
    dt_str = str(temp_ext.get("BeginningDateTime", ""))
    if not dt_str:
        return None

    urls: Dict[str, str] = {}
    for rel in umm.get("RelatedUrls", []):
        if rel.get("Type") != "GET DATA":
            continue
        href = str(rel.get("URL", ""))
        if not (href.startswith("https://") and href.endswith(".tif")):
            continue
        fname = href.rsplit("/", 1)[-1]
        if fname.endswith("_LST.tif"):
            urls["LST"] = href
        elif fname.endswith("_cloud.tif"):
            urls["cloud"] = href
        elif fname.endswith("_QC.tif"):
            urls["QC"] = href
        elif fname.endswith("_LST_err.tif"):
            urls["LST_err"] = href
        elif fname.endswith("_water.tif"):
            urls["water"] = href

    if "LST" not in urls or "cloud" not in urls or "QC" not in urls:
        return None

    dt_utc = pd.Timestamp(dt_str)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.tz_localize("UTC")
    else:
        dt_utc = dt_utc.tz_convert("UTC")
    solar_hr = compute_local_solar_hour(dt_utc, lon_deg)
    parts = gid.split("_")
    mgrs_tile = parts[5] if len(parts) > 5 else ""
    day_night = str(umm.get("DataGranule", {}).get("DayNightFlag", ""))
    return {
        "granule_id": gid,
        "datetime_utc": dt_utc.isoformat(),
        "year": int(dt_utc.year),
        "quarter": int((dt_utc.month - 1) // 3),
        "local_solar_hour": solar_hr,
        "diurnal_bin": diurnal_bin_from_solar_hour(solar_hr),
        "day_night_flag": day_night,
        "mgrs_tile": mgrs_tile,
        "urls": urls,
    }


def query_ecostress_granules_cmr(
    lat: float,
    lon: float,
    start_date: str = "2018-07-01",
    end_date: str = "2025-12-31",
    short_name: str = ECOSTRESS_SHORT_NAME,
    version: str = ECOSTRESS_VERSION,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """
    Query NASA CMR UMM-JSON for all ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002)
    granules covering the point `(lon, lat)` across `start_date..end_date`.
    Deduplicates adjacent-orbit same-timestamp tiles and retains the primary MGRS tile.
    """
    params = {
        "short_name": short_name,
        "version": version,
        "point": f"{float(lon):.5f},{float(lat):.5f}",
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "page_size": 2000,
    }
    headers: Dict[str, str] = {}
    records: List[Dict[str, Any]] = []
    for _page in range(5):
        resp = None
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = requests.get(CMR_GRANULES_UMM_URL, params=params, headers=headers, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    resp = None
                    continue
                resp.raise_for_status()
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        if resp is None:
            raise RuntimeError(f"CMR ECOSTRESS query failed for ({lat:.4f},{lon:.4f}): {last_exc}")

        items = resp.json().get("items", [])
        for it in items:
            rec = parse_cmr_granule_record(it, lon)
            if rec is not None:
                records.append(rec)

        sa = resp.headers.get("CMR-Search-After")
        if not sa or len(items) < 2000:
            break
        headers["CMR-Search-After"] = sa

    if not records:
        return []

    # Keep the dominant MGRS tile for this centroid (eliminates sliver edge tiles)
    tile_counts: Dict[str, int] = {}
    for r in records:
        t = r["mgrs_tile"]
        if t:
            tile_counts[t] = tile_counts.get(t, 0) + 1
    if tile_counts:
        primary_tile = max(tile_counts.items(), key=lambda kv: kv[1])[0]
        records = [r for r in records if r["mgrs_tile"] == primary_tile]

    # Deduplicate same-minute granules (adjacent scene IDs from same ISS overpass)
    records.sort(key=lambda r: (r["datetime_utc"], r["granule_id"]))
    dedup: List[Dict[str, Any]] = []
    last_minute = ""
    for r in records:
        minute_key = r["datetime_utc"][:16]
        if minute_key == last_minute:
            continue
        dedup.append(r)
        last_minute = minute_key
    return dedup


def select_diurnal_stratified_candidates(
    records: Sequence[Dict[str, Any]],
    max_candidates: int = 80,
    test_year_start: int = 2024,
    test_fraction: float = 0.30,
) -> List[Dict[str, Any]]:
    """
    Order candidate ECOSTRESS granules in round-robin fashion across:
      - Chronological split (`train <= 2023` vs `test >= 2024`, reserving `test_fraction` for holdout)
      - 4 diurnal local-solar-time bins (`night_00_06`, `morning_06_12`, `afternoon_12_18`, `evening_18_24`)
      - 4 calendar quarters (Q0..Q3) and diverse years
    so that scanning candidates in order yields balanced seasonal & 24-hour coverage in both
    train and holdout splits with minimal COG I/O.
    """
    if len(records) <= max_candidates:
        return list(records)

    def _round_robin_pool(pool: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        if len(pool) <= limit:
            return list(pool)
        # Bucket by (diurnal_bin, quarter) and interleave years evenly inside each bucket
        buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for r in pool:
            key = (str(r["diurnal_bin"]), int(r["quarter"]))
            buckets.setdefault(key, []).append(r)
        for key, blist in buckets.items():
            # Spread across years inside each (diurnal, quarter) bucket
            by_yr: Dict[int, List[Dict[str, Any]]] = {}
            for r in blist:
                by_yr.setdefault(int(r["year"]), []).append(r)
            # Pick middle-of-bucket representative per year first
            ordered_b: List[Dict[str, Any]] = []
            yr_keys = sorted(by_yr.keys(), reverse=True)
            step = 0
            while len(ordered_b) < len(blist):
                added = False
                for yk in yr_keys:
                    yl = by_yr[yk]
                    if step < len(yl):
                        # Spread picks across the year's quarter using stride
                        idx = (step * max(1, len(yl) // 3)) % len(yl)
                        cand = yl[idx]
                        if cand not in ordered_b:
                            ordered_b.append(cand)
                        else:
                            for alt in yl:
                                if alt not in ordered_b:
                                    ordered_b.append(alt)
                                    break
                        added = True
                if not added:
                    break
                step += 1
            buckets[key] = ordered_b

        # Round-robin across (diurnal_bin, quarter)
        keys = [(b, q) for q in (2, 1, 3, 0) for b in DIURNAL_BIN_LABELS if (b, q) in buckets]
        picked: List[Dict[str, Any]] = []
        rnd = 0
        while len(picked) < limit:
            added_any = False
            for k in keys:
                bl = buckets[k]
                if rnd < len(bl):
                    picked.append(bl[rnd])
                    added_any = True
                    if len(picked) >= limit:
                        break
            if not added_any:
                break
            rnd += 1
        return picked

    train_pool = [r for r in records if int(r["year"]) < test_year_start]
    test_pool = [r for r in records if int(r["year"]) >= test_year_start]
    n_test = min(len(test_pool), max(1, int(round(max_candidates * test_fraction))))
    n_train = min(len(train_pool), max_candidates - n_test)
    if n_train + n_test < max_candidates:
        n_test = min(len(test_pool), max_candidates - n_train)

    tr_sel = _round_robin_pool(train_pool, n_train)
    te_sel = _round_robin_pool(test_pool, n_test)

    # Interleave train and test candidates so early-stop targets can track both splits
    out: List[Dict[str, Any]] = []
    i_tr, i_te = 0, 0
    while i_tr < len(tr_sel) or i_te < len(te_sel):
        for _ in range(2):
            if i_tr < len(tr_sel):
                out.append(tr_sel[i_tr])
                i_tr += 1
        if i_te < len(te_sel):
            out.append(te_sel[i_te])
            i_te += 1
    return out


def _gdal_earthdata_env(cookie_path: Path, cookie_jar: Optional[Path] = None) -> Dict[str, str]:
    cookie_path.parent.mkdir(parents=True, exist_ok=True)
    jar = cookie_jar if cookie_jar is not None else cookie_path
    jar.parent.mkdir(parents=True, exist_ok=True)
    return {
        "GDAL_HTTP_NETRC": "YES",
        "GDAL_HTTP_COOKIEFILE": str(cookie_path),
        "GDAL_HTTP_COOKIEJAR": str(jar),
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_USE_HEAD": "NO",
        "GDAL_HTTP_MULTIPLEX": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "VSI_CACHE": "TRUE",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "1",
        "GDAL_HTTP_TIMEOUT": "30",
    }


def _reproject_cog_band(
    url: str,
    dst_transform,
    dst_crs: str,
    patch_size: int,
    resampling,
    dtype,
    dst_nodata,
) -> np.ndarray:
    import rasterio
    from rasterio.warp import reproject

    dst = np.full((patch_size, patch_size), dst_nodata, dtype=dtype)
    with rasterio.open(url) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
            src_nodata=src.nodata,
            dst_nodata=dst_nodata,
        )
    return dst


def extract_ecostress_patch(
    granule: Dict[str, Any],
    consensus_water_mask: np.ndarray,
    lat: float,
    lon: float,
    utm_epsg: int,
    dx_m: int,
    cookie_path: Optional[Path] = None,
    patch_size: int = 64,
    min_water_coverage: float = 0.70,
    min_water_pixels: int = 12,
    max_lst_err_k: float = 4.0,
    t_eq_72h_c: Optional[float] = None,
    air_temp_72h_c: Optional[float] = None,
    dst_transform=None,
) -> Tuple[Optional[Dict[str, np.ndarray]], str]:
    """
    Fast multi-stage authenticated COG extractor for one ECOSTRESS Collection 2 granule:
      Stage A: Read ONLY `_LST.tif` reprojected onto the complex's exact Landsat 64x64 UTM grid.
               Immediately reject swath misses, fully cloudy scenes, or unphysical temperatures.
      Stage B: Read `_cloud.tif` (early exit if cloudy), then `_QC.tif` and `_LST_err.tif`,
               enforcing strict Collection 2 clear-sky + TES mandatory QA.
      Stage C: Guard against unflagged thin cirrus (nighttime IR cold bias) via ERA5 sanity floor.
    """
    import contextlib
    import rasterio
    from rasterio.warp import Resampling

    cons = np.asarray(consensus_water_mask, dtype=bool)
    cons_n = int(cons.sum())
    if cons_n < min_water_pixels:
        return None, "insufficient_consensus_water"

    if dst_transform is None:
        dst_transform = landsat_patch_utm_transform(lat, lon, utm_epsg, dx_m, patch_size=patch_size)
    dst_crs = f"EPSG:{int(utm_epsg)}"
    urls = granule["urls"]

    ctx = rasterio.Env(**_gdal_earthdata_env(cookie_path)) if cookie_path is not None else contextlib.nullcontext()
    with ctx:
        # Stage A: LST fast screen (1 COG read rejects swath-miss/cloudy granules)
        lst_raw = _reproject_cog_band(
            urls["LST"], dst_transform, dst_crs, patch_size, Resampling.bilinear, np.float32, np.nan
        )
        temp_c = ecostress_kelvin_to_celsius(lst_raw)
        fin_water = cons & np.isfinite(temp_c) & (temp_c >= -5.0) & (temp_c <= 65.0)
        raw_cov = float(fin_water.sum()) / float(cons_n)
        if raw_cov < min_water_coverage or int(fin_water.sum()) < min_water_pixels:
            return None, f"low_lst_water_cov:{raw_cov:.2f}"

        # Stage B1: Cloud mask early exit before opening QC / LST_err
        cld = _reproject_cog_band(
            urls["cloud"], dst_transform, dst_crs, patch_size, Resampling.nearest, np.uint8, 255
        )
        clear_water = fin_water & (cld == 0)
        cld_cov = float(clear_water.sum()) / float(cons_n)
        if cld_cov < min_water_coverage or int(clear_water.sum()) < min_water_pixels:
            return None, f"cloudy_water_cov:{cld_cov:.2f}"

        # Stage B2: Mandatory QC + Uncertainty
        qc = _reproject_cog_band(
            urls["QC"], dst_transform, dst_crs, patch_size, Resampling.nearest, np.uint16, 65535
        )
        lst_err = None
        if "LST_err" in urls:
            lst_err = _reproject_cog_band(
                urls["LST_err"], dst_transform, dst_crs, patch_size, Resampling.bilinear, np.float32, np.nan
            )

    clear_qa = decode_ecostress_c2_qa(cld, qc, lst_err=lst_err, max_lst_err_k=max_lst_err_k)
    valid_water = fin_water & clear_qa
    qa_cov = float(valid_water.sum()) / float(cons_n)
    if qa_cov < min_water_coverage or int(valid_water.sum()) < min_water_pixels:
        return None, f"low_qa_water_cov:{qa_cov:.2f}"

    w_vals = temp_c[valid_water]
    if float(np.nanmin(w_vals)) < -5.0 or float(np.nanmax(w_vals)) > 65.0:
        return None, "unphysical_water_temp"

    med_c = float(np.median(w_vals))
    std_c = float(np.std(w_vals))
    if std_c > 12.0:
        return None, f"excessive_water_std:{std_c:.2f}"

    # Stage C: Liquid-water & thin-cirrus/steam-fog cold-contamination guard against ERA5 72h T_eq.
    # Across 2,603 optical-QA-verified Landsat scenes, 99.7% satisfy T_med >= T_eq_72h - 4.0 C.
    # Because ECOSTRESS lacks visible/SWIR cirrus bands at night, enforcing liquid T_med >= 0.5 C
    # and T_med >= T_eq_72h - 4.0 C cleanly removes unflagged cirrus/fog/ice scenes.
    if med_c < 0.5:
        return None, f"ice_or_cold_outlier:{med_c:.1f}C<0.5C"
    if t_eq_72h_c is not None and np.isfinite(t_eq_72h_c):
        amb_floor = float(t_eq_72h_c) - 4.0
        if med_c < amb_floor:
            return None, f"cold_cirrus_outlier:{med_c:.1f}C<teq72_floor:{amb_floor:.1f}C"

    # Smooth fill non-valid pixels with water median (matching Landsat .npz convention)
    filled = np.where(valid_water, temp_c, med_c).astype(np.float32)
    err_med = float(np.nanmedian(lst_err[valid_water])) if lst_err is not None else float("nan")
    return {
        "temp_c": filled,
        "water_mask": valid_water.astype(np.bool_),
        "clear_mask": clear_qa.astype(np.bool_),
        "lst_err_med_k": np.array(err_med, dtype=np.float32),
        "qa_water_cov": np.array(qa_cov, dtype=np.float32),
    }, "ok"


def _load_landsat_consensus_masks(
    curated_dir: Path,
    raw_dir: Path,
) -> Dict[str, np.ndarray]:
    """Compute per-complex 64x64 Landsat optical consensus water mask from archived Landsat scenes."""
    ov = pd.read_csv(curated_dir / "overpass_matched_dataset.csv")
    consensus: Dict[str, np.ndarray] = {}
    for cid, grp in ov.groupby("pond_complex_id"):
        masks = []
        for rel in grp["npz_relpath"].tolist():
            fp = raw_dir / rel
            if fp.exists():
                z = np.load(fp, allow_pickle=False)
                masks.append(z["water_mask"].astype(np.float32))
        if not masks:
            continue
        m_mean = np.mean(masks, axis=0)
        cons = m_mean >= 0.40
        if cons.sum() < 16:
            cons = m_mean > 0.15
        consensus[str(cid)] = cons
    return consensus


def _extract_complex_ecostress_scenes(
    row: Dict[str, Any],
    cons_mask: np.ndarray,
    scenes_root: Path,
    era_path: Path,
    cookie_path: Path,
    target_train: int = 16,
    target_test: int = 8,
    max_candidates: int = 72,
    start_date: str = "2018-07-01",
    end_date: str = "2025-12-31",
) -> List[Dict[str, Any]]:
    cid = str(row["pond_complex_id"])
    lat = float(row["pond_center_lat"]) if pd.notna(row.get("pond_center_lat")) else float(row["plant_latitude"])
    lon = float(row["pond_center_lon"]) if pd.notna(row.get("pond_center_lon")) else float(row["plant_longitude"])
    dx_m = int(row["recommended_dx_m"]) if pd.notna(row.get("recommended_dx_m")) else 60
    epsg = int(row["utm_epsg"])

    c_dir = scenes_root / cid
    c_dir.mkdir(parents=True, exist_ok=True)
    idx_cache = c_dir / "_ecostress_index.json"
    if idx_cache.exists():
        return json.loads(idx_cache.read_text())

    # Pre-load ERA5 72h rolling baseline for thin-cirrus cold guard
    met_roll72 = None
    if era_path.exists():
        met_h = pd.read_parquet(era_path)
        if getattr(met_h.index, "tz", None) is not None:
            met_h.index = met_h.index.tz_convert("UTC").tz_localize(None)
        met_roll72 = met_h[["AirTemp_C", "T_eq_C"]].sort_index().rolling(72, min_periods=1).mean()

    try:
        all_granules = query_ecostress_granules_cmr(lat, lon, start_date=start_date, end_date=end_date)
    except Exception as exc:
        return [
            {
                "pond_complex_id": cid,
                "item_id": "QUERY_ERROR",
                "datetime_utc": "",
                "platform": "ecostress",
                "sensor": "ecostress",
                "local_solar_hour": float("nan"),
                "diurnal_bin": "",
                "day_night_flag": "",
                "mgrs_tile": "",
                "utm_epsg": epsg,
                "dx_m": dx_m,
                "accepted": False,
                "reason": f"query_error:{type(exc).__name__}",
                "water_fraction": 0.0,
                "water_pixels": 0,
                "qa_water_coverage": 0.0,
                "lst_err_med_k": float("nan"),
                "water_p15_c": float("nan"),
                "water_median_c": float("nan"),
                "water_mean_c": float("nan"),
                "water_p95_c": float("nan"),
                "water_std_c": float("nan"),
                "npz_relpath": "",
                "lst_href": "",
            }
        ]

    test_frac = float(target_test) / max(float(target_train + target_test), 1.0)
    candidates = select_diurnal_stratified_candidates(
        all_granules, max_candidates=max_candidates, test_year_start=2024, test_fraction=test_frac
    )

    import shutil
    import rasterio

    dst_transform = landsat_patch_utm_transform(lat, lon, epsg, dx_m, patch_size=64)
    records: List[Dict[str, Any]] = []
    acc_train = 0
    acc_test = 0
    acc_by_bin: Dict[str, int] = {b: 0 for b in DIURNAL_BIN_LABELS}
    bin_cap = max(4, int(math.ceil((target_train + target_test) / 3.0)))

    # Thread-safe per-complex copy of warmed Earthdata session cookies
    local_cookie = c_dir / ".urs_cookies.tmp"
    if cookie_path.exists():
        shutil.copy2(cookie_path, local_cookie)

    try:
     with rasterio.Env(**_gdal_earthdata_env(local_cookie, local_cookie)):
      for g in candidates:
        is_test = int(g["year"]) >= 2024
        if acc_train >= target_train and acc_test >= target_test:
            break
        if is_test and acc_test >= target_test:
            continue
        if (not is_test) and acc_train >= target_train:
            continue
        dbin = str(g["diurnal_bin"])
        if acc_by_bin.get(dbin, 0) >= bin_cap and min(acc_by_bin.values()) + 2 < acc_by_bin[dbin]:
            continue

        gid = str(g["granule_id"])
        dt_iso = str(g["datetime_utc"])
        npz_path = c_dir / f"{gid}.npz"

        t_eq_72 = None
        t_air_72 = None
        if met_roll72 is not None:
            ts = pd.Timestamp(dt_iso).tz_convert("UTC").tz_localize(None)
            pos = int(np.clip(met_roll72.index.searchsorted(ts), 0, len(met_roll72) - 1))
            t_eq_72 = float(met_roll72["T_eq_C"].iloc[pos])
            t_air_72 = float(met_roll72["AirTemp_C"].iloc[pos])

        if npz_path.exists():
            d = np.load(npz_path, allow_pickle=False)
            temp_c = d["temp_c"].astype(np.float32)
            water_m = d["water_mask"].astype(bool)
            vals = temp_c[water_m]
            err_med = float(d["lst_err_med_k"]) if "lst_err_med_k" in d else float("nan")
            qa_cov = float(d["qa_water_cov"]) if "qa_water_cov" in d else float(water_m.sum()) / max(float(cons_mask.sum()), 1.0)
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": gid,
                    "datetime_utc": dt_iso,
                    "platform": "ecostress",
                    "sensor": "ecostress",
                    "local_solar_hour": float(g["local_solar_hour"]),
                    "diurnal_bin": dbin,
                    "day_night_flag": str(g["day_night_flag"]),
                    "mgrs_tile": str(g["mgrs_tile"]),
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": True,
                    "reason": "cached",
                    "water_fraction": float(water_m.mean()),
                    "water_pixels": int(water_m.sum()),
                    "qa_water_coverage": qa_cov,
                    "lst_err_med_k": err_med,
                    "water_p15_c": float(np.percentile(vals, 15)),
                    "water_median_c": float(np.median(vals)),
                    "water_mean_c": float(np.mean(vals)),
                    "water_p95_c": float(np.percentile(vals, 95)),
                    "water_std_c": float(np.std(vals)),
                    "npz_relpath": str(npz_path.relative_to(scenes_root.parent)),
                    "lst_href": str(g["urls"]["LST"]),
                }
            )
            if is_test:
                acc_test += 1
            else:
                acc_train += 1
            acc_by_bin[dbin] = acc_by_bin.get(dbin, 0) + 1
            continue

        try:
            bundle, reason = extract_ecostress_patch(
                g, cons_mask, lat, lon, epsg, dx_m, cookie_path=None,
                t_eq_72h_c=t_eq_72, air_temp_72h_c=t_air_72,
                dst_transform=dst_transform,
            )
        except Exception as exc:
            bundle, reason = None, f"extract_error:{type(exc).__name__}"

        if bundle is not None:
            temp_c = bundle["temp_c"]
            water_m = bundle["water_mask"].astype(bool)
            vals = temp_c[water_m]
            err_med = float(bundle["lst_err_med_k"])
            qa_cov = float(bundle["qa_water_cov"])
            np.savez_compressed(
                npz_path,
                temp_c=temp_c,
                water_mask=water_m,
                clear_mask=bundle["clear_mask"].astype(np.bool_),
                lst_err_med_k=np.array(err_med, dtype=np.float32),
                qa_water_cov=np.array(qa_cov, dtype=np.float32),
                dt_iso=np.array(dt_iso),
                platform=np.array("ecostress"),
                local_solar_hour=np.array(float(g["local_solar_hour"]), dtype=np.float32),
                dx_m=np.array(dx_m, dtype=np.int32),
                utm_epsg=np.array(epsg, dtype=np.int32),
            )
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": gid,
                    "datetime_utc": dt_iso,
                    "platform": "ecostress",
                    "sensor": "ecostress",
                    "local_solar_hour": float(g["local_solar_hour"]),
                    "diurnal_bin": dbin,
                    "day_night_flag": str(g["day_night_flag"]),
                    "mgrs_tile": str(g["mgrs_tile"]),
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": True,
                    "reason": "ok",
                    "water_fraction": float(water_m.mean()),
                    "water_pixels": int(water_m.sum()),
                    "qa_water_coverage": qa_cov,
                    "lst_err_med_k": err_med,
                    "water_p15_c": float(np.percentile(vals, 15)),
                    "water_median_c": float(np.median(vals)),
                    "water_mean_c": float(np.mean(vals)),
                    "water_p95_c": float(np.percentile(vals, 95)),
                    "water_std_c": float(np.std(vals)),
                    "npz_relpath": str(npz_path.relative_to(scenes_root.parent)),
                    "lst_href": str(g["urls"]["LST"]),
                }
            )
            if is_test:
                acc_test += 1
            else:
                acc_train += 1
            acc_by_bin[dbin] = acc_by_bin.get(dbin, 0) + 1
        else:
            records.append(
                {
                    "pond_complex_id": cid,
                    "item_id": gid,
                    "datetime_utc": dt_iso,
                    "platform": "ecostress",
                    "sensor": "ecostress",
                    "local_solar_hour": float(g["local_solar_hour"]),
                    "diurnal_bin": dbin,
                    "day_night_flag": str(g["day_night_flag"]),
                    "mgrs_tile": str(g["mgrs_tile"]),
                    "utm_epsg": epsg,
                    "dx_m": dx_m,
                    "accepted": False,
                    "reason": reason,
                    "water_fraction": 0.0,
                    "water_pixels": 0,
                    "qa_water_coverage": 0.0,
                    "lst_err_med_k": float("nan"),
                    "water_p15_c": float("nan"),
                    "water_median_c": float("nan"),
                    "water_mean_c": float("nan"),
                    "water_p95_c": float("nan"),
                    "water_std_c": float("nan"),
                    "npz_relpath": "",
                    "lst_href": str(g["urls"]["LST"]),
                }
            )
    finally:
        if local_cookie.exists():
            try:
                local_cookie.unlink()
            except OSError:
                pass

    idx_cache.write_text(json.dumps(records, indent=2))
    return records


def archive_conus_ecostress_and_match(
    curated_dir: Path = CURATED_DIR,
    raw_dir: Path = RAW_ARCHIVE_DIR,
    target_train_per_complex: int = 16,
    target_test_per_complex: int = 8,
    max_candidates_per_complex: int = 72,
    max_workers: int = 8,
    start_date: str = "2018-07-01",
    end_date: str = "2025-12-31",
    complex_ids: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path]:
    """
    Archive diurnal 2018-2025 ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002) 70 m LST scenes
    co-registered onto every CONUS cooling-pond complex's exact Landsat 64x64 UTM grid,
    and match every accepted scene with hourly ERA5 meteorology, EIA-860/923 ops,
    NRC daily nuclear power, local solar hour, and First-Law Ryan-Harleman physics.

    Outputs:
      - `curated_dir / "ecostress_scene_catalog.csv"`
      - `curated_dir / "ecostress_overpass_matched.csv"`
      - `raw_dir / "ecostress_scenes/<pond_complex_id>/<granule_id>.npz"`
    """
    cplx_df = pd.read_csv(curated_dir / "pond_complexes.csv")
    ops_df = pd.read_csv(curated_dir / "eia923_monthly_operations.csv", parse_dates=["report_date"])
    nrc_df = pd.read_csv(curated_dir / "nrc_daily_reactor_power.csv", parse_dates=["date"])
    consensus = _load_landsat_consensus_masks(curated_dir, raw_dir)

    if complex_ids is not None:
        cplx_df = cplx_df[cplx_df["pond_complex_id"].isin(set(complex_ids))].reset_index(drop=True)

    import tempfile

    scenes_root = raw_dir / "ecostress_scenes"
    scenes_root.mkdir(parents=True, exist_ok=True)
    era_dir = raw_dir / "era5_hourly"
    cookie_path = Path(tempfile.gettempdir()) / "thermal_earthdata_cookies.txt"

    # Filter to complexes that have a Landsat consensus water mask
    rows = [r for r in cplx_df.to_dict(orient="records") if str(r["pond_complex_id"]) in consensus]

    # Warm up the shared Earthdata cookie jar once before launching threads
    if rows:
        r0 = rows[0]
        try:
            lat0 = float(r0["pond_center_lat"]) if pd.notna(r0.get("pond_center_lat")) else float(r0["plant_latitude"])
            lon0 = float(r0["pond_center_lon"]) if pd.notna(r0.get("pond_center_lon")) else float(r0["plant_longitude"])
            warm_g = query_ecostress_granules_cmr(lat0, lon0, start_date="2024-06-01", end_date="2024-07-01")
            if warm_g:
                import rasterio
                with rasterio.Env(**_gdal_earthdata_env(cookie_path)):
                    with rasterio.open(warm_g[0]["urls"]["cloud"]) as _src:
                        _ = _src.crs
        except Exception:
            pass

    all_records: List[Dict[str, Any]] = []
    t0 = time.time()
    print(
        f"[ECOSTRESS Stage] Extracting diurnal 2018-2025 ECO_L2T_LSTE v002 scenes "
        f"(target {target_train_per_complex} train + {target_test_per_complex} test / complex, "
        f"<= {max_candidates_per_complex} candidates) for {len(rows)} complexes ({max_workers} workers)..."
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for r in rows:
            cid = str(r["pond_complex_id"])
            era_p = era_dir / f"{cid}_era5_hourly_2018_2025.parquet"
            futs[
                pool.submit(
                    _extract_complex_ecostress_scenes,
                    r,
                    consensus[cid],
                    scenes_root,
                    era_p,
                    cookie_path,
                    target_train_per_complex,
                    target_test_per_complex,
                    max_candidates_per_complex,
                    start_date,
                    end_date,
                )
            ] = cid
        done = 0
        for fut in as_completed(futs):
            recs = fut.result()
            all_records.extend(recs)
            done += 1
            if done % 5 == 0 or done == len(rows):
                acc_n = sum(1 for x in all_records if x["accepted"])
                print(
                    f"  ECOSTRESS progress: {done}/{len(rows)} complexes | "
                    f"accepted={acc_n}/{len(all_records)} candidates ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    scene_cat = pd.DataFrame(all_records).sort_values(["pond_complex_id", "datetime_utc"]).reset_index(drop=True)
    scene_cat_path = curated_dir / "ecostress_scene_catalog.csv"
    scene_cat.to_csv(scene_cat_path, index=False)

    # Match every accepted ECOSTRESS scene with ERA5 + EIA-860/923 + NRC + First-Law
    acc_df = scene_cat[scene_cat["accepted"]].copy()
    acc_df["dt_utc"] = pd.to_datetime(acc_df["datetime_utc"], format="ISO8601", utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    acc_df["report_month"] = acc_df["dt_utc"].dt.to_period("M").dt.to_timestamp()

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

    pid_to_cplx = dict(zip(ops_df["plant_id_eia"], ops_df["pond_complex_id"]))
    nrc_df["pond_complex_id"] = nrc_df["plant_id_eia"].map(pid_to_cplx)
    nrc_cplx_daily: Dict[str, Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]] = {}
    for cid, grp in nrc_df.dropna(subset=["pond_complex_id"]).groupby("pond_complex_id"):
        s = grp.groupby("date")["power_pct"].mean().sort_index().asfreq("1D").ffill().bfill()
        r3 = s.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32) / 100.0
        r7 = s.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32) / 100.0
        nrc_cplx_daily[str(cid)] = (s.index, r3, r7)

    cplx_meta = cplx_df.set_index("pond_complex_id")
    matched_parts: List[pd.DataFrame] = []
    for cid, grp in acc_df.groupby("pond_complex_id", sort=True):
        cid_s = str(cid)
        era_path = era_dir / f"{cid_s}_era5_hourly_2018_2025.parquet"
        if not era_path.exists():
            continue
        met_h = pd.read_parquet(era_path)
        ts_list = grp["dt_utc"].tolist()
        met_feat = extract_overpass_meteorology_features(met_h, ts_list).reset_index(drop=True)

        part = grp.reset_index(drop=True).copy()
        part = pd.concat([part, met_feat], axis=1)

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

        if cid_s in nrc_cplx_daily:
            n_idx, r3, r7 = nrc_cplx_daily[cid_s]
            pos = np.clip(n_idx.searchsorted(part["dt_utc"].dt.normalize()), 0, len(n_idx) - 1)
            p3 = r3[pos]
            p7 = r7[pos]
            part["nrc_power_3d_frac"] = p3
            part["nrc_power_7d_frac"] = p7
            member_ids = [int(x) for x in str(meta_r["member_plant_ids"]).split(";")]
            lic_mwth = sum(
                float(US_NUCLEAR_POND_PLANT_MAP[m]["licensed_mwth_total"])
                for m in member_ids
                if m in US_NUCLEAR_POND_PLANT_MAP
            )
            q_nuc_3d = lic_mwth * 0.67 * p3
            part["q_reject_effective_mwth"] = np.where(
                np.isfinite(q_nuc_3d) & (lic_mwth > 0),
                q_nuc_3d,
                part["complex_q_reject_mwth"].fillna(0.0),
            )
        else:
            part["nrc_power_3d_frac"] = np.nan
            part["nrc_power_7d_frac"] = np.nan
            part["q_reject_effective_mwth"] = part["complex_q_reject_mwth"].fillna(0.0)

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

    matched_df = pd.concat(matched_parts, ignore_index=True) if matched_parts else pd.DataFrame()
    if len(matched_df) > 0:
        # Apply uniform liquid-water + thin-cirrus ERA5 equilibrium QA screen across all scenes
        # (including previously cached scenes so catalog and matched table stay 100% consistent).
        cirrus_ok = (matched_df["water_median_c"] >= 0.5) & (
            matched_df["water_median_c"] >= (matched_df["T_eq_72h_C"] - 4.0)
        )
        rejected_pairs = set(
            zip(
                matched_df.loc[~cirrus_ok, "pond_complex_id"].astype(str).tolist(),
                matched_df.loc[~cirrus_ok, "item_id"].astype(str).tolist(),
            )
        )
        if rejected_pairs:
            rej_mask = [
                (str(c), str(i)) in rejected_pairs
                for c, i in zip(scene_cat["pond_complex_id"], scene_cat["item_id"])
            ]
            scene_cat.loc[rej_mask, "accepted"] = False
            scene_cat.loc[rej_mask, "reason"] = "cold_cirrus_or_ice_qa_screen"
            scene_cat.to_csv(scene_cat_path, index=False)
        matched_df = matched_df.loc[cirrus_ok].reset_index(drop=True)
    matched_path = curated_dir / "ecostress_overpass_matched.csv"
    matched_df.to_csv(matched_path, index=False)

    print(
        f"[ECOSTRESS Stage Complete] Archived {len(matched_df)} QA-verified ECOSTRESS scenes across "
        f"{matched_df['pond_complex_id'].nunique() if len(matched_df) else 0} CONUS complexes!\n"
        f"  Catalog: {scene_cat_path}\n"
        f"  Matched: {matched_path} ({len(matched_df)} rows)"
    )
    return scene_cat_path, matched_path
