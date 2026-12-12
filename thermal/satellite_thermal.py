from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from thermal.meteorology import extract_overpass_meteorology_features, fetch_era5_meteorology


@dataclass(frozen=True)
class CoolingLakeSite:
    name: str
    lat: float
    lon: float
    patch_size: int = 96
    resolution_m: int = 30
    rated_mw: float = 2000.0
    pond_area_m2: float = 8.0e6
    pond_depth_m: float = 3.5


# Verified Illinois nuclear cooling lakes with crisp 6-12 degC Landsat 8/9 thermal plumes
ILLINOIS_COOLING_LAKES: Dict[str, CoolingLakeSite] = {
    "Braidwood": CoolingLakeSite(
        name="Braidwood",
        lat=41.225,
        lon=-88.215,
        patch_size=96,
        resolution_m=30,
        rated_mw=2386.0,
        pond_area_m2=10.3e6,
        pond_depth_m=3.5,
    ),
    "LaSalle": CoolingLakeSite(
        name="LaSalle",
        lat=41.245,
        lon=-88.645,
        patch_size=96,
        resolution_m=30,
        rated_mw=2320.0,
        pond_area_m2=8.3e6,
        pond_depth_m=4.0,
    ),
    "Dresden": CoolingLakeSite(
        name="Dresden",
        lat=41.368,
        lon=-88.248,
        patch_size=96,
        resolution_m=30,
        rated_mw=1845.0,
        pond_area_m2=5.2e6,
        pond_depth_m=3.0,
    ),
    "Clinton": CoolingLakeSite(
        name="Clinton",
        lat=40.172,
        lon=-88.834,
        patch_size=96,
        resolution_m=30,
        rated_mw=1065.0,
        pond_area_m2=19.8e6,
        pond_depth_m=4.7,
    ),
}


def utm_epsg_from_latlon(lat: float, lon: float) -> int:
    """Compute exact WGS84 UTM zone EPSG code for true metric pixel spacing."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if lat >= 0.0 else (32700 + zone)


@dataclass
class MPCConfig:
    lat: float
    lon: float
    start_date: str
    end_date: str
    collection: str = "landsat-c2-l2"
    assets: Tuple[str, ...] = ("lwir11", "qa_pixel", "green", "swir16")
    platforms: Tuple[str, ...] = ("landsat-8", "landsat-9")
    cloud_cover_max: float = 20.0
    resolution_m: int = 30
    patch_size: int = 64
    epsg: Optional[int] = None  # None -> auto local UTM (avoids Web Mercator 1.33x distortion)
    max_scenes: int = 80
    min_water_fraction: float = 0.05
    cache_dir: str = "artifacts/satellite_cache_v2"

    def resolved_epsg(self) -> int:
        return int(self.epsg) if self.epsg is not None else utm_epsg_from_latlon(self.lat, self.lon)

    def config_hash(self) -> str:
        raw = (
            f"{self.lat:.5f}_{self.lon:.5f}_{self.patch_size}_{self.resolution_m}_"
            f"{self.resolved_epsg()}_{self.collection}_{','.join(self.platforms)}_v2"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


@dataclass
class FrameMeta:
    item_id: str
    dt: datetime
    cloud_cover: Optional[float]
    cache_path: Optional[str]
    accepted: bool
    reason: str
    water_fraction: float = 0.0
    water_temp_median_c: Optional[float] = None


THERMAL_ASSET_CANDIDATES: Tuple[str, ...] = ("lwir11", "ST_B10", "st_b10", "B10", "b10")
QA_ASSET_CANDIDATES: Tuple[str, ...] = ("qa_pixel", "QA_PIXEL")
GREEN_ASSET_CANDIDATES: Tuple[str, ...] = ("green", "SR_B3", "sr_b3")
SWIR16_ASSET_CANDIDATES: Tuple[str, ...] = ("swir16", "SR_B6", "sr_b6")


def _require_mpc_deps():
    try:
        import planetary_computer as pc
        import pystac_client
        import stackstac
    except Exception as exc:  # pragma: no cover - runtime dependency gate
        raise ImportError(
            "Missing MPC dependencies. Install: pystac-client planetary-computer stackstac xarray dask rioxarray"
        ) from exc
    return pc, pystac_client, stackstac


def landsat_dn_to_celsius(raw_lwir11: np.ndarray, already_kelvin: Optional[bool] = None) -> np.ndarray:
    """
    Convert Landsat Collection 2 Level-2 thermal band (`lwir11` / `ST_B10`) to degrees Celsius.

    Explicitly prevents the double-scaling bug where `stackstac(..., rescale=True)` already
    returns Kelvin (~240-360 K) and re-applying `0.00341802 * x + 149` crushes values to -123 C.
    DN == 0 (Landsat nodata fill) is converted to NaN.
    """
    arr = np.asarray(raw_lwir11, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out

    valid_vals = arr[valid]
    if already_kelvin is None:
        # Raw Collection 2 ST_B10 DN values for -50 C .. +90 C lie in [21,700 .. 62,700].
        # Rescaled Kelvin values lie in [220 .. 365].
        med = float(np.median(valid_vals))
        already_kelvin = 180.0 <= med <= 400.0

    if already_kelvin:
        out[valid] = valid_vals - 273.15
    else:
        kelvin = valid_vals * 0.00341802 + 149.0
        out[valid] = kelvin - 273.15

    # Reject physically impossible water/land radiometric artifacts
    out = np.where((out >= -40.0) & (out <= 80.0), out, np.nan).astype(np.float32)
    return out


# Backward-compatible helper alias
_landsat_to_celsius = landsat_dn_to_celsius


def _resolve_item_assets(
    item,
    thermal_candidates: Sequence[str] = THERMAL_ASSET_CANDIDATES,
    qa_candidates: Sequence[str] = QA_ASSET_CANDIDATES,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    keys = set(getattr(item, "assets", {}).keys())
    thermal = next((k for k in thermal_candidates if k in keys), None)
    qa = next((k for k in qa_candidates if k in keys), None)
    green = next((k for k in GREEN_ASSET_CANDIDATES if k in keys), None)
    swir = next((k for k in SWIR16_ASSET_CANDIDATES if k in keys), None)
    return thermal, qa, green, swir


def qa_clear_and_water_masks(qa_pixel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decode Landsat Collection 2 QA_PIXEL bitmask safely (handling NaNs explicitly!):
      bit 0: Fill
      bit 1: Dilated cloud
      bit 2: Cirrus
      bit 3: Cloud
      bit 4: Cloud shadow
      bit 5: Snow
      bit 7: Water
    Returns (clear_mask, water_mask) as boolean arrays.
    """
    arr = np.asarray(qa_pixel, dtype=np.float64)
    finite = np.isfinite(arr) & (arr > 0)
    qa = np.where(finite, arr, 1.0).astype(np.uint16)  # NaN/0 -> Bit 0 Fill = bad
    bad = (
        ((qa >> 0) & 1)
        | ((qa >> 1) & 1)
        | ((qa >> 2) & 1)
        | ((qa >> 3) & 1)
        | ((qa >> 4) & 1)
        | ((qa >> 5) & 1)
    )
    clear_mask = finite & (bad == 0)
    water_mask = finite & (((qa >> 7) & 1) == 1)
    return clear_mask, water_mask


def _qa_clear_mask(qa_pixel: np.ndarray) -> np.ndarray:
    clear, _ = qa_clear_and_water_masks(qa_pixel)
    return clear


def _center_crop(arr: np.ndarray, patch_size: int) -> Optional[np.ndarray]:
    if arr.ndim != 2:
        return None
    h, w = arr.shape
    if h < patch_size or w < patch_size:
        return None
    y0 = (h - patch_size) // 2
    x0 = (w - patch_size) // 2
    return arr[y0 : y0 + patch_size, x0 : x0 + patch_size]


def _bounds_latlon(lat: float, lon: float, patch_size: int, resolution_m: int, pad_pixels: int = 4) -> List[float]:
    half_m = ((patch_size + 2 * pad_pixels) * resolution_m) / 2.0
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * math.cos(math.radians(lat)))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


def _point_in_ring(lon: float, lat: float, ring: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(ring[i][0]), float(ring[i][1])
        xj, yj = float(ring[j][0]), float(ring[j][1])
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def item_covers_bounds(item: object, bounds: Sequence[float]) -> bool:
    """
    Check whether a STAC item's GeoJSON swath footprint polygon strictly covers the
    center and 4 corners of `bounds = [min_lon, min_lat, max_lon, max_lat]`.
    Eliminates WRS-2 adjacent swath-edge grazing scenes before any COG network I/O!
    """
    geom = getattr(item, "geometry", None)
    if not isinstance(geom, dict):
        return True
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return True
    if gtype == "Polygon":
        rings = [coords[0]]
    elif gtype == "MultiPolygon":
        rings = [poly[0] for poly in coords if poly]
    else:
        return True

    min_lon, min_lat, max_lon, max_lat = [float(v) for v in bounds]
    cx, cy = 0.5 * (min_lon + max_lon), 0.5 * (min_lat + max_lat)
    # Test center + 4 inset corners (inset 10% so slight swath tilt doesn't drop good scenes)
    dx = 0.4 * (max_lon - min_lon)
    dy = 0.4 * (max_lat - min_lat)
    pts = [(cx, cy), (cx - dx, cy - dy), (cx + dx, cy - dy), (cx - dx, cy + dy), (cx + dx, cy + dy)]
    return all(any(_point_in_ring(px, py, ring) for ring in rings) for px, py in pts)


def select_stratified_items(items: Sequence[object], max_scenes: int) -> List[object]:
    """
    Select up to `max_scenes` STAC items distributed evenly across (year, quarter)
    buckets, prioritizing lowest cloud cover within each bucket and ensuring every
    year & season in the study window is represented (avoiding chronological early
    truncation in sunny southwestern/southern states).
    """
    ordered = sorted(items, key=lambda it: getattr(it, "datetime", None) or datetime.min)
    if len(ordered) <= max_scenes:
        return list(ordered)

    buckets: Dict[Tuple[int, int], List[object]] = {}
    for it in ordered:
        dt = getattr(it, "datetime", None) or datetime.min
        key = (dt.year, (dt.month - 1) // 3)
        buckets.setdefault(key, []).append(it)

    # Sort items inside each (year, quarter) bucket by ascending cloud cover
    for key in buckets:
        buckets[key].sort(
            key=lambda it: float((getattr(it, "properties", {}) or {}).get("eo:cloud_cover", 50.0))
        )

    selected: List[object] = []
    bucket_keys = sorted(buckets.keys())
    round_idx = 0
    while len(selected) < max_scenes:
        added_any = False
        for key in bucket_keys:
            if round_idx < len(buckets[key]):
                selected.append(buckets[key][round_idx])
                added_any = True
                if len(selected) >= max_scenes:
                    break
        if not added_any:
            break
        round_idx += 1

    return sorted(selected, key=lambda it: getattr(it, "datetime", None) or datetime.min)


def query_mpc_items(config: MPCConfig, stratified: bool = False):
    pc, pystac_client, _ = _require_mpc_deps()
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    query: Dict[str, object] = {"eo:cloud_cover": {"lt": config.cloud_cover_max}}
    if config.platforms:
        query["platform"] = {"in": list(config.platforms)}
    bounds = _bounds_latlon(config.lat, config.lon, config.patch_size, config.resolution_m)
    search = catalog.search(
        collections=[config.collection],
        bbox=bounds,
        datetime=f"{config.start_date}/{config.end_date}",
        query=query,
    )
    items = list(search.items())
    if stratified:
        covered = [it for it in items if item_covers_bounds(it, bounds)]
        if len(covered) >= 4:
            items = covered
    items = sorted(items, key=lambda it: it.datetime or datetime.min)
    if stratified:
        return select_stratified_items(items, config.max_scenes)
    return items[: config.max_scenes]


def extract_patch_for_item(
    config: MPCConfig,
    item,
) -> Tuple[Optional[Dict[str, np.ndarray]], str]:
    """
    Extract a physically calibrated, UTM-projected thermal patch + water/clear masks
    for a single Landsat 8/9 Collection 2 Level-2 STAC item.
    """
    _, _, stackstac = _require_mpc_deps()
    thermal_asset, qa_asset, green_asset, swir_asset = _resolve_item_assets(item)
    if thermal_asset is None:
        return None, "missing_thermal_asset"
    if qa_asset is None:
        return None, "missing_qa_asset"

    assets = [thermal_asset, qa_asset]
    if green_asset and swir_asset:
        assets.extend([green_asset, swir_asset])

    bounds = _bounds_latlon(config.lat, config.lon, config.patch_size, config.resolution_m)
    # rescale=False keeps raw uint16 DN for both lwir11 and qa_pixel (no float corruption!)
    stack = stackstac.stack(
        [item],
        assets=assets,
        epsg=config.resolved_epsg(),
        resolution=config.resolution_m,
        bounds_latlon=bounds,
        rescale=False,
        chunksize=1024,
    )
    frame = stack.isel(time=0).compute(scheduler="synchronous")
    raw = frame.sel(band=thermal_asset).values
    qa = frame.sel(band=qa_asset).values

    temp_c = landsat_dn_to_celsius(raw, already_kelvin=False)
    clear_mask, water_qa = qa_clear_and_water_masks(qa)

    # Fuse QA bit 7 with optical MNDWI when green & swir16 are present
    if green_asset and swir_asset:
        g = frame.sel(band=green_asset).values.astype(np.float32) * 0.0000275 - 0.2
        sw = frame.sel(band=swir_asset).values.astype(np.float32) * 0.0000275 - 0.2
        mndwi = (g - sw) / np.where(np.abs(g + sw) > 1e-5, g + sw, np.nan)
        water_mask = water_qa | (np.isfinite(mndwi) & (mndwi > 0.05))
    else:
        mndwi = np.zeros_like(temp_c, dtype=np.float32)
        water_mask = water_qa

    temp_crop = _center_crop(temp_c, config.patch_size)
    clear_crop = _center_crop(clear_mask, config.patch_size)
    water_crop = _center_crop(water_mask, config.patch_size)
    mndwi_crop = _center_crop(mndwi, config.patch_size)
    if temp_crop is None or clear_crop is None or water_crop is None or mndwi_crop is None:
        return None, "patch_too_small"

    valid_clear = clear_crop & np.isfinite(temp_crop)
    clear_frac = float(valid_clear.mean())
    if clear_frac < 0.70:
        return None, f"low_clear_fraction:{clear_frac:.2f}"

    valid_water = water_crop & valid_clear
    water_frac = float(valid_water.mean())
    if water_frac < config.min_water_fraction:
        return None, f"low_water_fraction:{water_frac:.3f}"

    water_vals = temp_crop[valid_water]
    if float(np.nanmin(water_vals)) < -5.0 or float(np.nanmax(water_vals)) > 65.0:
        return None, "unphysical_water_temp"

    # Fill masked non-clear pixels with water-or-scene median for smooth tensor inputs,
    # while preserving exact boolean masks so losses & intake metrics evaluate WATER ONLY!
    fill_val = float(np.nanmedian(temp_crop[valid_clear]))
    temp_filled = np.where(valid_clear, temp_crop, fill_val).astype(np.float32)

    return {
        "temp_c": temp_filled,
        "water_mask": valid_water.astype(np.bool_),
        "clear_mask": valid_clear.astype(np.bool_),
        "mndwi": np.nan_to_num(mndwi_crop, nan=0.0).astype(np.float32),
    }, "ok"


class SatelliteThermalDataset(Dataset):
    """
    Crash-safe, versioned, water-masked Landsat 8/9 thermal dataset.
    Caches `{temp_c, water_mask, clear_mask, mndwi}` per item with a config hash
    so stale or cross-site caches never collide.
    """

    def __init__(
        self,
        config: MPCConfig,
        use_cache: bool = True,
        offline_only: bool = False,
    ):
        self.config = config
        self.use_cache = use_cache
        self.cfg_hash = config.config_hash()
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.meta: List[FrameMeta] = []
        self.valid_indices: List[int] = []
        self.items = [] if offline_only else query_mpc_items(config)
        if offline_only:
            self._load_offline_cache()
        else:
            self._index_items()

    def _cache_file(self, item_id: str) -> Path:
        return self.cache_dir / f"{item_id}_{self.cfg_hash}_v2.npz"

    def _load_offline_cache(self):
        for p in sorted(self.cache_dir.glob(f"*_{self.cfg_hash}_v2.npz")):
            data = np.load(p, allow_pickle=False)
            dt_str = str(data["dt_iso"].item()) if "dt_iso" in data else "1970-01-01T00:00:00"
            dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
            water = data["water_mask"].astype(bool)
            temp = data["temp_c"].astype(np.float32)
            idx = len(self.meta)
            self.meta.append(
                FrameMeta(
                    item_id=p.stem.replace(f"_{self.cfg_hash}_v2", ""),
                    dt=dt,
                    cloud_cover=None,
                    cache_path=str(p),
                    accepted=True,
                    reason="offline_cached",
                    water_fraction=float(water.mean()),
                    water_temp_median_c=float(np.median(temp[water])) if water.any() else None,
                )
            )
            self.valid_indices.append(idx)

    def _index_items(self):
        for idx, item in enumerate(self.items):
            item_id = str(getattr(item, "id", f"item_{idx}"))
            dt = getattr(item, "datetime", None) or datetime.min
            cloud_cover = getattr(item, "properties", {}).get("eo:cloud_cover", None)
            cache_path = self._cache_file(item_id)
            if self.use_cache and cache_path.exists():
                data = np.load(cache_path, allow_pickle=False)
                water = data["water_mask"].astype(bool)
                temp = data["temp_c"].astype(np.float32)
                self.meta.append(
                    FrameMeta(
                        item_id=item_id,
                        dt=dt,
                        cloud_cover=cloud_cover,
                        cache_path=str(cache_path),
                        accepted=True,
                        reason="cached",
                        water_fraction=float(water.mean()),
                        water_temp_median_c=float(np.median(temp[water])) if water.any() else None,
                    )
                )
                self.valid_indices.append(idx)
                continue

            try:
                bundle, reason = extract_patch_for_item(self.config, item)
            except Exception as exc:
                bundle, reason = None, f"extract_error:{type(exc).__name__}"

            accepted = bundle is not None
            water_frac = 0.0
            water_med = None
            if accepted and bundle is not None:
                water = bundle["water_mask"]
                temp = bundle["temp_c"]
                water_frac = float(water.mean())
                water_med = float(np.median(temp[water])) if water.any() else None
                if self.use_cache:
                    np.savez_compressed(
                        cache_path,
                        temp_c=temp,
                        water_mask=water,
                        clear_mask=bundle["clear_mask"],
                        mndwi=bundle["mndwi"],
                        dt_iso=np.array(dt.isoformat()),
                    )

            self.meta.append(
                FrameMeta(
                    item_id=item_id,
                    dt=dt,
                    cloud_cover=cloud_cover,
                    cache_path=str(cache_path) if (accepted and self.use_cache) else None,
                    accepted=accepted,
                    reason=reason,
                    water_fraction=water_frac,
                    water_temp_median_c=water_med,
                )
            )
            if accepted:
                self.valid_indices.append(idx)

    def __len__(self) -> int:
        return len(self.valid_indices)

    def get_frame_dict(self, idx: int) -> Dict[str, object]:
        item_idx = self.valid_indices[idx]
        meta = self.meta[item_idx]
        if meta.cache_path and Path(meta.cache_path).exists():
            data = np.load(meta.cache_path, allow_pickle=False)
            temp_c = data["temp_c"].astype(np.float32)
            water_mask = data["water_mask"].astype(bool)
            clear_mask = data["clear_mask"].astype(bool)
        else:
            bundle, reason = extract_patch_for_item(self.config, self.items[item_idx])
            if bundle is None:
                raise RuntimeError(f"Patch became invalid at fetch time: {reason}")
            temp_c = bundle["temp_c"]
            water_mask = bundle["water_mask"]
            clear_mask = bundle["clear_mask"]

        return {
            "item_id": meta.item_id,
            "dt": meta.dt,
            "temp_c": torch.from_numpy(temp_c).unsqueeze(0),
            "water_mask": torch.from_numpy(water_mask).unsqueeze(0),
            "clear_mask": torch.from_numpy(clear_mask).unsqueeze(0),
        }

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.get_frame_dict(idx)["temp_c"]  # type: ignore[return-value]

    def consensus_water_mask(self, min_freq: float = 0.5) -> np.ndarray:
        """Compute persistent water mask across all accepted frames in this lake."""
        if len(self) == 0:
            raise ValueError("Dataset is empty.")
        acc = None
        for i in range(len(self)):
            w = self.get_frame_dict(i)["water_mask"].squeeze(0).numpy().astype(np.float32)  # type: ignore[union-attr]
            acc = w if acc is None else (acc + w)
        return (acc / len(self)) >= min_freq

    def summary(self) -> Dict[str, object]:
        accepted = [m for m in self.meta if m.accepted]
        rejected = len(self.meta) - len(accepted)
        meds = [m.water_temp_median_c for m in accepted if m.water_temp_median_c is not None]
        return {
            "total_items": len(self.meta),
            "accepted_items": len(accepted),
            "rejected_items": rejected,
            "mean_water_fraction": float(np.mean([m.water_fraction for m in accepted])) if accepted else 0.0,
            "water_temp_min_c": float(np.min(meds)) if meds else None,
            "water_temp_max_c": float(np.max(meds)) if meds else None,
        }


class SatelliteThermalSequenceDataset(Dataset):
    """
    Builds t -> t+delta sequence pairs from accepted thermal frames (used to benchmark
    and diagnose unforced satellite-to-satellite autoregression).
    """

    def __init__(
        self,
        base_dataset: SatelliteThermalDataset,
        max_delta_days: int = 16,
    ):
        self.base = base_dataset
        self.max_delta_days = max_delta_days
        self.pairs: List[Tuple[int, int, int]] = []
        self._build_pairs()

    def _build_pairs(self):
        valid = self.base.valid_indices
        for i in range(len(valid) - 1):
            ia = valid[i]
            ib = valid[i + 1]
            dta = self.base.meta[ia].dt
            dtb = self.base.meta[ib].dt
            delta_days = (dtb - dta).days
            if 0 < delta_days <= self.max_delta_days:
                self.pairs.append((i, i + 1, delta_days))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b, _ = self.pairs[idx]
        return self.base[a], self.base[b]

    def get_pair_with_masks(self, idx: int) -> Dict[str, object]:
        a, b, delta_days = self.pairs[idx]
        fa = self.base.get_frame_dict(a)
        fb = self.base.get_frame_dict(b)
        return {
            "x": fa["temp_c"],
            "y": fb["temp_c"],
            "water_mask": fb["water_mask"],
            "delta_days": delta_days,
            "dt_x": fa["dt"],
            "dt_y": fb["dt"],
        }


def compute_shore_distance_map(water_mask: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy approximate Euclidean distance inside water from the nearest shoreline
    (normalized to [0, 1]), without requiring SciPy.
    """
    mask = water_mask.astype(bool)
    h, w = mask.shape
    dist = np.where(mask, float(h + w), 0.0).astype(np.float32)
    # 2-pass Chamfer distance transform
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            d = dist[y, x]
            if y > 0:
                d = min(d, dist[y - 1, x] + 1.0)
            if x > 0:
                d = min(d, dist[y, x - 1] + 1.0)
            if y > 0 and x > 0:
                d = min(d, dist[y - 1, x - 1] + 1.4142)
            if y > 0 and x + 1 < w:
                d = min(d, dist[y - 1, x + 1] + 1.4142)
            dist[y, x] = d
    for y in range(h - 1, -1, -1):
        for x in range(w - 1, -1, -1):
            if not mask[y, x]:
                continue
            d = dist[y, x]
            if y + 1 < h:
                d = min(d, dist[y + 1, x] + 1.0)
            if x + 1 < w:
                d = min(d, dist[y, x + 1] + 1.0)
            if y + 1 < h and x + 1 < w:
                d = min(d, dist[y + 1, x + 1] + 1.4142)
            if y + 1 < h and x > 0:
                d = min(d, dist[y + 1, x - 1] + 1.4142)
            dist[y, x] = d
    max_d = float(dist.max())
    return (dist / max_d) if max_d > 0 else dist


class WeatherForcedSatelliteDataset(Dataset):
    """
    Reframed 2D cooling-pond dataset: pairs EVERY valid Landsat 8/9 scene with:
      - static pond geometry (water mask, shore distance, normalized spatial anomaly prior fit on train only)
      - timestamp-matched + rolling 24h/72h/168h ERA5 meteorology (T_air, T_wb, T_eq, K_s, SW, wind, DOY)
      - optional 2D PDE physics prior field T_phys(x, y, t)
    Target: calibrated 30 m water-surface temperature T_landsat(x, y, t) + water mask.
    """

    def __init__(
        self,
        base_dataset: SatelliteThermalDataset,
        met_hourly_df: Optional[pd.DataFrame] = None,
        physics_prior_fields: Optional[np.ndarray] = None,
        met_cache_dir: str = "artifacts/met_cache",
    ):
        self.base = base_dataset
        if len(base_dataset) == 0:
            raise ValueError("Base SatelliteThermalDataset has no accepted scenes.")

        self.frames = [base_dataset.get_frame_dict(i) for i in range(len(base_dataset))]
        self.timestamps = [pd.Timestamp(f["dt"]) for f in self.frames]
        self.consensus_mask = base_dataset.consensus_water_mask(min_freq=0.4)
        self.shore_dist = compute_shore_distance_map(self.consensus_mask)

        if met_hourly_df is None:
            start_pad = (min(self.timestamps) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            end_pad = (max(self.timestamps) + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            met_hourly_df = fetch_era5_meteorology(
                lat=base_dataset.config.lat,
                lon=base_dataset.config.lon,
                start_date=start_pad,
                end_date=end_pad,
                freq="1h",
                cache_dir=met_cache_dir,
                use_cache=True,
            )
        self.met_features_df = extract_overpass_meteorology_features(met_hourly_df, self.timestamps)
        self.met_features = self.met_features_df.to_numpy(dtype=np.float32)
        self.feature_names = list(self.met_features_df.columns)
        self.physics_prior_fields = physics_prior_fields  # optional (N, H, W) float32

    def compute_train_plume_template(self, train_indices: Sequence[int]) -> np.ndarray:
        """
        Compute mean spatial thermal anomaly relative to scene median water temp
        STRICTLY from `train_indices` (zero validation/test leakage!).
        Reveals the lake's fixed outfall-to-intake thermal geometry.
        """
        anoms = []
        for idx in train_indices:
            f = self.frames[int(idx)]
            temp = f["temp_c"].squeeze(0).numpy()  # type: ignore[union-attr]
            w = f["water_mask"].squeeze(0).numpy().astype(bool)  # type: ignore[union-attr]
            med = float(np.median(temp[w])) if w.any() else float(np.median(temp))
            anoms.append(np.where(w, temp - med, 0.0))
        template = np.mean(anoms, axis=0).astype(np.float32)
        return np.where(self.consensus_mask, template, 0.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        f = self.frames[idx]
        item = {
            "temp_c": f["temp_c"],  # (1, H, W)
            "water_mask": f["water_mask"],  # (1, H, W) bool
            "consensus_mask": torch.from_numpy(self.consensus_mask.astype(np.float32)).unsqueeze(0),
            "shore_dist": torch.from_numpy(self.shore_dist).unsqueeze(0),
            "met_vec": torch.from_numpy(self.met_features[idx]),
        }
        if self.physics_prior_fields is not None:
            item["physics_prior"] = torch.from_numpy(self.physics_prior_fields[idx]).unsqueeze(0)
        return item


def time_block_split_indices(n: int, train_frac: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("Need at least 2 samples for split.")
    split = max(1, int(train_frac * n))
    split = min(split, n - 1)
    train_idx = np.arange(0, split)
    val_idx = np.arange(split, n)
    return train_idx, val_idx


def probe_satellite_pipeline(config: MPCConfig) -> Dict[str, object]:
    dataset = SatelliteThermalDataset(config=config, use_cache=True)
    summary = dataset.summary()
    summary["sequence_pairs"] = len(SatelliteThermalSequenceDataset(dataset))
    return summary
