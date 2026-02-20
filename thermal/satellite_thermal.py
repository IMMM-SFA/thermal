from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class MPCConfig:
    lat: float
    lon: float
    start_date: str
    end_date: str
    collection: str = "landsat-c2-l2"
    assets: Tuple[str, str] = ("lwir11", "qa_pixel")
    cloud_cover_max: float = 15.0
    resolution_m: int = 30
    patch_size: int = 64
    epsg: int = 3857
    max_scenes: int = 80
    cache_dir: str = "artifacts/satellite_cache"


@dataclass
class FrameMeta:
    item_id: str
    dt: datetime
    cloud_cover: Optional[float]
    cache_path: Optional[str]
    accepted: bool
    reason: str


THERMAL_ASSET_CANDIDATES: Tuple[str, ...] = (
    "lwir11",
    "ST_B10",
    "st_b10",
    "B10",
    "b10",
)
QA_ASSET_CANDIDATES: Tuple[str, ...] = ("qa_pixel", "QA_PIXEL")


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


def _landsat_to_celsius(raw_lwir11: np.ndarray) -> np.ndarray:
    kelvin = raw_lwir11.astype(np.float32) * 0.00341802 + 149.0
    return kelvin - 273.15


def _resolve_item_assets(item, thermal_candidates: Sequence[str], qa_candidates: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    keys = set(getattr(item, "assets", {}).keys())
    thermal = next((k for k in thermal_candidates if k in keys), None)
    qa = next((k for k in qa_candidates if k in keys), None)
    return thermal, qa


def _qa_clear_mask(qa_pixel: np.ndarray) -> np.ndarray:
    """
    Basic Landsat QA mask:
      bit 1: dilated cloud
      bit 2: cirrus
      bit 3: cloud
      bit 4: cloud shadow
      bit 5: snow
    """
    qa = qa_pixel.astype(np.uint16)
    bad = (
        ((qa >> 1) & 1)
        | ((qa >> 2) & 1)
        | ((qa >> 3) & 1)
        | ((qa >> 4) & 1)
        | ((qa >> 5) & 1)
    )
    return bad == 0


def _center_crop(arr: np.ndarray, patch_size: int) -> Optional[np.ndarray]:
    if arr.ndim != 2:
        return None
    h, w = arr.shape
    if h < patch_size or w < patch_size:
        return None
    y0 = (h - patch_size) // 2
    x0 = (w - patch_size) // 2
    return arr[y0 : y0 + patch_size, x0 : x0 + patch_size]


def _bounds_latlon(lat: float, lon: float, patch_size: int, resolution_m: int) -> List[float]:
    half_m = (patch_size * resolution_m) / 2.0
    dlat = half_m / 111_320.0
    dlon = half_m / (111_320.0 * np.cos(np.deg2rad(lat)))
    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


def query_mpc_items(config: MPCConfig):
    pc, pystac_client, _ = _require_mpc_deps()
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=pc.sign_inplace,
    )
    search = catalog.search(
        collections=[config.collection],
        bbox=_bounds_latlon(config.lat, config.lon, config.patch_size, config.resolution_m),
        datetime=f"{config.start_date}/{config.end_date}",
        query={"eo:cloud_cover": {"lt": config.cloud_cover_max}},
    )
    items = list(search.items())
    items = sorted(items, key=lambda it: it.datetime or datetime.min)
    return items[: config.max_scenes]


def extract_patch_for_item(config: MPCConfig, item) -> Tuple[Optional[np.ndarray], str]:
    _, _, stackstac = _require_mpc_deps()
    thermal_asset, qa_asset = _resolve_item_assets(item, THERMAL_ASSET_CANDIDATES, QA_ASSET_CANDIDATES)
    if thermal_asset is None:
        return None, "missing_thermal_asset"
    if qa_asset is None:
        return None, "missing_qa_asset"

    bounds = _bounds_latlon(config.lat, config.lon, config.patch_size, config.resolution_m)
    stack = stackstac.stack(
        [item],
        assets=[thermal_asset, qa_asset],
        epsg=config.epsg,
        resolution=config.resolution_m,
        bounds_latlon=bounds,
        chunksize=1024,
    )
    frame = stack.isel(time=0).compute()
    raw = frame.sel(band=thermal_asset).values
    qa = frame.sel(band=qa_asset).values

    temp_c = _landsat_to_celsius(raw)
    clear_mask = _qa_clear_mask(qa)
    clear_frac = float(clear_mask.mean())
    if clear_frac < 0.70:
        return None, f"low_clear_fraction:{clear_frac:.2f}"

    temp_c = np.where(clear_mask, temp_c, np.nan)
    patch = _center_crop(temp_c, config.patch_size)
    if patch is None:
        return None, "patch_too_small"
    if np.isnan(patch).mean() > 0.20:
        return None, "too_many_nan_pixels"

    fill = np.nanmedian(patch)
    patch = np.where(np.isnan(patch), fill, patch).astype(np.float32)
    return patch, "ok"


class SatelliteThermalDataset(Dataset):
    """
    Crash-safe bounded dataset:
      - caps item count,
      - caches accepted patches to disk,
      - records reject reasons.
    """

    def __init__(
        self,
        config: MPCConfig,
        use_cache: bool = True,
    ):
        self.config = config
        self.use_cache = use_cache
        self.cache_dir = Path(config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.items = query_mpc_items(config)
        self.meta: List[FrameMeta] = []
        self.valid_indices: List[int] = []
        self._index_items()

    def _cache_file(self, item_id: str) -> Path:
        return self.cache_dir / f"{item_id}_patch.npy"

    def _index_items(self):
        for idx, item in enumerate(self.items):
            item_id = str(getattr(item, "id", f"item_{idx}"))
            dt = getattr(item, "datetime", None) or datetime.min
            cloud_cover = getattr(item, "properties", {}).get("eo:cloud_cover", None)
            cache_path = self._cache_file(item_id)
            if self.use_cache and cache_path.exists():
                self.meta.append(
                    FrameMeta(item_id=item_id, dt=dt, cloud_cover=cloud_cover, cache_path=str(cache_path), accepted=True, reason="cached")
                )
                self.valid_indices.append(idx)
                continue

            try:
                patch, reason = extract_patch_for_item(self.config, item)
            except Exception as exc:
                patch, reason = None, f"extract_error:{type(exc).__name__}"
            accepted = patch is not None
            if accepted and self.use_cache:
                np.save(cache_path, patch)
            self.meta.append(
                FrameMeta(
                    item_id=item_id,
                    dt=dt,
                    cloud_cover=cloud_cover,
                    cache_path=str(cache_path) if accepted else None,
                    accepted=accepted,
                    reason=reason,
                )
            )
            if accepted:
                self.valid_indices.append(idx)

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        item_idx = self.valid_indices[idx]
        meta = self.meta[item_idx]
        if meta.cache_path:
            patch = np.load(meta.cache_path).astype(np.float32)
        else:
            patch, reason = extract_patch_for_item(self.config, self.items[item_idx])
            if patch is None:
                raise RuntimeError(f"Patch became invalid at fetch time: {reason}")
        return torch.from_numpy(patch).unsqueeze(0)

    def summary(self) -> Dict[str, int]:
        accepted = sum(1 for m in self.meta if m.accepted)
        rejected = len(self.meta) - accepted
        return {
            "total_items": len(self.meta),
            "accepted_items": accepted,
            "rejected_items": rejected,
        }


class SatelliteThermalSequenceDataset(Dataset):
    """
    Builds t->t+delta sequence pairs from accepted thermal frames.
    """

    def __init__(
        self,
        base_dataset: SatelliteThermalDataset,
        max_delta_days: int = 14,
    ):
        self.base = base_dataset
        self.max_delta_days = max_delta_days
        self.pairs: List[Tuple[int, int]] = []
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
                self.pairs.append((i, i + 1))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b = self.pairs[idx]
        x = self.base[a]
        y = self.base[b]
        return x, y


def time_block_split_indices(n: int, train_frac: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("Need at least 2 samples for split.")
    split = max(1, int(train_frac * n))
    split = min(split, n - 1)
    train_idx = np.arange(0, split)
    val_idx = np.arange(split, n)
    return train_idx, val_idx


def probe_satellite_pipeline(config: MPCConfig) -> Dict[str, int]:
    dataset = SatelliteThermalDataset(config=config, use_cache=True)
    summary = dataset.summary()
    summary["sequence_pairs"] = len(SatelliteThermalSequenceDataset(dataset))
    return summary
