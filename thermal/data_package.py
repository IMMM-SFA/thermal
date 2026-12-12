"""Build, verify, and unpack the FAIR CONUS Cooling-Pond Data Package.

Assembles the full self-contained archive (curated tables in ``data/conus_cooling_ponds/``,
verbatim raw satellite/meteorology/operational files in ``data/archive/raw/``, and pretrained
``ThermalPondOperator`` v2 checkpoints in ``thermal/checkpoints/``) alongside Frictionless
``datapackage.json``, ``SHA256SUMS.txt``, and a standalone ``README.md`` ready for upload to
DOE MSD-LIVE, Zenodo, or institutional data repositories.

Usage::

    # Build full FAIR archive into artifacts/data_package/
    python -m thermal.data_package --build

    # Cryptographically verify every member inside the built tarball
    python -m thermal.data_package --verify-archive \\
        artifacts/data_package/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz

    # Unpack into a fresh thermal checkout and verify SHA-256 sums
    python -m thermal.data_package --unpack \\
        conus_cooling_ponds_fair_archive_v1.2.0.tar.gz --target-dir /path/to/thermal
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURATED_DIR = REPO_ROOT / "data" / "conus_cooling_ponds"
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "archive" / "raw"
DEFAULT_CKPT_DIR = REPO_ROOT / "thermal" / "checkpoints"
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts" / "data_package"

RAW_GROUP_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "pudl_v2026.11.0": {
        "format": "parquet",
        "description": (
            "Verbatim Catalyst Cooperative PUDL v2026.11.0 Parquet tables for U.S. EIA-860 "
            "and EIA-923 (cooling equipment, monthly operations, nuclear generation/fuel, "
            "boiler-cooling/generator associations, and EPA-EIA crosswalk)."
        ),
    },
    "nrc_reactor_status": {
        "format": "txt",
        "description": (
            "Verbatim annual U.S. NRC Power Reactor Status text reports (2018-2025) "
            "providing daily % licensed thermal power for all 10 nuclear cooling-pond stations."
        ),
    },
    "era5_hourly": {
        "format": "parquet",
        "description": (
            "Hourly ECMWF ERA5 reanalysis meteorology (2018-2025, 6.6M station-hours across "
            "94 cooling-pond complexes) with derived Stull wet-bulb and Edinger K_s / T_eq."
        ),
    },
    "epacems_hourly": {
        "format": "parquet",
        "description": (
            "Hourly U.S. EPA CAMD CEMS unit-level heat input, gross load, steam load, and "
            "operating time (2018-2025, 19.67M unit-hours across 84 complexes / 90 plants / "
            "320 units) filtered from PUDL v2026.11.0 core_epacems__hourly_emissions."
        ),
    },
    "landsat_discovery": {
        "format": "npz",
        "description": (
            "Median multi-year Landsat 8/9 Collection 2 optical water-mask discovery patches "
            "used to verify pond centroids, open-water surface areas, and EIA-860 area audits."
        ),
    },
    "landsat_scenes": {
        "format": "npz",
        "description": (
            "2,603 QA-verified 64x64 UTM Landsat 8/9 Collection 2 Level-2 thermal patches "
            "(ST_B10 surface temperature in degC, binary water mask, metadata) plus per-complex "
            "consensus masks/caches across 93 complexes (2,697 total .npz files)."
        ),
    },
    "ecostress_scenes": {
        "format": "npz",
        "description": (
            "1,369 QA-verified diurnal 64x64 UTM NASA/JPL ECOSTRESS Collection 2 "
            "(ECO_L2T_LSTE v002) patches co-registered onto each complex's exact Landsat grid "
            "across all four 6-hour local-solar-time windows plus cached candidate masks across "
            "89 complexes (1,696 total .npz files)."
        ),
    },
}

CURATED_DESCRIPTIONS: dict[str, str] = {
    "plant_catalog.csv": "Audited catalog of 99 CONUS cooling-pond power plants (88 active, 11 retired, 2018-2025).",
    "pond_complexes.csv": "94 physical cooling-pond complexes (<=5 km spatial clusters) with Landsat-reconciled areas and UTM grids.",
    "eia923_monthly_operations.csv": "Monthly EIA-923 generation, fuel, condenser heat rejection, and Schedule 8D intake/discharge temperatures (2018-2025).",
    "nrc_daily_reactor_power.csv": "Daily U.S. NRC % licensed core thermal power across all 10 U.S. nuclear cooling-pond stations (2018-2025).",
    "era5_monthly_climatology.csv": "Monthly ERA5 meteorology and Edinger surface heat-exchange climatology for all 94 complexes.",
    "landsat_scene_catalog.csv": "Complete Microsoft Planetary Computer STAC manifest of all 3,008 queried Landsat 8/9 scenes (2,603 accepted).",
    "overpass_matched_dataset.csv": "Analysis-ready scene table pairing 2,603 Landsat scenes with rolling ERA5/Edinger forcing, NRC/EIA heat rejection, and First-Law anchor.",
    "ecostress_scene_catalog.csv": "NASA LP DAAC CMR manifest of all 4,536 diurnal-stratified ECOSTRESS v002 candidates (1,369 accepted).",
    "ecostress_overpass_matched.csv": "Analysis-ready diurnal scene table pairing 1,369 ECOSTRESS scenes with local solar hour, ERA5/Edinger forcing, and First-Law anchor.",
    "cems_unit_pond_mapping.csv": "Audited unit-level mapping of 320 EPA CAMD units across 84 complexes (245 pond-linked; 48 GT peakers and 27 tower-only boilers excluded).",
    "cems_complex_coverage.csv": "Per-complex EPA CAMD CEMS coverage, unit-hours, and monthly CEMS-vs-EIA-923 fuel reconciliation metrics.",
    "cems_overpass_hourly_features.csv": "Strictly causal hourly CEMS heat-rejection features (1h/24h/72h/168h and pond thermal relaxation tau) for all 3,972 Landsat + ECOSTRESS scenes.",
    "conus_study_results.json": "Complete machine-readable benchmark and validation results for Experiments A through H.",
    "DATA_PROVENANCE.json": "Cryptographic SHA-256 provenance manifest for all curated datasets and raw archive groups.",
    "DATA_DICTIONARY.md": "Column-level data dictionary describing all curated tabular schemas.",
    "README.md": "Overview of the curated CONUS cooling-pond archive.",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def verify_local_archive_integrity(
    curated_dir: Path = DEFAULT_CURATED_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> dict[str, Any]:
    """Verify local curated and raw files against ``DATA_PROVENANCE.json`` before packaging."""
    prov_path = curated_dir / "DATA_PROVENANCE.json"
    if not prov_path.exists():
        raise FileNotFoundError(f"Missing provenance manifest: {prov_path}")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    # 1. Verify all curated CSV SHA-256 entries
    curated_checked = 0
    for entry in prov.get("curated_datasets", []):
        fp = curated_dir / entry["filename"]
        if not fp.exists():
            raise FileNotFoundError(f"Missing curated dataset listed in provenance: {fp}")
        actual = sha256_file(fp)
        if actual != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for curated file {fp.name}: "
                f"expected {entry['sha256']}, got {actual}"
            )
        curated_checked += 1

    # 2. Verify raw archive groups exist and match expected counts & checksums (where listed)
    raw_checked = 0
    raw_total_bytes = 0
    raw_group_stats: dict[str, dict[str, Any]] = {}
    for group_name, inv in prov.get("raw_archive_inventory", {}).items():
        gdir = raw_dir / group_name
        if not gdir.exists():
            raise FileNotFoundError(f"Missing raw archive group directory: {gdir}")
        actual_files = sorted(p for p in gdir.rglob("*") if p.is_file())
        if len(actual_files) != int(inv["file_count"]):
            raise ValueError(
                f"File count mismatch in {group_name}: "
                f"provenance={inv['file_count']}, disk={len(actual_files)}"
            )
        actual_bytes = sum(p.stat().st_size for p in actual_files)
        if actual_bytes != int(inv["total_bytes"]):
            raise ValueError(
                f"Byte size mismatch in {group_name}: "
                f"provenance={inv['total_bytes']}, disk={actual_bytes}"
            )
        # Verify per-file checksums for groups that record individual digests
        for fentry in inv.get("files", []):
            fname = fentry.get("filename") or fentry["relpath"]
            rfp = gdir / fname
            if not rfp.exists():
                raise FileNotFoundError(f"Missing raw file in {group_name}: {rfp}")
            if sha256_file(rfp) != fentry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for raw file: {rfp}")
        raw_checked += len(actual_files)
        raw_total_bytes += actual_bytes
        raw_group_stats[group_name] = {
            "file_count": len(actual_files),
            "total_bytes": actual_bytes,
            "total_mb": round(actual_bytes / (1024 * 1024), 2),
        }

    # 3. Verify pretrained checkpoints exist
    ckpts = sorted(p for p in ckpt_dir.glob("*.pt") if p.is_file())
    if len(ckpts) < 4:
        raise FileNotFoundError(
            f"Expected at least 4 pretrained checkpoints in {ckpt_dir}, found {len(ckpts)}"
        )

    return {
        "schema_version": prov["schema_version"],
        "curated_verified": curated_checked,
        "raw_files_verified": raw_checked,
        "raw_total_bytes": raw_total_bytes,
        "raw_groups": raw_group_stats,
        "checkpoints_found": [p.name for p in ckpts],
    }


def _inspect_checkpoint_meta(path: Path) -> dict[str, Any]:
    """Read lightweight metadata from a PyTorch checkpoint without importing heavy deps if avoidable."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    n_params = int(sum(t.numel() for t in ckpt.get("state_dict", {}).values()))
    return {
        "model_class": ckpt.get("model_class", "ThermalPondOperator"),
        "n_params": n_params,
        "in_channels": int(cfg.get("in_channels", 0)),
        "forcing_dim": int(cfg.get("forcing_dim", 0)),
        "sensors": list(ckpt.get("sensors", [])),
        "operational_forcing": list(ckpt.get("operational_forcing", [])),
        "n_train_scenes": int(ckpt.get("n_train_scenes", 0)),
        "n_test_scenes": int(ckpt.get("n_test_scenes", 0)),
    }


def collect_package_files(
    curated_dir: Path = DEFAULT_CURATED_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
) -> list[tuple[str, Path]]:
    """Return sorted ``(archive_relpath, abs_path)`` pairs for the complete FAIR package."""
    pairs: list[tuple[str, Path]] = []

    for fp in sorted(p for p in curated_dir.rglob("*") if p.is_file()):
        rel = Path("data/conus_cooling_ponds") / fp.relative_to(curated_dir)
        pairs.append((rel.as_posix(), fp))

    for fp in sorted(p for p in raw_dir.rglob("*") if p.is_file()):
        rel = Path("data/archive/raw") / fp.relative_to(raw_dir)
        pairs.append((rel.as_posix(), fp))

    for fp in sorted(p for p in ckpt_dir.glob("*.pt") if p.is_file()):
        rel = Path("thermal/checkpoints") / fp.name
        pairs.append((rel.as_posix(), fp))

    pairs.sort(key=lambda item: item[0])
    return pairs


def build_datapackage_metadata(
    prov: dict[str, Any],
    curated_dir: Path,
    raw_dir: Path,
    ckpt_dir: Path,
    file_hashes: dict[str, tuple[int, str]],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Construct a Frictionless Data Package + FAIR metadata document."""
    version = str(prov.get("schema_version", "1.2.0"))
    complexes_df = pd.read_csv(curated_dir / "pond_complexes.csv")
    lat_min = round(float(complexes_df["pond_center_lat"].min()), 6)
    lat_max = round(float(complexes_df["pond_center_lat"].max()), 6)
    lon_min = round(float(complexes_df["pond_center_lon"].min()), 6)
    lon_max = round(float(complexes_df["pond_center_lon"].max()), 6)

    curated_meta_by_name = {e["filename"]: e for e in prov.get("curated_datasets", [])}
    resources: list[dict[str, Any]] = []

    # 1. Curated files
    for fp in sorted(p for p in curated_dir.iterdir() if p.is_file()):
        rel = f"data/conus_cooling_ponds/{fp.name}"
        size_b, digest = file_hashes[rel]
        fmt = fp.suffix.lstrip(".").lower()
        res: dict[str, Any] = {
            "name": fp.stem.lower(),
            "path": rel,
            "format": fmt,
            "bytes": size_b,
            "hash": f"sha256:{digest}",
            "description": CURATED_DESCRIPTIONS.get(fp.name, fp.name),
        }
        if fp.name in curated_meta_by_name:
            cm = curated_meta_by_name[fp.name]
            res["row_count"] = int(cm["row_count"])
            res["schema"] = {"fields": [{"name": col} for col in cm["columns"]]}
        resources.append(res)

    # 2. Pretrained checkpoints
    for fp in sorted(ckpt_dir.glob("*.pt")):
        rel = f"thermal/checkpoints/{fp.name}"
        size_b, digest = file_hashes[rel]
        cmeta = _inspect_checkpoint_meta(fp)
        resources.append(
            {
                "name": fp.stem.lower(),
                "path": rel,
                "format": "pt",
                "mediatype": "application/octet-stream",
                "bytes": size_b,
                "hash": f"sha256:{digest}",
                "description": (
                    f"Pretrained {cmeta['model_class']} checkpoint "
                    f"({cmeta['n_params']:,} params, {cmeta['in_channels']} spatial channels, "
                    f"{cmeta['forcing_dim']}-dim diurnal forcing)."
                ),
                "model_metadata": cmeta,
            }
        )

    # 3. Raw archive directory summaries (individual SHA-256 digests live in SHA256SUMS.txt)
    raw_groups_summary: list[dict[str, Any]] = []
    for gname, inv in prov.get("raw_archive_inventory", {}).items():
        ginfo = RAW_GROUP_DESCRIPTIONS.get(gname, {})
        raw_groups_summary.append(
            {
                "name": gname,
                "path": f"data/archive/raw/{gname}/",
                "format": ginfo.get("format", "mixed"),
                "file_count": int(inv["file_count"]),
                "bytes": int(inv["total_bytes"]),
                "size_mb": round(int(inv["total_bytes"]) / (1024 * 1024), 2),
                "description": ginfo.get("description", gname),
            }
        )

    total_payload_bytes = sum(sz for sz, _ in file_hashes.values())

    return {
        "profile": "tabular-data-package",
        "name": f"conus-cooling-ponds-fair-archive-v{version}",
        "title": (
            "CONUS Thermoelectric Cooling-Pond Thermal Dynamics, Multi-Sensor Satellite "
            "(Landsat 8/9 + ECOSTRESS), Hourly EPA CAMD CEMS & ThermalPondOperator v2 Archive"
        ),
        "version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Complete, cryptographically verified FAIR data package enabling full offline "
            "re-training, validation, figure reproduction, and deployment of ThermalPondOperator v2 "
            "across 99 U.S. thermoelectric power plants (94 physical cooling-pond complexes, 27 states, "
            "104.64 GW, 2018-2025). Bundles curated tabular datasets, 2,603 Landsat 8/9 and 1,369 "
            "diurnal NASA/JPL ECOSTRESS Collection 2 64x64 UTM thermal patches, 6.6M hourly ERA5 "
            "station-hours, 19.67M hourly EPA CAMD CEMS unit-hours, EIA-860/923 & NRC operational "
            "records, and 4 pretrained 28k-parameter ThermalPondOperator v2 checkpoints."
        ),
        "homepage": "https://github.com/IMMM-SFA/thermal",
        "source_repository": {
            "url": "https://github.com/IMMM-SFA/thermal",
            "branch": "main",
            "commit": _git_head_sha(repo_root),
            "companion_integration": "https://github.com/IMMM-SFA/mosartwmpy (branch feat/thermal-integration)",
        },
        "keywords": [
            "cooling ponds",
            "thermoelectric power plants",
            "thermal infrared remote sensing",
            "Landsat 8",
            "Landsat 9",
            "ECOSTRESS",
            "EPA CAMD CEMS",
            "EIA-860",
            "EIA-923",
            "NRC",
            "ERA5",
            "neural operator",
            "ThermalPondOperator",
            "MOSART-WM",
            "energy-water nexus",
        ],
        "spatial_coverage": {
            "region": "Contiguous United States (CONUS)",
            "states": prov["fleet_summary"]["states_covered"],
            "n_states": len(prov["fleet_summary"]["states_covered"]),
            "bbox_wgs84": [lon_min, lat_min, lon_max, lat_max],
        },
        "temporal_coverage": prov["temporal_coverage"],
        "fleet_summary": prov["fleet_summary"],
        "archive_summary": {
            "total_payload_files": len(file_hashes),
            "total_payload_bytes": total_payload_bytes,
            "total_payload_mb": round(total_payload_bytes / (1024 * 1024), 2),
            "checksum_manifest": "SHA256SUMS.txt",
        },
        "licenses": [
            {
                "name": "Upstream Public & Open Data Licenses",
                "title": (
                    "Derived from U.S. Public Domain (EIA, NRC, EPA CAMD, USGS/NASA Landsat, "
                    "NASA/JPL ECOSTRESS) and CC-BY-4.0 (Catalyst Cooperative PUDL v2026.11.0, "
                    "Copernicus C3S ERA5 via Open-Meteo) sources."
                ),
            }
        ],
        "sources": prov["primary_data_sources"],
        "resources": resources,
        "raw_archive_groups": raw_groups_summary,
    }


def render_datapackage_readme(
    dp: dict[str, Any],
    archive_filename: str,
    tarball_size_bytes: int | None = None,
    tarball_sha256: str | None = None,
) -> str:
    """Render standalone README_DATAPACKAGE.md suitable for MSD-LIVE / Zenodo."""
    fs = dp["fleet_summary"]
    asum = dp["archive_summary"]
    bbox = dp["spatial_coverage"]["bbox_wgs84"]
    version = dp["version"]
    commit = dp["source_repository"]["commit"]

    tar_line = (
        f"> **Compressed Archive:** `{archive_filename}` "
        f"(`{tarball_size_bytes:,}` bytes / `{tarball_size_bytes / (1024 * 1024):.1f} MB`, "
        f"SHA-256 `{tarball_sha256}`)  \n"
        if tarball_size_bytes is not None and tarball_sha256 is not None
        else f"> **Archive Bundle:** `{archive_filename}`  \n"
    )

    raw_rows = "\n".join(
        f"| `data/archive/raw/{g['name']}/` | `{g['format']}` | {g['file_count']:,} | "
        f"{g['size_mb']:.1f} MB | {g['description']} |"
        for g in dp["raw_archive_groups"]
    )

    ckpt_rows = "\n".join(
        f"| `{Path(r['path']).name}` | `{r['model_metadata']['n_params']:,}` | "
        f"`{r['model_metadata']['in_channels']}ch / {r['model_metadata']['forcing_dim']}f` | "
        f"{r['bytes'] / 1024:.1f} KB | `{r['hash'].split(':', 1)[1][:16]}...` |"
        for r in dp["resources"]
        if r["format"] == "pt"
    )

    curated_rows = "\n".join(
        f"| `{Path(r['path']).name}` | {r.get('row_count', '—')} | "
        f"{r['bytes'] / 1024:.1f} KB | {r['description']} |"
        for r in dp["resources"]
        if r["path"].startswith("data/conus_cooling_ponds/")
    )

    return f"""# CONUS Thermoelectric Cooling-Pond FAIR Data Package (`v{version}`)

> **Title:** {dp['title']}  
> **Code Repository:** [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (branch `main`, commit `{commit}`)  
> **Hydrologic Integration:** [`IMMM-SFA/mosartwmpy`](https://github.com/IMMM-SFA/mosartwmpy) (branch `feat/thermal-integration`)  
> **Temporal Coverage:** `{dp['temporal_coverage']['start_date']}` to `{dp['temporal_coverage']['end_date']}` (8 years)  
> **Spatial Coverage:** Contiguous United States — **{fs['unique_pond_complexes']} cooling-pond complexes / {fs['total_plants']} power plants across {dp['spatial_coverage']['n_states']} states** (WGS84 bbox `[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]`)  
{tar_line}> **Uncompressed Payload:** `{asum['total_payload_files']:,}` files (`{asum['total_payload_mb']:.1f} MB`), 100% SHA-256 verified in `SHA256SUMS.txt` and `data/conus_cooling_ponds/DATA_PROVENANCE.json`

---

## 1. Purpose & What You Can Do With This Package

This self-contained FAIR archive eliminates the need for NASA Earthdata credentials, multi-hour cloud/API downloads, or external version pinning so external researchers can:

1. **Run Pretrained Inference Immediately** using the 4 bundled `ThermalPondOperator` v2 checkpoints (`28,064` / `28,004` params, exact 40-dim `mosartwmpy`-compatible diurnal forcing).
2. **Re-Train & Re-Validate Every Model Offline** across all **3,972 co-registered `64×64` UTM satellite scenes** (`2,603` Landsat 8/9 + `1,369` diurnal NASA/JPL ECOSTRESS Collection 2), **19.67M hourly EPA CAMD CEMS unit-hours**, **6.6M hourly ERA5 station-hours**, and **EIA-860/923 + NRC** operational panels.
3. **Reproduce All Experiments (Exp A–H) & Publication Figures (Figures 1–8)** bit-for-bit from local disk with zero internet access.
4. **Re-Export `mosartwmpy.thermal_pond` Assets** (`thermal_pond_conus_diurnal_v2_cems.pt` and `conus_pond_geometries_8x8.npz`) directly from the unpacked archive.

---

## 2. Quickstart: Unpack & Verify Checksums

### Option A — Using the Built-In `thermal` CLI (Recommended)

```bash
git clone https://github.com/IMMM-SFA/thermal.git
cd thermal
pip install -e .

# Verify tarball integrity before unpacking (streams all {asum['total_payload_files']:,} files)
python -m thermal.data_package --verify-archive /path/to/{archive_filename}

# Unpack directly into the thermal repo root and verify every extracted SHA-256
python -m thermal.data_package --unpack /path/to/{archive_filename} --target-dir .
```

### Option B — Standard Unix Shell (`tar` + `shasum`)

```bash
# 1. Verify compressed archive checksum
shasum -a 256 -c {archive_filename}.sha256

# 2. Extract into the root of your `thermal` repository checkout
tar -xzf {archive_filename} --strip-components=1 -C /path/to/thermal

# 3. Verify all {asum['total_payload_files']:,} extracted payload files
cd /path/to/thermal && shasum -a 256 -c SHA256SUMS.txt
```

---

## 3. Reproducing Training, Validation & Figures Offline

Once unpacked into `/path/to/thermal`, **no network access or API credentials are required**:

```bash
# Verify automated test suite (43+ tests covering physics, ECOSTRESS, CEMS, checkpoints, provenance)
python -m unittest discover -s tests -v

# Reproduce Exp A, B, C, F observational & heatwave benchmarks + Figures 1–4, 6
python -m thermal.conus_study --stage observational
python -m thermal.conus_study --stage figures

# Reproduce Exp D (5-fold unseen-plant CV) & Exp E (2024–25 64->8 shootout) + Figure 5
python -m thermal.conus_study --stage operators

# Reproduce Exp G (Landsat + ECOSTRESS diurnal fusion, v2 checkpoints, Figure 7)
python -m thermal.conus_study --stage ecostress

# Reproduce Exp H (EPA CAMD hourly CEMS observational/Rankine/operators, v2_cems checkpoints, Figure 8)
python -m thermal.conus_study --stage cems

# Optional: re-export bundled artifacts into a companion mosartwmpy checkout
python /path/to/mosartwmpy/scripts/export_thermal_artifacts.py \\
    --thermal-root /path/to/thermal \\
    --out-dir /path/to/mosartwmpy/mosartwmpy/thermal_pond/data
```

### Standalone Pretrained Inference (No Re-Training Needed)

```python
from thermal.operators_2d import load_pretrained_thermal_pond_operator

# 7-channel calibrated CONUS diurnal + EPA CAMD CEMS model (28,064 params, 40-dim forcing)
model, meta = load_pretrained_thermal_pond_operator("diurnal_v2_cems")

# Or 4-channel zero-shot unseen-plant model (28,004 params, geometry + forcing only)
zs_model, zs_meta = load_pretrained_thermal_pond_operator("zeroshot_diurnal_v2_cems")
```

See `docs/THERMAL_POND_OPERATOR.md` in the code repository for six complete runnable tutorials covering synthetic ponds, CONUS training, `64×64 → 8×8` diurnal inference, unseen-plant zero-shot transfer, heatwave counterfactuals, and `mosartwmpy` coupling.

---

## 4. Archive Directory Layout & Contents

```text
conus_cooling_ponds_fair_archive_v{version}/
├── README_DATAPACKAGE.md                  # This standalone data package guide
├── datapackage.json                       # Frictionless Data Package + FAIR metadata
├── SHA256SUMS.txt                         # Per-file SHA-256 digests ({asum['total_payload_files']:,} files)
├── data/
│   ├── conus_cooling_ponds/               # 16 curated CSV/JSON/MD tables (17 MB)
│   └── archive/raw/                       # 4,778 verbatim raw source & patch files ({sum(g['size_mb'] for g in dp['raw_archive_groups']):.1f} MB)
│       ├── pudl_v2026.11.0/
│       ├── nrc_reactor_status/
│       ├── era5_hourly/
│       ├── epacems_hourly/
│       ├── landsat_discovery/
│       ├── landsat_scenes/
│       └── ecostress_scenes/
└── thermal/
    └── checkpoints/                       # 4 pretrained ThermalPondOperator v2 checkpoints (836 KB)
```

### 4.1 Raw Archive Groups (`data/archive/raw/`)

| Directory | Format | Files | Size | Description |
|---|---|---:|---:|---|
{raw_rows}

### 4.2 Curated Tabular Datasets (`data/conus_cooling_ponds/`)

| File | Rows | Size | Description |
|---|---:|---:|---|
{curated_rows}

### 4.3 Pretrained Checkpoints (`thermal/checkpoints/`)

| Checkpoint | Parameters | Inputs | Size | SHA-256 (prefix) |
|---|---:|---|---:|---|
{ckpt_rows}

---

## 5. Primary Upstream Data Sources & Licenses

All datasets are derived exclusively from public federal and open-science archives (full endpoints, tables, QA rules, and version metadata are recorded in `datapackage.json` and `data/conus_cooling_ponds/DATA_PROVENANCE.json`):

1. **U.S. EIA Form 860 & Form 923** via Catalyst Cooperative PUDL `v2026.11.0` — *U.S. Public Domain (EIA) / CC-BY-4.0 (PUDL)*
2. **U.S. NRC Daily Power Reactor Status Reports** (`2018–2025`) — *U.S. Public Domain (NRC)*
3. **U.S. EPA CAMD Hourly CEMS** via Catalyst Cooperative PUDL `v2026.11.0` (`19,667,251` unit-hours) — *U.S. Public Domain (EPA) / CC-BY-4.0 (PUDL)*
4. **USGS/NASA Landsat 8 & 9 Collection 2 Level-2 (`ST_B10`)** via Microsoft Planetary Computer STAC (`2,603` scenes) — *U.S. Public Domain (USGS/NASA)*
5. **NASA/JPL ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002, DOI `10.5067/ECOSTRESS/ECO_L2T_LSTE.002`)** via NASA LP DAAC (`1,369` diurnal scenes) — *NASA Open Data*
6. **ECMWF ERA5 Hourly Reanalysis** via Open-Meteo Historical Archive API (`6.6M` station-hours) — *CC-BY-4.0 / Copernicus C3S ERA5*
"""


def _add_bytes_to_tar(tar: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def _add_file_to_tar(tar: tarfile.TarFile, arcname: str, path: Path) -> None:
    info = tar.gettarinfo(str(path), arcname=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    info.mtime = 0
    with path.open("rb") as fh:
        tar.addfile(info, fh)


def build_fair_data_package(
    out_dir: Path = DEFAULT_OUT_DIR,
    curated_dir: Path = DEFAULT_CURATED_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    repo_root: Path = REPO_ROOT,
    compresslevel: int = 6,
) -> dict[str, Any]:
    """Verify local archive integrity, generate metadata, and build the full FAIR ``.tar.gz``."""
    integrity = verify_local_archive_integrity(
        curated_dir=curated_dir, raw_dir=raw_dir, ckpt_dir=ckpt_dir
    )
    prov = json.loads((curated_dir / "DATA_PROVENANCE.json").read_text(encoding="utf-8"))
    version = str(prov.get("schema_version", "1.2.0"))
    root_name = f"conus_cooling_ponds_fair_archive_v{version}"
    archive_filename = f"{root_name}.tar.gz"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_package_files(curated_dir=curated_dir, raw_dir=raw_dir, ckpt_dir=ckpt_dir)
    file_hashes: dict[str, tuple[int, str]] = {}
    sha_lines: list[str] = []
    for rel, abs_path in pairs:
        sz = abs_path.stat().st_size
        digest = sha256_file(abs_path)
        file_hashes[rel] = (sz, digest)
        sha_lines.append(f"{digest}  {rel}")

    sha_text = "\n".join(sha_lines) + "\n"
    dp_meta = build_datapackage_metadata(
        prov=prov,
        curated_dir=curated_dir,
        raw_dir=raw_dir,
        ckpt_dir=ckpt_dir,
        file_hashes=file_hashes,
        repo_root=repo_root,
    )
    dp_json_text = json.dumps(dp_meta, indent=2) + "\n"
    readme_in_tar = render_datapackage_readme(dp_meta, archive_filename=archive_filename)

    tar_path = out_dir / archive_filename
    with tarfile.open(tar_path, mode="w:gz", compresslevel=compresslevel) as tar:
        _add_bytes_to_tar(tar, f"{root_name}/README_DATAPACKAGE.md", readme_in_tar.encode("utf-8"))
        _add_bytes_to_tar(tar, f"{root_name}/datapackage.json", dp_json_text.encode("utf-8"))
        _add_bytes_to_tar(tar, f"{root_name}/SHA256SUMS.txt", sha_text.encode("utf-8"))
        for rel, abs_path in pairs:
            _add_file_to_tar(tar, f"{root_name}/{rel}", abs_path)

    tar_size = tar_path.stat().st_size
    tar_sha = sha256_file(tar_path)

    # Write upload-ready sidecar files alongside the tarball
    (out_dir / f"{archive_filename}.sha256").write_text(
        f"{tar_sha}  {archive_filename}\n", encoding="utf-8"
    )
    (out_dir / "SHA256SUMS.txt").write_text(sha_text, encoding="utf-8")
    (out_dir / "datapackage.json").write_text(dp_json_text, encoding="utf-8")
    readme_sidecar = render_datapackage_readme(
        dp_meta,
        archive_filename=archive_filename,
        tarball_size_bytes=tar_size,
        tarball_sha256=tar_sha,
    )
    (out_dir / "README_DATAPACKAGE.md").write_text(readme_sidecar, encoding="utf-8")

    return {
        "version": version,
        "archive_path": str(tar_path),
        "archive_filename": archive_filename,
        "archive_size_bytes": tar_size,
        "archive_size_mb": round(tar_size / (1024 * 1024), 2),
        "archive_sha256": tar_sha,
        "payload_files": len(pairs),
        "payload_bytes": dp_meta["archive_summary"]["total_payload_bytes"],
        "payload_mb": dp_meta["archive_summary"]["total_payload_mb"],
        "integrity": integrity,
        "sidecars": [
            str(out_dir / f"{archive_filename}.sha256"),
            str(out_dir / "README_DATAPACKAGE.md"),
            str(out_dir / "datapackage.json"),
            str(out_dir / "SHA256SUMS.txt"),
        ],
    }


def verify_fair_data_package_archive(archive_path: Path) -> dict[str, Any]:
    """Stream-verify every payload file inside a built ``.tar.gz`` against ``SHA256SUMS.txt``."""
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    # 1. Verify .sha256 sidecar if present
    sidecar = archive_path.parent / f"{archive_path.name}.sha256"
    actual_tar_sha = sha256_file(archive_path)
    if sidecar.exists():
        expected_tar_sha = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if actual_tar_sha != expected_tar_sha:
            raise ValueError(
                f"Archive SHA-256 mismatch vs {sidecar.name}: "
                f"expected {expected_tar_sha}, got {actual_tar_sha}"
            )

    # 2. Stream all members and hash each payload file in a single pass
    expected_sums: dict[str, str] | None = None
    dp_meta: dict[str, Any] | None = None
    actual_sums: dict[str, str] = {}
    root_prefix: str | None = None

    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 2:
                raise ValueError(f"Unexpected top-level member outside package root: {member.name}")
            if root_prefix is None:
                root_prefix = parts[0]
            rel = Path(*parts[1:]).as_posix()
            fh = tar.extractfile(member)
            assert fh is not None
            if rel == "SHA256SUMS.txt":
                expected_sums = {}
                for line in fh.read().decode("utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    dig, rpath = line.split("  ", 1)
                    expected_sums[rpath] = dig
            elif rel == "datapackage.json":
                dp_meta = json.loads(fh.read().decode("utf-8"))
            elif rel in ("README_DATAPACKAGE.md", "README.md"):
                _ = fh.read()
            else:
                h = hashlib.sha256()
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                actual_sums[rel] = h.hexdigest()

    if expected_sums is None:
        raise ValueError("Archive is missing SHA256SUMS.txt")
    if dp_meta is None:
        raise ValueError("Archive is missing datapackage.json")

    missing = sorted(set(expected_sums) - set(actual_sums))
    extra = sorted(set(actual_sums) - set(expected_sums))
    if missing or extra:
        raise ValueError(
            f"Archive file inventory mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )

    bad = [r for r, exp in expected_sums.items() if actual_sums[r] != exp]
    if bad:
        raise ValueError(f"SHA-256 mismatch on {len(bad)} files inside archive (first: {bad[0]})")

    return {
        "archive_path": str(archive_path),
        "archive_sha256": actual_tar_sha,
        "root_prefix": root_prefix,
        "version": dp_meta.get("version"),
        "files_verified": len(actual_sums),
        "status": "OK",
    }


def unpack_fair_data_package(
    archive_path: Path,
    target_dir: Path,
    verify_extracted: bool = True,
) -> dict[str, Any]:
    """Safely unpack a FAIR data package into a ``thermal`` repo root and verify SHA-256 sums."""
    archive_path = Path(archive_path)
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    expected_sums: dict[str, str] = {}

    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 2:
                continue
            rel = Path(*parts[1:])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Refusing unsafe archive path: {member.name}")
            dest = (target_dir / rel).resolve()
            if not str(dest).startswith(str(target_dir)):
                raise ValueError(f"Path traversal blocked: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            assert src is not None
            with dest.open("wb") as out_fh:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    out_fh.write(chunk)
            if rel.as_posix() == "SHA256SUMS.txt":
                for line in dest.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        dig, rpath = line.split("  ", 1)
                        expected_sums[rpath] = dig
            extracted += 1

    verified = 0
    if verify_extracted and expected_sums:
        for rpath, exp in expected_sums.items():
            fp = target_dir / rpath
            if not fp.exists() or sha256_file(fp) != exp:
                raise ValueError(f"Post-unpack SHA-256 verification failed for {rpath}")
            verified += 1

    return {
        "target_dir": str(target_dir),
        "files_extracted": extracted,
        "files_verified": verified,
        "status": "OK",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build, verify, or unpack the FAIR CONUS Cooling-Pond Data Package."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--build",
        action="store_true",
        help="Verify local archive, generate FAIR metadata, and build the full .tar.gz package.",
    )
    mode.add_argument(
        "--verify-archive",
        type=Path,
        metavar="ARCHIVE_TAR_GZ",
        help="Cryptographically verify every file inside a built .tar.gz archive.",
    )
    mode.add_argument(
        "--unpack",
        type=Path,
        metavar="ARCHIVE_TAR_GZ",
        help="Safely unpack a data package archive into --target-dir and verify SHA-256 sums.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for --build (default: artifacts/data_package).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=REPO_ROOT,
        help="Target thermal repo root for --unpack (default: repo root).",
    )
    parser.add_argument(
        "--compresslevel",
        type=int,
        default=6,
        help="gzip compression level 1-9 for --build (default: 6).",
    )
    args = parser.parse_args(argv)

    if args.build:
        res = build_fair_data_package(out_dir=args.out_dir, compresslevel=args.compresslevel)
        print(json.dumps(res, indent=2))
    elif args.verify_archive is not None:
        res = verify_fair_data_package_archive(args.verify_archive)
        print(json.dumps(res, indent=2))
    elif args.unpack is not None:
        res = unpack_fair_data_package(args.unpack, target_dir=args.target_dir)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
