# FAIR Data Package Guide — CONUS Cooling-Pond Thermal Archive (`v1.2.0`)

> **Builder / Verifier CLI:** [`thermal/data_package.py`](../thermal/data_package.py) (`python -m thermal.data_package` or `thermal-data-package`)  
> **Local Upload Bundle (git-ignored):** `artifacts/data_package/` (`conus_cooling_ponds_fair_archive_v1.2.0.tar.gz` + `.sha256` + `README_DATAPACKAGE.md` + `datapackage.json` + `SHA256SUMS.txt`)  
> **Provenance & Data Dictionary:** [`data/conus_cooling_ponds/DATA_PROVENANCE.json`](../data/conus_cooling_ponds/DATA_PROVENANCE.json) · [`DATA_DICTIONARY.md`](../data/conus_cooling_ponds/DATA_DICTIONARY.md)  
> **Model Reference & Study:** [`docs/THERMAL_POND_OPERATOR.md`](THERMAL_POND_OPERATOR.md) · [`docs/CONUS_COOLING_POND_STUDY.md`](CONUS_COOLING_POND_STUDY.md)

---

## 1. Do External Users Need This Data Package?

| Use Case | Data Package Needed? | What Is Required |
|---|---|---|
| **Run pretrained `ThermalPondOperator` v2 inference** (`diurnal_v2_cems`, `zeroshot_diurnal_v2_cems`) | **No** | Already bundled in `thermal/checkpoints/*.pt` (`836 KB`, included in `pip install`) |
| **Run coupled `mosartwmpy.thermal_pond` CONUS simulations** | **No** | Already bundled in `mosartwmpy/thermal_pond/data/` (`524 KB`, including `thermal_pond_conus_diurnal_v2_cems.pt` & `conus_pond_geometries_8x8.npz`) |
| **Reproduce tabular analyses (Exp A, B, C, F, H1–H3)** | **No** | Already git-tracked in `data/conus_cooling_ponds/` (`17 MB`) |
| **Re-train & re-validate 2D neural operators (Exp D, E, G, H5), hourly fossil Rankine (Exp H4), & re-export `mosartwmpy` geometries offline** | **Yes** | Unpack `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz` (`448.7 MB` compressed / `544.0 MB` payload) — eliminates NASA Earthdata Login, multi-hour API downloads, and upstream version drift |

---

## 2. Package Summary & Upload-Ready Bundle (`artifacts/data_package/`)

Running `python -m thermal.data_package --build` verifies every file in `data/conus_cooling_ponds/` and `data/archive/raw/` against [`DATA_PROVENANCE.json`](../data/conus_cooling_ponds/DATA_PROVENANCE.json) and writes a deterministic, upload-ready bundle to `artifacts/data_package/` (git-ignored):

| Upload File | Size | Purpose (DOE MSD-LIVE / Zenodo) |
|---|---:|---|
| `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz` | **~448.7 MB** | Complete FAIR archive (`4,798` payload files = `544.0 MB` uncompressed; exact digest in `.tar.gz.sha256`) |
| `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz.sha256` | `113 B` | Standard `shasum -a 256 -c` digest for the compressed tarball |
| `README_DATAPACKAGE.md` | `12 KB` | Standalone landing-page documentation (also bundled inside the tarball) |
| `datapackage.json` | `48 KB` | Frictionless Data Package (`tabular-data-package`) + FAIR spatial/temporal/source metadata |
| `SHA256SUMS.txt` | `728 KB` | Individual SHA-256 digests for all `4,798` payload files inside the archive |

### Contents Inside `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz`

| Component | Path Inside Archive | Files | Uncompressed Size | Contents |
|---|---|---:|---:|---|
| **Package Metadata** | `README_DATAPACKAGE.md`, `datapackage.json`, `SHA256SUMS.txt` | 3 | `0.8 MB` | Standalone docs, Frictionless schema, per-file SHA-256 sums |
| **Curated Tables** | `data/conus_cooling_ponds/*` | 16 | `16.8 MB` | Audited catalogs, EIA-923, NRC, ERA5, Landsat/ECOSTRESS/CEMS overpass tables, `conus_study_results.json`, provenance & dictionary |
| **PUDL EIA-860/923** | `data/archive/raw/pudl_v2026.11.0/` | 11 | `61.8 MB` | Verbatim Catalyst Cooperative PUDL `v2026.11.0` Parquet tables |
| **NRC Daily Nuclear** | `data/archive/raw/nrc_reactor_status/` | 8 | `9.4 MB` | Verbatim 2018–2025 annual NRC Power Reactor Status reports |
| **ERA5 Hourly Met** | `data/archive/raw/era5_hourly/` | 94 | `206.3 MB` | 6.6M hourly ERA5 station-hours + derived Edinger $K_s$, $T_e$, $T_{\text{wb}}$ |
| **EPA CAMD CEMS** | `data/archive/raw/epacems_hourly/` | 84 | `168.0 MB` | 19.67M hourly fossil unit-hours (`2018–2025`, 90 plants / 320 units) |
| **Landsat Discovery** | `data/archive/raw/landsat_discovery/` | 188 | `1.3 MB` | Optical water-mask discovery patches for EIA-860 area audit |
| **Landsat 8/9 Thermal** | `data/archive/raw/landsat_scenes/` | 2,697 | `67.7 MB` | 2,603 QA-verified `64×64` UTM `ST_B10` patches + consensus masks (`93` lakes) |
| **ECOSTRESS Diurnal** | `data/archive/raw/ecostress_scenes/` | 1,696 | `11.8 MB` | 1,369 QA-verified `64×64` UTM diurnal `ECO_L2T_LSTE` v002 patches + caches (`89` lakes) |
| **Pretrained Models** | `thermal/checkpoints/*.pt` | 4 | `0.8 MB` | `diurnal_v2_cems`, `zeroshot_diurnal_v2_cems`, `diurnal_v2`, `zeroshot_diurnal_v2` |
| **Total Payload** | — | **4,798** | **544.0 MB** | **100% SHA-256 verified** |

---

## 3. Consumer Workflow: Unpack, Verify & Reproduce Offline

### Step 1 — Install `thermal` and Unpack the Archive

Using the built-in CLI (does **not** overwrite the repository's `README.md` and blocks path traversal):

```bash
git clone https://github.com/IMMM-SFA/thermal.git
cd thermal
pip install -e .

# Verify all 4,798 files inside the tarball (streaming, no temp extraction needed)
python -m thermal.data_package --verify-archive /path/to/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz

# Unpack into the repository root and verify every extracted SHA-256 checksum
python -m thermal.data_package --unpack /path/to/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz --target-dir .
```

Or with standard Unix tools:

```bash
shasum -a 256 -c conus_cooling_ponds_fair_archive_v1.2.0.tar.gz.sha256
tar -xzf conus_cooling_ponds_fair_archive_v1.2.0.tar.gz --strip-components=1 -C /path/to/thermal
cd /path/to/thermal && shasum -a 256 -c SHA256SUMS.txt
```

### Step 2 — Verify Automated Tests & Reproduce Any Experiment Offline

No internet access or NASA Earthdata credentials are required once unpacked:

```bash
# Run full automated test suite (45 tests: physics, satellite QA, ECOSTRESS, CEMS, checkpoints, package integrity)
python -m unittest discover -s tests -v

# Reproduce Exp A, B, C, F observational & compound heatwave analyses + Figures 1–4, 6
python -m thermal.conus_study --stage observational
python -m thermal.conus_study --stage figures

# Reproduce Exp D (5-fold zero-shot CV) & Exp E (2024–25 64->8 shootout) + Figure 5
python -m thermal.conus_study --stage operators

# Reproduce Exp G (Landsat + ECOSTRESS diurnal fusion, v2 checkpoints, Figure 7)
python -m thermal.conus_study --stage ecostress

# Reproduce Exp H (EPA CAMD hourly CEMS observational/Rankine/operators, v2_cems checkpoints, Figure 8)
python -m thermal.conus_study --stage cems

# Re-export bundled artifacts into mosartwmpy (optional)
python /path/to/mosartwmpy/scripts/export_thermal_artifacts.py \
    --thermal-root /path/to/thermal \
    --out-dir /path/to/mosartwmpy/mosartwmpy/thermal_pond/data
```

---

## 4. Maintainer Workflow: Rebuilding & Publishing to MSD-LIVE / Zenodo

1. **Rebuild and verify the bundle** whenever the raw or curated archive changes:
   ```bash
   python -m thermal.conus_fleet --stage manifest
   python -m thermal.data_package --build
   python -m thermal.data_package --verify-archive \
       artifacts/data_package/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz
   ```
2. **Upload all five files** in `artifacts/data_package/` to **DOE MSD-LIVE** or **Zenodo**:
   - `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz`
   - `conus_cooling_ponds_fair_archive_v1.2.0.tar.gz.sha256`
   - `README_DATAPACKAGE.md`
   - `datapackage.json`
   - `SHA256SUMS.txt`
3. **Record the minted DOI** in `README.md`, `docs/DATA_PACKAGE.md`, and `docs/THERMAL_POND_OPERATOR.md` once published.

### Suggested Deposit Metadata (MSD-LIVE / Zenodo)
- **Title:** CONUS Thermoelectric Cooling-Pond Thermal Dynamics, Multi-Sensor Satellite (Landsat 8/9 + ECOSTRESS), Hourly EPA CAMD CEMS & ThermalPondOperator v2 Archive (`v1.2.0`)
- **Temporal Extent:** `2018-01-01` to `2025-12-31`
- **Spatial Extent (WGS84):** `[-119.812851, 25.434047, -71.475197, 47.381162]` (27 U.S. states, 94 physical cooling-pond complexes, 99 power plants)
- **Related Identifiers:**
  - Software (`isSupplementTo`): `https://github.com/IMMM-SFA/thermal` (branch `main`; exact commit embedded in `datapackage.json`)
  - Hydrologic Coupling (`isReferencedBy`): `https://github.com/IMMM-SFA/mosartwmpy` (branch `feat/thermal-integration`)
  - Upstream Satellite DOI (`isDerivedFrom`): `10.5067/ECOSTRESS/ECO_L2T_LSTE.002` (NASA/JPL ECOSTRESS Collection 2)
- **Upstream Licenses:** U.S. Public Domain (EIA-860/923, NRC, EPA CAMD, USGS/NASA Landsat 8/9, NASA/JPL ECOSTRESS) and CC-BY-4.0 (Catalyst Cooperative PUDL `v2026.11.0`, Copernicus C3S ERA5 via Open-Meteo).
