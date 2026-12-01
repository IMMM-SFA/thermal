# CONUS Power Plant Cooling-Pond Thermal Archive

- **Created (UTC):** `2026-12-01T17:48:56.512067+00:00`
- **Coverage:** 99 CONUS thermoelectric plants (74 Tier 1 primary active, 14 Tier 2 extended active, 11 Tier 3 retired during 2018–2025) across **94 physical cooling-pond complexes** in **27 U.S. states** (`2018–2025`).
- **Landsat 8/9 Thermal Imagery:** **2603 calibrated UTM thermal scenes** accepted (from 3008 stratified low-cloud queries).
- **Local Raw Source Archive:** `data/archive/raw/` (363.2 MB verbatim PUDL Parquet, NRC daily status files, hourly ERA5 Parquet, and calibrated 64×64 Landsat `.npz` patches — git-ignored, cryptographically verified via SHA-256 in [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json)).

## Reproducing or Re-Hydrating the Full Archive

```bash
python -m thermal.conus_fleet --stage all
```

Individual stages (`eia`, `discover`, `era5`, `landsat`, `manifest`) are crash-safe and resumable.
See [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) for schema details and [`DATA_PROVENANCE.json`](DATA_PROVENANCE.json) for full source URLs, versions, QA thresholds, and SHA-256 checksums.
