# Data Dictionary — CONUS Power Plant Cooling-Pond Archive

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
