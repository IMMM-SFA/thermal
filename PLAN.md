# `thermal` Engineering & Feasibility Plan

> **Branch:** `feat/thermal-redesign-feasibility`  
> **Objective:** Repair all codebase and physics defects, evaluate what is genuinely tractable vs. out of reach for cross-scale thermal modeling of cooling ponds and river networks coupled to power-plant efficiency, and benchmark FNO against stronger physics-informed alternatives on real data (USGS NWIS, Open-Meteo ERA5, and Microsoft Planetary Computer Landsat 8/9).

---

## Executive Checklist

- [x] **M0 — Audit & Branch Setup**
  - [x] Full codebase & data audit (15 critical bugs identified across satellite, USGS, 2D physics, 1D FNO, thermodynamics, and environment)
  - [x] Create feature branch `feat/thermal-redesign-feasibility`
  - [x] Fix editable package installation (`pip install -e .`) and update `pyproject.toml`
  - [x] Initialize living `PLAN.md` in repository root
- [x] **M1 — Real Rankine Thermodynamics & Edinger Surface Heat Exchange (`thermal/thermodynamics.py`)**
  - [x] Implement `EdingerSurfaceHeatExchange` (Stull wet-bulb, saturation vapor pressure, Brady wind function, equilibrium temperature $T_e$, surface exchange coefficient $K_s$)
  - [x] Implement `RankineCondenserModel` (real steam saturation curve $P_{\text{cond}}$, zero-at-design backpressure penalty, clean safety trip with 0 MWth rejected heat, unit-consistent coupled pond ODE step)
  - [x] Add `tests/test_thermodynamics.py` and verify all unit/physics invariants pass
- [x] **M2 — Real-Data Ingestion Overhaul (`thermal/meteorology.py`, `thermal/river_data.py`, `thermal/satellite_thermal.py`, `thermal/get_river_data.py`)**
  - [x] Add Open-Meteo ERA5 hourly/daily meteorological loader with disk caching and rolling thermal-inertia windows
  - [x] Build real 5-gauge Upper Illinois River cascade loader (`Kankakee 05527500`, `Des Plaines 05537980/05539670`, `Seneca 05543010`, `Marseilles 05543500`, `Starved Rock 05553700`, `Henry 05558300`) with column deduplication, bounded interpolation, and leak-free chronological split + gap buffer
  - [x] Fix Landsat 8/9 double-scaling bug (`-123.1 °C`), add Landsat 8/9 platform filter, local UTM auto-projection, `qa_pixel` Bit 0/1–5/7 + MNDWI water masking, versioned cache keys, Illinois cooling-lake registry (Braidwood, Dresden, LaSalle, Clinton), and `WeatherForcedSatelliteDataset`
  - [x] Add `tests/test_satellite_pipeline.py` and verify live data probes
- [x] **M3 — 2D Cooling-Pond Physics Simulator & Multi-Architecture Operator Shootout (`thermal/pond_physics.py`, `thermal/operators_2d.py`, `thermal/river_2d.py`)**
  - [x] Build CFL/diffusion-stable 2D masked ADR solver (`CoolingPondSimulator2D`) with incompressible potential flow around baffle dikes, Edinger surface cooling, randomized pond generator, and real-lake mask solver
  - [x] Implement & compare 4 architectures: repaired `FNO2d`, `ThermalPondOperator` (factorized spectral + mask-gated FiLM residual + PINO loss), `SpectralDeepONet2d`, and spatial `UNet2d`
  - [x] Repair legacy `thermal/river_2d.py` APIs (`RiverPhysics2D`, `SpectralConv2d`, `FNO2d`, `train_fno2d_on_satellite_sequences`, water-masked `compute_intake_metrics`)
  - [x] Add `tests/test_pond_physics_and_2d.py` and verify stability & zero-shot resolution invariance (`64→32→16→8`)
- [x] **M4 — Leak-Free 1D Models, Continuous-Time Differentiable River ODE & RiverThermalGNO (`thermal/river_models.py`, `thermal/river_graph.py`, `thermal/pino.py`)**
  - [x] Implement `AnalyticalRiverPhysics`, repaired `CausalFNO1d`, `CausalGRURiverNet`, and continuous-time `DifferentiableRiverODE` (zero-shot `1h → 6h → 24h` transfer)
  - [x] Build working prototype of `RiverThermalGNO` across the 5-gauge Illinois River DAG with coupled Dresden/LaSalle plant thermodynamics and heat-wave scenario stress testing
  - [x] Repair legacy `thermal/pino.py` (fixed Illinois cluster, leak-free splits, GELU fix, real thermodynamics)
  - [x] Add `tests/test_river_models_and_gno.py` verifying zero temporal leakage and energy conservation
- [x] **M5 — Empirical Feasibility Benchmarks & Report (`thermal/experiments.py`, `docs/FEASIBILITY_REPORT.md`)**
  - [x] Exp 1: 2D synthetic cooling-pond fine-to-coarse transfer (`64×64 → 32×32 → 16×16 → 8×8`) & architecture shootout
  - [x] Exp 2A/2B/2C: Real Landsat 8/9 cooling lakes (proved unforced autoregression fails at `3.64–5.40 °C`; benchmarked weather-forced & Sim-to-Real `ThermalPondOperator` vs. `FNO2d`, `UNet2d`, `WeatherRidge+Template` on chronological holdout, 8× coarse transfer, and zero-shot cross-plant transfer)
  - [x] Exp 3A/3B: Real Illinois River 1D cross-scale (`1h → 6h → 24h`) shootout & `RiverThermalGNO` multi-reach heat-wave cascade
  - [x] Publish `docs/FEASIBILITY_REPORT.md` with full metrics tables, committed figures (`docs/figures/`), and honest feasibility verdict
- [x] **M6 — Documentation, Notebook & Final Verification**
  - [x] Update `README.md` with repaired usage, architecture, and empirical verdict
  - [x] Update `notebooks/model_testing.ipynb` and verify every code cell runs cleanly against the repaired package
  - [x] Run full 21-test suite & CLI checks (`thermal-pino`, `thermal-river2d`) and verify clean git history on `feat/thermal-redesign-feasibility`
- [x] **M7 — Real EIA-860/923 & U.S. NRC Operational Data Integration (`thermal/eia_data.py`, Exp 4)**
  - [x] Fetch & cache official EIA-860 cooling equipment, EIA-923 Schedule 8D monthly intake/discharge temps & flows, EIA-923 nuclear generation, CONUS 75-plant cooling-pond catalog (via PUDL `v2026.11.0`), and U.S. NRC daily reactor power (`2018–2025`)
  - [x] Validate `RankineCondenserModel` against 266 full-power EIA-923/NRC plant-months (`0.58–1.22%` MW RMSE, $r = -0.89$ to $-0.95$) and cross-validate Landsat 8/9 water pixels against EIA-923 in-situ thermometers ($r = 0.88\text{–}0.94$)
  - [x] Evaluate Ryan–Harleman First-Law EIA+NRC physics prior & metadata-conditioned cross-plant transfer across Braidwood, LaSalle, Clinton, and unseen Dresden (`exp4`) and publish findings in `docs/FEASIBILITY_REPORT.md`
- [x] **M8 — Generalist Presentation Deck (`presentations/thermal_overview.pptx`)**
  - [x] Generate 5 bespoke 240-DPI story figures directly from verified cached datasets (`presentations/generate_deck_figures.py`)
  - [x] Build animated 18-slide PowerPoint deck (`presentations/deck.json` → `presentations/thermal_overview.pptx`) in the IM3 template (`single_slide_template.pptx`) with 3 native editable charts, speaker notes, and full visual/layout QA (0 layout warnings)
- [x] **M9 — Full CONUS Cooling-Pond Fleet Scale-Up, FAIR Archive & Continental Benchmarks (`thermal/conus_*.py`, `docs/CONUS_COOLING_POND_STUDY.md`)**
  - [x] Archive verbatim PUDL `v2026.11.0` EIA-860/923, 2018–2025 U.S. NRC reactor status (all 10 nuclear pond stations), 94 hourly ERA5 archives, and **2,603 calibrated 64×64 UTM Landsat 8/9 scenes** across **99 plants / 94 complexes / 27 states / 104.6 GW** with SHA-256 `DATA_PROVENANCE.json` & `DATA_DICTIONARY.md` (`thermal-conus-fleet`)
  - [x] Verify 94/94 pond geometries via Landsat and audit EIA-860 multi-unit area duplications (23/26 duplicated vs. 3 split)
  - [x] Run continental observational physics & climate stress test (`Exp A, B, C, F`): all 10 nuclear + 34 fossil Rankine validation, 67-complex cross-sensor validation (`median r = 0.924`), 93-complex First-Law + 6/6 Tier 3 retired-plant ON→OFF causal experiments (`−2.69 °C`, $t=5.24$), and 88-plant compound heatwave stress test (`3.1 → 15.3 → 36.6 GW`)
  - [x] Run 5-fold complex-grouped zero-shot cross-plant transfer (`Exp D`, 92 complexes / 2,598 scenes: `ThermalPondOp = 3.09 °C` RMSE / `1.67 °C` intake MAE) and 2024–2025 chronological holdout + `64→8` resolution transfer (`Exp E`, 91 complexes / 674 scenes: `ThermalPondOp` stays flat **`1.79 → 1.79 °C`** vs. `UNet 3.22 °C`, `FNO 2.72 °C`, `Ridge 2.21 °C`)
  - [x] Generate 6 publication figures (`docs/figures/conus_01..06_*.png`), publish `docs/CONUS_COOLING_POND_STUDY.md`, expand unit tests, and verify full test suite passes
- [x] **M10 — ECOSTRESS Collection 2 Diurnal Fusion, `ThermalPondOperator` v2 & Full Documentation (`thermal/ecostress.py`, `docs/THERMAL_POND_OPERATOR.md`)**
  - [x] Implement authenticated NASA LP DAAC CMR + COG ingestion (`ECO_L2T_LSTE` v002) co-registered onto exact per-complex Landsat `64×64` UTM grids across all 4 local-solar-time windows (`1,369` QA-verified scenes across `89` CONUS lakes; `375.5 MB` SHA-256 FAIR archive)
  - [x] Upgrade `conus_dataset.py` to 40-dim diurnal multi-sensor forcing (`solar_hour_sin/cos`, `is_daytime`, `skin_warm_proxy`, `diurnal_air_anom_c`, `is_ecostress`) and run Exp G paired validation (`ThermalPondOperator` v2 `28,064` params: `1.74 → 1.83 °C` Landsat, `3.18 → 3.30 °C` ECOSTRESS, `−18% to −50%` non-10:30 AM `8×8` RMSE reduction, `3.30 °C` `8×8` EIA-923 intake MAE, `3.37 °C` 5-fold zero-shot CV)
  - [x] Export SHA-256-verified v2 checkpoints (`thermal_pond_conus_diurnal_v2.pt`, `thermal_pond_conus_zeroshot_diurnal_v2.pt`), generate Figure 7 (`conus_07_ecostress_diurnal_fusion.png`), publish `docs/THERMAL_POND_OPERATOR.md` with 6 runnable code tutorials, and verify 37/37 unit tests pass

---

## Diagnostic Audit Summary (Pre-Fix Baseline)

1. **Editable install mismatch:** `pip list` pointed `thermal` to `/Users/d3y010/repos/crvernon/thermal`.
2. **Satellite double-scaling (`satellite_thermal.py`):** `stackstac(..., rescale=True)` returned Kelvin (~303 K), then `_landsat_to_celsius` scaled a second time → all cached `.npy` patches were `-123.12 °C` (`std=0.01`, val MSE `12,091`).
3. **Satellite platform/CRS/masking bugs:** No Landsat 8/9 filter (Landsat 7 `KeyError: lwir11`), `epsg=3857` 1.33× scale distortion, `NaN -> uint16 == 0` bypassing cloud mask, no Bit 7 water mask (averaging 87% land as "intake water temp"), and config-blind cache filenames.
4. **Ill-posed satellite framing:** Unforced 8–14 day Landsat autoregression on 2 pairs ignores 2–4 day pond thermal relaxation.
5. **2D physics degeneracy (`river_2d.py`):** Explicit Euler violated stability (`0.819 > 0.5`), `du_dy` unused, no surface cooling, and `generate_data(50)` emitted 50 identical copies of one frame.
6. **2D FNO crash on coarse grids:** `SpectralConv2d` did not clamp `modes1/modes2` to coarse FFT dimensions.
7. **1D USGS crash & total leakage (`pino.py`):** Default site `05543500` has no `00010` temp sensor (silent sine-wave fallback); `FNO1d` acausal FFT leaked `y[k] = x[k+1]`; full-dataset scaling & overlapping train/val windows leaked future data; missing GELU between `fc1` and `fc2`.
8. **Thermodynamics errors (`pino.py`):** Safety trip clamped `eta=0` to `1e-4` yielding a **10 TW** waste-heat spike; `pressure_penalty_percent` returned `1.0%` loss even at `-13 °C`; `max(water_temp, wet_bulb)` inverted evaporative physics; unitless `reject_heat_scale`.

---

## Live Progress & Empirical Findings Log

- **2026-11-30 (M0):** Created branch `feat/thermal-redesign-feasibility`, confirmed live access to Planetary Computer Landsat 8/9 (81–96 clear scenes per IL cooling lake, real 6–11.5 °C plumes visible at Braidwood/LaSalle/Dresden), Open-Meteo ERA5 hourly archive, and USGS NWIS 5-gauge Upper Illinois cascade (2020–2025).
- **2026-11-30 (M1):** Implemented `EdingerSurfaceHeatExchange` and `RankineCondenserModel` in `thermal/thermodynamics.py`. All 6 unit/physics tests pass (verifying monotonic saturation pressure, 0% penalty at design temp, ~1–3% penalty at 2.3–2.6 inHg, 0 MWth trip safety, and 1h vs 24h exponential-integrator invariance).
- **2026-11-30 (M2):** Overhauled data pipelines (`meteorology.py`, `river_data.py`, `satellite_thermal.py`, `get_river_data.py`). Live verification on Summer 2023 confirmed real thermal plume jump across Dresden (`Mix=24.0 °C → Seneca=26.6 °C → StarvedRock=26.5 °C`, `T_eq=26.0 °C`) and calibrated Braidwood Landsat water patches (`30.8–33.9 °C` across `46.5%` water pixels vs. broken `-123.1 °C`).
- **2026-11-30 (M3):** Implemented CFL-stable `CoolingPondSimulator2D` (potential flow around baffle dikes + Edinger cooling + real-lake mask prior), 4 competing 2D architectures (`FNO2dSurrogate`, `ThermalPondOperator`, `SpectralDeepONet2d`, `UNet2dSurrogate`), PINO steady residual loss, and repaired legacy `river_2d.py`. All 16 unit tests pass including zero-shot `64→32→16→8` resolution checks.
- **2026-11-30 (M4):** Implemented `AnalyticalRiverPhysics`, `CausalFNO1d`, `CausalGRURiverNet`, continuous-time `DifferentiableRiverODE`, and multi-reach `RiverThermalGNO` (`DesPlaines → Channahon + Kankakee → Dresden Plant → Seneca → LaSalle → Starved Rock`), plus repaired `pino.py`. All 21 tests pass with verified zero future leakage and `1h/6h/24h` ODE consistency.
- **2026-11-30 (M5):** Completed all 3 empirical feasibility experiments (`thermal/experiments.py`) and published `docs/FEASIBILITY_REPORT.md` + 4 figures in `docs/figures/`:
  - *Exp 1 (2D Synthetic 64→8):* `ThermalPondOperator` cut RMSE by 42% at 64×64 (`2.24 °C` vs. `3.85 °C` FNO2d/UNet) and ~50% at 8×8 (`3.78 °C` vs. `7.31 °C` FNO2d / `8.14 °C` UNet).
  - *Exp 2 (109 real Landsat 8/9 scenes):* Proved unforced `T(t)→T(t+≤16d)` fails (`3.64–5.40 °C`); weather-forced `WeatherRidge+Template` achieved `1.16 °C` RMSE (`0.52 °C` intake MAE); `ThermalPondOp_SimToReal` stayed flat (`1.71 → 1.67 °C`) across 8× coarsening (`30m→240m`) vs. FNO2d (`1.65→2.52 °C`); cross-plant zero-shot transfer to Dresden (`5.95 °C` RMSE / `1.98 °C` intake MAE) exposed the need for EIA-860/923 plant metadata.
  - *Exp 3 (Real Illinois River):* Repaired `CausalFNO1d` achieved `0.66→0.61→0.57 °C` zero-shot `1h→6h→24h` (`0.47 °C` hot-day MAE); `RiverThermalGNO` achieved `0.52 / 0.63 / 0.74 °C` RMSE ($R^2 > 0.995$) across the 83 km 3-reach cascade with zero teacher forcing and realistic Dresden heat-wave derating (`28 → 60 MWe`).
- **2026-11-30 (M6 — Complete):** Updated `README.md` and `notebooks/model_testing.ipynb`, verified all notebook code cells, all 21 unit tests, and both `thermal-pino` / `thermal-river2d` CLIs pass with exit code 0. All milestones complete on branch `feat/thermal-redesign-feasibility`.
- **2026-11-30 (M7 — EIA-860/923 + NRC Integration):** Added `thermal/eia_data.py` (PUDL `v2026.11.0` EIA-860/923 Parquet + NRC daily reactor status, 75 active CONUS cooling-pond plants, 384 IL plant-months) and Experiment 4 (`--suite exp4`). Empirically verified real Rankine condenser derating in EIA-923/NRC (`2.81%` Braidwood / `3.15%` LaSalle / `3.46%` Dresden, `0.58–1.22%` MW RMSE, $r = -0.89$ to $-0.95$), cross-validated Landsat 8/9 vs. EIA-923 in-situ thermometers ($r = 0.88\text{–}0.94$), and cut Zero-ML unseen-Dresden RMSE from `7.04 → 5.73 °C` via Ryan–Harleman First-Law EIA+NRC physics.
- **2026-11-30 (M8 — IM3 Presentation Deck):** Created generalist-technical 18-slide PowerPoint presentation (`presentations/thermal_overview.pptx`, spec `presentations/deck.json`, figure generator `presentations/generate_deck_figures.py`) built into the IM3 template with subtle story-beat animations, 5 data-grounded 240-DPI figures, 3 native editable charts, and full visual QA via PowerPoint PDF export (0 layout/overflow warnings).
- **2026-12-01 (M9 — Full CONUS Cooling-Pond Fleet Study & FAIR Archive):** Scaled the study to all **99 CONUS cooling-pond power plants (94 complexes, 27 states, 104.6 GW)** with a cryptographically verified FAIR archive (**363.2 MB raw** + curated CSVs, `2,603` balanced 2018–2025 Landsat 8/9 scenes, `94` hourly ERA5 archives, `9,037` EIA-923 plant-months, `46,752` NRC daily rows). Exposed 23 EIA-860 multi-unit area duplications and 2 federal nuclear intake gaps; validated zero-fit Rankine across all 10 nuclear stations (`404.1` vs `462.8 MWe` obs) and 67-complex cross-sensor Landsat–EIA agreement (`median r = 0.924`); proved causal cooling in 6/6 retired plants (`−2.69 °C`, $t=5.24$); achieved `3.09 °C` unseen-plant RMSE (`1.67 °C` intake MAE) across 92 complexes in 5-fold zero-shot CV and flat **`1.79 → 1.79 °C`** across `64→8` MOSART-WM coarsening on 674 held-out 2024–2025 scenes (beating per-lake Ridge, U-Net, and FNO); and quantified `3.1 → 15.3 → 36.6 GW` active-fleet heatwave vulnerability (`RC` ponds suffer 6× higher fractional risk than `OC`). Published `docs/CONUS_COOLING_POND_STUDY.md` + 6 figures (`docs/figures/conus_01..06_*.png`).
- **2026-12-11 (M10 — ECOSTRESS Collection 2 Diurnal Multi-Sensor Fusion & `ThermalPondOperator` v2):** Added `thermal/ecostress.py` (`ECO_L2T_LSTE` v002 via NASA Earthdata Login), ingesting **1,369 QA-verified diurnal 70 m scenes** across **89 CONUS complexes** (`3,972` total Landsat+ECOSTRESS scenes, `375.5 MB` SHA-256 FAIR archive). Resolved a `~4.2 °C` diurnal solar skin cycle (`+0.66 °C` at `00–06h` vs. `+4.87 °C` at `12–18h`; morning cross-cal `+0.29 °C`, $r=0.869$). Upgraded `ThermalPondOperator` to 40 diurnal forcing features (**28,064 params**, `thermal_pond_conus_diurnal_v2.pt`): improved held-out Landsat (`1.76→1.74 °C` at `64×64`, `1.86→1.83 °C` at `8×8`), cut non-10:30 AM `8×8` ECOSTRESS RMSE by **18–50%** across every diurnal bin (`2.40→2.50 °C` combined vs. `3.47 °C` U-Net / `3.45 °C` FNO2d), improved `8×8` in-situ EIA-923 intake MAE (`3.84→3.30 °C`, $r=0.821$), and cut 5-fold zero-shot CV RMSE (`3.91→3.37 °C`). Generated `docs/figures/conus_07_ecostress_diurnal_fusion.png`, published `docs/THERMAL_POND_OPERATOR.md`, and verified **37/37 tests pass**.
