# `thermal`

`thermal` is a physics-informed scientific ML package for learning **cross-scale cooling-pond and river-network thermal dynamics** and quantifying how thermal variation impacts **power plant condenser backpressure, efficiency, and derating**—aligned with future E3SM / MOSART-WM coupling.

- **CONUS Full-Fleet Study & Climate Stress Test (99 Plants / 94 Ponds / 3,972 Landsat + ECOSTRESS Scenes / 19.7M EPA CAMD CEMS Hours):** [docs/CONUS_COOLING_POND_STUDY.md](docs/CONUS_COOLING_POND_STUDY.md)
- **`ThermalPondOperator` Reference, `mosartwmpy` Integration & Code Tutorials:** [docs/THERMAL_POND_OPERATOR.md](docs/THERMAL_POND_OPERATOR.md)
- **FAIR Data Archive, Offline Data Package & Provenance:** [docs/DATA_PACKAGE.md](docs/DATA_PACKAGE.md) · [data/conus_cooling_ponds/README.md](data/conus_cooling_ponds/README.md) · [DATA_DICTIONARY.md](data/conus_cooling_ponds/DATA_DICTIONARY.md)
- **Empirical Feasibility Verdict & Illinois River GNO Benchmarks:** [docs/FEASIBILITY_REPORT.md](docs/FEASIBILITY_REPORT.md)
- **Living Engineering Plan & Task Tracker:** [PLAN.md](PLAN.md)

---

## Core Architecture (Beyond Vanilla FNO)

Empirical testing on synthetic baffled ponds, 109 real Landsat 8/9 cooling-lake scenes (Braidwood, LaSalle, Dresden), and 3.5 years of real Upper Illinois River USGS + ERA5 records showed that **vanilla FNO alone is not optimal across all regimes**. `thermal` provides a tiered physics-informed stack:

1. **Differentiable Thermodynamics (`thermal/thermodynamics.py`)**
   - `EdingerSurfaceHeatExchange`: Stull (2011) wet-bulb temperature, dew point, Brady wind function, surface heat exchange coefficient $K_s$ [W/(m²·K)], and equilibrium water temperature $T_e$ [°C].
   - `RankineCondenserModel` (alias `PowerPlantThermodynamics`): Magnus–Tetens condenser saturation pressure (kPa / inHg), zero-at-design turbine backpressure penalty (~1–3% across 1.5–2.8 inHg), clean safety trip (`0 MWth` rejected heat above `trip_temp`), and exact exponential-Euler coupled pond energy balance.
2. **Real-Data Ingestion (`thermal/satellite_thermal.py`, `thermal/ecostress.py`, `thermal/cems.py`, `thermal/river_data.py`, `thermal/meteorology.py`, `thermal/eia_data.py`)**
   - **EIA-860/923 & U.S. NRC Operational Data (`thermal/eia_data.py`):** Downloads and caches official U.S. EIA-860 cooling-system metadata (75 active CONUS `RC`/`OC` cooling-pond plants, pond area/volume/depth, cooling types), EIA-923 Schedule 8D monthly intake/discharge water temperatures & GPM withdrawal/discharge/consumption rates, EIA-923 nuclear generation, and U.S. NRC daily reactor `%` thermal power (`2018–2025`) via Catalyst Cooperative's open PUDL Parquet archive (`v2026.11.0`) and `nrc.gov`.
   - **EPA CAMD Hourly CEMS Fossil Heat Input (`thermal/cems.py`):** Archives **19.67M hourly unit records** (`2018–2025`) across **84 CONUS complexes / 90 plants / 320 units** from Catalyst Cooperative PUDL `v2026.11.0` (`core_epacems__hourly_emissions.parquet` + `core_epa__assn_eia_epacamd.parquet`), linked through EIA-860 boiler-to-cooling associations (excluding 48 simple-cycle `GT` peakers and 27 tower-only boilers on 13 mixed pond+tower stations; median monthly fuel correlation vs. EIA-923 $r = 0.9946$), with strictly causal rolling windows (`1h/24h/72h/168h`) and pond-specific thermal-relaxation exponential memory $\tau_k$ (`hybrid_tau`).
   - **Landsat 8/9 Collection 2 L2 (Planetary Computer):** Single-scaled Collection 2 DN-to-°C conversion (`rescale=False` to prevent Kelvin double-scaling), Landsat 8/9 platform filtering, auto-selected local UTM projection (true 30 m pixels), `qa_pixel` Bit 0/1–5/7 + optical MNDWI water masking, versioned config-hashed caching, and built-in `ILLINOIS_COOLING_LAKES` registry (`Braidwood`, `LaSalle`, `Dresden`, `Clinton`).
   - **ECOSTRESS Collection 2 L2T Diurnal LST (`thermal/ecostress.py`, NASA LP DAAC Earthdata Cloud):** Diurnal-stratified 70 m `ECO_L2T_LSTE` v002 COG ingestion across all four 6-hour local-solar-time windows (`00–06h`, `06–12h`, `12–18h`, `18–24h`), pixel-aligned onto each lake's exact Landsat `64×64` UTM grid with Collection 2 cloud/QC/uncertainty & ERA5 thin-cirrus QA (`1,369` scenes across `89` CONUS complexes).
   - **Open-Meteo Historical ERA5 Archive:** Cached hourly/daily `AirTemp_C`, `RH_pct`, `Shortwave_Wm2`, `Wind_ms`, `WetBulb_C`, `K_s_W_m2_K`, and `T_eq_C` with rolling 24h/72h/168h thermal-inertia windows.
   - **Upper Illinois River USGS Cascade:** Verified multi-gauge network (`Kankakee 05527500`, `Des Plaines Joliet 05537980`, `Des Plaines Channahon 05539670`, `Seneca 05543010` below Dresden, `Marseilles 05543500` discharge, `Starved Rock 05553700` below LaSalle, `Henry 05558300`) with column deduplication, bounded interpolation, and leak-free chronological splits with buffer gaps.
3. **2D Cooling-Pond Physics & Neural Operators (`thermal/pond_physics.py`, `thermal/operators_2d.py`, `thermal/river_2d.py`)**
   - `CoolingPondSimulator2D`: Fast M-matrix Red-Black Gauss-Seidel steady solver and CFL-stable transient 2D advection-diffusion-Edinger solver with incompressible potential flow around baffle dikes and real Landsat shorelines.
   - `ThermalPondOperator`: Factorized spectral convolution + water-mask-gated local residual conv + FiLM diurnal/meteorological conditioning + multi-resolution anchor-residual formulation. On the fused CONUS Landsat + ECOSTRESS + EPA CAMD CEMS archive (`3,972` scenes), the **28,064-parameter v2 diurnal CEMS model** (`thermal/checkpoints/thermal_pond_conus_diurnal_v2_cems.pt`, bundled by default in `mosartwmpy.thermal_pond`, sharing the exact 40-dim `mosartwmpy`-compatible interface with the Exp G baseline `thermal_pond_conus_diurnal_v2.pt`) achieves **`1.74 → 1.79 °C`** on held-out Landsat (`64×64 → 8×8`), slashes non-10:30 AM `8×8` ECOSTRESS error by **18–51%** across every diurnal window (`2.41 → 2.46 °C` combined vs. `3.05 °C` U-Net / `3.49 °C` FNO2d), cuts mixed pond+tower `8×8` RMSE by **`−0.20 °C`**, and improves 5-fold unseen-lake CV (`3.28 °C` all / `2.97 °C` unseen fossil Landsat). See [docs/THERMAL_POND_OPERATOR.md](docs/THERMAL_POND_OPERATOR.md) for architecture, checkpoints, `mosartwmpy` integration, validation plots, and tutorials.
   - Also includes repaired `FNO2dSurrogate`, `UNet2dSurrogate`, and mesh-free `SpectralDeepONet2d`.
4. **1D Cross-Scale River Models & Multi-Reach GNO (`thermal/river_models.py`, `thermal/river_graph.py`, `thermal/pino.py`)**
   - `CausalFNO1d` (repaired, strictly causal, physical mixing anchor): achieves **`0.66 °C` (1h) → `0.61 °C` (6h) → `0.57 °C` (24h MOSART-WM)** zero-shot on held-out Summer 2024 Seneca observations (`0.47 °C` hot-day MAE).
   - `DifferentiableRiverODE`: Continuous-time physics-informed ODE (`0.92 → 0.91 → 0.90 °C` across `1h → 6h → 24h`) with exact energy conservation under climate extremes.
   - `RiverThermalGNO`: Shared reach-length-parameterized directed graph operator across the 83 km Upper Illinois River cascade with embedded Rankine plant nodes—achieving **`0.52 °C` (Channahon), `0.63 °C` (Seneca), and `0.74 °C` (Starved Rock)** RMSE ($R^2 > 0.995$) with zero teacher forcing, plus compound heat-wave + drought stress testing.

---

## Quickstart

```bash
# Editable install in your Python >=3.10 environment
pip install -e .

# Run full unit & physics-invariant test suite
python -m unittest discover -s tests -v

# Run full CONUS cooling-pond archival pipeline & continental study
thermal-conus-fleet --stage all
thermal-conus-fleet --stage ecostress    # Requires NASA Earthdata Login in ~/.netrc
thermal-conus-fleet --stage cems         # Archives 19.7M hourly EPA CAMD CEMS unit-hours (PUDL S3)
thermal-conus-fleet --stage manifest
thermal-conus-study --stage all          # Or --stage ecostress / --stage cems for Exp G / Exp H

# Build, verify, or unpack the self-contained offline FAIR data package (MSD-LIVE / Zenodo)
thermal-data-package --build
thermal-data-package --verify-archive artifacts/data_package/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz

# Run Illinois empirical feasibility benchmark suite (Exp 1, 2, 3, 4)
thermal-benchmark --suite all

# Run individual repaired CLIs (set THERMAL_NO_PLOT=1 for headless execution)
THERMAL_NO_PLOT=1 thermal-pino
THERMAL_NO_PLOT=1 thermal-river2d
```

---

## Key Empirical Findings (Summary)

| Task | Result | Key Takeaway |
|---|---|---|
| Unforced Landsat `T(t) → T(t + ≤16d)` | `3.64–5.40 °C` RMSE | **Out of reach** without weather/plant forcing (pond memory is 2–4 days) |
| Weather-forced Braidwood Landsat (2024–25 holdout) | `1.16 °C` (Ridge+Template), `1.65–1.71 °C` (Neural Ops) | **Works today**; `ThermalPondOperator` stays flat (`1.71 → 1.67 °C`) across `30m → 240m` |
| 2D Baffled Ponds (`64×64 → 8×8` zero-shot) | `ThermalPondOp`: `2.24 → 3.78 °C` vs `FNO2d`: `3.85 → 7.31 °C` | **Hybrid spectral + mask-gated operator beats vanilla FNO & UNet by ~42–50%** |
| Real Illinois River `1h → 24h` Zero-Shot | `CausalFNO1d`: `0.57 °C` (`0.47 °C` hot-day MAE) | **Works strongly** once leakage is fixed and physical `T_mix` anchor is used |
| Real 83 km Multi-Reach `RiverThermalGNO` | `0.52 / 0.63 / 0.74 °C` RMSE ($R^2 > 0.995$) | **Ready for MOSART-WM pilot**; Dresden derating scales `28 → 60 MWe` under extreme heat/drought |
| Real EIA-923 + NRC Rankine Validation (All 10 U.S. Nuclear Ponds, 677 mos) | **`404.1` vs `462.8 MWe` obs** ($r = 0.83\text{–}0.97$ on 7/10) | **Zero-fit First-Law fills EIA-923 intake gaps** (Comanche Peak, Turkey Point) & river-makeup bias (Braidwood, LaSalle) |
| CONUS Cross-Sensor Landsat 8/9 vs. EIA-923 (67 Complexes, 1,654 scenes) | Pooled $r = 0.841$, **median per-lake $r = 0.924$**, bias `+0.28 °C` | `p15` skin temp is a near-unbiased national proxy for plant intake temp; 6/6 retired plants cool by `−2.69 °C` ($t=5.24$) |
| CONUS 5-Fold Unseen-Plant Zero-Shot Transfer (92 Complexes, 2,598 scenes) | **`ThermalPondOp`: `3.09 °C` RMSE / `1.67 °C` intake MAE** ($r = 0.967$) | Wins across **6/6 climate regions & 5/5 fuels**; cuts ambient `6.84 °C` RMSE in more than half with zero thermal history |
| CONUS 2024–25 Holdout & `64→8` Resolution Transfer (91 Lakes, 674 scenes) | **`ThermalPondOp` (27.7k): flat `1.79 → 1.79 °C`** vs `UNet 3.22 °C`, `FNO 2.72 °C` | Pooling 91 lakes beats per-lake Ridge (`2.36 °C`) by 24% & achieves **0.00 °C drift** down to MOSART-WM `8×8` scale |
| CONUS Multi-Sensor Diurnal Fusion: Landsat + ECOSTRESS (89 Lakes, 3,972 scenes) | **`ThermalPondOp` v2 (28.1k): `1.74 → 1.83 °C` Landsat; `3.18 → 3.30 °C` ECOSTRESS** | Slashes non-10:30 AM `8×8` error by **18–50%** across all 4 diurnal bins & improves `8×8` EIA-923 intake MAE (`3.84 → 3.30 °C`, `r=0.821`) |
| CONUS EPA CAMD Hourly CEMS Fossil Forcing (84 Complexes, 19.7M unit-hours, Exp H) | **Outage cooling `−2.31 °C` ($t=-9.5$); Coal Rankine `0.71% → 1.66%`; Mixed `8×8` `−0.20 °C`; Zero-Shot `3.35 → 3.28 °C`** | Resolves 283 sub-monthly fossil outages & 13 mixed pond+tower stations within the exact 40-dim `mosartwmpy`-compatible schema (`2.46 °C` `8×8` combined, `2.17 °C` NGCC; bundled default in `mosartwmpy`) |
| CONUS Compound Heatwave Stress Test (88 Active Plants, 97.8 GW) | **`3.1 → 4.8 → 15.3 → 36.6 GW`** lost (`Baseline → +2/+4/+6 °C`) | Closed `RC` ponds (`21.7%` lost at `+4 °C`) suffer **6× higher fractional risk** than once-through `OC` ponds (`3.6%`) |

See [docs/CONUS_COOLING_POND_STUDY.md](docs/CONUS_COOLING_POND_STUDY.md) for the full continental study and [docs/FEASIBILITY_REPORT.md](docs/FEASIBILITY_REPORT.md) for the Illinois pilot & river-network GNO benchmarks.
