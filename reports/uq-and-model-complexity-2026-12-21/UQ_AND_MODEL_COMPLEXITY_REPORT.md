# CONUS Cooling-Pond Uncertainty Quantification and Model-Complexity Hierarchy (`uq-and-model-complexity-2026-12-21`)

**Date:** December 21, 2026  
**Report ID:** `uq-and-model-complexity-2026-12-21`  
**Primary Engine / Dataset:** `thermal` CONUS Cooling-Pond Archive (99 plants / 94 complexes / 3,972 Landsat 8/9 + ECOSTRESS scenes / 19.7M EPA CAMD CEMS unit-hours / 94 ERA5 hourly archives, 2018-2025)  
**Core Deliverables:** End-to-End Uncertainty Quantification (`thermal/uncertainty.py`) + 0D/1D/2D Model Complexity Assessment (`thermal/pond_models_simple.py`, `thermal/conus_uq_complexity.py`)  
**Companion Reference Document:** [COMPARISON_MODELS.md](COMPARISON_MODELS.md) _(Complete Mathematical and Architectural Reference for 0D, 1D, 2D Tiers and UQ Methods)_

---

## 1. Executive Summary

We audited upstream data uncertainties across all six data feeds in the CONUS cooling-pond archive, constructed a full **0D -> 1D -> 2D** model hierarchy (11 model variants evaluated on identical chronological, zero-shot, in-situ EIA-923, nuclear Rankine, and compound heatwave benchmarks), and propagated data, physical-parameter, neural-ensemble, and thermodynamic-threshold uncertainties via **Mondrian conformal calibration**, **4,000-draw Monte Carlo**, and **Saltelli/Sobol variance decomposition**.

1. **Can we get reliable results relative to data and model error? Yes for warming direction, smooth backpressure derating, and historical fleet aggregates; No for deterministic 0/1 thermal-trip counts or precise single-plant trip lists:**
   - **Historical nuclear Rankine validation** is solid: observed 10-station summer derating (`452.4 MWe`) sits dead-center inside both 0D (`432.1 MWe`, 90% CI `[258.0, 663.9]`) and 1D (`431.4 MWe`, 90% CI `[267.0, 651.1]`) predictive intervals, with 1D covering **8/10 stations** (vs. 7/10 for 0D; [historical_rankine_uq.csv](data/historical_rankine_uq.csv)).
   - **Smooth Rankine backpressure derating under `+4 C` warming** is tight and trustworthy (`2C` 10:30h: `3.74 GW`, 90% CI `[2.31, 5.58] GW`; plant rank stability Spearman $\rho = 0.968$), with **83%** of its variance driven by Rankine condenser curve parameters (`G5`), not water-temperature error.
   - **Total capacity loss including the `40 C` safety-trip cliff is dominated by uncertainty:** `2C` (10:30h) spans **`9.65 GW` (90% CI `[3.79, 26.58] GW`)** and `0A` steady spans **`24.13 GW` (`[10.26, 42.68] GW`)**. Zero of 24 adjacent scenario pairs have disjoint 90% CIs ([heatwave_scenario_separability.csv](data/heatwave_scenario_separability.csv)), although the *paired* monotonic warming direction holds in **100%** of Monte Carlo worlds. Single-plant Top-15 membership Jaccard drops to **`0.429`** because dozens of gigawatts sit in the `36-40 C` pre-cliff zone.
2. **Symmetric uncertainty creates a large upward Jensen cliff bias relative to deterministic heatwave estimates:**
   - The published deterministic `0A` Exp F model ([conus_observational.py](../../thermal/conus_observational.py#L365-L492)) predicts `4.82 GW` (`+2 C`) and `15.27 GW` (`+4 C`), whereas propagating zero-mean parameter and model uncertainty pushes the Monte Carlo median to **`13.87 GW` (+188%)** at `+2 C` and **`24.13 GW` (+58%)** at `+4 C`. Deterministic point estimates systematically understate expected trip risk when large baseload fleets sit `0.1-2.0 C` below a hard trip cliff.
   - Structural model choice (0D steady vs. 0D transient vs. 1D plug-flow vs. 2D operator at 10:30h vs. 15:00h) produces a **`2.7x` spread** in `+4 C` median fleet loss (`9.65` to `26.32 GW`), comparable to the entire parametric/data uncertainty band.
3. **What order of model complexity is needed? 0D ML is sufficient for scalar intake and Rankine derating on monitored ponds; 1D physics fixes once-through and outfall bias at negligible cost; 2D is justified only for spatial plume mapping, compliance areas, and unseen-plant screening:**
   - On held-out 2024-2025 scenes (`n = 1,090`), a **7,430-parameter 0D physics-anchored scalar MLP (`0C_Scalar_MLP_Ens`)** with zero 2D grid runs **225x faster** than 2D `ThermalPondOperator` (`0.031` vs. `6.98 ms / 100 ponds`), matches satellite intake `p15` MAE within `0.08 C` (`1.66` vs. `1.58 C`), **beats 2D on Rankine efficiency MAE (`0.110` vs. `0.168 pp`)**, and **beats 2D on independent in-situ EIA-923 intake thermometers (`3.41 C`, `r = 0.824` vs. `3.67 C`, `r = 0.797`)** ([model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv)).
   - Pure-physics **1D analytical plug-flow (`1A_PlugFlow_NTU`)** improves over 0D steady across Landsat bulk (`4.68` vs. `4.72 C`), outfall `p95` (`4.40` vs. `5.53 C`), and nuclear station coverage (`8/10` vs. `7/10`, capturing Dresden `OC`). The 1D neural operator (`1C_ThermalPond1D_Ens`) recovers half the spatial RMSE gap from 0D (`3.04 C`) to 2D (`2.45 C`) at `2.75 C` (`R^2 = 0.33`), showing roughly half of within-lake thermal structure is 1D outfall-to-intake cooling and half is genuinely 2D baffle/lateral geometry.
   - **2D `ThermalPondOperator` (`2C`) earns its complexity** on full spatial plume fields (`2.45 C` at `64x64`, `2.30 C` at `8x8`, `R^2 = 0.50`), tightest satellite conformal intervals (`8.05 C` 90% width vs. `9.50 C` 0D / `15.79 C` physics), and **unseen-plant zero-shot transfer** (`3.39 C` field RMSE, `1.88 C` `p15` MAE, `8.40 C` 90% width vs. `9.96 C` 0D; [model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv)).
4. **Data-quality bottlenecks are now ranked quantitatively:**
   - Saltelli Sobol indices at `+4 C` show total fleet-loss variance is governed by **thermal trip threshold uncertainty (`ST = 0.42-0.46`)**, **spatial/intake model & skin-to-intake error (`ST = 0.43-0.44`)**, and **meteorology/$K_s$/humidity regime (`ST = 0.24-0.30`)** ([heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv)). Improving plant-level trip limits, calibrating skin-to-bulk intake translation (especially ECOSTRESS nighttime `-5.78 C` cold bias), and constraining heatwave humidity scaling (`+2.27 C` shift between constant-RH and constant-$q$ at `+4 C`) will reduce decision uncertainty far more than further tuning 2D neural architectures.

---

## 2. Upstream Data-Source & Physical-Parameter Uncertainty Audit

Before fitting probabilistic models, we measured concrete empirical discrepancies directly across the six archived data streams (`thermal/uncertainty.py`, [audit_data_source_uncertainties](../../thermal/uncertainty.py#L343-L441)).

![Figure 1: Empirical Upstream Data-Source and Physical-Parameter Uncertainty Audit](figures/fig1_upstream_data_uncertainty_audit.png)
**Figure 1:** _(a) Temperature-scale discrepancies and spreads (median and p10-p90 range in C or K) across satellite retrievals, skin-to-intake translation, interannual JJA extremes, and warming humidity assumptions; (b) relative spreads (%) in hourly CEMS vs. monthly EIA fossil heat loads, satellite vs. EIA-860 pond surface area, and evaporative wind-function $K_s$ parameterizations._

<details>
<summary><strong>Table 1: Upstream Data-Source and Physical-Parameter Uncertainty Budget (Click to expand)</strong></summary>

**Table 1:** _Empirical error distributions measured directly from [data_source_uncertainty_audit.csv](data/data_source_uncertainty_audit.csv) across the 2018-2025 CONUS cooling-pond archive._

| Category | Component | $n$ | Median | Spread (Std) | p10 | p90 | Unit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Satellite / Skin | Near-coincident morning ECOSTRESS - Landsat ($\le 48\text{ h}$) | 379 | -0.60 | 6.94 | -8.69 | +7.89 | C |
| Satellite / Skin | ECOSTRESS afternoon `p15` - EIA-923 intake | 222 | +0.62 | 6.24 | -4.87 | +7.03 | C |
| Satellite / Skin | ECOSTRESS night `p15` - EIA-923 intake | 179 | **-5.78** | 5.41 | -10.44 | -0.49 | C |
| Satellite / Skin | Landsat `p15` - EIA-923 intake (scene level) | 1,654 | +0.27 | 4.73 | -4.71 | +5.10 | C |
| Satellite / Skin | Per-lake bulk-to-intake offset (`med - EIA`) | 67 | +0.95 | **2.73** | -0.77 | +3.78 | C |
| Satellite / Skin | ECOSTRESS native retrieval error (`lst_err_med_k`) | 1,369 | +1.44 | 0.68 | +0.80 | +2.56 | K |
| Meteorology / $K_s$ | `+4 C` warming: $T_e(\text{const RH}) - T_e(\text{const } q)$ | 84 | **+2.27** | 0.26 | +2.03 | +2.40 | C |
| Meteorology / $K_s$ | Interannual std of JJA 72h `p95` $T_e$ (2018-2025) | 84 | +0.63 | 0.17 | +0.41 | +0.87 | C |
| Operations | Fossil 72h CEMS vs. monthly EIA relative divergence | 2,581 | -0.03 | 0.60 | -0.95 | +0.40 | frac |
| Geometry | Satellite / Reconciled EIA-860 pond area ratio | 84 | 0.82 | 6.91 | 0.30 | 1.01 | ratio |
| Geometry | EIA-860 derived pond depth (8/84 hit 1.5 m clamp) | 84 | 3.96 | 2.98 | 1.55 | 8.33 | m |
| Meteorology / $K_s$ | Surface $K_s$ relative spread (Brady / RH74 / Sweers) | 84 | 0.10 | 0.08 | 0.03 | 0.22 | frac |

</details>

> [!NOTE]
> **Three upstream findings directly shape every downstream uncertainty bound:**
> 1. **Per-lake bulk-to-intake spread (`std = 2.73 C`, p10-p90 `[-0.8, +3.8] C`):** Replacing lake-specific hydrodynamics with a single scalar `1.27 C` offset (as in deterministic Exp F) omits substantial cross-lake structural variance.
> 2. **ECOSTRESS nocturnal cold bias (`-5.78 C` vs. EIA-923 intake):** At night (`00-06h`), cool radiative skin layers combine with 70 m IFOV land-edge adjacency on narrow ponds, making raw nighttime ECOSTRESS `p15` much colder than submerged condenser intake thermometers.
> 3. **Humidity warming regime (`+2.27 C` at `+4 C`):** Assuming constant relative humidity (humid Gulf/Midwest heatwave) adds ~28% atmospheric water vapor compared to constant specific humidity (dry continental heat dome), shifting equilibrium water temperatures by `+2.0 to +2.4 C` across all 84 active complexes.

---

## 3. Model-Complexity Hierarchy on Held-Out 2024-2025 Scenes (0D -> 1D -> 2D)

All 11 variants (`0A` through `2C`, implemented in [pond_models_simple.py](../../thermal/pond_models_simple.py) and [uncertainty.py](../../thermal/uncertainty.py)) were evaluated on the exact same held-out **2024-2025 CONUS test set** (`n = 1,090` scenes: 676 Landsat + 414 ECOSTRESS across 89 complexes, trained strictly on `2018-2023`, `n = 2,882` with EPA CAMD CEMS `hybrid_tau` forcing). For `1C`, 1D streamline profiles were projected onto 2D water masks so every bulk, `p15`, and `p95` metric is strictly water-area-weighted.

![Figure 2: Model-Complexity Hierarchy Shootout on Held-Out 2024-2025 Scenes](figures/fig2_model_complexity_2024_2025_shootout.png)
**Figure 2:** _(a) Held-out 2024-2025 accuracy across all 11 model variants ordered by 64x64 field RMSE; (b) intake p15 MAE versus CPU inference latency (log scale, ms per 100 ponds), illustrating the Pareto knee at 0C Scalar MLP and 2C ThermalPond2D; (c) within-lake spatial pattern R^2 versus outfall hotspot p95 MAE._

<details>
<summary><strong>Table 2: Held-Out 2024-2025 Model-Complexity Benchmark Across 0D, 1D, and 2D Tiers (Click to expand)</strong></summary>

**Table 2:** _Chronological 2024-2025 holdout metrics from [model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv), sorted ascending by 64x64 water field RMSE (primary sort key). Latency measured on CPU per 100 pond evaluations._

| Model | Tier | Params | Latency (ms/100) | **64x64 Field RMSE (C)** | 8x8 Field RMSE (C) | 64x64 Landsat RMSE (C) | Spatial $R^2$ | Intake `p15` MAE (C) | Hotspot `p95` MAE (C) | Rankine Eff. MAE (pp) | EIA-923 Intake MAE 8x8 (C) | EIA-923 $r$ (8x8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2C_ThermalPond2D_Ens`** | 2D ML | 28,285 | 6.98 | **2.45** | **2.30** | **1.78** | **0.497** | **1.58** | **1.88** | 0.168 | 3.67 | 0.797 |
| `1C_ThermalPond1D_Ens` | 1D ML | 25,562 | 1.82 | **2.75** | 2.49 | 2.10 | 0.327 | 1.88 | 2.35 | 0.154 | 3.68 | 0.804 |
| `2B_Ridge_Template` | 2D Stat | 1,183 | 32.99 | **2.97** | 2.78 | 2.40 | 0.420 | 2.06 | 2.37 | 0.121 | 3.72 | 0.773 |
| `0C_Scalar_MLP_Ens` | 0D ML | 7,430 | **0.031** | **3.04** | 2.79 | 2.65 | 0.000 | 1.66 | 2.00 | **0.110** | **3.41** | **0.824** |
| `0C_Scalar_Ridge` | 0D ML | 123 | 0.027 | **3.31** | 3.07 | 3.03 | 0.000 | 2.03 | 2.63 | 0.191 | 3.58 | 0.809 |
| `2A_PDE_Prior_Cal` | 2D Physics | 0 | 250.0 | **4.05** | 3.80 | 3.39 | 0.154 | 3.14 | 3.28 | 0.278 | 3.82 | 0.792 |
| `1A_PlugFlow_NTU` | 1D Physics | 0 | 0.051 | **4.68** | 4.69 | 4.34 | 0.238 | 3.68 | 4.40 | 0.551 | 4.24 | 0.739 |
| `0A_Steady_FirstLaw` | 0D Physics | 0 | 0.033 | **4.72** | 4.68 | 4.56 | 0.000 | 3.76 | 5.53 | 0.623 | 3.98 | 0.765 |
| `0A_Steady_Offset1.27C` | 0D Physics | 1 | 0.033 | **4.72** | 4.68 | 4.56 | 0.000 | 3.76 | 4.69 | 0.555 | 4.07 | 0.770 |
| `0B_Transient_ODE` | 0D Physics | 0 | 1.17 | **4.92** | 4.87 | 4.92 | 0.000 | 3.83 | 6.09 | 0.408 | 3.79 | 0.772 |
| `1B_Transient_ADE` | 1D Physics | 0 | 41.16 | **5.03** | 5.02 | 4.81 | 0.205 | 4.07 | 4.90 | 0.503 | 4.17 | 0.742 |

</details>

> [!IMPORTANT]
> **Why `0C_Scalar_MLP_Ens` matches or beats 2D on scalar intake & EIA-923 thermometers (and where 2D genuinely wins):**
> 1. **Direct scalar supervision vs. pixel-averaged loss:** `0C_Scalar_MLP_Ens` directly optimizes `[T_bulk, T_p15, T_p95]` from the 40-dim meteorological, diurnal, CEMS, and pond-metadata forcing vector without fighting pixel-level spatial noise, achieving `3.41 C` MAE (`r = 0.824`, bias `-0.17 C`) against independent in-situ EIA-923 thermometers and `0.110 pp` Rankine efficiency MAE at **225x lower CPU latency** than 2D.
> 2. **Why `0B_Transient_ODE` looks slightly worse on satellite skin (`4.92 C`) yet beats `0A` on EIA-923 (`3.79` vs. `3.98 C`):** True bulk pond thermal inertia dampens rapid daytime radiative excursions, moving closer to submerged EIA-923 intake thermometers while increasing the gap to 10:30 AM / 15:00 PM skin temperatures.
> 3. **Where 1D and 2D earn their complexity:** Pure-physics 1D (`1A`) slashes outfall hotspot `p95` MAE by `1.14 C` (`5.53 -> 4.40 C`) over 0D steady with zero tuning. Adding 1D ML (`1C`) captures roughly half the spatial error reduction from 0D (`3.04 C`, $R^2=0$) to 2D (`2.45 C`, $R^2=0.50$), leaving the remaining `~0.30 C` pixel RMSE and `+0.17` $R^2$ to genuinely 2D baffle dikes, bays, and lateral dead zones.

---

## 4. Zero-Shot Unseen-Plant Transfer & Mondrian Conformal UQ

We next tested whether higher dimensionality improves generalization to **strictly unseen power plants** (5-fold complex-grouped CV across 92 complexes / 3,972 scenes, zero spatial leakage) and audited **calibrated uncertainty interval widths** across satellite skin targets, independent in-situ EIA-923 intake thermometers, and heterogeneous data regimes.

![Figure 3: Zero-Shot Unseen-Plant Transfer and Mondrian Conformal UQ Diagnostics](figures/fig3_zeroshot_unseen_plants_and_uq_calibration.png)
**Figure 3:** _(a) 5-fold complex-grouped zero-shot transfer errors across 92 unseen CONUS lakes; (b) Mondrian conformal-calibrated 90% prediction interval widths and empirical coverages comparing satellite p15 targets against independent in-situ EIA-923 intake thermometers; (c) heterogeneity of 2C calibrated 90% interval width across sensors, diurnal windows, cooling types, and operational data tiers; (d) 2C 5-member ensemble epistemic spread across out-of-distribution heatwave warming (+0 to +6 C) at 10:30h vs. 15:00h._

<details>
<summary><strong>Table 3: Zero-Shot Unseen-Plant Transfer (5-Fold CV) and Conformal UQ Calibration Summary (Click to expand)</strong></summary>

**Table 3:** _Zero-shot 5-fold unseen-plant transfer ([model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv), sorted ascending by all-sensor field RMSE) and held-out 2024-2025 Mondrian conformal calibration ([uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv))._

**Part A — 5-Fold Unseen-Plant Zero-Shot Transfer (92 Complexes)**

| Model (Unseen Plants) | Tier | **Field RMSE All (C)** | Field RMSE Landsat (C) | Intake `p15` MAE (C) | Hotspot `p95` MAE (C) | EIA-923 Intake MAE (C) | EIA-923 $r$ | Unseen 90% Cov | Unseen 90% Width (C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2C_ThermalPond2D_ZS`** | 2D ML | **3.39** | **3.20** | **1.88** | **2.54** | 3.77 | 0.796 | 90.0% | **8.40** |
| `1C_ThermalPond1D_ZS` | 1D ML | **3.66** | 3.43 | 2.12 | 2.84 | 3.81 | 0.786 | 89.8% | 9.99 |
| `0C_Scalar_MLP_ZS` | 0D ML | **3.77** | 3.54 | 2.17 | 2.60 | 3.81 | 0.785 | 89.9% | 9.96 |
| `0C_Scalar_Ridge_ZS` | 0D ML | **3.90** | 3.67 | 2.30 | 2.94 | **3.75** | **0.801** | 89.9% | 9.74 |
| `1A_PlugFlow_NTU` | 1D Physics | **5.19** | 4.98 | 3.82 | 4.79 | 4.08 | 0.757 | 90.1% | 15.14 |
| `0A_Steady_FirstLaw` | 0D Physics | **5.21** | 5.08 | 3.92 | 5.99 | 4.21 | 0.752 | 90.2% | 15.78 |
| `0B_Transient_ODE` | 0D Physics | **5.21** | 5.20 | 3.86 | 6.41 | 3.86 | 0.768 | 89.8% | 15.63 |
| `1B_Transient_ADE` | 1D Physics | **5.39** | 5.27 | 4.11 | 5.19 | 4.22 | 0.762 | 89.8% | 16.06 |

**Part B — Held-Out 2024-2025 Mondrian Conformal Calibration and Sharpness**

| Model | Target | Slice | CRPS (C) | Raw 90% Cov | Cal 90% Cov | **Cal 90% Width (C)** | Epistemic Var Frac | Spearman($|e|, \sigma$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2C_ThermalPond2D (64x64)` | Sat `p15` | All 2024-25 | **1.18** | 95.8% | 92.6% | **8.05** | 5.8% | 0.362 |
| `2C_ThermalPond2D (64x64)` | Sat `p15` | Landsat 8/9 | **0.89** | 96.3% | 91.9% | **5.76** | 6.0% | - |
| `2C_ThermalPond2D (64x64)` | Sat `p15` | ECOSTRESS All | 1.65 | 94.9% | 93.7% | **11.79** | 5.3% | - |
| `2C_ThermalPond2D (8x8)` | Sat `p15` | All 2024-25 | 1.27 | 88.2% | 84.0% | 6.13 | 9.2% | 0.359 |
| `0C_Scalar_MLP_Ens` | Sat `p15` | All 2024-25 | 1.20 | 86.9% | 95.8% | 9.50 | 16.2% | 0.330 |
| `1C_ThermalPond1D_Ens` | Sat `p15` | All 2024-25 | 1.36 | 83.9% | 94.9% | 10.19 | 16.1% | 0.366 |
| `1A_PlugFlow_NTU` | Sat `p15` | All 2024-25 | 3.20 | 27.6% | 90.5% | 15.29 | - | - |
| `0A_Steady_Offset1.27C` | Sat `p15` | All 2024-25 | 3.28 | 26.7% | 91.3% | 15.79 | - | - |
| `2C_ThermalPond2D (8x8)` | EIA-923 Intake | All 2024-25 | 2.89 | 59.6% | 84.1% | **12.69** | - | 0.317 |
| `1C_ThermalPond1D_Ens` | EIA-923 Intake | All 2024-25 | 2.81 | 55.8% | 95.2% | 18.06 | - | 0.305 |
| `0C_Scalar_MLP_Ens` | EIA-923 Intake | All 2024-25 | **2.72** | 56.8% | 95.6% | 19.79 | - | 0.229 |

</details>

> [!IMPORTANT]
> **Key UQ calibration takeaways across heterogeneous data sources:**
> - **Data noise (aleatoric) dominates model weights (epistemic):** Across all three neural tiers, epistemic ensemble variance is only **5.8-16.2%** of total variance in-distribution; **84-94%** is irreducible aleatoric spread driven by sensor quality, meteorology, and unmeasured pond operations.
> - **ECOSTRESS intervals are double Landsat intervals:** On held-out `p15`, 2C calibrated 90% intervals are **`5.76 C` (`+/-2.9 C`) on Landsat 8/9** versus **`11.79 C` (`+/-5.9 C`) on ECOSTRESS** (`12.54 C` afternoon, `11.09 C` night).
> - **Satellite-trained uncertainty severely undercovers in-situ EIA-923 thermometers without cross-sensor calibration:** Raw satellite uncertainty covers only **56-60%** of monthly EIA-923 intake measurements. After Mondrian conformal recalibration against EIA-923, 90% intervals widen to **`12.7-19.8 C`** (reflecting monthly averaging vs. instantaneous skin overpasses, plus river-makeup reporting anomalies).
> - **Note on `2C (8x8)` slight undercoverage (`84.0%`):** Calibrating conformal multipliers on `64x64` OOB residuals and transferring them zero-shot to `8x8` slightly undercovers (`84%` vs. `90%`), meaning MOSART-WM `8x8` deployments should calibrate conformal scores directly at `8x8` resolution.

---

## 5. Historical Rankine UQ Validation Across All 10 U.S. Nuclear Stations

To ground our UQ propagation against real power-plant generation losses (independent of satellite skin temperatures), we propagated pond area, $K_s$, intake-offset, and Rankine condenser uncertainties (`N = 1,500` MC draws) across all **10 U.S. nuclear cooling-pond stations** during full-power months (`NRC >= 98%`, winter DJF vs. summer JJA).

![Figure 4: Historical Rankine Condenser UQ Validation Across All 10 U.S. Nuclear Stations](figures/fig4_historical_nuclear_rankine_uq.png)
**Figure 4:** _(a) Station-level observed summer MWe loss (terracotta diamonds) against 0D steady First-Law and 1D analytical plug-flow NTU 90% prediction intervals; (b) 10-station nuclear fleet aggregate observed summer loss (`452.4 MWe`) compared with 0D and 1D 90% predictive intervals._

<details>
<summary><strong>Table 4: Historical Nuclear Summer Capacity Loss Validation (0D vs. 1D with 90% CIs) (Click to expand)</strong></summary>

**Table 4:** _Observed vs. predicted summer backpressure capacity loss (MWe) from [historical_rankine_uq.csv](data/historical_rankine_uq.csv), sorted descending by observed summer loss._

| Station (State) | Mode | Full-Power Months | **Observed Loss (MWe)** | 0D p50 [p05, p95] (MWe) | In 0D 90% CI? | 1D p50 [p05, p95] (MWe) | In 1D 90% CI? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| South Texas Project (TX) | RC | 68 | **80.6** | 71.5 [42.4, 108.0] | Yes | 64.8 [40.0, 97.8] | Yes |
| LaSalle (IL) | RC | 71 | **77.2** | 76.8 [47.4, 117.3] | Yes | 62.1 [37.7, 94.9] | Yes |
| Braidwood (IL) | RC | 75 | **64.1** | 69.6 [41.8, 107.8] | Yes | 56.1 [33.4, 86.8] | Yes |
| **Dresden (IL)** | **OC** | 60 | **62.0** | 26.8 [11.6, 45.5] | **No** | **67.0 [42.7, 99.5]** | **Yes** |
| Comanche Peak (TX) | RC | 67 | **48.7** | 83.0 [51.7, 125.4] | No | 79.2 [50.2, 117.5] | No |
| Turkey Point (FL) | RC | 62 | **35.3** | 41.4 [28.6, 59.1] | Yes | 42.3 [29.6, 58.9] | Yes |
| H B Robinson (SC) | RC | 73 | **28.2** | 15.1 [7.8, 24.0] | No | 15.9 [9.3, 24.8] | No |
| Wolf Creek (KS) | RC | 64 | **25.0** | 18.6 [8.6, 30.8] | Yes | 17.0 [8.5, 28.3] | Yes |
| V C Summer (SC) | RC | 77 | **21.0** | 17.3 [9.1, 27.6] | Yes | 17.2 [9.6, 27.6] | Yes |
| Clinton (IL) | RC | 60 | **10.5** | 12.0 [4.3, 21.5] | Yes | 11.2 [4.2, 19.9] | Yes |
| **All 10 Nuclear Stations** | **ALL** | **677** | **452.4** | **432.1 [258.0, 663.9]** | **Yes (7/10)** | **431.4 [267.0, 651.1]** | **Yes (8/10)** |

</details>

This validation provides an essential reality check: even when **zero** safety trips occur, the honest 90% uncertainty on fleet-wide summer nuclear Rankine loss spans **`+/-45%` (`267-651 MWe`)**, driven primarily by condenser backpressure parameters and effective pond cooling area. Upgrading from 0D to 1D plug-flow resolves Dresden (`OC`) without adding any fitted parameters (`7/10 -> 8/10` stations covered), while Comanche Peak (deep reservoir thermal stratification) and H B Robinson (narrow intake cove) remain structural outliers.

---

## 6. CONUS Compound Heatwave Stress Test (`Exp F`): Deterministic vs. Full UQ Across 0D, 1D, and 2D

We extended `Exp F` across all **88 active CONUS cooling-pond plants (`97.82 GW`)** to run **five model tiers** (`0A_steady`, `0B_transient`, `1A_plugflow`, `1B_ade`, and the actual 5-member `2C_operator2d` ensemble evaluated at `8x8` MOSART-WM resolution at both `10:30h` and `15:00h` local solar time) across `N = 4,000` correlated Monte Carlo draws (`MCSE <= 0.21 GW`) under both **fixed constant-RH** (original Exp F assumption) and **uncertain humidity regime** ($\alpha_{\text{RH}} \sim U[0.25, 1.0]$).

![Figure 5: CONUS Compound Heatwave Vulnerability UQ Across 0D, 1D, and 2D Tiers](figures/fig5_heatwave_exp_f_uq_and_complexity.png)
**Figure 5:** _(a) Total CONUS fleet capacity loss (GW, including 40 C safety trips) under constant-RH warming across 0D, 1D, and 2D tiers (median lines, 0A/2C 90% CI ribbons, and black X markers for published deterministic Exp F); (b) smooth Rankine backpressure derating only (no trip cliff); (c) Severe +4 C comparison exposing upward Jensen cliff bias (deterministic vs. MC median), structural spread across 0D/1D/2D, and humidity-regime shift; (d) posterior RC/OC fractional loss ratios at +4 C compared to the deterministic 6.0x estimate._

<details>
<summary><strong>Table 5: CONUS Compound Heatwave Fleet Capacity Loss (GW) Across 0D, 1D, and 2D Tiers with 90% CIs (Click to expand)</strong></summary>

**Table 5:** _CONUS compound heatwave fleet capacity loss ([heatwave_exp_f_uq_scenarios.csv](data/heatwave_exp_f_uq_scenarios.csv), 88 active plants = 97.82 GW, `N = 4,000` MC draws) under fixed constant-RH and uncertain humidity regimes._

**Part A — Fixed Constant-RH Scenarios Across Model Tiers**

| Model Tier | Scenario | Det. Total (GW) | **MC p50 Total [p05, p95] (GW)** | MCSE (GW) | Smooth p50 [p05, p95] (GW) | Tripped Plants (p50) | RC/OC Ratio p50 | $P(\text{RC} > 2\times \text{OC})$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0A_steady` | Baseline `p95` | 3.10 | **7.09** [2.60, 17.68] | 0.075 | 3.01 [1.84, 4.58] | 3 | 3.69x | 79.8% |
| `0A_steady` | Moderate `+2 C` | 4.82 | **13.87** [5.04, 28.51] | 0.115 | 3.72 [2.32, 5.55] | 8 | 4.46x | 85.7% |
| `0A_steady` | **Severe `+4 C`** | **15.27** | **24.13** [10.26, 42.68] | 0.157 | 4.46 [2.85, 6.59] | 15 | 3.69x | 80.7% |
| `0A_steady` | Extreme `+6 C` | 37.01 | **38.36** [19.96, 59.64] | 0.191 | 5.33 [3.46, 7.80] | 26 | 2.45x | 64.0% |
| `0B_transient` | **Severe `+4 C`** | 15.00 | **19.65** [8.20, 35.27] | 0.132 | 4.14 [2.62, 6.09] | 11 | **5.74x** | **92.5%** |
| `1A_plugflow` | Baseline `p95` | 3.13 | **6.03** [2.25, 17.28] | 0.078 | 3.02 [1.82, 4.65] | 3 | 1.48x | 36.8% |
| `1A_plugflow` | **Severe `+4 C`** | 9.95 | **23.14** [8.27, 46.08] | 0.184 | 4.48 [2.83, 6.72] | 14 | 1.68x | 36.2% |
| `1A_plugflow` | Extreme `+6 C` | 35.84 | **39.31** [17.55, 63.86] | 0.223 | 5.35 [3.41, 7.97] | 27 | 1.48x | 23.0% |
| `1B_ade` | **Severe `+4 C`** | 9.75 | **20.97** [7.63, 42.62] | 0.171 | 4.27 [2.68, 6.45] | 13 | 1.61x | 34.9% |
| `2C_operator2d` (10:30h) | Baseline `p95` | 2.33 | **2.82** [1.42, 5.53] | 0.022 | 2.29 [1.32, 3.58] | 1 | 1.49x | 32.3% |
| `2C_operator2d` (10:30h) | Moderate `+2 C` | 4.05 | **4.57** [2.19, 11.25] | 0.047 | 2.96 [1.78, 4.49] | 2 | 1.95x | 47.6% |
| `2C_operator2d` (10:30h) | **Severe `+4 C`** | **6.79** | **9.65** [3.79, 26.58] | 0.114 | **3.74** [2.31, 5.58] | 6 | 2.03x | 50.8% |
| `2C_operator2d` (10:30h) | Extreme `+6 C` | 18.58 | **25.37** [8.77, 51.07] | 0.205 | 4.69 [2.98, 6.91] | 18 | 1.52x | 29.4% |
| `2C_operator2d` (15:00h) | **Severe `+4 C`** | **21.47** | **26.32** [8.81, 53.58] | 0.214 | 4.75 [2.99, 7.05] | 19 | 1.55x | 30.3% |

**Part B — Humidity Warming Regime Sensitivity ($\alpha_{\text{RH}} \sim U[0.25, 1.0]$)**

| Model Tier | Scenario | Total p50 [p05, p95] (Const-RH, GW) | Total p50 [p05, p95] (Uncert. Hum., GW) | Median Drop from Dry-Heat-Dome Weighting |
| :--- | :--- | :---: | :---: | :---: |
| `0A_steady` | Severe `+4 C` | 24.13 [10.26, 42.68] | **19.26** [7.62, 37.00] | -4.87 GW (-20%) |
| `1A_plugflow` | Severe `+4 C` | 23.14 [8.27, 46.08] | **17.99** [5.98, 39.02] | -5.15 GW (-22%) |
| `2C_operator2d` (10:30h) | Severe `+4 C` | 9.65 [3.79, 26.58] | **7.22** [3.10, 20.65] | -2.43 GW (-25%) |
| `0A_steady` | Extreme `+6 C` | 38.36 [19.96, 59.64] | **28.71** [12.60, 50.87] | -9.65 GW (-25%) |
| `2C_operator2d` (10:30h) | Extreme `+6 C` | 25.37 [8.77, 51.07] | **15.94** [5.10, 40.27] | -9.43 GW (-37%) |

</details>

> [!IMPORTANT]
> **Three major mechanisms revealed by coupling 0D, 1D, and 2D with full UQ under heatwaves:**
> 1. **Jensen's convex-cliff bias:** Our deterministic `0A` baseline reproduces the exact published Exp F numbers (`3.10 -> 4.82 -> 15.27 -> 37.01 GW`). Yet under symmetric zero-mean UQ, MC medians jump dramatically (`7.09 -> 13.87 -> 24.13 -> 38.36 GW`) because ~80 GW of capacity sits just below `40 C`—positive temperature perturbations trigger 100% plant trips while negative perturbations only save ~1% smooth efficiency.
> 2. **Diurnal timing matters as much as dimensionality:** Running the 2D `ThermalPondOperator` ensemble at morning/daily-mean solar phase (`10:30h`, `9.65 GW`) vs. peak afternoon (`15:00h`, `26.32 GW`) swings `+4 C` fleet loss by **2.7x**, reflecting the learned `+2.2 C` afternoon diurnal skin/surface warming (`operator2d_heatwave_ood_epistemic.csv`). Whether condenser intakes submerged at 3-6 m depth experience the full afternoon surface skin swing is an open physical caveat that directly bounds whether true `+4 C` risk sits near `10 GW` or `26 GW`.
> 3. **Attenuation of the `RC / OC` structural ratio:** Under full UQ, `RC` ponds remain consistently riskier than `OC` ponds across every tier (`1.61x` to `5.74x`), but the deterministic `6.0x` headline ratio shrinks substantially in 1D (`1.68x`) and 2D (`2.03x`) once Gulf Coast `OC` stations (such as W A Parish and Cedar Bayou) pick up `12-25%` trip probability under `+/-2.5 C` intake uncertainty.

---

## 7. Global Variance Decomposition (Sobol) & Plant-Level Decision Reliability

To pinpoint exactly which uncertainty sources drive the wide intervals above—and whether we can reliably prioritize individual high-risk stations—we ran **Saltelli/Jansen grouped Sobol sensitivity analysis** (`N_base = 1,024`, 14,336 fleet evaluations per target) and computed plant-level trip probabilities and rank-stability metrics across all 88 active plants.

![Figure 6: Saltelli Sobol Sensitivity Attribution and Top-15 Plant Trip Probabilities](figures/fig6_sobol_sensitivity_and_plant_trip_reliability.png)
**Figure 6:** _(a) Saltelli total-order Sobol indices ($S_{Ti} \pm 1\text{ MCSE}$) across the six uncertainty groups at Severe +4 C for 2C ThermalPond2D, contrasting smooth Rankine derating against total capacity loss including safety trips; (b) Top-15 highest-expected-derate plants showing per-plant trip probability $P(T_{\text{in}} \ge T_{\text{trip}})$ across 0A, 1A, and 2C tiers alongside Top-15 membership probability._

<details>
<summary><strong>Table 6: Saltelli Sobol Variance Attribution and Top-15 Vulnerable Plant Trip Probabilities at Severe +4 C (Click to expand)</strong></summary>

**Table 6:** _Saltelli Sobol variance attribution ([heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv), `N_base = 1,024`) and Top-15 vulnerable plant trip probabilities ([heatwave_plant_trip_probabilities.csv](data/heatwave_plant_trip_probabilities.csv), sorted descending by `2C` expected derate) at Severe `+4 C`._

**Part A — Saltelli First-Order ($S_1$) and Total-Order ($S_T$) Variance Attribution (`2C_operator2d`)**

| Uncertainty Group | Smooth Derate `const_RH` $S_1$ | **Smooth Derate `const_RH` $S_T$** | Total Loss `const_RH` $S_1$ | **Total Loss `const_RH` $S_T$** | **Total Loss Uncert. Hum. $S_T$** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Thermal Trip Threshold (40 C Cliff)** | 0.000 | **0.000** | 0.248 | **0.458** ($\pm 0.032$) | **0.424** ($\pm 0.033$) |
| **Spatial / Intake Model & Residual** | 0.013 | **0.117** ($\pm 0.006$) | 0.339 | **0.436** ($\pm 0.025$) | **0.435** ($\pm 0.028$) |
| **Meteorology, $K_s$ & Humidity** | 0.062 | **0.045** ($\pm 0.002$) | 0.143 | **0.240** ($\pm 0.017$) | **0.305** ($\pm 0.025$) |
| Pond Geometry & Hydraulics | 0.006 | 0.021 ($\pm 0.001$) | 0.067 | 0.134 ($\pm 0.010$) | 0.145 ($\pm 0.012$) |
| Operational Heat Load (CEMS/EIA) | -0.013 | 0.006 ($\pm 0.000$) | 0.006 | 0.061 ($\pm 0.004$) | 0.072 ($\pm 0.005$) |
| **Rankine Condenser Curve** | **0.966** | **0.831** ($\pm 0.042$) | 0.019 | **0.011** ($\pm 0.001$) | **0.016** ($\pm 0.001$) |

**Part B — Top-15 Vulnerable Active CONUS Plants (`const_RH`; Rank Spearman $\rho = 0.875$ Total / $0.968$ Smooth; Top-15 Jaccard = $0.429$)**

| Plant (State) | Mode | Fuel | Cap (MW) | $T_{\text{in}}$ p50: 0A / 1A / 2C (C) | $P(\text{Trip})$: 0A / 1A / 2C | **2C Exp. Derate (MW)** | 2C Top-15 Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Cholla (AZ) | RC | COAL | 1,023 | 38.6 / 37.0 / 42.5 | 34% / 18% / **83%** | **856** | 86% |
| Comanche Peak (TX) | RC | NUC | 2,400 | 39.9 / 39.6 / 38.7 | 49% / 44% / 28% | **772** | 92% |
| Winyah (SC) | RC | COAL | 1,130 | 42.6 / 41.6 / 40.7 | 81% / 71% / **60%** | **705** | 68% |
| W A Parish (TX) | OC | COAL | 3,632 | 36.7 / 38.1 / 37.6 | 14% / 25% / 12% | **599** | 94% |
| Victor J Daniel Jr (MS) | RC | COAL | 2,908 | 40.4 / 39.6 / 37.4 | 55% / 44% / 14% | **518** | 90% |
| Gibson (IN) | RC | COAL | 3,132 | 39.7 / 39.0 / 37.3 | 45% / 36% / 12% | **513** | 92% |
| Welsh (TX) | RC | COAL | 1,000 | 39.7 / 39.2 / 39.8 | 45% / 38% / 47% | **499** | 48% |
| LaSalle (IL) | RC | NUC | 2,264 | 41.1 / 39.6 / 37.7 | 61% / 45% / 18% | **498** | 79% |
| Martin Lake (TX) | RC | COAL | 2,455 | 38.3 / 38.4 / 37.8 | 27% / 28% / 13% | **438** | 85% |
| Cedar Bayou (TX) | OC | NG_STEAM | 1,495 | 36.6 / 36.9 / 38.6 | 13% / 13% / 24% | **416** | 53% |
| South Texas Project (TX) | RC | NUC | 2,580 | 38.6 / 38.2 / 37.3 | 33% / 27% / 10% | **386** | 85% |
| Wilkes (TX) | RC | NG_STEAM | 883 | 38.4 / 38.8 / 39.3 | 28% / 33% / 38% | **375** | 37% |
| Braidwood (IL) | RC | NUC | 2,332 | 40.2 / 38.8 / 37.1 | 53% / 35% / 11% | **365** | 73% |
| Oak Grove (TX) | RC | COAL | 1,710 | 38.6 / 38.2 / 37.7 | 33% / 27% / 16% | **355** | 51% |
| Manatee (FL) | RC | NGCC | 2,751 | 37.1 / 37.5 / 37.1 | 17% / 19% / 9% | **286** | 8% |

</details>

---

## 8. Synthesis: What Order of Model Complexity Is Needed for Each Research Question?

Bringing the UQ error budget and the 0D -> 1D -> 2D benchmark ladder together yields a clear, research-question-specific engineering recommendation for `thermal` and `mosartwmpy`:

| Research Question | Recommended Complexity Tier | Why This Order Is Sufficient (or Required) | What Higher Complexity Buys vs. Cost |
| :--- | :--- | :--- | :--- |
| **RQ1: Bulk pond heat balance & historical operational attribution** (Exp C, H2) | **0D Transient ODE (`0B`)** or **1D Plug-Flow (`1A`)** | `0B` captures thermal inertia $\tau_k$ and beats `0A` on EIA-923 intake (`3.79` vs. `3.98 C`); `1A` adds outfall-intake separation with zero ML parameters and `0.05 ms / 100 ponds`. | 2D adds pixel maps, but bulk attribution is already resolved by 0D/1D. |
| **RQ2: Condenser intake temperature & Rankine backpressure derating on monitored ponds / `mosartwmpy` coupling** (Exp A, E, G) | **0D Physics-Anchored Scalar ML (`0C_Scalar_MLP_Ens`)** for speed + EIA fidelity; **1D Plug-Flow (`1A`)** for zero-ML physics | `0C_MLP` achieves `1.66 C` sat `p15` MAE (within `0.08 C` of 2D), **best Rankine efficiency MAE (`0.110 pp`)**, **best in-situ EIA-923 MAE (`3.41 C`, `r = 0.824`)**, built-in heteroscedastic UQ, and runs **225x faster** than 2D. | 2D tightens satellite `p15` 90% CI by `1.45 C` (`8.05` vs. `9.50 C`), but **does not improve** in-situ EIA-923 intake error (`3.67` vs. `3.41 C`). |
| **RQ3: Outfall hotspots (`p95`), 2D plume geometry & NPDES thermal-compliance area mapping** | **2D `ThermalPondOperator` (`2C`)** *(minimum: `1C` 1D operator for 1D channel gradients)* | Only 2D resolves baffled U-loops, bays, and lateral dead zones (`2.45 C` pixel RMSE, `R^2 = 0.50`, `1.88 C` `p95` MAE vs. `0C` `R^2 = 0` and `1C` `R^2 = 0.33`). | Justified whenever spatial exceedance fractions (`>32/35/40 C` area) or discharge mixing zones are the scientific output. |
| **RQ4: Zero-shot screening of unseen / unmonitored / newly proposed ponds** (Exp D) | **2D `ThermalPondOperator` (`2C_ZS`)** for spatial screening; **`0C_Ridge_ZS`** for fast bulk/EIA screening | On unseen plants, `2C_ZS` achieves the best pixel RMSE (`3.39 C`), best `p15` MAE (`1.88 C`), and **16% tighter 90% conformal intervals** (`8.40` vs. `9.96 C` 0D). On EIA-923 intake, `0C_Ridge_ZS` ties (`3.75` vs. `3.77 C`). | 2D geometry channels (`water_mask`, `shore_dist`, `powerhouse_prox`) genuinely reduce unseen-plant intake interval width by ~1.6 C. |
| **RQ5: Continental compound heatwave fleet vulnerability & climate risk** (Exp F / E3SM) | **Multi-Tier Ensemble (`0B` + `1A` + `2C`) with Probabilistic Trip Risk** | Structural model discrepancy (`9.65` to `26.32 GW` at `+4 C`) and diurnal/humidity assumptions rival all parametric UQ combined. No single deterministic tier can honestly bound thermal-trip cliff risk. | Report **smooth derating** (`2.3-7.0 GW`) separately from **probabilistic trip capacity**, and replace binary 0/1 flags with plant trip probabilities $P(\text{Trip})$. |

---

## 9. Practical Recommendations and Next Priorities

1. **Replace binary `40 C` trip flags in `Exp F` and `mosartwmpy` reporting with probabilistic trip risk:** Because `ST = 0.42-0.46` of total heatwave capacity-loss variance sits on the trip cliff, compiling plant-specific NPDES / NRC Ultimate Heat Sink limits (even for the top ~20 vulnerable baseload stations) will cut fleet-loss variance dramatically more than refining ML architectures.
2. **Resolve the submerged-intake vs. afternoon-skin coupling gap:** `2C_operator2d` at `10:30h` (`9.65 GW`) vs. `15:00h` (`26.32 GW`) demonstrates that diurnal skin warming must be carefully distinguished from submerged bulk condenser intake temperature (3-6 m depth) when coupling satellite-trained operators into `mosartwmpy`. Pairing 0D/1D transient bulk physics with a calibrated skin-to-bulk bias model (using in-situ USGS/EIA/plant thermistor profiles) is the highest-leverage next data addition.
3. **Consider adding `0C_Scalar_MLP_Ens` (or `1A_PlugFlow_NTU`) as a fast probabilistic option in `mosartwmpy.thermal_pond`:** For multi-decade CONUS E3SM / MOSART-WM ensembles where only scalar intake temperatures, Rankine derates, and evaporative losses are needed per timestep, `0C_Scalar_MLP_Ens` offers ~225x faster inference, equal-or-better EIA-923 accuracy, and built-in calibrated uncertainty bands, while retaining 2D `ThermalPondOperator` whenever 2D plume diagnostics or compliance maps are requested.

---

## 10. Reproducibility

```sh
# 1. Run full automated unit & physics/UQ invariant test suite (55 tests)
python -m unittest discover -s tests -v

# 2. Reproduce all CSV datasets and results.yaml in this report bundle
python -m thermal.conus_uq_complexity \
    --out-dir reports/uq-and-model-complexity-2026-12-21 \
    --n-ensemble 5 --epochs-2d 30 --n-mc 4000 --n-sobol 1024 --seed 2026

# 3. Regenerate all 6 figures deterministically from data/*.csv
python scripts/plot_uq_complexity_figures.py \
    --report-dir reports/uq-and-model-complexity-2026-12-21
```
