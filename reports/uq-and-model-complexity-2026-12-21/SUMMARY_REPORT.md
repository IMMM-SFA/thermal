# Cooling-Pond Uncertainty and Model Complexity: High-Level Summary

**Date:** December 21, 2026  
**Audience:** Water-resources engineering & computational science review (plain-language overview)  
**Detailed Technical Results:** [UQ_AND_MODEL_COMPLEXITY_REPORT.md](UQ_AND_MODEL_COMPLEXITY_REPORT.md) | [COMPARISON_MODELS.md](COMPARISON_MODELS.md) (equations & architectures) | [README.md](README.md) (full bundle index)

---

## 1. Bottom Line Up Front

We asked two practical questions before scaling this cooling-pond model into national river-routing and water-management runs (`mosartwmpy` / MOSART-WM):

1. **How big are the real-world uncertainty bars compared to the deterministic predictions, and can we trust the results?**
   - **Yes for historical trends, warming direction, and gradual efficiency losses:** Warmer weather always reduces power output across 100% of our 4,000 Monte Carlo worlds. Gradual heat-related efficiency drag under a `+4 °C` heatwave is tightly constrained (`3.7 GW`, 90% CI `[2.3, 5.6] GW` in 2D; `4.5 GW` `[2.8, 6.6] GW` in 0D) and validates well against real summer power drops at 10 U.S. nuclear stations (`452 MW` observed vs. `[267, 651] MW` predicted).
   - **No for deterministic counts of sudden plant shutdowns:** Once the model adds a hard `40 °C` shutdown cutoff, uncertainty explodes (`9.6 GW` `[3.8, 26.6] GW` for 2D at 10:30 AM; `24.1 GW` `[10.3, 42.7] GW` for 0D steady; `26.3 GW` `[8.8, 53.6] GW` for 2D at 3:00 PM). Even worse, adding zero-mean uncertainty *raises* median projected losses by `+58%` to `+188%` over the published deterministic numbers because ~80 GW of U.S. plants sit just 1–3 °C below `40 °C`.
   - **Where the uncertainty comes from:** Nearly all of the heatwave shutdown uncertainty comes from three real-world unknowns—the exact plant-by-plant shutdown limit (`46%`), translating pond surface temperature to submerged intake water (`44%`), and humid vs. dry heatwave meteorology (`24–30%`)—not from neural-network weights (which account for only `6–16%` of satellite prediction spread).

2. **What level of model complexity do we actually need (0D box vs. 1D flow-path vs. 2D map)?**
   - **If you only need intake water temperature, evaporation, and power loss for `mosartwmpy` on monitored ponds:** A tiny **0D scalar ML model** (no 2D grid, 7,430 parameters) runs **~200x faster** than the 2D neural operator (`0.035` vs. `6.85 ms` per 100 ponds), matches 2D within `0.08 °C` on satellite intake zones (`1.66` vs. `1.58 °C`), and actually **beats 2D on real utility intake thermometers** (`3.41` vs. `3.67 °C` MAE).
   - **If you want pure physics with no ML training:** Upgrading from a 0D box to a **1D flow-path formula** (`0.051 ms` per 100 ponds) cuts warm-outfall error by `1.1 °C` and fixes once-through lake behavior (improving nuclear station coverage from `7/10` to `8/10`).
   - **When the 2D `ThermalPondOperator` earns its keep:** Mapping full 2D warm-water plumes and thermal-permit exceedance zones (`2.45 °C` map RMSE, `R^2 = 0.50`), producing the narrowest satellite intervals (`8.1` vs. `9.5 °C`), and screening **unmonitored / proposed ponds** zero-shot (`16%` narrower uncertainty bands than 0D).

---

## 2. High-Level Approach (So You Can Sanity-Check the Setup)

In water-resources terms, a thermoelectric cooling pond is simply a heated reservoir. A power plant draws cool water from an intake (usually submerged 3–6 m deep), runs it past its steam condensers to absorb waste heat, and discharges warmer water at the outfall. The pond sheds that heat back to the atmosphere mainly through evaporation and radiation, just like any shallow lake energy budget.

Warm intake water reduces electricity generation in **two very different ways**:

- **Gradual efficiency drag (smooth, ~1–5% loss):** Warmer cooling water reduces how effectively steam condenses back to liquid, gently lowering turbine output with every degree of warming. There is no cliff—a `1 °C` temperature error shifts power output by only a fraction of a percent.
- **Hard shutdown cliff (binary, 100% loss):** If intake water hits an environmental discharge permit limit or plant safety ceiling—modeled across the fleet in the original study as a single flat `40 °C` threshold—the plant shuts down completely. Here, a `1–2 °C` water-temperature error can swing an entire 1–3 GW power station from running to offline.

To test both uncertainty and required model complexity on a level playing field, we built **three model tiers**—mirroring standard hydrologic model abstractions—each implemented in pure-physics and ML/hybrid forms, and trained/tested strictly out of sample (`2018–2023` training, `2024–2025` testing across 1,090 held-out satellite scenes, plus 5-fold unseen-plant cross-validation across 92 complexes):

- **0D (Well-Mixed Box):** Treats the whole pond as a single temperature node (like a lumped reservoir energy balance). Tested as steady energy balance, hourly transient ODE, and fast scalar ML.
- **1D (Flow-Path Channel):** Tracks water cooling along the streamline path from hot outfall to cool intake (like a 1D river reach). Tested as an analytical plug-flow formula, an implicit 1D advection-dispersion solver, and a 1D neural model.
- **2D (Full Pond Map):** Resolves the full 2D lake shape, dikes, coves, and lateral dead zones. Tested as a calibrated 2D PDE and the existing 2D `ThermalPondOperator` neural ensemble.

> [!NOTE]
> **Key Modeling Assumptions to Verify Before Next Steps:**
> 1. **Flat `40 °C` shutdown rule:** Following the original heatwave test ([Exp F](../../thermal/conus_observational.py#L365-L492)), our UQ perturbs a fleet-wide shutdown threshold centered at `40 °C` (`±2.0 °C` across plants) because plant-specific EPA discharge permits (NPDES) and nuclear safety limits are not in the archive yet.
> 2. **Satellite surface skin vs. submerged intake depth:** Landsat and ECOSTRESS measure the top millimeter of lake water, whereas power plants pull water from 3–6 m down. We explicitly compare satellite cool-zone proxies (`p15`, the 15th-percentile cool water pixels) against independent monthly utility intake thermometers (`EIA-923`) so that gap shows up in the error bars.
> 3. **Humid vs. dry heatwave scaling:** The original `+4 °C` scenario holds relative humidity constant (a humid Gulf/Midwest heatwave). We also test allowing drier continental "heat dome" conditions (partial constant specific humidity), which shifts equilibrium water temperature by `2.3 °C`.

![Figure 1: Study Pipeline and Empirical Input Data Discrepancies](figures/summary_fig1_approach_and_data_noise.png)
**Figure 1:** _(a) End-to-end architecture connecting six real-world datasets through 0D, 1D, and 2D pond models to gradual efficiency losses, hard shutdowns, and Monte Carlo / Sobol uncertainty analysis; (b) the five largest temperature-scale discrepancies measured directly across the raw input datasets before fitting any model ([data_source_uncertainty_audit.csv](data/data_source_uncertainty_audit.csv))._

<details>
<summary><strong>Table 1: Key Upstream Data Discrepancies Measured Before Modeling (Click to expand)</strong></summary>

**Table 1:** _Plain-language summary of the largest real-world data gaps audited across the 2018–2025 CONUS cooling-pond archive ([data_source_uncertainty_audit.csv](data/data_source_uncertainty_audit.csv); full 12-row breakdown in [Detailed Report Section 2](UQ_AND_MODEL_COMPLEXITY_REPORT.md#2-upstream-data-source--physical-parameter-uncertainty-audit))._

| What We Compared | Sample Size | Median | 10th–90th Percentile | Why It Matters |
| :--- | :---: | :---: | :---: | :--- |
| Two satellites on the same lake within 48h (ECOSTRESS vs. Landsat) | 379 pairs | -0.6 °C | -8.7 to +7.9 °C | Sets a hard floor on satellite-derived accuracy |
| Night ECOSTRESS cool zone vs. utility intake thermometer | 179 scenes | **-5.8 °C** | -10.4 to -0.5 °C | Night surface cooling + 70 m shoreline pixel mixing create a large cold bias |
| Landsat cool zone vs. utility intake thermometer | 1,654 scenes | +0.3 °C | -4.7 to +5.1 °C | Nearly unbiased on average, but `±5 °C` scene-to-scene scatter |
| Lake-by-lake average surface temp minus utility intake temp | 67 lakes | +0.9 °C | -0.8 to +3.8 °C | Standard deviation is `2.7 °C`; a single constant offset (`-1.27 °C`) misses real lake differences |
| Humid (`const RH`) vs. dry (`const q`) heatwave equilibrium temp at `+4 °C` | 84 lakes | **+2.3 °C** | +2.0 to +2.4 °C | Humidity assumption alone shifts lake temperatures by >2 °C in heatwaves |
| Hourly stack heat load (CEMS) vs. monthly utility average (EIA-923) | 2,581 scenes | -3% | -95% to +40% | `33%` of active fossil scenes diverge by `>=40%` from monthly averages |
| Satellite water area vs. reported utility pond area (EIA-860) | 84 lakes | 0.82 ratio | 0.30 to 1.01 | Dead zones, coves, and partial water detection create ~20–35% effective-area uncertainty |
| Evaporation wind-speed formulas (3 standard hydrology equations) | 84 lakes | 10% spread | 3% to 22% | Directly scales how much a pond warms per megawatt of waste heat |

</details>

---

## 3. Finding 1: What We Can Trust — and Why Heatwave Shutdown Ranges Are So Wide

Comparing deterministic point predictions against our 4,000-draw Monte Carlo uncertainty bands draws a sharp dividing line between **reliable outputs** and **uncertainty-dominated outputs**:

- **Reliable — Historical nuclear validation & gradual efficiency drag:** Across all 10 U.S. nuclear cooling-pond stations (where real summer power losses are cleanly measurable during full-power months with zero shutdowns), observed fleet loss (`452 MW`) sits right in the middle of our predicted 90% interval (`[267, 651] MW`, covering 8 of 10 stations in 1D; [Detailed Report Section 5](UQ_AND_MODEL_COMPLEXITY_REPORT.md#5-historical-rankine-uq-validation-across-all-10-us-nuclear-stations)). Under a `+4 °C` severe heatwave, gradual efficiency loss stays compact and consistent across models (`2.3–6.6 GW` across 0D, 1D, and 2D).
- **Reliable — Direction of warming risk:** Across 100% of paired Monte Carlo worlds, warmer scenarios produce strictly higher fleet losses than cooler scenarios ([heatwave_scenario_separability.csv](data/heatwave_scenario_separability.csv)).
- **Uncertainty-dominated — Total fleet loss including `40 °C` shutdowns:** At `+4 °C` (humid heatwave), 90% confidence intervals span **`3.8–26.6 GW`** for 2D ML (10:30 AM), **`8.3–46.1 GW`** for 1D physics, **`10.3–42.7 GW`** for 0D steady, and **`8.8–53.6 GW`** for 2D ML (3:00 PM). None of the adjacent warming steps (`+0`, `+2`, `+4`, `+6 °C`) have non-overlapping 90% intervals once shutdowns are included.

Two physical behaviors explain why the shutdown uncertainty is so dramatic:

1. **The asymmetric "cliff jump" (why deterministic point estimates understate risk):** Under the original deterministic 0D model, `+2 °C` and `+4 °C` heatwaves cause `4.8 GW` and `15.3 GW` of loss. Adding realistic, *zero-mean* uncertainty pushes the Monte Carlo medians up to **`13.9 GW` (+188%)** and **`24.1 GW` (+58%)**. The reason is simple geometry: roughly `80 GW` of U.S. capacity sits just below `40 °C`. A `+2 °C` random push knocks an entire 2 GW power plant offline (100% loss), while a `-2 °C` push only saves ~1% efficiency. Averaging over uncertainty therefore skews strongly upward.
2. **Morning vs. afternoon water temperature (`9.6 GW` vs. `26.3 GW` in 2D ML):** Evaluating the satellite-trained 2D neural model at `10:30 AM` (roughly daily-mean surface conditions) gives `9.6 GW` median loss at `+4 °C`, whereas `3:00 PM` (peak afternoon sun) gives `26.3 GW`—a `2.7x` swing caused by `+2.2 °C` of afternoon surface warming. Because real condenser intakes sit 3–6 m below the surface, knowing how much of that daytime skin warming reaches the submerged intake directly bounds whether true `+4 °C` risk sits near `10 GW` or `26 GW`.

![Figure 2: Reliability Check and Heatwave Uncertainty Across Model Tiers](figures/summary_fig2_reliability_and_heatwave_uncertainty.png)
**Figure 2:** _(a) Severe +4 °C heatwave capacity loss (88 active plants = 97.8 GW) contrasting tight gradual efficiency drag against wide shutdown-inclusive 90% intervals, deterministic point estimates (white diamonds), and the morning-vs-afternoon 2D swing; (b) warming trajectory from historical p95 (+0 °C) to extreme +6 °C showing 100% clear upward direction alongside overlapping 90% error bands, plus the 10-station nuclear validation check ([heatwave_exp_f_uq_scenarios.csv](data/heatwave_exp_f_uq_scenarios.csv), [historical_rankine_uq.csv](data/historical_rankine_uq.csv))._

<details>
<summary><strong>Table 2: Deterministic vs. Full-UQ Heatwave Losses at Severe +4 C and Historical Validation (Click to expand)</strong></summary>

**Table 2:** _Summary of Severe `+4 °C` compound heatwave capacity losses (88 active plants = `97.8 GW`, 4,000 MC draws) from [heatwave_exp_f_uq_scenarios.csv](data/heatwave_exp_f_uq_scenarios.csv) plus historical nuclear validation from [historical_rankine_uq.csv](data/historical_rankine_uq.csv). See [Detailed Report Sections 5–6](UQ_AND_MODEL_COMPLEXITY_REPORT.md#6-conus-compound-heatwave-stress-test-exp-f-deterministic-vs-full-uq-across-0d-1d-and-2d) for all 44 scenario rows._

| Case / Model Tier | Deterministic Point Est. | **MC Median [90% CI]** | Tripped Plants (Median) | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Historical 10 Nuclear Plants (No Trips)** | 452 MW (observed) | **431 MW [267, 651]** (1D) | 0 | Observed fleet loss sits dead-center; 1D covers 8/10 stations (0D covers 7/10) |
| **+4 °C Gradual Efficiency Drag — 2D ML (10:30 AM)** | 3.8 GW | **3.7 GW [2.3, 5.6]** | 0 | Tight, reliable, and stable across plants |
| **+4 °C Gradual Efficiency Drag — 0D Steady** | 4.4 GW | **4.5 GW [2.8, 6.6]** | 0 | Closely agrees with 1D (`4.5 GW`) and 2D (`3.7 GW`) |
| **+4 °C Total (with 40 °C Cliff) — 2D ML (10:30 AM, humid/dry)** | 6.8 GW | **7.2 GW [3.1, 20.7]** | 4 | Allowing dry heat domes trims median loss by 25% |
| **+4 °C Total (with 40 °C Cliff) — 2D ML (10:30 AM, humid)** | 6.8 GW | **9.6 GW [3.8, 26.6]** | 6 | Coolest 2D morning baseline; still spans `7x` from p05 to p95 |
| **+4 °C Total (with 40 °C Cliff) — 0D Transient ODE (humid)** | 15.0 GW | **19.7 GW [8.2, 35.3]** | 11 | Thermal inertia buffers 3-day peaks by ~4.5 GW vs. steady 0D |
| **+4 °C Total (with 40 °C Cliff) — 1D Flow-Path Physics (humid)** | 10.0 GW | **23.1 GW [8.3, 46.1]** | 14 | Strong cliff jump once intake uncertainty pushes plants over 40 °C |
| **+4 °C Total (with 40 °C Cliff) — 0D Steady / Original Exp F** | **15.3 GW** | **24.1 GW [10.3, 42.7]** | 15 | Deterministic `15.3 GW` understates uncertain median by `8.9 GW` |
| **+4 °C Total (with 40 °C Cliff) — 2D ML (3:00 PM peak skin)** | 21.5 GW | **26.3 GW [8.8, 53.6]** | 19 | `+2.2 °C` afternoon surface warming drives a `2.7x` swing vs. 10:30 AM |

</details>

---

## 4. Finding 2: Where the Uncertainty Comes From (and What Fixes Matter Most)

Global variance decomposition (Saltelli Sobol sensitivity analysis across 14,336 fleet evaluations) shows clearly where further work will pay off—and where it won't:

- **Top lever #1 — Real plant shutdown limits (`46%` total sensitivity):** Replacing the single assumed `40 °C` cutoff with actual plant-specific EPA thermal discharge permits (NPDES) and nuclear Ultimate Heat Sink limits—even for just the top 20 vulnerable stations—is the single largest way to shrink fleet-loss error bars.
- **Top lever #2 — Translating lake surface temperature to intake water (`44%`):** Most water-temperature prediction error (`84–94%` of satellite variance) is real-world observation, weather, and skin-vs-depth noise rather than neural-network parameter uncertainty (`6–16%`). Notably, ECOSTRESS 90% intervals (`±5.9 °C`) are twice as wide as Landsat (`±2.9 °C`), and error bars widen further (`±6.3` to `±9.9 °C`) when validated directly against independent monthly utility intake thermometers (`EIA-923`).
- **Top lever #3 — Heatwave humidity & evaporation (`24–30%`):** Whether a future heatwave behaves like a humid Gulf/Midwest event or a dry continental heat dome shifts `+4 °C` median losses by `20–25%` (`2.4–5.2 GW`).
- **What does *not* drive shutdown uncertainty:** Power-plant turbine efficiency mechanics account for `83%` of *gradual* efficiency-loss variance, but only `1%` of *total* heatwave loss variance once `40 °C` shutdowns enter the picture. Similarly, refining neural architectures alone cannot fix upstream data noise.

A practical takeaway for reporting plant-level risk: while we can rank which stations lose the most *gradual* efficiency very reliably (Spearman rank correlation `0.97`), the exact list of "Top 15 plants that shut down" shuffles across Monte Carlo draws (only `43%` overlap). Instead of binary "trips / doesn't trip" labels, individual plants should be reported with **trip probabilities** (for example, at `+4 °C`: Winyah `60–81%`, Cholla `18–83%`, Comanche Peak `28–49%`, LaSalle `18–61%`; full 88-plant table in [heatwave_plant_trip_probabilities.csv](data/heatwave_plant_trip_probabilities.csv)). Also, recirculating ponds (`RC`) remain riskier than once-through lakes (`OC`) in every model (`1.6x–5.7x`), though the gap narrows from the deterministic `6.0x` headline to `1.7x–2.0x` in 1D/2D once Gulf Coast once-through plants pick up `12–25%` shutdown probability.

![Figure 3: Sobol Sensitivity Drivers and Cross-Sensor Temperature Error Bars](figures/summary_fig3_what_drives_uncertainty.png)
**Figure 3:** _(a) Saltelli Sobol total sensitivity indices at Severe +4 °C (2D ML) contrasting what drives total loss with shutdowns (terracotta) against gradual efficiency drag only (pine); (b) calibrated 90% water-temperature prediction interval widths across sensors, targets, and model tiers, showing that real-world data and sensor noise dominate ML parameter spread ([heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv), [uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv))._

<details>
<summary><strong>Table 3: Variance Attribution (Sobol) and Calibrated 90% Water-Temp Intervals (Click to expand)</strong></summary>

**Table 3:** _Sobol total sensitivity indices at `+4 °C` (`2C_operator2d`, [heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv)) and calibrated 90% water-temperature interval widths on 2024–2025 held-out scenes ([uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv); full breakdowns in [Detailed Report Sections 4 & 7](UQ_AND_MODEL_COMPLEXITY_REPORT.md#7-global-variance-decomposition-sobol--plant-level-decision-reliability)). Note: Sobol total indices include interactions and can sum above 100%._

| Uncertainty Source (Severe +4 °C, 2D ML) | Share of Gradual Drag Variance | **Share of Total Loss Variance (Const RH)** | **Share of Total Loss (Humid/Dry Uncertain)** | Best Action to Reduce It |
| :--- | :---: | :---: | :---: | :--- |
| **Exact shutdown limit (40 °C cutoff)** | 0% | **46%** | **42%** | Pull plant-specific NPDES permits & NRC safety limits |
| **Lake-to-intake model & skin-to-depth error** | 12% | **44%** | **43%** | Calibrate surface-to-submerged intake offset using in-situ sensors |
| **Weather, evaporation & humidity regime** | 4% | **24%** | **30%** | Drive heatwave runs with coupled climate-model humidity (not flat RH) |
| **Pond area, depth & dead zones** | 2% | **13%** | **14%** | Refine effective active cooling area vs. stagnant bays |
| **Plant heat load (CEMS vs. EIA)** | 1% | **6%** | **7%** | Keep hourly CEMS forcing where available |
| **Turbine efficiency curve** | **83%** | **1%** | **2%** | Already good enough for shutdown risk; only matters for gradual drag |

</details>

---

## 5. Finding 3: What Level of Model Complexity Do We Actually Need?

Evaluating all three tiers side-by-side on the exact same 2024–2025 holdout scenes, unseen plants, utility intake thermometers, and CPU timings reveals a clean, practical division of labor—not a single "winner takes all":

- **0D Scalar ML (`0C_Scalar_MLP_Ens`) is the surprise workhorse for scalar river-routing coupling:** Using only bulk weather, heat load, time-of-day, and pond metadata (no 2D grid at all), this tiny 7,430-parameter ensemble runs **~200x faster** than 2D `ThermalPondOperator` (`0.035` vs. `6.85 ms` per 100 ponds), comes within `0.08 °C` of 2D on satellite cool-zone intake temperatures (`1.66` vs. `1.58 °C` MAE), and **beats 2D on real utility intake thermometers** (`3.41 °C` MAE, `r = 0.82` vs. `3.67 °C`, `r = 0.80`). Why? Because it optimizes intake temperature directly instead of averaging loss across noisy 2D surface pixels. Its only blind spot is spatial structure inside the lake (`R^2 = 0`).
- **1D Models (`1A` plug-flow physics & `1C` 1D ML) sit right in the middle:** Pure-physics 1D plug-flow costs essentially nothing (`0.051 ms` per 100 ponds, zero ML weights), cuts hot-outfall error by `1.1 °C` over 0D (`5.53 -> 4.40 °C`), and fixes once-through lake behavior (capturing Dresden Nuclear in our historical validation). Adding ML along the 1D flow path (`1C`) captures roughly **half** of the spatial accuracy jump from 0D (`3.04 °C`) to 2D (`2.45 °C`) at `2.75 °C` (`R^2 = 0.33`).
- **2D `ThermalPondOperator` (`2C`) earns its complexity in three specific jobs:** (1) mapping full 2D thermal plumes, hot discharge zones, and spatial compliance areas (`2.45 °C` map RMSE, `R^2 = 0.50`, `1.88 °C` hotspot MAE), (2) delivering the tightest satellite prediction intervals (`8.1 °C` vs. `9.5 °C` for 0D), and (3) generalizing to **brand-new / unmonitored ponds** zero-shot (`3.39 °C` map RMSE, `1.88 °C` intake MAE, and `16%` narrower 90% intervals than 0D because the 2D lake-shape channels transfer geometry information to unseen sites).

### Which Model Should We Use for Each Job?

| Research or Modeling Goal | Best Tier to Use | Why It Fits Best |
| :--- | :--- | :--- |
| **Coupling into `mosartwmpy` / E3SM** (multi-decade CONUS runs needing intake temp, evaporation, and power loss per timestep) | **0D Scalar ML** (or **1D Plug-Flow** for pure physics) | ~200x faster than 2D, best accuracy on real EIA-923 intake thermometers (`3.41 °C`), built-in uncertainty bands, zero spatial-grid overhead. |
| **2D plume mapping, outfall hotspots & thermal permit mixing zones** | **2D `ThermalPondOperator`** | Only tier that resolves dikes, coves, lateral dead zones, and spatial exceedance areas (`R^2 = 0.50`, `1.88 °C` hotspot MAE). |
| **Screening unseen / proposed power plants** (no satellite history at that site) | **2D `ThermalPondOperator`** | Lake-shape geometry channels reduce unseen-plant intake error (`1.88` vs. `2.17 °C`) and narrow 90% intervals by `16%`. |
| **Continental climate/heatwave risk studies** (evaluating shutdown risk) | **Multi-tier ensemble (`0D` + `1D` + `2D`) with probabilistic trip risk** | Model structure (`9.6–26.3 GW`) and timing/humidity assumptions rival all parameter uncertainty combined; never rely on a single deterministic tier. |

![Figure 4: Model Complexity Trade-Off Across 0D, 1D, and 2D Archetypes](figures/summary_fig4_model_complexity_tradeoff.png)
**Figure 4:** _Head-to-head comparison of the six core model archetypes (0D/1D/2D pure physics vs. ML/hybrid) across (a) intake temperature accuracy on satellite cool zones and real utility thermometers, (b) full-lake spatial map accuracy on 2024–2025 holdout and 5-fold unseen plants, and (c) CPU runtime per 100 ponds on a log scale ([model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv), [model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv))._

<details>
<summary><strong>Table 4: Head-to-Head Summary of the Six Core Model Archetypes (Click to expand)</strong></summary>

**Table 4:** _Held-out 2024–2025 accuracy, unseen-plant zero-shot transfer (5-fold CV across 92 lakes), calibrated 90% satellite interval width, and CPU runtime from [model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv), [model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv), and [uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv). All 11 tested variants appear in [Detailed Report Table 2](UQ_AND_MODEL_COMPLEXITY_REPORT.md#3-model-complexity-hierarchy-on-held-out-2024-2025-scenes-0d---1d---2d)._

| Archetype | Params | CPU Time (ms / 100 ponds) | **Satellite Intake MAE (°C)** | **Utility EIA-923 Intake MAE (°C)** | Full-Lake Map RMSE (°C) | Spatial Pattern $R^2$ | Unseen-Plant Map RMSE (°C) | Cal. 90% Sat. Width (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2D ML (`ThermalPond2D`)** | 28,285 | 6.85 | **1.58** | 3.67 | **2.45** | **0.50** | **3.39** | **8.1** |
| **1D ML (`ThermalPond1D`)** | 25,562 | 1.79 | 1.88 | 3.68 | 2.75 | 0.33 | 3.66 | 10.2 |
| **0D ML (`Scalar MLP`)** | 7,430 | **0.035** | 1.66 | **3.41** | 3.04 | 0.00 | 3.77 | 9.5 |
| **2D Physics (`Cal. 2D PDE`)** | 0 | 250.0 | 3.14 | 3.82 | 4.05 | 0.15 | — | — |
| **1D Physics (`Plug-Flow NTU`)** | 0 | 0.051 | 3.68 | 4.24 | 4.68 | 0.24 | 5.19 | 15.3 |
| **0D Physics (`Steady Box`)** | 0 | 0.034 | 3.76 | 3.98 | 4.72 | 0.00 | 5.21 | 15.8 |

</details>

---

## 6. Suggested Discussion Topics & Next Steps (Cam + Chris)

1. **Pull real plant-specific thermal discharge limits (highest ROI for narrowing UQ):** Because `46%` of total heatwave loss variance comes from the `40 °C` cutoff assumption, gathering EPA NPDES discharge permits and NRC nuclear Ultimate Heat Sink temperature limits—starting with the top 15–20 most vulnerable plants in [heatwave_plant_trip_probabilities.csv](data/heatwave_plant_trip_probabilities.csv)—would immediately turn the widest uncertainty source into real plant-level constraints.
2. **Decide what `mosartwmpy` / MOSART-WM coupling actually needs from the sub-grid pond module:**
   - If the coupled runs only need scalar intake temperature, evaporative water loss, and probabilistic power derating per timestep, **0D Scalar ML** (or pure-physics **1D Plug-Flow**) can run inside continental ensembles with ~200x lower compute cost and equal-or-better agreement with utility thermometers.
   - If spatial plume outputs or unmonitored-site screening are central to the paper, keep **2D `ThermalPondOperator`**, and recalibrate its conformal uncertainty directly at `8x8` resolution (transferring `64x64` error bars zero-shot to `8x8` slightly undercovers at `84%` vs. target `90%`).
3. **Bridge the surface-skin vs. submerged-intake gap:** The `9.6 GW` (10:30 AM) vs. `26.3 GW` (3:00 PM) split in the 2D heatwave test highlights a real physical question for any satellite-trained water-temperature surrogate: how strongly does afternoon surface heating penetrate to 3–6 m condenser intakes? Pairing a 0D/1D transient bulk heat budget with targeted in-situ thermistor or USGS gage checks is the cleanest way to anchor that translation.

---

## 7. Links to Detailed Results, Data & Source Code

| Topic | Detailed Report Section | Underlying Data / Code |
| :--- | :--- | :--- |
| Full technical report (all 11 models, 6 detailed figures & tables) | [UQ_AND_MODEL_COMPLEXITY_REPORT.md](UQ_AND_MODEL_COMPLEXITY_REPORT.md) | [results.yaml](results.yaml) |
| Equations, model architectures & UQ math reference | [COMPARISON_MODELS.md](COMPARISON_MODELS.md) | [thermal/pond_models_simple.py](../../thermal/pond_models_simple.py), [thermal/uncertainty.py](../../thermal/uncertainty.py) |
| Upstream input data error audit (all 12 components) | [Detailed Report §2](UQ_AND_MODEL_COMPLEXITY_REPORT.md#2-upstream-data-source--physical-parameter-uncertainty-audit) | [data_source_uncertainty_audit.csv](data/data_source_uncertainty_audit.csv) |
| 0D / 1D / 2D benchmark (2024–2025 holdout + unseen plants) | [Detailed Report §3–4](UQ_AND_MODEL_COMPLEXITY_REPORT.md#3-model-complexity-hierarchy-on-held-out-2024-2025-scenes-0d---1d---2d) | [model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv), [model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv) |
| Cross-sensor conformal interval calibration & epistemic spread | [Detailed Report §4](UQ_AND_MODEL_COMPLEXITY_REPORT.md#4-zero-shot-unseen-plant-transfer--mondrian-conformal-uq) | [uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv), [operator2d_heatwave_ood_epistemic.csv](data/operator2d_heatwave_ood_epistemic.csv) |
| Historical 10-station nuclear summer power-loss validation | [Detailed Report §5](UQ_AND_MODEL_COMPLEXITY_REPORT.md#5-historical-rankine-uq-validation-across-all-10-us-nuclear-stations) | [historical_rankine_uq.csv](data/historical_rankine_uq.csv) |
| Compound heatwave stress test across 0D/1D/2D + humidity | [Detailed Report §6](UQ_AND_MODEL_COMPLEXITY_REPORT.md#6-conus-compound-heatwave-stress-test-exp-f-deterministic-vs-full-uq-across-0d-1d-and-2d) | [heatwave_exp_f_uq_scenarios.csv](data/heatwave_exp_f_uq_scenarios.csv), [heatwave_scenario_separability.csv](data/heatwave_scenario_separability.csv) |
| Global Sobol sensitivity & per-plant trip probabilities (88 plants) | [Detailed Report §7](UQ_AND_MODEL_COMPLEXITY_REPORT.md#7-global-variance-decomposition-sobol--plant-level-decision-reliability) | [heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv), [heatwave_plant_trip_probabilities.csv](data/heatwave_plant_trip_probabilities.csv) |
| End-to-end experiment runner & figure regeneration scripts | [Detailed Report §10](UQ_AND_MODEL_COMPLEXITY_REPORT.md#10-reproducibility) | [thermal/conus_uq_complexity.py](../../thermal/conus_uq_complexity.py), [scripts/plot_uq_summary_figures.py](../../scripts/plot_uq_summary_figures.py), [scripts/plot_uq_complexity_figures.py](../../scripts/plot_uq_complexity_figures.py) |
