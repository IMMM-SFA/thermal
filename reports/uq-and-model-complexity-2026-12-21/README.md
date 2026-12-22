# CONUS Cooling-Pond Uncertainty Quantification & Model-Complexity Bundle (`2026-12-21`)

This self-contained report bundle evaluates end-to-end data, parameter, and model uncertainty across the CONUS thermoelectric cooling-pond archive (99 plants, 94 complexes, 3,972 Landsat 8/9 + ECOSTRESS scenes, 19.7M EPA CAMD CEMS unit-hours) and benchmarks a complete **0D -> 1D -> 2D** model complexity hierarchy across historical, unseen-plant, in-situ EIA-923, nuclear Rankine, and compound heatwave stress-test tasks.

## Start Here

- **High-Level Summary (Recommended First Read):** [SUMMARY_REPORT.md](SUMMARY_REPORT.md) — Plain-language synthesis with 4 executive graphics tailored for water-resources and computational-science review, linking directly to the detailed tables and code below.
- **Detailed Technical Report:** [UQ_AND_MODEL_COMPLEXITY_REPORT.md](UQ_AND_MODEL_COMPLEXITY_REPORT.md) — Full 11-model benchmark, 6 diagnostic figures, and complete quantitative breakdowns.
- **Model & UQ Reference:** [COMPARISON_MODELS.md](COMPARISON_MODELS.md) — Equations, architectures, and uncertainty-quantification methods.

## Key Takeaways

- **Reliability vs. uncertainty:** Warming direction (`100%` paired probability), historical nuclear fleet derating (`452.4 MWe` obs inside `[267, 651] MWe` 90% CI), and gradual efficiency drag (`2C` `+4 C`: `3.74 GW`, 90% CI `[2.33, 5.59] GW`, plant rank Spearman $\rho = 0.967$) are reliable. Total heatwave capacity loss including the `40 C` safety-trip cliff is uncertainty-dominated (`9.65 GW` `[3.79, 26.58]` for `2C` 10:30h; `24.13 GW` `[10.26, 42.68]` for `0A`; `26.32 GW` `[8.81, 53.58]` for `2C` 15:00h), with zero disjoint adjacent-scenario 90% CIs and an upward cliff jump relative to deterministic estimates.
- **Model complexity verdict:** A 7.4k-parameter **0D physics-anchored scalar MLP (`0C_Scalar_MLP_Ens`)** matches 2D `ThermalPondOperator` on scalar satellite `p15` (`1.66` vs. `1.58 C`), beats 2D on Rankine efficiency (`0.110` vs. `0.168 pp`) and independent in-situ EIA-923 intake thermometers (`3.41` vs. `3.67 C`), and runs **~200x faster** (`0.035` vs. `6.85 ms / 100 ponds`). Pure-physics **1D plug-flow (`1A`)** improves outfall hotspots and captures Dresden nuclear derating (`8/10` vs. `7/10` stations). **2D `ThermalPondOperator` (`2C`)** is warranted for full 2D plume mapping (`2.45 C`, $R^2 = 0.50$), thermal-compliance areas, and sharper zero-shot unseen-plant screening (`8.40` vs. `9.96 C` 90% CI width).

## Bundle Contents

- **Reports & Metadata:**
  - [SUMMARY_REPORT.md](SUMMARY_REPORT.md) — High-level summary report (4 figures, 4 collapsible tables)
  - [UQ_AND_MODEL_COMPLEXITY_REPORT.md](UQ_AND_MODEL_COMPLEXITY_REPORT.md) — Full technical report (6 figures, 6 collapsible tables)
  - [COMPARISON_MODELS.md](COMPARISON_MODELS.md) — Mathematical & architectural reference
  - [results.yaml](results.yaml) — Provenance & headline scalar KPIs
- **Tabular Datasets ([data/](data/)):**
  - [data_source_uncertainty_audit.csv](data/data_source_uncertainty_audit.csv) — Empirical upstream error distributions across satellite, CEMS, EIA-860, ERA5, and $K_s$ sources
  - [model_complexity_chronological_2024_2025.csv](data/model_complexity_chronological_2024_2025.csv) — Held-out 2024-2025 accuracy & latency across all 11 0D/1D/2D model variants
  - [model_complexity_zeroshot_cv.csv](data/model_complexity_zeroshot_cv.csv) — 5-fold complex-grouped zero-shot transfer across 92 unseen lakes
  - [uq_calibration_and_sharpness.csv](data/uq_calibration_and_sharpness.csv) — Mondrian conformal coverage, sharpness, CRPS, and epistemic variance fractions
  - [historical_rankine_uq.csv](data/historical_rankine_uq.csv) — 10-station nuclear summer derating UQ validation (0D vs. 1D)
  - [heatwave_exp_f_uq_scenarios.csv](data/heatwave_exp_f_uq_scenarios.csv) — CONUS compound heatwave UQ across 0D/1D/2D tiers and humidity regimes
  - [heatwave_scenario_separability.csv](data/heatwave_scenario_separability.csv) — Paired vs. unpaired scenario separability and 90% CI overlap
  - [heatwave_sobol_sensitivity.csv](data/heatwave_sobol_sensitivity.csv) — Saltelli/Jansen first-order and total-order variance decomposition
  - [heatwave_plant_trip_probabilities.csv](data/heatwave_plant_trip_probabilities.csv) — Per-plant +4 C intake posteriors, trip probabilities, and Top-15 stability
  - [operator2d_heatwave_ood_epistemic.csv](data/operator2d_heatwave_ood_epistemic.csv) — 2D ensemble OOD epistemic growth at 10:30h vs. 15:00h
- **High-Level Summary Figures ([figures/](figures/)):**
  - [summary_fig1_approach_and_data_noise.png](figures/summary_fig1_approach_and_data_noise.png)
  - [summary_fig2_reliability_and_heatwave_uncertainty.png](figures/summary_fig2_reliability_and_heatwave_uncertainty.png)
  - [summary_fig3_what_drives_uncertainty.png](figures/summary_fig3_what_drives_uncertainty.png)
  - [summary_fig4_model_complexity_tradeoff.png](figures/summary_fig4_model_complexity_tradeoff.png)
- **Detailed Technical Figures ([figures/](figures/)):**
  - [fig1_upstream_data_uncertainty_audit.png](figures/fig1_upstream_data_uncertainty_audit.png)
  - [fig2_model_complexity_2024_2025_shootout.png](figures/fig2_model_complexity_2024_2025_shootout.png)
  - [fig3_zeroshot_unseen_plants_and_uq_calibration.png](figures/fig3_zeroshot_unseen_plants_and_uq_calibration.png)
  - [fig4_historical_nuclear_rankine_uq.png](figures/fig4_historical_nuclear_rankine_uq.png)
  - [fig5_heatwave_exp_f_uq_and_complexity.png](figures/fig5_heatwave_exp_f_uq_and_complexity.png)
  - [fig6_sobol_sensitivity_and_plant_trip_reliability.png](figures/fig6_sobol_sensitivity_and_plant_trip_reliability.png)
- **Source Code & Regeneration Scripts:**
  - [thermal/pond_models_simple.py](../../thermal/pond_models_simple.py)
  - [thermal/uncertainty.py](../../thermal/uncertainty.py)
  - [thermal/conus_uq_complexity.py](../../thermal/conus_uq_complexity.py)
  - [scripts/plot_uq_summary_figures.py](../../scripts/plot_uq_summary_figures.py)
  - [scripts/plot_uq_complexity_figures.py](../../scripts/plot_uq_complexity_figures.py)
  - [tests/test_pond_models_simple.py](../../tests/test_pond_models_simple.py) & [tests/test_uncertainty.py](../../tests/test_uncertainty.py)
