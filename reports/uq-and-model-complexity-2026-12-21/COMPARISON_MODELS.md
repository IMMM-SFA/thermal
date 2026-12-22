# Model Hierarchy and Uncertainty Quantification Reference (`COMPARISON_MODELS.md`)

Companion mathematical and architectural reference for [UQ_AND_MODEL_COMPLEXITY_REPORT.md](UQ_AND_MODEL_COMPLEXITY_REPORT.md). All implementations live in [thermal/pond_models_simple.py](../../thermal/pond_models_simple.py), [thermal/uncertainty.py](../../thermal/uncertainty.py), and [thermal/operators_2d.py](../../thermal/operators_2d.py).

---

## 1. Model Complexity Hierarchy (0D -> 1D -> 2D)

### Tier 0 — Lumped 0D Energy Balance Models

- **`0A_Steady_FirstLaw` (`ZeroDSteadyEnergyBalance`):** Solves the steady nonlinear Ryan-Harleman (1974) cooling-pond balance with buoyancy- and Clausius-Clapeyron-enhanced surface heat exchange $K_{s,\text{eff}}(T, T_a, w)$:
  - Recirculating (`RC`): $T_{\text{bulk}} = T_e + \frac{Q_{\text{reject}}}{K_{s,\text{eff}} A + \rho c_p Q_{\text{blowdown}}}$.
  - Once-through (`OC`): $T_{\text{bulk}} = T_e + \frac{Q_{\text{reject}}}{\rho c_p Q_w + K_{s,\text{eff}} A} \cdot \frac{1 - e^{-\text{NTU}}}{\text{NTU}} (1 - 0.85 f_{\text{flush}})$.
  - **`0A_Steady_Offset1.27C`** subtracts the CONUS empirical median bulk-to-intake offset (`1.27 C`) matching deterministic `Exp F`.
- **`0B_Transient_ODE` (`ZeroDTransientEnergyBalance`):** Exact exponential-Euler hourly integration over the strictly causal 336-hour (14-day) ERA5 + EPA CAMD CEMS / NRC daily forcing history ending at each overpass timestamp, with pond-specific thermal relaxation time $\tau_k = \frac{\rho c_p D A}{K_{s,\text{eff}} A + \rho c_p Q_{\text{flush}}}$.
- **`0C_Scalar_Ridge` & `0C_Scalar_MLP_Ens` (`ZeroDScalarHeteroscedasticMLP`):** Zero-grid scalar residual models conditioned on the exact 40-dim meteorological/diurnal/CEMS/metadata forcing vector from [conus_dataset.py](../../thermal/conus_dataset.py), anchored on `0B_Transient_ODE`, directly predicting `[T_bulk_mean, T_intake_p15, T_hotspot_p95]`. `0C_Scalar_MLP_Ens` is a 5-member heteroscedastic ensemble (7,430 params/member) outputting both mean $\hat{\mu}$ and aleatoric std $\hat{\sigma}$.

### Tier 1 — 1D Streamline Cooling-Pond Models ($s \in [0, 1]$)

Water pixels map to normalized outfall-to-intake streamline coordinate $s(x, y) \in [0, 1]$ via train-only geodesic potential $s = (1 - \phi)/2$ (historical mode) or ranked EIA-860 powerhouse proximity + shore distance (zero-shot mode), enabling exact bidirectional projection between 1D profiles and 2D lake masks.

- **`1A_PlugFlow_NTU` (`OneDAnalyticalPlugFlowModel`):** Closed-form Ryan-Harleman 1D NTU plug-flow model with dimensionless $\text{NTU} = \frac{K_{s,\text{eff}} A_{\text{eff}}}{\rho c_p Q_{\text{circ}}}$ (circulation flow $Q_{\text{circ}}$ estimated from EIA-860 `design_intake_gpm`, bounded to physical condenser rise $\Delta T_{\text{cond}} \in [3, 14]\text{ C}$):
  $$T_{\text{end}} - T_e = \frac{(1 - f_{\text{flush}})\,\Delta T_{\text{cond}}\,e^{-\text{NTU}}}{1 - (1 - f_{\text{flush}})\,e^{-\text{NTU}}}, \qquad T_{\text{plug}}(s) = T_e + (T_{\text{end}} - T_e + \Delta T_{\text{cond}})\,e^{-\text{NTU}\cdot s}.$$
  Blended with well-mixed fraction $r_{\text{mix}} \in [0, 1]$, $T(s) = (1 - r_{\text{mix}}) T_{\text{plug}}(s) + r_{\text{mix}} \overline{T}$, preserving exact First-Law bulk conservation while reducing smoothly to 0D as $r_{\text{mix}} \to 1$. For `OC` condenser intake, river makeup dilution applies: $T_{\text{in,cond}} = (1 - f_{\text{flush}}) T_{\text{pond}}(s=0.85) + f_{\text{flush}} T_e$.
- **`1B_Transient_ADE` (`OneDTransientADEModel`):** Unconditionally stable implicit backward-Euler Danckwerts finite-volume 1D advection-dispersion-Edinger PDE on $N_s = 24$ cells:
  $$\frac{\partial T}{\partial t} + \frac{1}{\tau_{\text{res}}}\frac{\partial T}{\partial s} = \frac{1}{Pe\,\tau_{\text{res}}}\frac{\partial^2 T}{\partial s^2} - \frac{K_s(T)}{\rho c_p D}(T - T_e)$$
  with implicit recirculating/flushed inlet boundary condition at $s = 0$ and zero diffusive flux at both ends. Verified in [test_pond_models_simple.py](../../tests/test_pond_models_simple.py) to satisfy exact discrete First-Law conservation to `< 1e-6 C` across $Pe \in [0.1, 50]$.
- **`1C_ThermalPond1D_Ens` (`ThermalPond1DOperator`):** 5-member ensemble of a compact 1D spectral + depthwise-separable local conv + FiLM neural operator (25,562 params/member) over the 24-cell streamline grid, conditioned on the exact 40-dim forcing vector and anchored on calibrated `1A` profiles, with a parallel heteroscedastic log-std head.

### Tier 2 — 2D Spatial Models

- **`2A_PDE_Prior_Cal`:** Train-bias-calibrated steady 2D advection-diffusion-Edinger PDE prior ([pond_physics.py](../../thermal/pond_physics.py)).
- **`2B_Ridge_Template`:** Per-complex Ridge regression on compact weather/ops/diurnal features plus train-only 2D spatial plume anomaly template.
- **`2C_ThermalPond2D_Ens` (`HeteroscedasticThermalPond2D`):** 5-member ensemble wrapping the exact 28k-param factorized spectral + water-mask-gated local conv + FiLM `ThermalPondOperator` backbone with a lightweight pixel-wise aleatoric log-std head (28,285 params/member), trained with the multi-resolution curriculum `(64, 64, 32, 16)` and evaluated at `64x64` and zero-shot `8x8`.

---

## 2. Uncertainty Quantification & Sensitivity Methods

1. **Seitzer et al. (2022) $\beta$-NLL Loss (`beta_nll_loss`):** Weights Gaussian NLL gradients by $\text{sg}(\sigma^{2\beta})$ ($\beta = 0.5$) combined with `0.4 * Huber` regularization so predictive variance calibration never degrades mean temperature accuracy.
2. **Epistemic vs. Aleatoric Decomposition:** Across $M = 5$ out-of-bag ensemble members, total predictive variance decomposes via the law of total variance: $\hat{\sigma}_{\text{tot}}^2 = \text{Var}_m(\hat{\mu}_m) + \frac{1}{M}\sum_m \hat{\sigma}_m^2$.
3. **Mondrian Adaptive Conformal Prediction (`MondrianConformalCalibrator`):** Calibrates finite-sample multipliers $q_{1-\alpha}$ on normalized strictly out-of-bag `2018-2023` nonconformity scores $s_i = |y_i - \hat{\mu}_i| / \max(\hat{\sigma}_i, \sigma_{\text{floor}})$, stratified by `(sensor, cooling_mode)` with smooth backoff to the global quantile when stratum size $< 25$.
4. **Correlated Monte Carlo & Saltelli/Jansen Sobol Variance Decomposition:** Propagates 6 independent uncertainty groups (`G1` pond geometry/hydraulics, `G2` operational heat load, `G3` meteorology/$K_s$/humidity regime, `G4` spatial/intake model & residual, `G5` Rankine condenser curve, `G6` thermal trip cliff) with correlated fleet-wide factors plus $P = 88$ independent per-plant local factors. First-order ($S_1$) and total-order ($S_T$) indices are estimated via Saltelli (2010) / Jansen (1999) with $N_{\text{base}} = 1,024$ (14,336 evaluations per target) and verified on an analytical additive test function in [test_uncertainty.py](../../tests/test_uncertainty.py).
