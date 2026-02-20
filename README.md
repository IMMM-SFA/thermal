# Purpose

`thermal` is a research package for learning thermal dynamics with neural operators that scale across grid resolutions, with a focus on quantifying how thermal variation affects power plant efficiency.

The initial application is **cooling ponds** at individual plants, where local thermal plume behavior directly impacts intake temperature and plant thermodynamic performance.

The core objective is to train on high-resolution data (where local plume physics are best resolved) and run inference on coarser gridded models (regional/CONUS-style domains) without retraining for each mesh.

Near-term, this is a local-patch **FNO** workflow. Longer-term, the roadmap is a **Graph Neural Operator (GNO)** that links local patches into a full US river network so that the output state from one plant/FNO patch becomes the downstream boundary condition for the next.

In short: **train high-resolution, infer coarse-resolution, preserve operator behavior across grids, and compose local operators into a network-scale model**.

## Default Training Profile (Illinois Gold Cluster)

The default USGS profile for temporal training uses a three-site Illinois cluster:

- `05527500` (Kankakee) as upstream cold-source forcing,
- `05537980` (Des Plaines) as tributary control forcing,
- `05543500` (Marseilles) as downstream thermal response target.

The code aligns these gauges to hourly data, applies bounded interpolation, enforces minimum site coverage, and uses deterministic time-block train/validation splits to reduce leakage risk.

## Why FNO Is a Good Fit

Fourier Neural Operators (FNOs) are a strong choice for this problem because the task is fundamentally **operator learning**: map one thermal field/state to the next under changing forcing, not just fit pointwise regressions.

- **Resolution transfer:** FNO learns in function space, so models trained on fine local patches can run on coarser domains without architecture changes.
- **PDE-like dynamics:** Cooling-pond and river temperature evolution is advection-diffusion dominated; spectral representations capture large-scale transport and smooth diffusion behavior efficiently.
- **Data + physics balance:** FNO can absorb observed forcing (USGS temperature/flow and meteorology proxies) while still representing structured spatiotemporal dynamics that purely tabular ML tends to miss.
- **Efficient inference:** Once trained, FNO supports fast rollout for scenario analysis (heat waves, altered discharge, different operating targets) needed for planning and risk screening.
- **Composable roadmap:** Local FNO patches provide natural building blocks for the planned GNO network, where each upstream patch output defines boundary conditions for downstream plants.

## Satellite Supervision (MPC, Crash-Safe)

For 2D spatial supervision, the package includes a Microsoft Planetary Computer loader that:

- queries `landsat-c2-l2` with cloud filtering and scene caps,
- extracts fixed `64x64` thermal patches around plant coordinates,
- applies Landsat thermal scaling to degC,
- filters pixels with `qa_pixel` cloud/shadow bits,
- caches accepted patches to disk to avoid repeated remote downloads.

Recommended setup:

```bash
pip install pystac-client planetary-computer stackstac xarray rioxarray dask
```

Operational guidance:

- Start with short windows and low `max_scenes` to validate end-to-end flow.
- Use cached patch artifacts for iterative model work.
- Train 2D models with small batches and checkpoint/resume enabled.

## Why Cooling Ponds Matter for Efficiency

Cooling ponds influence power plant efficiency through the Rankine cycle's cold-reservoir temperature.

In thermodynamic terms, the plant is a heat engine operating between:
- a high-temperature source \(T_h\) (boiler/reactor), and
- a low-temperature sink \(T_c\) (cooling pond / condenser cooling-water system).

The theoretical maximum efficiency is the Carnot limit:

\[
\eta_{\max} = 1 - \frac{T_c}{T_h}
\]

Because \(T_h\) is constrained by material and safety limits, operational efficiency is preserved primarily by keeping \(T_c\) as low as possible.

## Engineering Causality Chain to Model

### 1) Mechanism: Condenser Backpressure

The physical link between pond conditions and turbine output is **condenser backpressure**.

1. Steam exits the turbine and enters the condenser, exchanging heat with relatively cool pond water.
2. The cooling water absorbs latent heat so steam can condense back to liquid.
3. Condensation temperature sets condenser pressure via the steam saturation relationship.
   - **Cool pond water:** lower condensing temperature, lower condenser pressure (deeper vacuum), more turbine work extraction.
   - **Warm pond water:** higher condensing temperature, higher condenser pressure, stronger backpressure opposing turbine expansion.

Practical impact: an increase in condenser pressure (for example, from about 1.0 inHg to 2.5 inHg vacuum-equivalent conditions) can reduce output by roughly **1-3%**. At gigawatt scale, this is economically and operationally significant.

### 2) Feedback Loop (Vicious Cycle)

This non-linear loop is essential for time-stepping models:

1. Heat-wave conditions raise ambient forcing.
2. Pond temperature increases.
3. Thermodynamic efficiency drops.
4. To maintain electrical output, the unit increases fuel/reactor duty.
5. Waste-heat rejection to the pond increases.
6. Pond temperature rises further.

The learning target is coupled dynamics, not a one-step static map. In compact form:

\[
T_{\text{pond},\,t+1} = f\!\left(T_{\text{pond},\,t},\,Q_{\text{reject},\,t},\,\text{met forcing}_t,\,\text{hydrology}_t\right),\quad
Q_{\text{reject},\,t} = g\!\left(P_{\text{target}},\,\eta(T_{\text{pond},\,t})\right)
\]

## Key Variables for `PowerPlantThermodynamics`

- **Wet-bulb temperature (critical):** evaporative cooling controls pond heat rejection, so dry-bulb-only forcing can fail across humidity regimes (e.g., arid vs humid regions).
- **Thermal inertia (high):** ponds are large thermal buffers, so efficiency impacts are lagged; this motivates recurrent or autoregressive neural-operator time stepping.
- **Recirculation (geometric):** short-circuiting of hot discharge to intake depends on pond geometry and flow patterns; this is a core reason to keep local 2D FNO physics in the workflow.

## Efficiency Penalty Approximation

A practical efficiency-penalty parameterization can be represented with quadratic or exponential forms, for example:

\[
\eta(T_w) = \eta_{\text{ref}} - a\,[\max(0,\,T_w - T_{\text{ref}})]^2
\]

or

\[
\eta(T_w) = \eta_{\text{ref}}\exp\!\left[-b\,\max(0,\,T_w - T_{\text{ref}})\right]
\]

where \(T_w\) is intake/cooling-water temperature, \(T_{\text{ref}}\) is often in the \(15\!-\!20^\circ\text{C}\) range, and penalties typically accelerate above about \(30^\circ\text{C}\). A safety cutoff (for example near \(40^\circ\text{C}\), technology-dependent) can be modeled as an operational trip constraint.
