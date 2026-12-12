# `ThermalPondOperator`: Architecture, Usage, `mosartwmpy` Integration, Validation & Tutorial

> **Implementation:** [`thermal/operators_2d.py`](../thermal/operators_2d.py) (`ThermalPondOperator`, `ThermalPondBlock`, `FactorizedSpectralConv2d`, `FiLM2d`, `load_pretrained_thermal_pond_operator`; backward-compatible alias `GeoThermalOperator`)  
> **CONUS Training, ECOSTRESS Fusion, EPA CAMD CEMS & Benchmarks:** [`thermal/conus_operators.py`](../thermal/conus_operators.py) · [`thermal/conus_dataset.py`](../thermal/conus_dataset.py) · [`thermal/ecostress.py`](../thermal/ecostress.py) · [`thermal/cems.py`](../thermal/cems.py)  
> **Companion Studies:** [`docs/CONUS_COOLING_POND_STUDY.md`](CONUS_COOLING_POND_STUDY.md) · [`docs/FEASIBILITY_REPORT.md`](FEASIBILITY_REPORT.md)  
> **Data Archive, Offline Data Package & Provenance:** [`docs/DATA_PACKAGE.md`](DATA_PACKAGE.md) · [`data/conus_cooling_ponds/README.md`](../data/conus_cooling_ponds/README.md) · [`DATA_PROVENANCE.json`](../data/conus_cooling_ponds/DATA_PROVENANCE.json)

---

## 1. What Is `ThermalPondOperator`?

`ThermalPondOperator` is a **Physics-Informed, Geometry-Aware, Multi-Scale Factorized Spectral Neural Operator** designed to predict 2D cooling-pond water temperature fields $T(x, y)$ across irregular shorelines, baffle dikes, and varying spatial grid resolutions.

Large-scale hydrologic and river-routing models such as **MOSART-WM / `mosartwmpy`** operate on coarse `1/8°` (~12 km) grid cells—a single cell often encloses an entire thermoelectric cooling lake. Inside that lake, hot condenser outfalls (`p95`) and baffled cool-end intakes (`p15`) routinely differ by **5–11 °C**. A single cell-average temperature cannot represent the condenser intake temperature that drives Rankine backpressure losses and `40 °C` safety trips. `ThermalPondOperator` solves this by running a lightweight (**28,064-parameter** in v2 diurnal / `27,704` in v1 Landsat-only) sub-grid 2D operator whose accuracy stays flat when coarsened **8× zero-shot** from native `64×64` satellite resolution down to `8×8` MOSART-WM sub-grid scale across the full 24-hour diurnal cycle.

### 1.1 Architecture

```text
Spatial Inputs (B, C_in, H, W) + Normalized Coords (x, y)
        │
        ▼
  Lift: 1×1 Conv2d (C_in + 2 → width)
        │
        ▼  × n_layers (ThermalPondBlock)
  ┌─────────────────────────────────────────────────────────────────────┐
  │  1. Global Branch: Reflect-pad → FactorizedSpectralConv2d (1D FFTs  │
  │     along X & Y with adaptive mode clamping) → Unpad                │
  │  2. Local Branch:  Water-mask-gated depthwise 3×3 Conv + 1×1 Conv   │
  │     (prevents land-temperature leakage across shorelines & dikes)   │
  │  3. Mix & Norm:    GroupNorm(4, width) on                           │
  │                    σ(α)·h_spec + (1 − σ(α))·h_loc + skip_1x1(x)     │
  │  4. Conditioning:  FiLM2d(forcing) → x·(1 + 0.5·tanh(γ)) + β        │
  │  5. Residual:      x + GELU(h)                                      │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼
  Head: 1×1 Conv2d → GELU → 1×1 Conv2d  ──►  Residual ΔT (B, 1, H, W)
        │
        ▼
  Output: T_hat(x, y) = T_anchor(x, y) + ΔT(x, y)
```

Key architectural design choices (in [`thermal/operators_2d.py`](../thermal/operators_2d.py)):

1. **Factorized Spectral Convolution (`FactorizedSpectralConv2d`):** Applies independent 1D FFTs along the X and Y axes with reflect padding (`pad = max(1, min(H, W) // 8)`) and adaptive mode clamping (`min(modes, size // 2 + 1)`). This uses $O(M C^2)$ parameters instead of $O(M^2 C^2)$ (5.7× smaller than standard `FNO2dSurrogate`), captures long-range advective plume transport, and never crashes on coarse grids (`16×16` or `8×8`).
2. **Water-Mask-Gated Local Refinement:** A depthwise-separable `3×3` + `1×1` convolution multiplied by the binary `water_mask` before and after (`local_pw(GELU(local_dw(x * w))) * w`). This preserves sharp thermal discontinuities across baffle dikes and prevents warm land pixels from contaminating nearshore water.
3. **FiLM Conditioning (`FiLM2d`):** Modulates each block's feature maps using meteorological, plant operational, and First-Law forcing scalars. The final linear layer is zero-initialized so training starts smoothly near identity, and scaling is bounded via `1.0 + 0.5 * tanh(gamma)`.
4. **Anchor-Residual Formulation:** Rather than predicting raw temperature from scratch, `ThermalPondOperator` predicts a learned correction $\Delta T(x, y)$ added to a physical anchor field $T_{\text{anchor}}(x, y)$ (such as a First-Law energy-balance + 2D PDE prior or ambient equilibrium temperature $T_e$). This keeps predictions physically bounded out of distribution (e.g., under extreme climate heatwaves).

### 1.2 Canonical Model Configurations & Inputs

| Configuration | `in_channels` | `forcing_dim` | `modes` | `width` | `n_layers` | Parameters | Primary Use Case |
|---|---:|---:|---:|---:|---:|---:|---|
| **CONUS Diurnal Multi-Sensor v2 CEMS (Landsat + ECOSTRESS + EPA CAMD CEMS, Exp G+H)** | 7 | **40** | 8 | 20 | 3 | **28,064** | **Recommended & bundled default in `mosartwmpy.thermal_pond`:** full 24-hour diurnal cycle, hourly fossil CEMS heat input (`hybrid_tau`), and `64×64 → 8×8` MOSART-WM coupling |
| **CONUS Zero-Shot Diurnal v2 CEMS (Unseen Plants, Exp G+H)** | 4 | **40** | 8 | 20 | 3 | **28,004** | Unseen cooling lakes with zero prior thermal imagery across all 24 local solar hours |
| **CONUS Landsat-Only v1 (Legacy Exp E)** | 7 | 34 | 8 | 20 | 3 | 27,704 | Morning (~10:30 AM) Landsat-only ablation baseline |
| **CONUS Zero-Shot Landsat-Only (Exp D)** | 4 | 34 | 8 | 20 | 3 | 27,644 | Landsat-only unseen-plant baseline |
| **Synthetic Baffled-Pond PDE Surrogate (Exp 1)** | 6 | 5 | 12 | 32 | 4 | — | Idealized procedural U-loop / double-baffle PDE benchmarks |

#### Spatial Input Channels (CONUS Pipeline, [`thermal/conus_dataset.py`](../thermal/conus_dataset.py))

*Note: `ThermalPondOperator.forward()` assumes `spatial[:, 0:1]` is the binary `water_mask` unless `water_mask` is explicitly passed.*

| Channel | Name | Mode | Description |
|---:|---|---|---|
| `0` | `water_mask` | 4-ch & 7-ch | Binary water mask (`1` = water, `0` = land/dike) |
| `1` | `bfs_shore_distance` | 4-ch & 7-ch | Normalized `[0, 1]` BFS distance from shoreline/dikes inside water |
| `2` | `powerhouse_proximity` | 4-ch & 7-ch | Gaussian proximity `[0, 1]` to public EIA-860 powerhouse coordinates |
| `3` | `log2_dx_ratio` | 4-ch & 7-ch | Spatial grid scale $\log_2(\max(\Delta x, 15) / 60)$ masked to water |
| `4` | `tpl_norm` | 7-ch only | Train-only normalized spatial plume anomaly template (clipped to `[-3, 3]`) |
| `5` | `pde_anom_norm` | 7-ch only | Normalized 2D advection-diffusion-Edinger PDE plume anomaly |
| `6` | `flow_potential_phi` | 7-ch only | Geodesic potential-flow field $\phi(x, y) \in [-1, 1]$ from outfall to intake |

#### Forcing Scalars (34 Base Features + 6 Diurnal/Multi-Sensor Features = 40 Features)

Built by `_extract_forcing_matrix(df, include_diurnal=...)` in [`thermal/conus_dataset.py`](../thermal/conus_dataset.py#L84-L143) (z-scored strictly on training split):
- **21 ERA5 Meteorological & Seasonal Features:** Instantaneous, 24h, 72h, and 168h rolling `AirTemp`, `WetBulb`, `T_eq` (Edinger equilibrium temp), `K_s` (surface heat exchange coeff), `Shortwave`, `Wind`, plus `doy_sin` and `doy_cos`.
- **13 Plant, Pond & First-Law Features:** `log1p_q_reject`, `log1p_actual_flux`, `log1p_eff_flux`, `log1p_pond_area`, `pond_depth_m`, `is_once_through`, `has_helper_tower`, `river_flush_frac`, `log1p_cap_mw`, `is_nuclear`, `fl_excess_c` ($T_{\text{FirstLaw}} - T_{\text{eq},72h}$), `fl_k_s_eff`, and `log2_dx_ratio`.
- **6 Diurnal & Multi-Sensor Features (v2, `include_diurnal=True`, indices `34..39`):**
  - `solar_hour_sin` = $\sin(2\pi \cdot \text{local\_solar\_hour} / 24)$
  - `solar_hour_cos` = $\cos(2\pi \cdot \text{local\_solar\_hour} / 24)$
  - `is_daytime` = `1.0` if `Shortwave_inst_Wm2 > 10.0` else `0.0`
  - `skin_warm_proxy` = $\log(1 + \max(\text{Shortwave\_inst\_Wm2}, 0) / \max(\text{Wind\_inst\_ms}, 0.5))$ (Gentemann/Fairall diurnal warm-layer solar-vs-wind mixing scaling)
  - `diurnal_air_anom_c` = `AirTemp_inst_C - AirTemp_24h_C`
  - `is_ecostress` = `1.0` for ECOSTRESS 70 m TES LST, `0.0` for Landsat 8/9 ST_B10

---

## 2. Where the Trained Models Are

| Checkpoint | Repository / Path | Parameters | Size | SHA-256 | Training Corpus & Role |
|---|---|---:|---:|---|---|
| **`thermal_pond_conus_diurnal_v2_cems.pt`** *(Recommended & Bundled Default in `mosartwmpy`)* | `thermal`: [`thermal/checkpoints/thermal_pond_conus_diurnal_v2_cems.pt`](../thermal/checkpoints/thermal_pond_conus_diurnal_v2_cems.pt) & `mosartwmpy`: `mosartwmpy/thermal_pond/data/thermal_pond_conus_diurnal_v2_cems.pt` (`load_pretrained_thermal_pond_operator("diurnal_v2_cems")`) | **28,064** | 215.4 KB | `4af7f68e00b239b48b0ef4412bceb2cb1b50c4892b372899cb3ab46dae4baa9f` | 2018–2023 **Landsat + ECOSTRESS + NRC Daily + EPA CAMD Hourly CEMS (`hybrid_tau`)** (2,882 scenes, 7-ch, exact **40-dim** `mosartwmpy`-compatible diurnal forcing, seed 504). Byte-identical in both repos. Achieves `2.41 / 2.46 °C` Combined, `1.74 / 1.79 °C` Landsat, `3.19 / 3.26 °C` ECOSTRESS (`64×64 / 8×8`), `2.17 °C` NGCC, `2.58 °C` Coal, and `−0.20 °C` 3-seed gain on mixed pond+tower stations. |
| **`thermal_pond_conus_zeroshot_diurnal_v2_cems.pt`** | `thermal`: [`thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2_cems.pt`](../thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2_cems.pt) (`load_pretrained_thermal_pond_operator("zeroshot_diurnal_v2_cems")`) | **28,004** | 212.1 KB | `90a6ec6bb5f7fde87f25b4e059f5b58924479c451e35dd6007eea9c68deee86e` | 2018–2023 **Landsat + ECOSTRESS + NRC Daily + EPA CAMD Hourly CEMS (`hybrid_tau`)** (4-ch static geometry only, 40-dim diurnal forcing, seed 505). Cuts 5-fold unseen-lake RMSE from `3.35 → 3.28 °C` (`2.97 °C` unseen fossil Landsat). |
| **`thermal_pond_conus_diurnal_v2.pt`** *(Exp G Monthly-EIA Baseline)* | `thermal`: [`thermal/checkpoints/thermal_pond_conus_diurnal_v2.pt`](../thermal/checkpoints/thermal_pond_conus_diurnal_v2.pt) (`load_pretrained_thermal_pond_operator("diurnal_v2")`) | **28,064** | 212.0 KB | `acc207089f4d17ea631f2a51033b077c80399018f4e0c5b38c7bee50e7d48061` | 2018–2023 **Landsat + ECOSTRESS** (monthly EIA fossil forcing, 2,882 scenes, 7-ch, 40-dim diurnal forcing, seed 504). Preserved in `thermal/checkpoints/` for paired Exp G vs. Exp H reproducibility. |
| **`thermal_pond_conus_zeroshot_diurnal_v2.pt`** | `thermal`: [`thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2.pt`](../thermal/checkpoints/thermal_pond_conus_zeroshot_diurnal_v2.pt) (`load_pretrained_thermal_pond_operator("zeroshot_diurnal_v2")`) | **28,004** | 209.4 KB | `b7429fc8527279fd09b65a9ea4c33ef1aea31f8b5c49c58843bb1f17f3bcabad` | 2018–2023 **Landsat + ECOSTRESS** (monthly EIA fossil forcing, 4-ch static geometry only, 40-dim diurnal forcing, seed 505). |

*Note:* All four checkpoints in `thermal/checkpoints/` are self-contained PyTorch dictionaries sharing the **exact 40-dim diurnal forcing schema** (`state_dict`, `config`, `forcing_mean`, `forcing_std`, `forcing_names`, `spatial_channels`, `sensors`, `operational_forcing`, and embedded held-out `validation_metrics`). Regenerate Exp G via `python3 -m thermal.conus_study --stage ecostress` or Exp H CEMS checkpoints via `python3 -m thermal.conus_study --stage cems`, and sync into `mosartwmpy` via `python scripts/export_thermal_artifacts.py --thermal-root /path/to/thermal` (which defaults to `--variant diurnal_v2_cems`).

---

## 3. Current Integration with `mosartwmpy` (`mosartwmpy.thermal_pond`)

`ThermalPondOperator` v2 is integrated into `mosartwmpy` as the primary cooling-pond neural operator inside the **`mosartwmpy.thermal_pond`** extension (on `mosartwmpy`'s `feat/thermal-integration` branch; see `mosartwmpy/docs/THERMAL_POND.md` for full documentation). **Pond-only mode is the default (`thermal_pond.river_heat.enabled: false`), while pure-Numba 1D river & GRanD reservoir heat transport can be opted into (`thermal_pond.river_heat.enabled: true`) without requiring `RiverThermalGNO`**:

- **Zero-Regression Default:** `thermal_pond.enabled` defaults to `false`, preserving bit-identical hydrology relative to `mosartwmpy v1.0.0`.
- **Layered Optional Extra (`pond_model: auto`):** Core `mosartwmpy.thermal_pond` uses pure NumPy/Numba kernels (transient Ryan–Harleman cooling ponds, Rankine dispatch, exact mass-conserving evaporative feedback, and optional 1D river heat routing) with no PyTorch dependency. Installing `pip install -e '.[thermal]'` activates `ThermalPondAdapter` (`mosartwmpy/thermal_pond/ml_operators.py`), which lazily loads the bundled byte-identical **`thermal_pond_conus_diurnal_v2_cems.pt`** (`28,064` params, exact 40-dim diurnal forcing trained with Landsat 8/9 + ECOSTRESS + NRC daily + EPA CAMD hourly CEMS `hybrid_tau`) and CEMS-calibrated `conus_pond_geometries_8x8.npz` (`93` CONUS complexes, SHA-256 `ace1faa5...`). Any 40-dim checkpoint (including the 4-channel unseen-plant `thermal_pond_conus_zeroshot_diurnal_v2_cems.pt`) can also be swapped via `thermal_pond.ml_operators.checkpoint_path`.
- **How It Runs Inside a Timestep:**
  1. For each matched active cooling pond (`78` of `84` active CONUS complexes), `ThermalPondAdapter` updates rolling `24h`/`72h`/`168h` meteorological EMAs, computes `local_solar_hour` from MOSART's UTC timestamp and pond longitude, and builds the exact **40-feature diurnal forcing vector** (`is_ecostress = 0.0` by default under `sensor_calibration: landsat` for unbiased bulk/intake temperatures with full learned diurnal phase).
  2. `ThermalPondOperator` predicts the `8×8` sub-grid water temperature field anchored on the live transient Ryan–Harleman bulk temperature plus train-only PDE plume anomaly.
  3. The cool-end intake (`p15`) and outfall hotspot (`p95`) feed `step_cooling_ponds_numba` to compute Rankine backpressure derating (`MWe`), `≥40 °C` safety trips, waste heat rejection (`MWth`), and forced evaporative losses (`m³/s`), which are deducted from GRanD reservoir and main-channel storage with exact cell-by-cell water mass conservation (`rtol = 1e-12`).
  4. When `thermal_pond.river_heat.enabled: true`, exported blowdown/throughflow waste heat (`river_heat_injection_mwth`) feeds `route_river_temperature_numba()` across the Kahn river DAG (with GRanD reservoir thermal buffering), and routed `channel_water_temperature_c` feeds back into `OC`/blowdown ponds and Edinger linearization on the next timestep.
- **Dynamic BMI Surface:**
  - **Pond-Only (`enabled: true`, `river_heat.enabled: false` — `7` in / `14` out):** adds 4 meteorological inputs (`air_temperature`, `relative_humidity`, `wind_speed`, `shortwave_radiation`) and 8 cooling-pond/power outputs (`surface_equilibrium_temperature`, `cooling_pond_bulk_temperature`, `cooling_pond_intake_temperature`, `cooling_pond_hotspot_temperature`, `thermoelectric_rejected_heat_flux`, `thermoelectric_power_derate`, `thermoelectric_evaporative_water_loss`, `thermoelectric_tripped_capacity`).
  - **Coupled River Heat + Ponds (`river_heat.enabled: true` — `7` in / `17` out):** additionally exposes `river_water_temperature`, `reservoir_water_temperature`, and `river_thermal_heat_injection`.
- **Diurnal Physical Impact on 80,053 CONUS Cells:** Under Severe compound heatwave + drought (`+4 °C` air, `−15%` wind, `−25%` runoff), the `ThermalPondOperator` v2 CEMS diurnal run captures the real 24-hour solar swing across the 97.8 GW CONUS fleet — rising from ~`4.0–4.4 GW` derate pre-dawn (`03:00–06:00` local solar) to **`13.33 GW` (`7` trips, mean intake `35.64 °C`, mean hotspot `38.29 °C`)** in pond-only mode (and **`13.31 GW`, `7` trips**, peak river `41.82 °C` with `river_heat.enabled: true`) at peak afternoon while maintaining CONUS wall-time parity (`333.2` vs. `329.6 ms/step`, `+1.1%`).

---

## 4. What `ThermalPondOperator` Can Produce More Wholly

Beyond `mosartwmpy`'s `8×8` sub-grid intake temperatures, `ThermalPondOperator` can produce a full suite of spatial, operational, and grid-reliability outputs:

| Output Category | Quantity | How It Is Derived |
|---|---|---|
| **2D Spatial Thermal Fields** | Full pond surface temperature map $T(x, y)$ | Direct output at `64×64`, `32×32`, `16×16`, `8×8`, or arbitrary $(H, W)$ |
| **Intake & Outfall Diagnostics** | Cool-end intake $T_{\text{in}}$ (`p15` or masked intake), hot outfall $T_{\text{out}}$ (`p95`), plume spread ($p_{95} - p_{15}$), bulk mean/median | Water-masked spatial percentiles/means on `pred[water_mask > 0.5]` |
| **Thermal Compliance & Plume Metrics** | Fraction of pond area exceeding regulatory thresholds (e.g., `32 °C`, `35 °C`, `40 °C`), excess warming $T - T_e$ | Thresholding water pixels in $T(x, y)$ |
| **Thermodynamic & Power Outputs** | Condenser backpressure (`kPa` / `inHgA`), net efficiency $\eta$, power derate (`MWe`), delivered power (`MWe`), safety trip flag (`T_in >= 40 °C`), waste heat (`MWth`) | Passing $T_{\text{in}}$ into [`RankineCondenserModel`](../thermal/thermodynamics.py#L149) |
| **Scenario & Planning Analysis** | Counterfactual heatwave/drought stress maps, zero-shot screening of unmonitored/new cooling ponds, multi-resolution downscaling/coarsening | Perturbing ERA5 forcing & anchor (Condition 5) or using 4-channel geometry mode (Condition 4) |

---

## 5. Code Tutorial: Using `ThermalPondOperator` Under Different Conditions

All examples below assume you are running inside the `thermal` repository environment (`pip install -e .`).

### Condition 1: Quickstart — Multi-Resolution Inference (`64×64 → 8×8`) on Synthetic Baffled Ponds

This example requires **no external data download**. It generates procedural baffled cooling ponds with `CoolingPondSimulator2D`, runs `ThermalPondOperator` at `64×64`, and evaluates zero-shot coarsening down to `8×8`.

```python
import torch
from thermal.operators_2d import ThermalPondOperator, evaluate_2d_plume_metrics
from thermal.pond_physics import (
    generate_synthetic_cooling_pond_dataset,
    water_aware_downsample_2d,
)

# 1. Generate 4 synthetic baffled cooling ponds at 64x64 (45 m/pixel)
ds = generate_synthetic_cooling_pond_dataset(
    n_samples=4, grid_size=64, dx_m=45.0, seed=42, warmup_hours=12.0, step_hours=4.0
)
spatial = ds["spatial_inputs"]   # (4, 6, 64, 64): [water, outfall, intake, vx, vy, phi]
forcing = ds["forcing_scalars"]  # (4, 5): [T_eq, K_s, depth, diffusivity, condenser_dt]
target  = ds["target_steady"]    # (4, 1, 64, 64): PDE steady-state water temp (degC)
w_mask  = ds["water_mask"]       # (4, 1, 64, 64)
in_mask = ds["intake_mask"]      # (4, 1, 64, 64)

# Anchor on equilibrium temperature T_eq (channel 0 of forcing)
anchor = forcing[:, 0].view(-1, 1, 1, 1).expand_as(target)

# 2. Instantiate ThermalPondOperator
model = ThermalPondOperator(
    in_channels=spatial.shape[1],  # 6
    forcing_dim=forcing.shape[1],  # 5
    modes=12,
    width=32,
    n_layers=4,
)
model.eval()

# 3. Zero-shot multi-resolution inference from 64x64 down to 8x8 (MOSART-WM scale)
with torch.no_grad():
    for res in (64, 32, 16, 8):
        if res == 64:
            s_r, t_r, w_r, a_r, i_r = spatial, target, w_mask, anchor, in_mask
        else:
            # Water-masked area-averaged coarsening (no land contamination)
            t_r, w_r = water_aware_downsample_2d(target, w_mask, target_size=res)
            a_r, _   = water_aware_downsample_2d(anchor, w_mask, target_size=res)
            i_r, _   = water_aware_downsample_2d(in_mask, w_mask, target_size=res)
            s_r, _   = water_aware_downsample_2d(spatial, w_mask, target_size=res)
            s_r[:, 0:1] = w_r

        pred = model(s_r, forcing=forcing, anchor=a_r, water_mask=w_r)
        metrics = evaluate_2d_plume_metrics(pred, t_r, w_r, intake_mask=i_r)
        print(f"{res:2d}x{res:<2d} | shape={tuple(pred.shape)} | water_RMSE={metrics['water_rmse_c']:.2f} C")
```

### Condition 2: Training & Exporting the CONUS Multi-Sensor Diurnal Model (`thermal_pond_conus_diurnal_v2_cems.pt` Recipe)

This reproduces the exact Exp G+H multi-sensor diurnal + EPA CAMD CEMS recipe (`in_channels=7`, `forcing_dim=40`, `modes=8`, `width=20`, `n_layers=3`, **28,064 parameters**) over fused `2018–2023` Landsat 8/9 + ECOSTRESS scenes forced by NRC daily + EPA CAMD hourly CEMS (`hybrid_tau`) with the multi-resolution training curriculum `(64, 64, 32, 16)` and saves a self-contained checkpoint with normalization statistics. *(Set `use_cems=False` to reproduce the Exp G monthly-EIA baseline `thermal_pond_conus_diurnal_v2.pt`, or `include_ecostress=False, include_diurnal_features=False, use_cems=False, epochs=32, seed=204` for the legacy v1 34-feature Landsat-only baseline.)*

```python
from pathlib import Path
import numpy as np
import torch
from thermal.conus_dataset import (
    build_chronological_physics_channels,
    downsample_batch_masked,
    evaluate_predictions_np,
    load_conus_scene_dataset,
)
from thermal.operators_2d import (
    ThermalPondOperator,
    masked_water_huber,
    masked_water_mse,
)

# 1. Load fused CONUS Landsat + ECOSTRESS diurnal archive (40 forcing features)
# Set `use_cems=True, cems_mode="hybrid_tau"` to train with hourly EPA CAMD CEMS fossil heat rejection (Exp H)
ds = load_conus_scene_dataset(
    min_scenes=8,
    include_ecostress=True,
    include_diurnal_features=True,
    use_cems=True,
    cems_mode="hybrid_tau",
)
df = ds["df"]

# Chronological split: train <= 2023, test >= 2024 (complexes with >=2 train & >=1 test scenes)
qual_cids = {
    cid for cid, g in df.groupby("pond_complex_id")
    if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
}
keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
tr = (df["year"] <= 2023).to_numpy() & keep
te = (df["year"] >= 2024).to_numpy() & keep

# 2. Build strictly train-only physics channels [tpl_norm, pde_anom_norm, flow_potential_phi]
extra3, _, cal_pde_anchor, _ = build_chronological_physics_channels(ds, tr)
spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

# Z-score 40-dim diurnal forcing strictly on training split
f_tr_raw = ds["forcing"][tr]
f_mu = f_tr_raw.mean(axis=0, keepdims=True)
f_sd = np.where(f_tr_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, f_tr_raw.std(axis=0, keepdims=True))
f_tr = ((f_tr_raw - f_mu) / f_sd).astype(np.float32)
f_te = ((ds["forcing"][te] - f_mu) / f_sd).astype(np.float32)

S_tr, F_tr = torch.from_numpy(spatial7[tr]), torch.from_numpy(f_tr)
Y_tr, M_tr, A_tr = (
    torch.from_numpy(ds["temps"][tr]),
    torch.from_numpy(ds["water_masks"][tr]),
    torch.from_numpy(cal_pde_anchor[tr]),
)

# 3. Initialize 28,064-param v2 diurnal ThermalPondOperator
torch.manual_seed(504)
rng = np.random.default_rng(504)
model = ThermalPondOperator(in_channels=7, forcing_dim=F_tr.shape[1], modes=8, width=20, n_layers=3)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
epochs, batch_size = 36, 64
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

# 4. Multi-resolution curriculum training
res_choices = (64, 64, 32, 16)
model.train()
for ep in range(epochs):
    perm = torch.from_numpy(rng.permutation(len(S_tr)))
    for start in range(0, len(S_tr), batch_size):
        idx = perm[start : start + batch_size]
        sb, fb, yb, mb, ab = S_tr[idx], F_tr[idx], Y_tr[idx], M_tr[idx], A_tr[idx]
        sz = int(res_choices[(ep * 7 + start) % len(res_choices)])
        if sz != 64:
            sb, yb, mb, ab = downsample_batch_masked(sb, yb, mb, ab, sz)
        opt.zero_grad(set_to_none=True)
        pred = model(sb, fb, anchor=ab)
        loss = 0.5 * masked_water_mse(pred, yb, mb) + 0.5 * masked_water_huber(pred, yb, mb, delta=1.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
    sched.step()

# 5. Save checkpoint with normalization stats and metadata
ckpt_path = Path("thermal/checkpoints/thermal_pond_conus_diurnal_v2_cems.pt")
ckpt_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(
    {
        "state_dict": model.state_dict(),
        "config": {"in_channels": 7, "forcing_dim": int(F_tr.shape[1]), "modes": 8, "width": 20, "n_layers": 3},
        "forcing_mean": f_mu.squeeze(0),
        "forcing_std": f_sd.squeeze(0),
        "forcing_names": ds["forcing_names"],
    },
    ckpt_path,
)
print(f"Saved {sum(p.numel() for p in model.parameters()):,} params to {ckpt_path}")
```

### Condition 3: Loading the Pretrained Diurnal v2 CEMS Checkpoint, Running `8×8` Sub-Grid Inference Across the 24-Hour Cycle & Computing Rankine Power Derating

This loads the exported **`thermal_pond_conus_diurnal_v2_cems.pt`** checkpoint directly from `thermal/checkpoints/` via `load_pretrained_thermal_pond_operator("diurnal_v2_cems")`, evaluates a real held-out 2024–2025 CONUS cooling lake at **`8×8` MOSART-WM resolution** across pre-dawn night (`03:00`), morning (`10:30`), and peak afternoon (`15:00`) local solar hours, and couples the predicted `p15` intake temperature into `RankineCondenserModel`.

```python
import numpy as np
import torch
from thermal.conus_dataset import (
    build_chronological_physics_channels,
    downsample_batch_masked,
    load_conus_scene_dataset,
)
from thermal.operators_2d import load_pretrained_thermal_pond_operator
from thermal.thermodynamics import RankineCondenserModel

# 1. Load packaged v2 multi-sensor diurnal checkpoint (28,064 params, 40 forcing features)
# Use `"diurnal_v2_cems"` for the EPA CAMD hourly CEMS-trained checkpoint or `"diurnal_v2"` for the Exp G baseline
model, ckpt = load_pretrained_thermal_pond_operator("diurnal_v2_cems")

f_mu = torch.as_tensor(ckpt["forcing_mean"], dtype=torch.float32)
f_sd = torch.as_tensor(ckpt["forcing_std"], dtype=torch.float32)
f_names = ckpt["forcing_names"]

# 2. Load a held-out 2024-2025 summer scene for Braidwood (IL)
ds = load_conus_scene_dataset(min_scenes=8, include_ecostress=True, include_diurnal_features=True)
df = ds["df"]
tr = (df["year"] <= 2023).to_numpy()
extra3, _, cal_pde_a, _ = build_chronological_physics_channels(ds, tr)
spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

bw_te = df[(df["rep_plant_name"].str.contains("Braidwood")) & (df["year"] >= 2024)]
idx = int(bw_te["water_median_c"].idxmax())

s_64 = torch.from_numpy(spatial7[idx : idx + 1])
w_64 = torch.from_numpy(ds["water_masks"][idx : idx + 1])
a_64 = torch.from_numpy(cal_pde_a[idx : idx + 1])
s8, _, w8, a8 = downsample_batch_masked(s_64, a_64, w_64, a_64, size=8)

# 3. Query the 8x8 sub-grid operator across three local solar hours (03:00, 10:30, 15:00)
rankine = RankineCondenserModel(
    design_temp=20.0, base_efficiency=0.35, condenser_temp_rise_c=10.0,
    terminal_temp_diff_c=3.0, trip_temp=40.0,
)
i_sin, i_cos = f_names.index("solar_hour_sin"), f_names.index("solar_hour_cos")
i_day, i_sw = f_names.index("is_daytime"), f_names.index("Shortwave_inst_Wm2")
i_proxy, i_wind = f_names.index("skin_warm_proxy"), f_names.index("Wind_inst_ms")
i_eco = f_names.index("is_ecostress")

for label, hr, sw_wm2, is_eco in [
    ("Pre-dawn 03:00 (ECOSTRESS)", 3.0, 0.0, 1.0),
    ("Morning  10:30 (Landsat)  ", 10.5, 580.0, 0.0),
    ("Peak     15:00 (ECOSTRESS)", 15.0, 720.0, 1.0),
]:
    f_raw = torch.from_numpy(ds["forcing"][idx : idx + 1].copy())
    ang = 2.0 * np.pi * hr / 24.0
    f_raw[0, i_sin] = float(np.sin(ang))
    f_raw[0, i_cos] = float(np.cos(ang))
    f_raw[0, i_sw] = sw_wm2
    f_raw[0, i_day] = 1.0 if sw_wm2 > 10.0 else 0.0
    f_raw[0, i_proxy] = float(np.log1p(sw_wm2 / max(float(f_raw[0, i_wind]), 0.5)))
    f_raw[0, i_eco] = is_eco
    f_norm = (f_raw - f_mu) / f_sd

    with torch.no_grad():
        pred_8x8 = model(s8, forcing=f_norm, anchor=a8, water_mask=w8)

    w_vals = pred_8x8[0, 0][w8[0, 0] > 0.5]
    t_in, t_bulk, t_hot = torch.quantile(w_vals, 0.15), w_vals.mean(), torch.quantile(w_vals, 0.95)
    disp = rankine.dispatch_and_heat_rejection(t_in, target_mw=2360.0, fixed_thermal_input=True)
    print(f"{label} | p15={t_in:.2f}C bulk={t_bulk:.2f}C p95={t_hot:.2f}C | Derate={disp['derate_mw']:.1f} MWe")
```

### Condition 4: Zero-Shot Inference on an Unseen Power Plant (4-Channel Geometry-Only Mode)

When applying `ThermalPondOperator` to a **brand-new or unmonitored cooling pond** with no historical Landsat thermal scenes, use the **4-channel Exp D configuration** (`in_channels=4`): `[water_mask, bfs_shore_distance, powerhouse_proximity, log2_dx_ratio]`, anchored on the zero-ML First-Law temperature `first_law_t_lake_c`.

```python
import numpy as np
import torch
from thermal.conus_dataset import bfs_shore_distance, powerhouse_proximity_map
from thermal.operators_2d import ThermalPondOperator

# Static optical water mask for an unseen 64x64 pond (e.g., from Sentinel-2/Landsat optical bands)
water_mask_np = np.zeros((64, 64), dtype=np.float32)
water_mask_np[12:52, 14:50] = 1.0  # Example rectangular lake
water_mask_np[20:44, 30:34] = 0.0  # Interior baffle dike

dx_m = 60.0
shore = bfs_shore_distance(water_mask_np)
prox = powerhouse_proximity_map(
    pond_lat=41.24, pond_lon=-88.21,
    plant_lat=41.243, plant_lon=-88.229,
    utm_epsg=32616, dx_m=dx_m, size=64,
) * water_mask_np
scale = float(np.log2(max(dx_m, 15.0) / 60.0)) * water_mask_np

spatial4 = torch.from_numpy(
    np.stack([water_mask_np, shore * water_mask_np, prox, scale], axis=0)[None].astype(np.float32)
)  # (1, 4, 64, 64)

# First-Law anchor broadcast over the 64x64 grid (e.g., 33.5 degC)
fl_anchor = torch.full((1, 1, 64, 64), 33.5, dtype=torch.float32)

# Load packaged 4-channel unseen-plant diurnal CEMS checkpoint (28,004 params; or "zeroshot_diurnal_v2")
from thermal.operators_2d import load_pretrained_thermal_pond_operator

zero_shot_model, zs_meta = load_pretrained_thermal_pond_operator("zeroshot_diurnal_v2_cems")

with torch.no_grad():
    # forcing_z: (1, 40) z-scored ERA5 + EIA-860/923 + diurnal metadata vector
    pred_unseen = zero_shot_model(spatial4, forcing=forcing_z, anchor=fl_anchor)
```

### Condition 5: Compound Heatwave Counterfactual (`+4 °C` Air, `−15%` Wind)

Because `ThermalPondOperator` is anchor-residual and FiLM-conditioned on meteorology, you can run physically consistent heatwave counterfactuals by recomputing Edinger surface exchange (`T_eq`, `K_s`, `WetBulb`), shifting the First-Law anchor, and updating the forcing vector.

```python
import torch
from thermal.thermodynamics import EdingerSurfaceHeatExchange

# Baseline summer heatwave meteorology vs. Severe (+4 C air, -15% wind, constant RH)
base_surf = EdingerSurfaceHeatExchange.compute(
    air_temp_c=33.0, rh_pct=55.0, wind_speed_ms=3.5, shortwave_wm2=280.0
)
sev_surf = EdingerSurfaceHeatExchange.compute(
    air_temp_c=37.0, rh_pct=55.0, wind_speed_ms=3.5 * 0.85, shortwave_wm2=280.0
)

# First-Law bulk shift: delta_T_lake = delta_T_eq + Q_flux * (1/K_s_sev - 1/K_s_base)
q_flux_w_m2 = 250.0  # Effective pond waste-heat flux [W/m^2]
t_lake_base = float(base_surf.equilibrium_temp_c + q_flux_w_m2 / base_surf.exchange_coeff_w_m2_k)
t_lake_sev  = float(sev_surf.equilibrium_temp_c  + q_flux_w_m2 / sev_surf.exchange_coeff_w_m2_k)
delta_anchor = t_lake_sev - t_lake_base

# Shift the anchor and update the corresponding meteorological forcing indices, then re-evaluate:
anchor_sev = anchor_base + delta_anchor
# (Update AirTemp, WetBulb, T_eq, K_s, Wind, fl_excess_c, fl_k_s_eff in forcing_raw_sev, then z-score)
with torch.no_grad():
    pred_base = model(s8, forcing=f_base_norm, anchor=anchor_base, water_mask=w8)
    pred_sev  = model(s8, forcing=f_sev_norm,  anchor=anchor_sev,  water_mask=w8)
```

### Condition 6: Using `ThermalPondOperator` Inside `mosartwmpy` (`mosartwmpy.thermal_pond`)

In the `mosartwmpy` repository (`feat/thermal-integration` branch):

```bash
# Install mosartwmpy with the optional PyTorch/thermal ML extra
pip install -e ".[thermal]"
```

Then enable `thermal_pond` in your `mosartwmpy` configuration (`pond_model: auto` automatically selects the bundled `thermal_pond_conus_diurnal_v2_cems.pt` checkpoint when `[thermal]` is installed, or set `pond_model: thermal_pond_operator` explicitly):

```yaml
thermal_pond:
  enabled: true
  two_way_coupling: true
  pond_model: thermal_pond_operator  # Runs 78 CONUS ponds at 8x8 diurnal scale (or 'auto' / 'first_law_transient')
  ml_operators:
    checkpoint_path: ~               # null loads bundled thermal_pond_conus_diurnal_v2_cems.pt (28,064 params, 40-dim)
    sensor_calibration: landsat
  river_heat:
    enabled: false                   # Default pond-only; set true to couple pure-Numba 1D river & reservoir heat routing
  meteorology:
    format: complex_table
    path: ~                          # Bundled CONUS JJA p95 heatwave climatology
    delta_air_temp_c: 4.0
    wind_multiplier: 0.85
    runoff_multiplier: 0.75
```

---

## 6. Test Cases & Validation Information

### 6.1 Automated Unit & Integration Tests

In this repository (`python -m unittest discover -s tests -v`, **43 tests passing**), [`tests/test_pond_physics_and_2d.py`](../tests/test_pond_physics_and_2d.py), [`tests/test_ecostress.py`](../tests/test_ecostress.py), and [`tests/test_cems.py`](../tests/test_cems.py) verify:

| Test Case | What It Verifies |
|---|---|
| `test_cooling_pond_simulator_potential_flow_and_plume_physics` | Finite fields, sample diversity, outfall warmer than intake, strictly zero velocity on land/dikes. |
| `test_zero_shot_cross_resolution_inference_all_models` | `ThermalPondOperator` (plus `FNO2dSurrogate`, `UNet2dSurrogate`, `SpectralDeepONet2d`) produces exact `(B, 1, res, res)` shapes and finite outputs at `64×64`, `32×32`, `16×16`, and `8×8`. |
| `test_pde_residual_loss_and_metrics_are_finite_and_differentiable` | `pde_steady_residual_loss` is finite and backpropagates finite gradients; `water_aware_downsample_2d` preserves shapes; `evaluate_2d_plume_metrics` matches analytical error. |
| `test_local_solar_hour_and_diurnal_bins` & `test_decode_ecostress_c2_qa` | Local solar hour conversion, 4 diurnal windows, ECOSTRESS Kelvin-to-Celsius bounds, Collection 2 cloud + mandatory QC bits `0–1` + `LST_err` filtering. |
| `test_landsat_patch_utm_transform_consistency` | Pixel-aligned UTM grid origin matching `stackstac` Landsat `64×64` patches within `< 1 px`. |
| `test_diurnal_40dim_forcing_and_multires_thermal_pond_operator` | 40-feature diurnal forcing construction and 28,064-param `ThermalPondOperator` inference across `64, 32, 16, 8`. |
| `test_exp_g_results_and_exported_diurnal_checkpoints` | Verifies SHA-256 checksums, loading, and `64→8` inference of both exported Exp G v2 checkpoints plus Exp G quantitative win gates. |
| `test_causal_cems_features_zero_future_leakage_and_outage_detection` | Strictly zero future leakage in causal CEMS windows (`1h/24h/72h/168h/tau`), exact sub-monthly outage detection, and faster $\tau$ response on shallow `OC` vs. deep `RC` ponds. |
| `test_unit_pond_table_and_40dim_mosartwmpy_forcing_parity` | Verifies unit-level pond vs. tower/peaker classification (e.g., W A Parish `WAP1–6` vs. `WAP7–8`, Turkey Point `TPCT5A` excluded, 3 EIA≠EPA IDs) and exact 40-dim `mosartwmpy` forcing parity. |
| `test_exp_h_results_and_figure8_integrity` | Verifies Exp H coverage, causal outage cooling, First-Law `hybrid_tau` gain, `ThermalPondOperator` 40f wins over U-Net/FNO2d, Figure 8, and SHA-256 integrity of both `*_v2_cems.pt` checkpoints. |

In `mosartwmpy` (`feat/thermal-integration`), **143 tests pass** (120 baseline + 23 `thermal_pond` tests, including `NUMBA_BOUNDSCHECK=1 pytest` and `ruff`/`black` quality gates), passing all integration invariants:
- `thermal_pond.enabled = false` vs. `v1.0.0`: **bit-identical** (`rtol 1e-9, atol 0`).
- Numba thermodynamics vs. `thermal.thermodynamics`: **6-decimal parity** (`atol < 1e-5`).
- Two-way evaporative water mass conservation: **`rtol = 1e-12`** (cell by cell).
- Bundled `ThermalPondOperator` v2 CEMS (`thermal_pond_conus_diurnal_v2_cems.pt`, `28,064` params, `40`-dim forcing, `epacamd-cems-hourly-hybrid_tau`) verified in `test_thermal_pond_operator.py` across `8×8`, `64×64`, 24-hour diurnal BMI push, and optional `river_heat.enabled: true` coupling.

### 6.2 Quantitative Validation Benchmarks

#### A. CONUS 2024–2025 Chronological Holdout & Zero-Shot `64×64 → 8×8` Transfer (Exp E)
Trained on `2018–2023` (1,912 scenes), evaluated on held-out `2024–2025` (**674 scenes across 91 CONUS lakes**), coarsened zero-shot via water-masked area averaging ([`docs/CONUS_COOLING_POND_STUDY.md`](CONUS_COOLING_POND_STUDY.md#L130-L143)):

| Model | Params | `64×64` RMSE | `32×32` RMSE | `16×16` RMSE | **`8×8` RMSE** | `64→8` Drift | `64×64` Intake `p15` MAE | Rankine Eff. MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EIA_FirstLaw_PDE_Prior` | 0 | 3.55 °C | 3.79 °C | 3.42 °C | 3.19 °C | −0.36 °C | 2.51 °C | 0.176 pp |
| `PerComplex_WeatherRidge+Template` (91 models) | 0 | 2.36 °C | 2.41 °C | 2.28 °C | 2.21 °C | −0.15 °C | 1.65 °C | 0.127 pp |
| `UNet2d_CONUS_SimToReal` | 44,193 | 1.94 °C | 2.36 °C | 2.71 °C | 3.22 °C | **+66%** | 1.30 °C | 0.216 pp |
| `FNO2d_CONUS_SimToReal` | 156,741 | **1.79 °C** | 1.99 °C | 2.14 °C | 2.72 °C | **+52%** | **1.14 °C** | **0.110 pp** |
| `ThermalPondOperator_NoPhi` | **27,704** | **1.79 °C** | **1.93 °C** | **1.77 °C** | **1.78 °C** | **0%** | 1.21 °C | 0.113 pp |
| **`ThermalPondOperator_CONUS_SimToReal`** | **27,704** | **1.79 °C** | 1.94 °C | **1.79 °C** | **1.79 °C** | **0.00 °C (FLAT)** | 1.19 °C | 0.115 pp |

*Note: The legacy v1 Exp E export (`geothermal_conus_27k.pt`) achieves `1.79 / 1.95 / 1.81 / 1.81 °C` across `64 / 32 / 16 / 8`; the upgraded v2 CEMS checkpoint (`thermal_pond_conus_diurnal_v2_cems.pt`) achieves `1.74 / 1.95 / 1.79 / 1.79 °C` on Landsat daytime and `2.41 / 2.56 / 2.46 / 2.46 °C` across full 24h Landsat + ECOSTRESS.*

#### B. CONUS 5-Fold Complex-Grouped Zero-Shot Cross-Plant Transfer (Exp D)
Strictly unseen lakes (**92 complexes / 2,598 scenes**, shared-lake complexes clustered `<5 km` for zero spatial leakage, 4-channel geometry-only input):

| Model (Strictly Unseen Plants) | Water RMSE | Water MAE | Intake `p15` MAE | Hotspot `p95` MAE | Bulk $r$ | RC / OC RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `AmbientEquilibrium_T_eq` (72h) | 6.84 °C | 5.49 °C | 4.37 °C | 9.19 °C | 0.906 | — |
| `EIA_FirstLaw_ZeroML` | 5.04 °C | 3.80 °C | 3.52 °C | 6.33 °C | 0.872 | 4.77 / 6.08 °C |
| `GlobalMetadataWeatherRidge` | 3.44 °C | 2.46 °C | 2.39 °C | 3.86 °C | 0.955 | 3.41 / 3.57 °C |
| `UNet2d_CONUS_ZeroShot` | 3.23 °C | 2.17 °C | 1.88 °C | 2.66 °C | 0.955 | — |
| `FNO2d_CONUS_ZeroShot` | 3.30 °C | 2.33 °C | **1.67 °C** | 2.64 °C | 0.964 | — |
| **`ThermalPondOperator_CONUS_ZeroShot`** | **3.09 °C** | **2.17 °C** | **1.67 °C** | **2.57 °C** | **0.967** | **3.04 / 3.28 °C** |

`ThermalPondOperator` wins in **all 6/6 U.S. climate regions** (South/Gulf `2.62 °C` to Southwest/West `4.34 °C`), **all 5/5 fuel groups**, and both `RC` and `OC` cooling modes.

![CONUS Cross-Plant Zero-Shot Transfer and 64×64→8×8 Resolution Shootout (Exp D & E)](figures/conus_05_cross_plant_and_resolution_shootout.png)

#### C. Synthetic Procedural Baffled Ponds (Exp 1) & Illinois Pilot (Exp 2)
- **Exp 1 (140 procedural baffled ponds, `64→8`):** `ThermalPondOp_MultiRes_PINO` achieves `2.50 → 2.59 → 3.01 → 3.78 °C` RMSE (`0.12 pp` eff. error) vs. `FNO2d_Repaired` (`3.85 → 7.31 °C`) and `UNet2d_Spatial` (`3.85 → 8.14 °C`).
- **Exp 2 (Single-lake Braidwood holdout, `30 m → 240 m`):** `ThermalPondOp_SimToReal` stays flat at `1.71 → 1.67 °C` (`−2%`) while `FNO2d` degrades `+53%` (`1.65 → 2.52 °C`) and `UNet2d` degrades `+48%` (`1.95 → 2.89 °C`).

![Synthetic 2D Baffled-Pond Cross-Resolution Shootout (Exp 1)](figures/exp1_2d_cross_resolution.png)

![Real Landsat 8/9 Multi-Resolution Cooling Plumes at Braidwood (Exp 2)](figures/exp2_real_landsat_plumes.png)

#### D. Physical & Cross-Sensor Ground-Truthing (Exp A, B, C)
- **Nuclear & Fossil Rankine Validation (Exp A):** Across all 10 U.S. nuclear cooling-pond stations (677 full-power months), zero-fit First-Law + Rankine physics captures `404.1 MWe` vs. `462.8 MWe` observed summer derating ($r = 0.83\text{–}0.97$ at 7/10 stations). Hourly EPA CAMD CEMS full-load filtering (Exp H4 below) extends this validation to fossil coal steam units (`1.66%` observed vs. `2.31%` theoretical summer loss).
- **Landsat `p15` vs. EIA-923 Intake Thermometers (Exp B):** Across 1,654 scenes at 67 lakes, pooled $r = 0.841$, per-complex median $r = 0.924$, national bias `+0.28 °C` — validating Landsat `p15` as a continental intake-temperature training target.
- **Causal Retirement Natural Experiments (Exp C):** 6/6 Tier 3 retired plants (177 scenes) cooled immediately upon shutdown (pooled $\Delta = -2.69\,^\circ\text{C}$, Welch $t = 5.24$) with spatial plume collapse ($\Delta(p_{95}-p_{15}) = -0.79\,^\circ\text{C}$).

![Fleet-Wide Rankine Condenser Validation (Exp A)](figures/conus_02_rankine_nuclear_and_fossil_validation.png)

![Cross-Sensor Landsat 8/9 p15 vs. Federal EIA-923 Intake Thermometers (Exp B)](figures/conus_03_cross_sensor_landsat_vs_eia923.png)

![Zero-ML First-Law Physics & Causal Plant-Retirement Natural Experiments (Exp C)](figures/conus_04_first_law_and_retirement_experiments.png)

#### E. Multi-Sensor Diurnal Fusion: Landsat 8/9 + ECOSTRESS Collection 2 (Exp G)

Layering **1,369 QA-verified diurnal ECOSTRESS scenes** (89 CONUS complexes, balanced across all four 6-hour local solar windows) onto the 2,603 Landsat scenes produces **3,972 calibrated 64×64 UTM scenes** (`2,882` train `≤2023` / `1,090` held-out test `≥2024`).

**1. Multi-Sensor Chronological Holdout & Zero-Shot `64×64 → 8×8` Shootout (`1,090` held-out scenes: `676` Landsat + `414` ECOSTRESS):**

| Model | Params | Combined `64×64` | Combined `32×32` | Combined `16×16` | **Combined `8×8`** | Landsat `64×64 / 8×8` | **ECOSTRESS `64×64 / 8×8`** | Combined `64×64` `p15` MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EIA_FirstLaw_PDE_Prior` | 0 | 4.09 °C | 4.38 °C | 4.09 °C | 3.85 °C | 3.43 / 3.06 °C | 4.97 / 4.84 °C | 3.17 °C |
| `ThermalPondOperator_LandsatOnly` (34f) | 27,704 | 2.95 °C | 3.11 °C | 3.04 °C | 3.19 °C | 1.76 / 1.86 °C | 4.20 / 4.56 °C | 1.77 °C |
| `UNet2d_Landsat+ECOSTRESS` (40f) | 44,385 | 2.55 °C | 2.77 °C | 2.85 °C | 3.47 °C | 1.91 / 3.10 °C | 3.32 / 4.00 °C | 1.70 °C |
| `FNO2d_Landsat+ECOSTRESS` (40f) | 156,861 | 2.61 °C | 2.75 °C | 2.88 °C | 3.45 °C | 1.80 / 2.87 °C | 3.54 / 4.21 °C | 1.63 °C |
| **`ThermalPondOperator_Landsat+ECOSTRESS` (40f)** | **28,064** | **2.40 °C** | **2.57 °C** | **2.48 °C** | **2.50 °C** | **1.74 / 1.83 °C** | **3.18 / 3.30 °C** | **1.56 °C** |

**2. Held-Out 2024–2025 ECOSTRESS Water RMSE by Diurnal Window (`64×64` / `8×8` MOSART-WM):**

| Model | Night (`00–06h`) | Morning (`06–12h`) | Afternoon (`12–18h`) | Evening (`18–24h`) |
|---|---:|---:|---:|---:|
| `EIA_FirstLaw_PDE_Prior` | 5.89 / 5.79 °C | 4.48 / 4.24 °C | 4.26 / 4.07 °C | 5.13 / 5.14 °C |
| `ThermalPondOperator_LandsatOnly` | 4.60 / 5.07 °C | 3.48 / 3.53 °C | 4.19 / 4.49 °C | 4.53 / 5.18 °C |
| `UNet2d_Landsat+ECOSTRESS` | 3.27 / 3.91 °C | 3.38 / 4.12 °C | 3.79 / 4.25 °C | 2.51 / 3.52 °C |
| `FNO2d_Landsat+ECOSTRESS` | 3.80 / 4.41 °C | 3.52 / 4.06 °C | 3.69 / 4.46 °C | 2.86 / 3.71 °C |
| **`ThermalPondOperator_Landsat+ECOSTRESS`** | **3.25 / 3.41 °C** | **3.11 / 3.22 °C** | **3.64 / 3.69 °C** | **2.36 / 2.57 °C** |

**3. Additional Exp G Validation Checks:**
- **Zero regression on Landsat:** Adding ECOSTRESS *improves* held-out Landsat RMSE (`1.76 → 1.74 °C` at `64×64`, `1.86 → 1.83 °C` at `8×8`) while slashing non-10:30 AM ECOSTRESS error by **18–50%** across every diurnal window.
- **In-Situ Federal EIA-923 Intake Validation at `8×8` MOSART-WM Scale (`n=620` held-out scenes):** `ThermalPondOperator_Landsat+ECOSTRESS` achieves **`r = 0.821`, `MAE = 3.30 °C`, `RMSE = 4.89 °C`, `bias = −0.26 °C`**, improving over both `ThermalPondOperator_LandsatOnly` (`r = 0.788`, `MAE = 3.84 °C`, `RMSE = 5.47 °C`, `bias = −0.90 °C`) and `EIA_FirstLaw_PDE_Prior` (`r = 0.815`, `MAE = 3.58 °C`, `RMSE = 5.05 °C`, `bias = +0.93 °C`).
- **5-Fold Complex-Grouped Zero-Shot Cross-Plant CV (Unseen Lakes, `3,972` scenes):** Combined RMSE drops **`3.91 → 3.37 °C`** (`−14%`), unseen-plant ECOSTRESS RMSE drops **`5.10 → 3.73 °C`** (`−27%`), and combined `p15` intake MAE drops **`2.22 → 1.90 °C`**.
- **Near-Coincident Morning Cross-Calibration (`|Δt| ≤ 48h`, `n=25` pairs):** ECOSTRESS morning vs. Landsat agrees to **`+0.29 °C` median bias** (`r = 0.869`) and **`−0.08 °C` `p15` bias** (`r = 0.879`), while ECOSTRESS exposes a **`~4.2 °C` diurnal radiative skin cycle** (`+0.66 °C` above $T_{eq,72h}$ at `00–06h` vs. `+4.87 °C` at `12–18h`).

![ECOSTRESS Diurnal Fusion & Multi-Sensor Validation](figures/conus_07_ecostress_diurnal_fusion.png)

#### F. Hourly EPA CAMD CEMS Fossil Heat Input & Sub-Monthly Outage Resolution (Exp H)

To resolve fossil sub-monthly dispatch dynamics invisible to monthly EIA-923, we archived **19,667,251 hourly EPA CAMD CEMS unit records** (`2018–2025`, PUDL `v2026.11.0`) across **84 CONUS complexes / 90 plants / 320 units**, linked through EIA-860 `assn_boiler_cooling` (`245` pond-linked units; excluding `48` simple-cycle `GT` peakers and `27` cooling-tower boilers across `13` mixed pond+tower stations; median monthly fuel correlation vs. EIA-923 **`r = 0.9946`**; matching **3,207 / 3,535 = 90.7%** of fossil satellite overpasses).

**1. Physical & Observational Outcomes (Exp H1–H4):**
- **Sub-Monthly Outage & Surge Exposure:** **283 scenes (`11.0%` of EIA-active fossil overpasses; `19.0%` of NG-steam)** occur during CEMS-detected sub-monthly outages (`<15%` load over 72h), with **1,001 scenes (`31.2%`)** diverging `≥40%` from monthly EIA-923.
- **Causal Outage Cooling & Surge Warming from Space:** Strictly inside EIA-active months, short sub-monthly outages cool ponds by **`−2.31 °C`** in Landsat (Welch $t = -9.54$; hotspot `−2.81 °C`; plume spread `−1.22 °C`) and **`−1.79 °C`** combined ($t = -7.33$; plume spread `−1.30 °C`, $t = -5.25$). Strictly within-lake paired differences confirm **`−1.68 °C`** cooling across 38 Landsat lakes (paired $t = -4.27$, `71%` cool; `81.8%` of 44 lakes cool on curtailments) and **`+0.84 °C`** warming on surge days across 49 combined lakes ($t = +3.54$).
- **Physical Relaxation $\tau_k$ Beats Fixed Windows:** Exponential thermal-memory weighting using each pond's physical time constant $\tau_k = \rho c_p D_k A_k / (K_s A_k + \rho c_p Q_{\text{flush},k})$ (`hybrid_tau`) beats monthly EIA-923 and fixed `24h / 72h / 168h` boxcars on calibrated First-Law RMSE across all fossil scenes (`2.851 → 2.798 °C`), outages (`2.624 → 2.522 °C`, $r = 0.893 → 0.921$), and **mixed pond+tower stations (`3.337 → 2.936 °C`)**.
- **Hourly Full-Load Fossil Rankine Recovery:** Filtering **129 pond-linked fossil steam units (`1.71M` full-load hours `≥85%` peak)** eliminates monthly load-following confounding, lifting **Coal Steam (`88` units)** from `0.71% → 1.66%` observed summer efficiency loss (`79.5%` negative $r$, recovering **72%** of `2.31%` theoretical full-load Rankine loss).

**2. Paired 2D Neural Operator Outcomes (`40-dim` `mosartwmpy`-Compatible Schema, Exp H5):**

| Paired Benchmark (`cems_mode = hybrid_tau`, Identical Splits & Seeds) | Monthly EIA-923 | **Hourly EPA CAMD CEMS** | Delta |
|---|---:|---:|---:|
| **3-Seed Fused Holdout (`40f`, `28,064` params) — Combined `64×64 / 8×8`** | `2.442 / 2.506 °C` | **`2.422 / 2.481 °C`** | **`−0.020 / −0.026 °C`** |
| **3-Seed Fused Holdout (`40f`) — Fossil All `64×64 / 8×8`** | `2.382 / 2.442 °C` | **`2.359 / 2.412 °C`** | **`−0.023 / −0.029 °C`** |
| **3-Seed Fused Holdout (`40f`) — Fossil Landsat `64×64 / 8×8`** | `1.810 / 1.895 °C` | **`1.783 / 1.841 °C`** | **`−0.027 / −0.054 °C`** |
| **3-Seed Fused Holdout (`40f`) — Sub-Monthly Outages `8×8`** | `2.469 ± 0.033 °C` | **`2.432 ± 0.070 °C`** | **`−0.036 °C`** *(seed 504: `−0.084 °C`)* |
| **3-Seed Fused Holdout (`40f`) — Mixed Pond+Tower `8×8`** | `2.994 ± 0.055 °C` | **`2.798 ± 0.015 °C`** | **`−0.196 °C` (`>3.5σ`)** |
| **Seed 504 Checkpoint (`40f`, `8×8`) — Combined / Coal / NGCC** | `2.502 / 2.646 / 2.320 °C` | **`2.465 / 2.578 / 2.170 °C`** | **`−0.037 / −0.068 / −0.150 °C`** |
| **Landsat-Only Holdout (`34f`, `64×64 / 8×8`) — All / Fossil / Outages (`64`)** | `1.798 / 1.821` · `1.862` · `1.959 °C` | **`1.762 / 1.790` · `1.815` · `1.899 °C`** | **`−0.036 / −0.031` · `−0.047` · `−0.060 °C`** |
| **5-Fold Zero-Shot Unseen Lakes (`4-ch`, `40f`) — All / Fossil / Fossil LS** | `3.350 / 3.283 / 3.077 °C` | **`3.282 / 3.189 / 2.972 °C`** | **`−0.068 / −0.094 / −0.105 °C`** |
| **5-Fold Zero-Shot Unseen Lakes (`4-ch`, `40f`) — High-Div `≥40%` / `p15` MAE** | `3.263 / 1.881 °C` | **`3.139 / 1.826 °C`** | **`−0.124 / −0.055 °C`** |

- **Why 40-Dim `mosartwmpy` Parity Wins:** An ablation appending 3 extra CEMS ramp features (`43f`, breaking `mosartwmpy` schema compatibility) degrades sub-monthly outages (`2.338 → 2.665 °C`) and fossil Landsat (`1.778 → 1.845 °C`), whereas keeping the **exact 40-dim `28,064`-param architecture** improves every held-out `8×8` fossil slice and continues to beat `UNet2d` (`3.048 °C`) by **19%** and `FNO2d` (`3.488 °C`) by **29%** at MOSART-WM `8×8` scale.

![EPA CAMD Hourly CEMS Integration & Validation](figures/conus_08_epacamd_cems_hourly.png)

#### G. CONUS Fleet Atlas, Surface-Area Audit & Compound Heatwave Vulnerability (Exp F)

Across all **88 active CONUS cooling-pond power plants (`97.82 GW`)** spanning 27 states (after auditing and correcting EIA-860 duplicated multi-unit pond areas on 23 of 26 multi-unit complexes against Landsat optical open-water masks), compound JJA 72-hr heatwave and wind-stilling stress drives sharply nonlinear Rankine derating and `40 °C` safety-trip escalation:

| Compound Heatwave Scenario (88 Active Plants, `97.82 GW`) | Mean Intake $T_{\text{in}}$ | Plants `≥35 °C` (GW) | `≥40 °C` Safety Trips (GW) | Fleet Capacity Lost (GW / %) |
|---|---:|---:|---:|---:|
| **Baseline 2018–2025 JJA p95** | `33.2 °C` | 22 (`36.4 GW`) | 1 (`0.11 GW`) | **`3.10 GW` (`3.2%`)** |
| **Moderate (`+2 °C` air, `−10%` wind)** | `34.9 °C` | 45 (`61.3 GW`) | 2 (`1.24 GW`) | **`4.82 GW` (`4.9%`)** |
| **Severe (`+4 °C` air, `−15%` wind)** | `36.5 °C` | 68 (`80.6 GW`) | 6 (`11.75 GW`) | **`15.27 GW` (`15.6%`)** |
| **Extreme (`+6 °C` air, `−20%` wind)** | `38.1 °C` | 79 (`90.7 GW`) | 19 (`33.72 GW`) | **`36.56 GW` (`37.4%`)** |

![CONUS Cooling-Pond Fleet Atlas & EIA-860 Surface-Area Audit](figures/conus_01_fleet_atlas_and_area_audit.png)

![CONUS Compound Heatwave & Wind-Stilling Fleet Vulnerability (Exp F)](figures/conus_06_climate_heatwave_fleet_vulnerability.png)

---

## 7. Training Data Sources & Provenance

The CONUS cooling-pond archive covers **99 power plants / 94 physical pond complexes / 27 states / 104.64 GW** (`2018–2025`): 74 Tier 1 primary active (`90.37 GW`), 14 Tier 2 extended active (`7.45 GW`), and 11 Tier 3 retired (`6.82 GW`). The **551.9 MB** raw archive is 100% SHA-256 verified in [`data/conus_cooling_ponds/DATA_PROVENANCE.json`](../data/conus_cooling_ponds/DATA_PROVENANCE.json).

| Data Source | Version / Endpoint | Coverage & Role | Key QA / Processing Rules |
|---|---|---|---|
| **U.S. EIA-860 & EIA-923** (via Catalyst Cooperative PUDL) | `v2026.11.0` (`pudl.catalyst.coop`) | 9,037 monthly rows (2018–2025); capacity, cooling type (`RC`/`OC`), powerhouse coords, intake/discharge temps | Audited against Landsat: corrected **23 of 26** multi-unit complexes where EIA-860 duplicated total pond area per unit. |
| **U.S. NRC Daily Power Reactor Status** | `nrc.gov/.../{year}PowerStatus.txt` (2018–2025) | 46,752 daily records across all 10 U.S. nuclear cooling-pond stations | Exact overpass-day reactor load (`nrc_power_pct`) and full-power (`≥98%`) Rankine validation. |
| **U.S. EPA CAMD Hourly CEMS** (via Catalyst Cooperative PUDL) | `v2026.11.0` (`core_epacems__hourly_emissions.parquet` + `core_epa__assn_eia_epacamd.parquet`) | **19.67M hourly unit records** (`2018–2025`) across 84 complexes / 90 plants / 320 units (`3,207/3,535` = `90.7%` fossil overpasses matched) | Crosswalked via EIA-860 `assn_boiler_cooling`; excludes 48 `GT` peakers & 27 tower-only boilers on 13 mixed stations; resolves 3 EIA≠EPA IDs & 2 cross-plant ORISPL collisions; strictly causal rolling windows (`1h/24h/72h/168h`) & pond-specific thermal-relaxation $\tau_k$ (`hybrid_tau`); median monthly fuel $r = 0.9946$ vs. EIA-923. |
| **USGS/NASA Landsat 8 & 9 Collection 2 L2** | Microsoft Planetary Computer STAC (`landsat-c2-l2`) | **2,603 accepted 64×64 UTM scenes** across 93 complexes (from 3,008 queries) | Single-scaled `ST_B10` (`rescale=False`, `DN*0.00341802 + 149.0 - 273.15`); QA Bits 0–5 excluded; water = QA Bit 7 OR `MNDWI > 0.05`; `clear_frac ≥ 0.70`, `water_frac ≥ 0.03`; adaptive `dx_m ∈ {30..180} m`. |
| **NASA/JPL ECOSTRESS Collection 2 L2T** | NASA LP DAAC CMR UMM + Earthdata Cloud COGs (`ECO_L2T_LSTE` v002, DOI `10.5067/ECOSTRESS/ECO_L2T_LSTE.002`) | **1,369 QA-verified diurnal 70 m UTM scenes** across 89 complexes (from 4,536 stratified candidates across all 4 local solar windows) | Float32 TES `LST - 273.15` reprojected onto exact per-complex Landsat `64×64` UTM grid; `cloud == 0`, mandatory `QC` bits `0–1 ≤ 1`, `LST_err ≤ 4.0 K`, consensus water coverage `≥ 0.70`, `T_med ≥ 0.5 °C`, cirrus guard `T_med ≥ T_eq_72h − 4.0 °C`. |
| **ECMWF ERA5 Hourly Meteorology** | Open-Meteo Historical Archive API | 94 sites, 6.6M station-hours (`temperature_2m`, `relative_humidity_2m`, `shortwave_radiation`, `wind_speed_10m`, `dew_point_2m`) | Computes Stull (2011) wet-bulb and Edinger/Brady (1968–69) `K_s` and `T_eq` over inst / 24h / 72h / 168h windows. |

To re-hydrate the full raw + curated archive locally without external API calls or NASA Earthdata credentials, unpack the self-contained FAIR data package ([`docs/DATA_PACKAGE.md`](DATA_PACKAGE.md)):

```bash
python -m thermal.data_package --unpack /path/to/conus_cooling_ponds_fair_archive_v1.2.0.tar.gz --target-dir .
```

Or re-download every source directly from upstream APIs (requires NASA Earthdata Login in `~/.netrc` for the `ecostress` stage):

```bash
python -m thermal.conus_fleet --stage all
python -m thermal.conus_fleet --stage ecostress
python -m thermal.conus_fleet --stage cems
python -m thermal.conus_fleet --stage manifest
python -m thermal.conus_study --stage ecostress
python -m thermal.conus_study --stage cems
```

### Known Limitations
- **Non-CEMS & Industrial CHP Edge Cases (Hourly Fossil Resolution Resolved in Exp H):** EPA CAMD hourly CEMS now resolves sub-monthly fossil outages (`283` scenes) and mixed pond+tower unit separation (`13` stations) across `90.7%` of fossil overpasses (Section 6.2.F). Only non-combustion facilities (`Solana` Solar CSP, 51 scenes) and industrial CHP process-steam hosts (where total CEMS boiler fuel includes non-electric process steam reconciled via EIA-923) fall back to monthly EIA-923 scaling.
- **70 m Nighttime Land Adjacency on Narrow Ponds:** While ECOSTRESS resolves the full 24-hour diurnal cycle and cuts non-10:30 AM error by 18–50%, ECOSTRESS's 70 m native IFOV and ~50–100 m ISS geolocation jitter can bleed cooler nighttime shoreline land into the outer water pixels of very small (`< 0.5 km²`) auxiliary holding ponds (evident in nighttime `p15` vs. interior-water diagnostics). Using interior water weighting or optical-thermal sharpening can tighten nighttime `p15` on narrow canals even further.
