from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

# Physical constants
RHO_WATER_KG_M3: float = 998.0
CP_WATER_J_KG_K: float = 4184.0
STEFAN_BOLTZMANN_W_M2_K4: float = 5.670374419e-8
WATER_EMISSIVITY: float = 0.97
WATER_ALBEDO: float = 0.06
KPA_TO_INHG: float = 0.29529983
HPA_TO_MMHG: float = 0.75006168
BOWEN_MMHG_PER_C: float = 0.47

TensorOrFloat = Union[torch.Tensor, np.ndarray, float, int]


def _as_tensor(
    val: TensorOrFloat,
    ref: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if torch.is_tensor(val):
        if ref is not None:
            return val.to(dtype=ref.dtype, device=ref.device)
        return val.to(dtype=torch.float32) if not val.is_floating_point() else val
    dtype = ref.dtype if ref is not None else torch.float32
    device = ref.device if ref is not None else None
    return torch.as_tensor(val, dtype=dtype, device=device)


@dataclass
class SurfaceExchangeResult:
    wet_bulb_c: torch.Tensor
    dew_point_c: torch.Tensor
    exchange_coeff_w_m2_k: torch.Tensor
    equilibrium_temp_c: torch.Tensor


class EdingerSurfaceHeatExchange:
    """
    Differentiable surface heat exchange model for lakes, cooling ponds, and rivers
    following Edinger, Duttweiler & Geyer (1968) and Brady, Graves & Geyer (1969).

    Computes wet-bulb temperature (Stull 2011), dew point, surface heat exchange
    coefficient K_s [W/(m^2*K)], and equilibrium water temperature T_e [degC]
    from standard meteorological forcing (air temperature, relative humidity,
    10 m wind speed, and downwelling shortwave radiation).
    """

    @staticmethod
    def wet_bulb_stull_c(dry_bulb_c: TensorOrFloat, rh_pct: TensorOrFloat) -> torch.Tensor:
        """Stull (2011) wet-bulb temperature approximation in degC."""
        t = _as_tensor(dry_bulb_c)
        rh = torch.clamp(_as_tensor(rh_pct, ref=t), min=1.0, max=100.0)
        return (
            t * torch.atan(0.151977 * torch.sqrt(rh + 8.313659))
            + torch.atan(t + rh)
            - torch.atan(rh - 1.676331)
            + 0.00391838 * torch.pow(rh, 1.5) * torch.atan(0.023101 * rh)
            - 4.686035
        )

    @staticmethod
    def saturation_vapor_pressure_hpa(temp_c: TensorOrFloat) -> torch.Tensor:
        """Magnus-Tetens saturation vapor pressure over liquid water in hPa."""
        t = _as_tensor(temp_c)
        return 6.1094 * torch.exp((17.625 * t) / (t + 243.04))

    @staticmethod
    def saturation_vapor_pressure_slope_hpa_per_c(temp_c: TensorOrFloat) -> torch.Tensor:
        """Analytical derivative d(e_s)/dT in hPa/degC."""
        t = _as_tensor(temp_c)
        es = EdingerSurfaceHeatExchange.saturation_vapor_pressure_hpa(t)
        return es * (17.625 * 243.04) / torch.pow(t + 243.04, 2)

    @staticmethod
    def dew_point_c(air_temp_c: TensorOrFloat, rh_pct: TensorOrFloat) -> torch.Tensor:
        """Dew-point temperature in degC from air temperature and relative humidity (%)."""
        t = _as_tensor(air_temp_c)
        rh = torch.clamp(_as_tensor(rh_pct, ref=t), min=1.0, max=100.0)
        gamma = torch.log(rh / 100.0) + (17.625 * t) / (t + 243.04)
        return (243.04 * gamma) / (17.625 - gamma)

    @staticmethod
    def brady_wind_function_w_m2_mmhg(wind_speed_ms: TensorOrFloat) -> torch.Tensor:
        """Brady, Graves & Geyer (1969) empirical wind function f(w) in W/(m^2*mmHg)."""
        w = torch.clamp(_as_tensor(wind_speed_ms), min=0.0, max=35.0)
        return 9.2 + 0.46 * (w ** 2)

    @classmethod
    def compute(
        cls,
        air_temp_c: TensorOrFloat,
        rh_pct: TensorOrFloat,
        wind_speed_ms: TensorOrFloat,
        shortwave_wm2: TensorOrFloat,
        water_temp_ref_c: Optional[TensorOrFloat] = None,
    ) -> SurfaceExchangeResult:
        """
        Compute K_s [W/(m^2*K)] and T_e [degC] via linearized full surface heat balance:
          - Absorbed shortwave: (1 - albedo) * R_sw
          - Net longwave with Brunt atmospheric emissivity & linearized Stefan-Boltzmann slope
          - Evaporative cooling with Brady wind function
          - Sensible heat transfer via Bowen ratio (0.47 mmHg/degC)
        """
        t_a = _as_tensor(air_temp_c)
        rh = torch.clamp(_as_tensor(rh_pct, ref=t_a), min=1.0, max=100.0)
        w = torch.clamp(_as_tensor(wind_speed_ms, ref=t_a), min=0.0, max=35.0)
        r_sw = torch.clamp(_as_tensor(shortwave_wm2, ref=t_a), min=0.0)

        t_wb = cls.wet_bulb_stull_c(t_a, rh)
        t_d = cls.dew_point_c(t_a, rh)
        t_ref = _as_tensor(water_temp_ref_c, ref=t_a) if water_temp_ref_c is not None else t_a
        t_star = 0.5 * (t_d + t_ref)

        # Vapor pressure and slope in mmHg
        e_a_hpa = cls.saturation_vapor_pressure_hpa(t_a) * (rh / 100.0)
        beta_mmhg = cls.saturation_vapor_pressure_slope_hpa_per_c(t_star) * HPA_TO_MMHG
        f_w = cls.brady_wind_function_w_m2_mmhg(w)

        # Radiative terms
        t_star_k = t_star + 273.15
        t_a_k = t_a + 273.15
        t_d_k = t_d + 273.15
        k_lw = 4.0 * WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * torch.pow(t_star_k, 3)

        eps_air = torch.clamp(0.605 + 0.048 * torch.sqrt(torch.clamp(e_a_hpa, min=0.1)), min=0.55, max=0.98)
        net_lw_at_td = WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * (
            eps_air * torch.pow(t_a_k, 4) - torch.pow(t_d_k, 4)
        )
        net_sw = (1.0 - WATER_ALBEDO) * r_sw
        sensible_at_td = BOWEN_MMHG_PER_C * f_w * (t_a - t_d)

        k_s = torch.clamp(k_lw + (beta_mmhg + BOWEN_MMHG_PER_C) * f_w, min=5.0)
        t_eq = t_d + (net_sw + net_lw_at_td + sensible_at_td) / k_s

        return SurfaceExchangeResult(
            wet_bulb_c=t_wb,
            dew_point_c=t_d,
            exchange_coeff_w_m2_k=k_s,
            equilibrium_temp_c=t_eq,
        )


class RankineCondenserModel:
    """
    Physically grounded Rankine-cycle steam condenser and cooling-pond feedback model.

    Maps intake cooling-water temperature -> condenser saturation temperature ->
    condenser backpressure (kPa / inHg) -> turbine output & efficiency penalty ->
    actual delivered electrical power and waste-heat rejection (with clean trip logic).
    """

    def __init__(
        self,
        design_temp: float = 20.0,
        base_efficiency: float = 0.40,
        condenser_temp_rise_c: float = 10.0,
        terminal_temp_diff_c: float = 3.0,
        backpressure_linear_coeff: float = 0.014,
        backpressure_quad_coeff: float = 0.004,
        trip_temp: float = 40.0,
        pond_area_m2: float = 5.0e6,
        pond_depth_m: float = 3.5,
        # Legacy keyword compatibility (ignored when physically superseded, stored for inspection)
        quadratic_coeff: Optional[float] = None,
        pressure_ref_inhg: Optional[float] = None,
        pressure_slope_inhg_per_c: Optional[float] = None,
    ):
        self.T_design = float(design_temp)
        self.eta_base = float(base_efficiency)
        self.condenser_temp_rise_c = float(condenser_temp_rise_c)
        self.terminal_temp_diff_c = float(terminal_temp_diff_c)
        self.c1 = float(backpressure_linear_coeff)
        self.c2 = float(backpressure_quad_coeff)
        self.trip_temp = float(trip_temp)
        self.pond_area_m2 = float(pond_area_m2)
        self.pond_depth_m = float(pond_depth_m)

        # Compute exact thermodynamic design condenser pressure at T_design
        p_design_val = float(self.condenser_pressure_inhg(torch.tensor(self.T_design)).item())
        self.pressure_design_inhg = p_design_val

        # Store legacy attributes for compatibility
        self.alpha = float(quadratic_coeff) if quadratic_coeff is not None else 0.0005
        self.pressure_ref_inhg = float(pressure_ref_inhg) if pressure_ref_inhg is not None else p_design_val
        self.pressure_slope_inhg_per_c = (
            float(pressure_slope_inhg_per_c) if pressure_slope_inhg_per_c is not None else 0.075
        )

    @staticmethod
    def estimate_wet_bulb_c(dry_bulb_c: TensorOrFloat, rh_pct: TensorOrFloat) -> torch.Tensor:
        return EdingerSurfaceHeatExchange.wet_bulb_stull_c(dry_bulb_c, rh_pct)

    def condenser_saturation_temp_c(self, intake_temp_c: TensorOrFloat) -> torch.Tensor:
        t_in = _as_tensor(intake_temp_c)
        return t_in + self.condenser_temp_rise_c + self.terminal_temp_diff_c

    def condenser_pressure_kpa(self, water_temp: TensorOrFloat) -> torch.Tensor:
        """Condenser steam saturation pressure in kPa via Magnus-Tetens equation."""
        t_cond = self.condenser_saturation_temp_c(water_temp)
        return 0.1 * EdingerSurfaceHeatExchange.saturation_vapor_pressure_hpa(t_cond)

    def condenser_pressure_inhg(self, water_temp: TensorOrFloat) -> torch.Tensor:
        """Condenser absolute backpressure in inHgA."""
        return self.condenser_pressure_kpa(water_temp) * KPA_TO_INHG

    def pressure_penalty_fraction(self, pressure_inhg: TensorOrFloat) -> torch.Tensor:
        """
        Fractional turbine output / efficiency loss caused by backpressure exceeding
        design condenser pressure. Strictly 0.0 at/below design pressure.
        """
        p = _as_tensor(pressure_inhg)
        delta_p = torch.clamp(p - self.pressure_design_inhg, min=0.0)
        frac = self.c1 * delta_p + self.c2 * (delta_p ** 2)
        return torch.clamp(frac, min=0.0, max=0.50)

    def pressure_penalty_percent(self, pressure_inhg: TensorOrFloat) -> torch.Tensor:
        """Output penalty in percentage points (0% at/below design pressure)."""
        return 100.0 * self.pressure_penalty_fraction(pressure_inhg)

    def get_efficiency(
        self,
        water_temp: TensorOrFloat,
        wet_bulb_temp: Optional[TensorOrFloat] = None,
    ) -> torch.Tensor:
        """
        Calculates net plant thermal efficiency from cooling-water intake temperature.

        Note: Wet-bulb temperature constrains evaporative cooling towers/ponds through
        surface heat exchange (affecting water_temp dynamically), rather than directly
        overriding cooler intake water inside the condenser shell. The `wet_bulb_temp`
        parameter is accepted for API compatibility; if `water_temp` is None, it can
        serve as an approach-adjusted proxy.
        """
        t_in = _as_tensor(water_temp)
        pressure = self.condenser_pressure_inhg(t_in)
        penalty_frac = self.pressure_penalty_fraction(pressure)
        eta = self.eta_base * (1.0 - penalty_frac)
        eta = torch.clamp(eta, min=0.0)

        trip_mask = t_in >= self.trip_temp
        return torch.where(trip_mask, torch.zeros_like(eta), eta)

    def dispatch_and_heat_rejection(
        self,
        intake_temp_c: TensorOrFloat,
        target_mw: float,
        fixed_thermal_input: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes actual delivered electrical output (MWe), thermal duty (MWth),
        and waste heat rejected to the cooling pond/river (MWth).

        - If `fixed_thermal_input=True` (typical nuclear reactor at 100% rated thermal power):
          thermal duty is fixed at `target_mw / eta_base` (unless tripped), so elevated
          backpressure derates electrical output `P_elec = Q_th * eta` and increases
          waste heat `Q_reject = Q_th - P_elec`.
        - If `fixed_thermal_input=False` (load-following thermal unit):
          unit increases thermal duty `Q_th = target_mw / eta` up to max rated duty
          (1.10x design) to hold `target_mw`, amplifying waste-heat feedback.
        - When `intake_temp_c >= trip_temp`, the unit trips cleanly:
          `eta = 0`, `delivered_mw = 0`, `thermal_input_mwth = 0`, `rejected_heat_mwth = 0`.
        """
        t_in = _as_tensor(intake_temp_c)
        pressure = self.condenser_pressure_inhg(t_in)
        penalty_pct = self.pressure_penalty_percent(pressure)
        eta = self.get_efficiency(t_in)
        tripped = t_in >= self.trip_temp

        target = torch.full_like(t_in, float(target_mw))
        design_q_th = target / self.eta_base

        if fixed_thermal_input:
            q_th = torch.where(tripped, torch.zeros_like(t_in), design_q_th)
            delivered_mw = q_th * eta
        else:
            max_q_th = 1.10 * design_q_th
            eta_safe = torch.clamp(eta, min=1e-4)
            req_q_th = torch.minimum(target / eta_safe, max_q_th)
            q_th = torch.where(tripped, torch.zeros_like(t_in), req_q_th)
            delivered_mw = q_th * eta

        rejected_heat = torch.clamp(q_th - delivered_mw, min=0.0)
        derate_mw = torch.clamp(target - delivered_mw, min=0.0)

        return {
            "intake_temp_c": t_in,
            "condenser_pressure_inhg": pressure,
            "efficiency": eta,
            "output_penalty_pct": penalty_pct,
            "delivered_mw": delivered_mw,
            "derate_mw": derate_mw,
            "thermal_input_mwth": q_th,
            "rejected_heat_mwth": rejected_heat,
            "tripped": tripped,
        }

    def coupled_pond_step(
        self,
        pond_temp_t: TensorOrFloat,
        target_mw: float,
        ambient_air_temp_t: TensorOrFloat,
        wet_bulb_temp_t: Optional[TensorOrFloat] = None,
        rh_pct_t: Optional[TensorOrFloat] = None,
        wind_speed_ms_t: Optional[TensorOrFloat] = None,
        shortwave_wm2_t: Optional[TensorOrFloat] = None,
        dt_hours: float = 1.0,
        recirculation_factor: float = 0.15,
        fixed_thermal_input: bool = True,
        # Legacy optional kwargs (kept for backward compatibility)
        thermal_inertia: Optional[float] = None,
        reject_heat_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Unit-consistent, unconditionally stable exponential-Euler feedback step for:
            pond_temp -> intake_temp (with recirculation) -> condenser pressure ->
            efficiency -> waste heat rejection -> Edinger surface cooling -> pond_temp_next.

        Returns
        -------
        (pond_temp_next_c, efficiency, rejected_heat_mwth)
        """
        t_pond = _as_tensor(pond_temp_t)
        t_air = _as_tensor(ambient_air_temp_t, ref=t_pond)

        # Estimate effective intake temperature accounting for geometric recirculation
        # of warm outfall plume back into the intake structure.
        r = float(np.clip(recirculation_factor, 0.0, 0.8))
        t_intake = t_pond + r * self.condenser_temp_rise_c

        dispatch = self.dispatch_and_heat_rejection(
            intake_temp_c=t_intake,
            target_mw=target_mw,
            fixed_thermal_input=fixed_thermal_input,
        )
        eta_t = dispatch["efficiency"]
        q_reject_mw = dispatch["rejected_heat_mwth"]

        # Surface heat exchange forcing (full Edinger if weather provided; else sensible proxy)
        if rh_pct_t is not None or wind_speed_ms_t is not None or shortwave_wm2_t is not None:
            rh = rh_pct_t if rh_pct_t is not None else 65.0
            wind = wind_speed_ms_t if wind_speed_ms_t is not None else 3.0
            sw = shortwave_wm2_t if shortwave_wm2_t is not None else 180.0
            surf = EdingerSurfaceHeatExchange.compute(
                air_temp_c=t_air,
                rh_pct=rh,
                wind_speed_ms=wind,
                shortwave_wm2=sw,
                water_temp_ref_c=t_pond,
            )
            k_s = surf.exchange_coeff_w_m2_k
            t_eq = surf.equilibrium_temp_c
        elif wet_bulb_temp_t is not None:
            t_wb = _as_tensor(wet_bulb_temp_t, ref=t_pond)
            k_s = torch.full_like(t_pond, 30.0)
            t_eq = 0.5 * (t_air + t_wb)
        else:
            k_s = torch.full_like(t_pond, 30.0)
            t_eq = t_air

        # Exact analytical integration of:
        #   rho * cp * h * dT/dt = -K_s * (T - T_eq) + Q_reject_W / A_pond
        q_flux_w_m2 = (q_reject_mw * 1.0e6) / self.pond_area_m2
        t_steady = t_eq + q_flux_w_m2 / k_s

        heat_cap_j_m2_k = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * self.pond_depth_m
        tau_sec = heat_cap_j_m2_k / k_s
        dt_sec = float(dt_hours) * 3600.0
        decay = torch.exp(-dt_sec / tau_sec)
        pond_temp_next = t_steady + (t_pond - t_steady) * decay

        return pond_temp_next, eta_t, q_reject_mw


# Backward-compatible class name used throughout thermal and notebooks
PowerPlantThermodynamics = RankineCondenserModel
