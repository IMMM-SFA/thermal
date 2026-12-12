from __future__ import annotations

import unittest

import torch

from thermal.thermodynamics import (
    EdingerSurfaceHeatExchange,
    PowerPlantThermodynamics,
    RankineCondenserModel,
)


class TestEdingerAndRankineThermodynamics(unittest.TestCase):
    def test_stull_wet_bulb_bounds(self):
        t_air = torch.tensor([10.0, 25.0, 35.0])
        rh_low = torch.tensor([30.0, 30.0, 30.0])
        rh_high = torch.tensor([95.0, 95.0, 95.0])

        wb_low = EdingerSurfaceHeatExchange.wet_bulb_stull_c(t_air, rh_low)
        wb_high = EdingerSurfaceHeatExchange.wet_bulb_stull_c(t_air, rh_high)

        # Wet-bulb must never exceed dry-bulb and increases with humidity
        self.assertTrue(torch.all(wb_low < t_air))
        self.assertTrue(torch.all(wb_high <= t_air + 0.2))
        self.assertTrue(torch.all(wb_high > wb_low))

    def test_edinger_surface_exchange_physical_range(self):
        surf = EdingerSurfaceHeatExchange.compute(
            air_temp_c=25.0,
            rh_pct=65.0,
            wind_speed_ms=3.0,
            shortwave_wm2=240.0,
            water_temp_ref_c=25.0,
        )
        # Summer cooling pond K_s is typically 20-50 W/(m^2*K), T_e near 23-29 C
        self.assertGreater(float(surf.exchange_coeff_w_m2_k), 20.0)
        self.assertLess(float(surf.exchange_coeff_w_m2_k), 50.0)
        self.assertGreater(float(surf.equilibrium_temp_c), 22.0)
        self.assertLess(float(surf.equilibrium_temp_c), 30.0)

    def test_condenser_pressure_and_penalty_monotonicity(self):
        model = RankineCondenserModel(design_temp=20.0, base_efficiency=0.35)
        temps = torch.tensor([5.0, 15.0, 20.0, 28.0, 35.0, 39.0])
        pressures = model.condenser_pressure_inhg(temps)
        penalties = model.pressure_penalty_percent(pressures)
        effs = model.get_efficiency(temps)

        # Pressure increases strictly with intake temperature
        self.assertTrue(torch.all(pressures[1:] > pressures[:-1]))
        # At or below design temp (20 C), penalty must be strictly 0%
        self.assertAlmostEqual(float(penalties[0]), 0.0, places=5)
        self.assertAlmostEqual(float(penalties[2]), 0.0, places=5)
        # Around 28-30 C (P ~ 2.3-2.6 inHg), output loss should be ~1-3%
        self.assertGreater(float(penalties[3]), 1.0)
        self.assertLess(float(penalties[3]), 3.0)
        # Efficiency decreases monotonically above design temp
        self.assertTrue(torch.all(effs[3:] < effs[2]))

    def test_safety_trip_rejects_zero_heat(self):
        """Regression test for the 10-terawatt bug when eta==0 at trip_temp."""
        model = PowerPlantThermodynamics(design_temp=20.0, base_efficiency=0.35, trip_temp=40.0)
        for fixed_th in (True, False):
            out = model.dispatch_and_heat_rejection(
                intake_temp_c=torch.tensor([25.0, 40.0, 45.0]),
                target_mw=1000.0,
                fixed_thermal_input=fixed_th,
            )
            self.assertGreater(float(out["rejected_heat_mwth"][0]), 1500.0)
            self.assertEqual(float(out["efficiency"][1]), 0.0)
            self.assertEqual(float(out["delivered_mw"][1]), 0.0)
            self.assertEqual(float(out["rejected_heat_mwth"][1]), 0.0)
            self.assertEqual(float(out["rejected_heat_mwth"][2]), 0.0)

    def test_coupled_pond_step_converges_and_is_resolution_invariant(self):
        """Exact exponential step should give consistent results for 24x1h vs 1x24h."""
        model = RankineCondenserModel(
            design_temp=20.0,
            base_efficiency=0.35,
            pond_area_m2=6.0e6,
            pond_depth_m=3.5,
        )
        t_1h = torch.tensor(24.0)
        for _ in range(24):
            t_1h, _, _ = model.coupled_pond_step(
                pond_temp_t=t_1h,
                target_mw=1000.0,
                ambient_air_temp_t=28.0,
                rh_pct_t=60.0,
                wind_speed_ms_t=3.0,
                shortwave_wm2_t=250.0,
                dt_hours=1.0,
            )

        t_24h, _, _ = model.coupled_pond_step(
            pond_temp_t=torch.tensor(24.0),
            target_mw=1000.0,
            ambient_air_temp_t=28.0,
            rh_pct_t=60.0,
            wind_speed_ms_t=3.0,
            shortwave_wm2_t=250.0,
            dt_hours=24.0,
        )
        self.assertAlmostEqual(float(t_1h), float(t_24h), delta=0.15)
        self.assertTrue(torch.isfinite(t_1h) and torch.isfinite(t_24h))

    def test_differentiability(self):
        model = RankineCondenserModel()
        t_in = torch.tensor(30.0, requires_grad=True)
        eta = model.get_efficiency(t_in)
        eta.backward()
        self.assertIsNotNone(t_in.grad)
        self.assertLess(float(t_in.grad), 0.0)


if __name__ == "__main__":
    unittest.main()
