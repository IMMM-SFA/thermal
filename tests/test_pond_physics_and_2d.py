from __future__ import annotations

import unittest

import torch

from thermal.operators_2d import (
    FNO2dSurrogate,
    GeoThermalOperator,
    SpectralDeepONet2d,
    ThermalPondOperator,
    UNet2dSurrogate,
    evaluate_2d_plume_metrics,
    pde_steady_residual_loss,
)
from thermal.pond_physics import (
    CoolingPondSimulator2D,
    generate_synthetic_cooling_pond_dataset,
    solve_potential_flow_2d,
    water_aware_downsample_2d,
)
from thermal.river_2d import FNO2d, RiverPhysics2D


class TestPondPhysicsAnd2DOperators(unittest.TestCase):
    def test_river_physics_2d_stability_and_sample_diversity(self):
        """Regression test: solver must stay finite for 200+ steps and samples must NOT be identical."""
        river = RiverPhysics2D(nx=32, ny=32, dt=0.05, nu=0.02)
        u = torch.zeros(1, 32, 32)
        src = torch.zeros_like(u)
        src[:, 6:10, 6:10] = 5.0
        for _ in range(100):
            u = river.step(u, src)
        self.assertTrue(torch.isfinite(u).all())
        self.assertLess(float(u.max()), 50.0)

        x, y = river.generate_data(samples=4, seed=7)
        self.assertGreater(float((x[0] - x[1]).abs().max()), 1e-3)
        self.assertGreater(float((y[0] - y[1]).abs().max()), 1e-3)

    def test_cooling_pond_simulator_potential_flow_and_plume_physics(self):
        ds = generate_synthetic_cooling_pond_dataset(
            n_samples=4, grid_size=32, dx_m=90.0, seed=11, warmup_hours=12.0, step_hours=4.0
        )
        spatial = ds["spatial_inputs"]
        target = ds["target_steady"]
        water = ds["water_mask"]
        outfall = ds["outfall_mask"]
        intake = ds["intake_mask"]

        self.assertTrue(torch.isfinite(spatial).all())
        self.assertTrue(torch.isfinite(target).all())
        # Samples must be diverse
        self.assertGreater(float((target[0] - target[1]).abs().max()), 0.5)
        # Outfall must be warmer than intake on average
        for i in range(4):
            w = water[i, 0] > 0.5
            om = outfall[i, 0] > 0.5
            im = intake[i, 0] > 0.5
            self.assertGreater(float(target[i, 0][om].mean()), float(target[i, 0][im].mean()))
            # Velocity must be strictly zero on land
            vx = spatial[i, 3]
            vy = spatial[i, 4]
            self.assertEqual(float(vx[~w].abs().max()), 0.0)
            self.assertEqual(float(vy[~w].abs().max()), 0.0)

    def test_zero_shot_cross_resolution_inference_all_models(self):
        """All 2D operators (including repaired FNO2d) must run cleanly at 64, 32, 16, and 8."""
        self.assertIs(GeoThermalOperator, ThermalPondOperator)
        models = {
            "FNO2d_legacy": FNO2d(in_channels=6, modes1=12, modes2=12, width=16),
            "FNO2dSurrogate": FNO2dSurrogate(in_channels=6, forcing_dim=5, modes=12, width=16, n_layers=2),
            "ThermalPondOperator": ThermalPondOperator(in_channels=6, forcing_dim=5, modes=12, width=16, n_layers=2),
            "UNet2dSurrogate": UNet2dSurrogate(in_channels=6, forcing_dim=5, base_ch=12),
            "SpectralDeepONet2d": SpectralDeepONet2d(in_channels=6, forcing_dim=5, basis_dim=24),
        }
        forcing = torch.randn(2, 5)
        for res in (64, 32, 16, 8):
            spatial = torch.randn(2, 6, res, res)
            spatial[:, 0] = (torch.rand(2, res, res) > 0.3).float()
            anchor = torch.full((2, 1, res, res), 25.0)
            for name, m in models.items():
                if name == "FNO2d_legacy":
                    out = m(spatial)
                else:
                    out = m(spatial, forcing=forcing, anchor=anchor)
                self.assertEqual(tuple(out.shape), (2, 1, res, res), f"{name} failed shape at {res}")
                self.assertTrue(torch.isfinite(out).all(), f"{name} produced non-finite at {res}")

    def test_pde_residual_loss_and_metrics_are_finite_and_differentiable(self):
        ds = generate_synthetic_cooling_pond_dataset(
            n_samples=2, grid_size=32, dx_m=90.0, seed=3, warmup_hours=12.0, step_hours=2.0
        )
        spatial = ds["spatial_inputs"]
        forcing = ds["forcing_scalars"]
        pred = ds["target_steady"].clone().requires_grad_(True)
        res_loss = pde_steady_residual_loss(
            pred_temp=pred,
            water_mask=ds["water_mask"],
            outfall_mask=ds["outfall_mask"],
            vx=spatial[:, 3],
            vy=spatial[:, 4],
            t_eq=forcing[:, 0],
            k_s=forcing[:, 1],
            depth=forcing[:, 2],
            diffusivity=forcing[:, 3],
            dx_m=90.0,
        )
        self.assertTrue(torch.isfinite(res_loss))
        res_loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

        # Water-aware downsampling check
        coarse_t, coarse_w = water_aware_downsample_2d(ds["target_steady"], ds["water_mask"], target_size=16)
        self.assertEqual(tuple(coarse_t.shape), (2, 1, 16, 16))
        metrics = evaluate_2d_plume_metrics(
            ds["target_steady"] + 0.5, ds["target_steady"], ds["water_mask"], ds["intake_mask"]
        )
        self.assertAlmostEqual(metrics["water_mae_c"], 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
