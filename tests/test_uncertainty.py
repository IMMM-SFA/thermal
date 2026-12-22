from __future__ import annotations

import unittest

import numpy as np
import torch

from thermal.uncertainty import (
    HeteroscedasticThermalPond2D,
    MondrianConformalCalibrator,
    beta_nll_loss,
    compute_plant_rank_stability,
    compute_saltelli_sobol_indices,
    compute_uq_metrics,
    crps_gaussian,
)


class TestUncertaintyFramework(unittest.TestCase):
    def test_crps_gaussian_ordering_and_deterministic_limit(self) -> None:
        rng = np.random.default_rng(11)
        y = rng.normal(25.0, 2.0, size=500)
        mu = np.full_like(y, 25.0)
        # Properly calibrated sigma=2.0 must beat badly under-dispersed sigma=0.2 and over-dispersed sigma=8.0
        c_good = float(np.mean(crps_gaussian(y, mu, np.full_like(y, 2.0))))
        c_under = float(np.mean(crps_gaussian(y, mu, np.full_like(y, 0.2))))
        c_over = float(np.mean(crps_gaussian(y, mu, np.full_like(y, 8.0))))
        self.assertLess(c_good, c_under)
        self.assertLess(c_good, c_over)

        # Deterministic limit: sigma -> 0 approaches MAE
        c_det = float(np.mean(crps_gaussian(y, mu, np.full_like(y, 1e-6))))
        self.assertAlmostEqual(c_det, float(np.mean(np.abs(y - mu))), places=4)

    def test_mondrian_conformal_empirical_coverage_across_groups(self) -> None:
        """Mondrian conformal calibration must achieve nominal 90% coverage within each stratum."""
        rng = np.random.default_rng(42)
        n_cal, n_te = 1000, 2000
        g_cal = rng.choice(["Landsat_RC", "ECO_RC"], size=n_cal)
        g_te = rng.choice(["Landsat_RC", "ECO_RC"], size=n_te)

        # Deliberately misspecified heteroscedastic scales across the two groups
        true_sd_cal = np.where(g_cal == "Landsat_RC", 1.2, 3.5)
        true_sd_te = np.where(g_te == "Landsat_RC", 1.2, 3.5)
        y_cal = rng.normal(0.0, true_sd_cal)
        y_te = rng.normal(0.0, true_sd_te)

        # Uncalibrated raw sigma=1.0 severely undercovers ECO_RC before conformal calibration
        cal = MondrianConformalCalibrator(sigma_floor=0.2, min_group_size=30).fit(
            y_cal, np.zeros(n_cal), np.ones(n_cal), groups_cal=g_cal, levels=(0.50, 0.80, 0.90)
        )
        lo90, hi90 = cal.predict_intervals(np.zeros(n_te), np.ones(n_te), groups=g_te, level=0.90)
        cov_all = float(np.mean((y_te >= lo90) & (y_te <= hi90)))
        self.assertGreaterEqual(cov_all, 0.87)
        self.assertLessEqual(cov_all, 0.94)

        for grp in ("Landsat_RC", "ECO_RC"):
            m = g_te == grp
            cov_g = float(np.mean((y_te[m] >= lo90[m]) & (y_te[m] <= hi90[m])))
            self.assertGreaterEqual(cov_g, 0.86)
            self.assertLessEqual(cov_g, 0.94)
        # ECO_RC must get strictly wider calibrated intervals than Landsat_RC
        w_ls = float(np.mean(hi90[g_te == "Landsat_RC"] - lo90[g_te == "Landsat_RC"]))
        w_eco = float(np.mean(hi90[g_te == "ECO_RC"] - lo90[g_te == "ECO_RC"]))
        self.assertGreater(w_eco, 2.0 * w_ls)

    def test_heteroscedastic_2d_operator_multires_inference(self) -> None:
        torch.manual_seed(13)
        model = HeteroscedasticThermalPond2D(in_channels=7, forcing_dim=40, modes=8, width=16, n_layers=2)
        f = torch.randn(2, 40)
        for sz in (64, 32, 16, 8):
            s = torch.randn(2, 7, sz, sz)
            s[:, 0:1] = (s[:, 0:1] > 0.0).float()
            a = torch.full((2, 1, sz, sz), 28.0)
            mu, sd = model(s, f, anchor=a)
            self.assertEqual(tuple(mu.shape), (2, 1, sz, sz))
            self.assertEqual(tuple(sd.shape), (2, 1, sz, sz))
            self.assertTrue(bool(torch.isfinite(mu).all() and (sd > 0.0).all()))

        # Gradient flow check at 16x16
        s = torch.randn(2, 7, 16, 16)
        s[:, 0:1] = 1.0
        a = torch.full((2, 1, 16, 16), 28.0)
        y = torch.full((2, 1, 16, 16), 29.0)
        mu, sd = model(s, f, anchor=a)
        loss = beta_nll_loss(mu, sd, y, mask=s[:, 0:1])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_saltelli_sobol_recovers_exact_additive_variance_shares(self) -> None:
        """On Y = 3*Z1 + 1*Z2 + 0*Z3 (independent standard normals), exact S1 = ST = [0.9, 0.1, 0.0]."""
        from scipy.stats import norm

        def eval_fn(u_dict):
            z1 = norm.ppf(np.clip(u_dict["G1"][:, 0], 1e-5, 1.0 - 1e-5))
            z2 = norm.ppf(np.clip(u_dict["G2"][:, 0], 1e-5, 1.0 - 1e-5))
            return {"Y": 3.0 * z1 + 1.0 * z2}

        sb = compute_saltelli_sobol_indices(eval_fn, {"G1": 1, "G2": 1, "G3": 1}, n_base=2048, seed=99)
        self.assertAlmostEqual(sb["Y"]["G1"]["S1"], 0.90, delta=0.05)
        self.assertAlmostEqual(sb["Y"]["G1"]["ST"], 0.90, delta=0.05)
        self.assertAlmostEqual(sb["Y"]["G2"]["S1"], 0.10, delta=0.04)
        self.assertAlmostEqual(sb["Y"]["G2"]["ST"], 0.10, delta=0.04)
        self.assertLess(sb["Y"]["G3"]["ST"], 0.01)

    def test_plant_rank_stability_monotonic_with_noise(self) -> None:
        rng = np.random.default_rng(17)
        base = np.linspace(10.0, 200.0, 30)[None, :]
        low_noise = base + rng.normal(0.0, 2.0, size=(300, 30))
        high_noise = base + rng.normal(0.0, 80.0, size=(300, 30))
        r_lo = compute_plant_rank_stability(low_noise, seed=1)
        r_hi = compute_plant_rank_stability(high_noise, seed=1)
        self.assertGreater(r_lo["spearman_median"], 0.98)
        self.assertLess(r_hi["spearman_median"], 0.70)


if __name__ == "__main__":
    unittest.main()
