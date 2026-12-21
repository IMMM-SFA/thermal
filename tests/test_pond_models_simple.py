from __future__ import annotations

import unittest

import numpy as np
import torch

from thermal.pond_models_simple import (
    OneDAnalyticalPlugFlowModel,
    OneDTransientADEModel,
    ThermalPond1DOperator,
    ZeroDScalarHeteroscedasticMLP,
    ZeroDSteadyEnergyBalance,
    ZeroDTransientEnergyBalance,
    compute_streamline_coordinate_2d,
    extract_1d_profile_from_2d,
    project_1d_profile_to_2d,
)
from thermal.uncertainty import beta_nll_loss


class TestPondModelsSimple(unittest.TestCase):
    def test_1d_ade_exact_first_law_conservation_across_peclet(self) -> None:
        """At constant K_s and f_flush=0, 1D-ADE area-mean must equal exact 0D First-Law for any Pe."""
        t_eq = 22.0
        k_s = 35.0
        q_mwth = 1500.0
        area = 10.0e6
        t_exact_0d = t_eq + (q_mwth * 1.0e6) / (k_s * area)

        spreads = []
        for pe in (0.1, 2.0, 10.0, 50.0):
            ade = OneDTransientADEModel(n_cells=24, peclet_rc=pe, effective_area_frac=1.0)
            res = ade.solve_steady(
                np.array([25.0]), np.array([t_eq]), np.array([k_s]), np.array([3.0]),
                np.array([q_mwth]), np.array([area]), np.array([False]),
                np.array([500000.0]), np.array([500000.0]), np.array([0.0]),
                np.array([0.0]), np.array([False]),
                constant_ks_override=np.array([k_s]),
            )
            self.assertAlmostEqual(float(res["t_bulk_c"][0]), t_exact_0d, places=4)
            prof = res["profile_1d"][0]
            # Monotonic cooling from outfall (cell 0) to intake (cell -1)
            self.assertTrue(np.all(np.diff(prof) <= 1e-4))
            spreads.append(float(prof[0] - prof[-1]))

        # Higher Peclet (less dispersion -> closer to plug flow) must increase outfall-to-intake spread
        self.assertTrue(all(spreads[i] < spreads[i + 1] for i in range(len(spreads) - 1)))

    def test_1d_analytical_plugflow_well_mixed_limit_and_monotonicity(self) -> None:
        """Setting r_mix=1 collapses 1A to a uniform 0D profile while preserving bulk temperature."""
        args = (
            np.array([28.0]), np.array([24.0]), np.array([32.0]), np.array([3.0]),
            np.array([1800.0]), np.array([10.0e6]), np.array([False]),
            np.array([600000.0]), np.array([600000.0]), np.array([0.0]),
            np.array([0.0]), np.array([False]),
        )
        m_plug = OneDAnalyticalPlugFlowModel(n_cells=24, r_mix_rc=0.0, effective_area_frac=1.0).predict_batch(*args)
        m_mix = OneDAnalyticalPlugFlowModel(n_cells=24, r_mix_rc=1.0, effective_area_frac=1.0).predict_batch(*args)
        # Bulk temperature conserved between pure plug-flow and completely mixed
        self.assertAlmostEqual(float(m_plug["t_bulk_c"][0]), float(m_mix["t_bulk_c"][0]), places=2)
        # Pure plug flow has strictly hotter outfall than intake; well-mixed has zero spread
        self.assertGreater(float(m_plug["t_hotspot_c"][0] - m_plug["t_intake_c"][0]), 3.0)
        self.assertAlmostEqual(float(m_mix["t_hotspot_c"][0] - m_mix["t_intake_c"][0]), 0.0, places=5)

    def test_0b_transient_converges_to_0a_steady_under_constant_forcing(self) -> None:
        """Under constant forcing over 336 hours, 0B transient ODE converges closely to 0A steady."""
        L = 336
        ta = np.full((2, L), 26.0, dtype=np.float32)
        te = np.full((2, L), 23.0, dtype=np.float32)
        ks = np.full((2, L), 30.0, dtype=np.float32)
        wd = np.full((2, L), 3.0, dtype=np.float32)
        q = np.array([[1200.0] * L, [800.0] * L], dtype=np.float32)
        area = np.array([8.0e6, 12.0e6])
        depth = np.array([3.0, 4.0])
        is_oc = np.array([False, True])
        w_gpm = np.array([300000.0, 400000.0])
        d_gpm = np.array([5000.0, 350000.0])
        flush = np.array([0.02, 0.85])
        ht = np.array([False, False])

        r0a = ZeroDSteadyEnergyBalance().predict_batch(
            ta[:, -1], te[:, -1], ks[:, -1], wd[:, -1], q[:, -1], area, is_oc, w_gpm, d_gpm, flush, ht
        )
        r0b = ZeroDTransientEnergyBalance().integrate_histories(
            ta, te, ks, wd, q, area, depth, is_oc, w_gpm, d_gpm, flush, ht
        )
        np.testing.assert_allclose(r0b["t_bulk_c"], r0a["t_bulk_c"], atol=0.15)

    def test_streamline_coordinate_and_1d_2d_roundtrip(self) -> None:
        """Linear temperature field along potential phi must survive 2D -> 1D -> 2D roundtrip accurately."""
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 4:28] = True
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 32), np.linspace(-1.0, 1.0, 32), indexing="ij")
        phi = np.where(mask, -xx, 0.0).astype(np.float32)  # outfall on left (phi=+1), intake on right (phi=-1)

        s_coord = compute_streamline_coordinate_2d(mask, flow_potential_phi=phi)
        field_true = np.where(mask, 35.0 - 8.0 * s_coord, 20.0).astype(np.float32)

        prof, frac = extract_1d_profile_from_2d(field_true, s_coord, mask, n_cells=24)
        self.assertAlmostEqual(float(frac.sum()), 1.0, places=5)
        recon = project_1d_profile_to_2d(prof, s_coord, mask)
        mae = float(np.mean(np.abs(recon[mask] - field_true[mask])))
        self.assertLess(mae, 0.25)

    def test_0c_mlp_and_1c_operator_forward_and_gradients(self) -> None:
        torch.manual_seed(7)
        mlp = ZeroDScalarHeteroscedasticMLP(forcing_dim=40, hidden_dim=32, n_targets=3)
        f = torch.randn(8, 40)
        a = torch.full((8, 1), 25.0)
        y = torch.full((8, 3), 26.0)
        mu, sd = mlp(f, a)
        self.assertEqual(tuple(mu.shape), (8, 3))
        self.assertTrue(bool((sd > 0.0).all()))
        loss = beta_nll_loss(mu, sd, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        op1d = ThermalPond1DOperator(in_channels=5, forcing_dim=40, modes=8, width=16, n_layers=2)
        s1 = torch.randn(8, 5, 24)
        a1 = torch.full((8, 1, 24), 25.0)
        y1 = torch.full((8, 1, 24), 26.5)
        mu1, sd1 = op1d(s1, f, a1)
        self.assertEqual(tuple(mu1.shape), (8, 1, 24))
        self.assertTrue(bool((sd1 > 0.0).all()))
        loss1 = beta_nll_loss(mu1, sd1, y1)
        loss1.backward()
        self.assertTrue(torch.isfinite(loss1))


if __name__ == "__main__":
    unittest.main()
