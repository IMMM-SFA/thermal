from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from thermal.pino import deterministic_time_block_split, prepare_usgs_sequence_tensors
from thermal.river_graph import RiverThermalGNO, run_heatwave_cascade_scenarios
from thermal.river_models import (
    AnalyticalRiverPhysics,
    CausalFNO1d,
    CausalGRURiverNet,
    DifferentiableRiverODE,
)


class TestRiverModelsAndGNO(unittest.TestCase):
    def test_causal_models_have_zero_future_leakage(self):
        """Perturbing inputs at t > t0 must produce EXACTLY zero change at t <= t0."""
        T = 48
        t_mix = torch.linspace(15.0, 25.0, T)
        q = torch.full((T,), 250.0)
        t_eq = torch.linspace(16.0, 28.0, T)
        k_s = torch.full((T,), 30.0)
        sw = torch.full((T,), 200.0)
        wind = torch.full((T,), 3.0)
        doy_s = torch.zeros(T)
        doy_c = torch.ones(T)

        t_mix_pert = t_mix.clone()
        t_mix_pert[25:] += 15.0  # huge perturbation after index 24

        with torch.no_grad():
            # 1. AnalyticalRiverPhysics
            phys = AnalyticalRiverPhysics()
            y_base = phys(t_mix, q, t_eq, k_s, dt_hours=1.0)
            y_pert = phys(t_mix_pert, q, t_eq, k_s, dt_hours=1.0)
            self.assertEqual(float((y_base[:25] - y_pert[:25]).abs().max()), 0.0)
            self.assertGreater(float((y_base[25:] - y_pert[25:]).abs().max()), 1.0)

            # 2. DifferentiableRiverODE
            ode = DifferentiableRiverODE()
            o_base = ode(t_mix, q, t_eq, k_s, sw, wind, doy_s, doy_c, dt_hours=1.0)
            o_pert = ode(t_mix_pert, q, t_eq, k_s, sw, wind, doy_s, doy_c, dt_hours=1.0)
            self.assertEqual(float((o_base[:25] - o_pert[:25]).abs().max()), 0.0)

            # 3. CausalGRURiverNet
            gru = CausalGRURiverNet(in_channels=4, hidden_dim=16, num_layers=1)
            x = torch.randn(1, T, 4)
            x_p = x.clone()
            x_p[:, 25:, :] += 10.0
            g_base = gru(x)
            g_pert = gru(x_p)
            self.assertEqual(float((g_base[:, :25] - g_pert[:, :25]).abs().max()), 0.0)

    def test_differentiable_river_ode_continuous_time_resolution_invariance(self):
        """Evaluating the exact same continuous ODE at dt=1h vs dt=6h vs dt=24h must agree closely."""
        ode = DifferentiableRiverODE()
        ode.eval()
        # Constant forcing for 48 hours -> exact analytical trajectory at any dt
        T_h = 48
        t_mix = torch.full((T_h,), 22.0)
        q = torch.full((T_h,), 250.0)
        t_eq = torch.full((T_h,), 28.0)
        k_s = torch.full((T_h,), 32.0)
        sw = torch.full((T_h,), 220.0)
        wind = torch.full((T_h,), 3.0)
        ds = torch.zeros(T_h)
        dc = torch.ones(T_h)
        t0 = torch.tensor([20.0])

        with torch.no_grad():
            y_1h = ode(t_mix, q, t_eq, k_s, sw, wind, ds, dc, dt_hours=1.0, t_init=t0)
            y_6h = ode(
                t_mix[::6], q[::6], t_eq[::6], k_s[::6], sw[::6], wind[::6], ds[::6], dc[::6],
                dt_hours=6.0, t_init=t0,
            )
            y_24h = ode(
                t_mix[::24], q[::24], t_eq[::24], k_s[::24], sw[::24], wind[::24], ds[::24], dc[::24],
                dt_hours=24.0, t_init=t0,
            )

        self.assertAlmostEqual(float(y_1h[-1]), float(y_6h[-1]), delta=0.05)
        self.assertAlmostEqual(float(y_1h[-1]), float(y_24h[-1]), delta=0.05)

    def test_causal_fno1d_runs_across_window_lengths(self):
        model = CausalFNO1d(in_channels=6, modes=12, width=16, n_layers=2)
        for L in (48, 24, 12, 8):
            x = torch.randn(4, 6, L)
            anc = torch.full((4,), 20.0)
            out = model(x, anchor_last=anc)
            self.assertEqual(tuple(out.shape), (4,))
            self.assertTrue(torch.isfinite(out).all())

    def test_prepare_usgs_sequences_has_no_overlap_and_gap_split(self):
        idx = pd.date_range("2023-01-01", periods=200, freq="1h")
        df = pd.DataFrame(
            {"Temp_C": np.arange(200, dtype=np.float32), "Discharge_cfs": np.full(200, 100.0, dtype=np.float32)},
            index=idx,
        )
        x, y, stats = prepare_usgs_sequence_tensors(df, window=24, horizon=6, train_end_row=140)
        # First sample target must strictly follow the last input timestep (index 24 > 23)
        self.assertEqual(tuple(x.shape[1:]), (2, 24))
        self.assertEqual(tuple(y.shape[1:]), (1, 6))
        # Denormalize x[0, 0, -1] (step 23) vs y[0, 0, 0] (step 24)
        last_in = float(x[0, 0, -1] * stats.std[0] + stats.mean[0])
        first_tgt = float(y[0, 0, 0] * stats.std[0] + stats.mean[0])
        self.assertAlmostEqual(last_in, 23.0, delta=1e-3)
        self.assertAlmostEqual(first_tgt, 24.0, delta=1e-3)

        x_tr, y_tr, x_val, y_val = deterministic_time_block_split(x, y, train_frac=0.7)
        # Gap of window=24 guarantees val first input > train last input
        tr_last_t = float(x_tr[-1, 0, -1] * stats.std[0] + stats.mean[0])
        val_first_t = float(x_val[0, 0, 0] * stats.std[0] + stats.mean[0])
        self.assertGreater(val_first_t, tr_last_t)

    def test_river_thermal_gno_forward_and_heatwave_scenarios(self):
        T = 60
        gno = RiverThermalGNO(hidden_dim=16)
        tensors = {
            "t_kankakee": torch.linspace(20.0, 27.0, T),
            "q_kankakee_m3s": torch.full((T,), 120.0),
            "t_desplaines": torch.linspace(22.0, 29.0, T),
            "q_desplaines_m3s": torch.full((T,), 130.0),
            "q_marseilles_m3s": torch.full((T,), 260.0),
            "t_eq": torch.linspace(22.0, 31.0, T),
            "k_s": torch.full((T,), 32.0),
            "air_temp_c": torch.linspace(22.0, 32.0, T),
            "rh_pct": torch.full((T,), 65.0),
            "wind_ms": torch.full((T,), 3.0),
            "sw_wm2": torch.full((T,), 250.0),
            "doy_sin": torch.zeros(T),
            "doy_cos": torch.ones(T),
        }
        out = gno(
            t_kankakee=tensors["t_kankakee"],
            q_kankakee_m3s=tensors["q_kankakee_m3s"],
            t_desplaines=tensors["t_desplaines"],
            q_desplaines_m3s=tensors["q_desplaines_m3s"],
            q_marseilles_m3s=tensors["q_marseilles_m3s"],
            t_eq=tensors["t_eq"],
            k_s=tensors["k_s"],
            doy_sin=tensors["doy_sin"],
            doy_cos=tensors["doy_cos"],
            dt_hours=24.0,
        )
        for k in ("DesPlaines_Channahon_Temp_C", "Seneca_Temp_C", "StarvedRock_Temp_C", "dresden_efficiency"):
            self.assertEqual(tuple(out[k].shape), (T,))
            self.assertTrue(torch.isfinite(out[k]).all())

        # Heatwave scenario check: +4C/-40%Q must yield hotter peak Seneca temp & higher derating than baseline
        scen = run_heatwave_cascade_scenarios(gno, tensors, dt_hours=24.0)
        self.assertGreater(
            scen["severe_heatwave_+4C_-40pctQ"]["seneca_max_c"],
            scen["baseline_observed"]["seneca_max_c"] + 2.0,
        )
        self.assertGreater(
            scen["severe_heatwave_+4C_-40pctQ"]["dresden_peak_derate_mw"],
            scen["baseline_observed"]["dresden_peak_derate_mw"],
        )


if __name__ == "__main__":
    unittest.main()
