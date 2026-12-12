from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thermal.cems import (
    NGCC_CONDENSER_REJECT_FRAC,
    build_cems_unit_pond_table,
    classify_cems_unit_prime_mover,
    compute_causal_cems_overpass_features,
    compute_pond_thermal_tau_hours,
    compute_unit_condenser_reject_mwth,
)


class TestEPACAMDCEMSPipeline(unittest.TestCase):
    def test_classify_cems_unit_prime_mover(self):
        self.assertEqual(classify_cems_unit_prime_mover(["ST"]), "ST")
        self.assertEqual(classify_cems_unit_prime_mover(["CA", "CT"]), "NGCC")
        self.assertEqual(classify_cems_unit_prime_mover(["CS"]), "NGCC")
        self.assertEqual(classify_cems_unit_prime_mover(["GT"]), "GT_SIMPLE")
        self.assertEqual(classify_cems_unit_prime_mover(["GT", "IC"]), "GT_SIMPLE")
        self.assertEqual(classify_cems_unit_prime_mover([]), "OTHER")

    def test_unit_condenser_reject_physics_and_guards(self):
        # 1000 MMBtu/hr = 293.07107 MWth
        h = np.array([1000.0, 1000.0, 0.0, np.nan], dtype=np.float64)
        g = np.array([100.0, 0.0, 0.0, np.nan], dtype=np.float64)

        # Pond-linked fossil steam boiler: 0.88 * 293.071 - 0.94 * 100 = 163.90 MWth
        q_st = compute_unit_condenser_reject_mwth(h, g, "ST", is_pond_linked=True)
        self.assertAlmostEqual(float(q_st[0]), 0.88 * 293.07107 - 0.94 * 100.0, places=2)
        # Warm-up with heat > 0 and gross == 0 uses ST_DEFAULT_REJECT_FRAC (0.55)
        self.assertAlmostEqual(float(q_st[1]), 0.55 * 293.07107, places=2)
        self.assertEqual(float(q_st[2]), 0.0)
        self.assertEqual(float(q_st[3]), 0.0)

        # Pond-linked NGCC: bottoming steam condenser rejects 0.305 * Q_fuel
        q_cc = compute_unit_condenser_reject_mwth(h, g, "NGCC", is_pond_linked=True)
        self.assertAlmostEqual(float(q_cc[0]), NGCC_CONDENSER_REJECT_FRAC * 293.07107, places=2)

        # Simple-cycle GT peakers and tower-only units must reject EXACTLY 0 MWth to pond
        q_gt = compute_unit_condenser_reject_mwth(h, g, "GT_SIMPLE", is_pond_linked=True)
        q_tw = compute_unit_condenser_reject_mwth(h, g, "ST", is_pond_linked=False)
        self.assertTrue(np.all(q_gt == 0.0))
        self.assertTrue(np.all(q_tw == 0.0))

    def test_pond_thermal_tau_bounds_and_ordering(self):
        # Shallow once-through river-flushed pond responds much faster than deep closed lake
        tau_oc = compute_pond_thermal_tau_hours(
            pond_area_m2=2.0e6, pond_depth_m=2.0, k_s_w_m2_k=40.0,
            mean_withdraw_gpm=600_000.0, mean_discharge_gpm=550_000.0, is_once_through_pond=True,
        )
        tau_rc = compute_pond_thermal_tau_hours(
            pond_area_m2=10.0e6, pond_depth_m=6.0, k_s_w_m2_k=35.0,
            mean_withdraw_gpm=400_000.0, mean_discharge_gpm=10_000.0, is_once_through_pond=False,
        )
        self.assertGreaterEqual(tau_oc, 12.0)
        self.assertLessEqual(tau_rc, 168.0)
        self.assertLess(tau_oc, tau_rc)

    def test_causal_cems_features_zero_future_leakage_and_outage_detection(self):
        # 30-day synthetic hourly series: ON (500 MWth) for days 1-24, OFF (0 MWth) for days 25-27,
        # ON (500 MWth) for days 28-30.
        idx = pd.date_range("2024-07-01 00:00:00", periods=30 * 24, freq="1h")
        q = np.full(len(idx), 500.0, dtype=np.float32)
        op = np.ones(len(idx), dtype=np.float32)
        # 72-hour sub-monthly outage: hours [24*24 .. 27*24)
        q[24 * 24 : 27 * 24] = 0.0
        op[24 * 24 : 27 * 24] = 0.0

        df_base = pd.DataFrame(
            {
                "operating_datetime_utc": idx,
                "heat_mwth": q * 1.8,
                "q_reject_cems_mwth": q,
                "gross_load_mw": q * 0.6,
                "operating_time_hours": op,
            }
        )
        t_outage = pd.Timestamp("2024-07-27 23:00:00+00:00")
        t_normal = pd.Timestamp("2024-07-15 16:00:00+00:00")

        f_base = compute_causal_cems_overpass_features(df_base, [t_normal, t_outage], pond_tau_hours=48.0)
        self.assertTrue(bool(f_base.loc[0, "cems_reported_72h"]))
        self.assertTrue(bool(f_base.loc[1, "cems_reported_72h"]))
        self.assertAlmostEqual(float(f_base.loc[0, "cems_q_reject_direct_72h"]), 500.0, places=2)
        # At end of 72h outage, 72h rolling heat rejection must drop to 0.0
        self.assertAlmostEqual(float(f_base.loc[1, "cems_q_reject_direct_72h"]), 0.0, places=3)
        self.assertAlmostEqual(float(f_base.loc[1, "cems_load_ratio_72h"]), 0.0, places=3)

        # Strictly zero future leakage: wildly perturb all hours strictly AFTER t_normal
        df_pert = df_base.copy()
        after_mask = df_pert["operating_datetime_utc"] > pd.Timestamp("2024-07-15 16:00:00")
        df_pert.loc[after_mask, "q_reject_cems_mwth"] = 99999.0
        df_pert.loc[after_mask, "heat_mwth"] = 99999.0
        f_pert = compute_causal_cems_overpass_features(df_pert, [t_normal], pond_tau_hours=48.0)
        for col in (
            "cems_heat_mwth_inst",
            "cems_heat_mwth_24h",
            "cems_heat_mwth_72h",
            "cems_heat_mwth_168h",
            "cems_heat_mwth_tau",
            "cems_q_reject_direct_inst",
            "cems_q_reject_direct_24h",
            "cems_q_reject_direct_72h",
            "cems_q_reject_direct_168h",
            "cems_q_reject_direct_tau",
        ):
            self.assertAlmostEqual(float(f_base.loc[0, col]), float(f_pert.loc[0, col]), places=5)

        # Shorter tau reacts faster to a recent 24h drop than longer tau
        t_24h_drop = pd.Timestamp("2024-07-25 23:00:00+00:00")
        f_fast = compute_causal_cems_overpass_features(df_base, [t_24h_drop], pond_tau_hours=18.0)
        f_slow = compute_causal_cems_overpass_features(df_base, [t_24h_drop], pond_tau_hours=120.0)
        self.assertLess(float(f_fast.loc[0, "cems_q_reject_direct_tau"]), float(f_slow.loc[0, "cems_q_reject_direct_tau"]))

    def test_unit_pond_table_and_40dim_mosartwmpy_forcing_parity(self):
        from thermal.conus_dataset import _extract_forcing_matrix

        xwalk = Path("data/archive/raw/pudl_v2026.11.0/core_epa__assn_eia_epacamd.parquet")
        if xwalk.exists() and Path("data/conus_cooling_ponds/plant_catalog.csv").exists():
            u = build_cems_unit_pond_table()
            self.assertGreaterEqual(int(u["plant_id_eia"].nunique()), 88)
            # Verify mixed pond+tower separation on W A Parish (3470) & Turkey Point (621)
            wap = u[u["plant_id_eia"] == 3470].set_index("emissions_unit_id_epa")["is_pond_linked"]
            self.assertTrue(bool(wap["WAP1"]))
            self.assertTrue(bool(wap["WAP6"]))
            self.assertFalse(bool(wap["WAP7"]))
            self.assertFalse(bool(wap["WAP8"]))
            tp = u[u["plant_id_eia"] == 621].set_index("emissions_unit_id_epa")["is_pond_linked"]
            self.assertFalse(bool(tp["TPCT5A"]))
            # Verify all GT_SIMPLE peakers excluded
            gt = u[u["unit_prime_mover_class"] == "GT_SIMPLE"]
            self.assertGreater(len(gt), 30)
            self.assertFalse(bool(gt["is_pond_linked"].any()))
            # Verify 3 EIA != EPA crosswalk plants mapped cleanly
            mism = set(u[u["plant_id_eia"] != u["plant_id_epa"]]["plant_id_eia"].unique().tolist())
            self.assertTrue({58215, 58697, 7512}.issubset(mism))

        # Verify 40-dim mosartwmpy-compatible forcing vs 43-dim ramp ablation
        row = {
            "AirTemp_inst_C": 30.0, "WetBulb_inst_C": 23.0, "T_eq_inst_C": 30.0, "K_s_inst": 35.0,
            "Shortwave_inst_Wm2": 500.0, "Wind_inst_ms": 3.0,
            "AirTemp_24h_C": 28.0, "WetBulb_24h_C": 22.0, "T_eq_24h_C": 28.5, "K_s_24h": 34.0,
            "Shortwave_24h_Wm2": 240.0, "Wind_24h_ms": 3.1,
            "AirTemp_72h_C": 27.5, "WetBulb_72h_C": 21.5, "T_eq_72h_C": 28.0, "K_s_72h": 33.5,
            "Shortwave_72h_Wm2": 230.0, "AirTemp_168h_C": 27.0, "T_eq_168h_C": 27.5,
            "doy_sin": 0.1, "doy_cos": -0.9,
            "q_reject_effective_mwth": 1200.0, "actual_heat_flux_w_m2": 180.0,
            "effective_pond_flux_w_m2": 170.0, "pond_area_km2": 6.6, "pond_depth_m": 3.5,
            "is_once_through_pond": 0.0, "has_helper_tower": 0.0, "river_flush_fraction": 0.08,
            "total_complex_capacity_mw": 1000.0, "primary_fuel_group": "COAL",
            "first_law_t_lake_c": 33.5, "first_law_k_s_eff_w_m2_k": 48.0, "dx_m": 60.0,
            "local_solar_hour": 14.0, "sensor": "ecostress",
            "q_reject_cems_hybrid_24h_mwth": 900.0,
            "q_reject_cems_hybrid_72h_mwth": 1200.0,
            "q_reject_cems_hybrid_168h_mwth": 1500.0,
            "cems_op_frac_24h": 0.75,
        }
        df1 = pd.DataFrame([row])
        X40, n40 = _extract_forcing_matrix(df1, include_diurnal=True, include_cems_ramp=False)
        X43, n43 = _extract_forcing_matrix(df1, include_diurnal=True, include_cems_ramp=True)
        self.assertEqual(X40.shape, (1, 40))
        self.assertEqual(X43.shape, (1, 43))
        self.assertEqual(n43[:40], n40)
        self.assertEqual(n43[40:], ["cems_ramp_24_72", "cems_ramp_72_168", "cems_op_frac_24h"])

    def test_exp_h_results_and_figure8_integrity(self):
        res_p = Path("data/conus_cooling_ponds/conus_study_results.json")
        if not res_p.exists():
            self.skipTest("CONUS study results JSON not generated yet.")
        res = json.loads(res_p.read_text())
        if "exp_h_cems_observational" not in res or "exp_h_cems_operators" not in res:
            self.skipTest("Exp H CEMS analysis not run yet.")

        h_obs = res["exp_h_cems_observational"]
        h_ops = res["exp_h_cems_operators"]

        # Coverage & EIA reconciliation sanity
        h1 = h_obs["h1_coverage_and_audit"]
        self.assertGreaterEqual(h1["n_cems_complexes_archived"], 80)
        self.assertGreater(h1["monthly_fuel_r_cems_vs_eia"]["median_r"], 0.90)
        self.assertGreater(h1["overpass_matching"]["combined"]["fossil_match_pct"], 80.0)

        # Causal sub-monthly outage cooling: ponds cool during CEMS-detected outages inside active EIA months
        h2_c = h_obs["h2_submonthly_outage_experiments"]["combined"]
        self.assertLess(h2_c["pooled_outage_vs_normal"]["delta_excess_med_c"], 0.0)
        self.assertLess(h2_c["within_complex_paired_outage"]["mean_delta_c"], 0.0)

        # First-Law dynamic tracking improves on sub-monthly outages when switching from Monthly EIA to Hourly CEMS
        # (centered/de-biased RMSE drops and Pearson r rises once the ~3.5 C daytime skin offset is separated)
        h3_out = h_obs["h3_first_law_monthly_vs_cems"]["combined_submonthly_outage"]
        self.assertLess(h3_out["cems_hybrid_tau"]["centered_rmse"], h3_out["eia_monthly"]["centered_rmse"])
        self.assertLess(h3_out["cems_hybrid_tau"]["per_complex_cal_rmse"], h3_out["eia_monthly"]["per_complex_cal_rmse"])
        self.assertGreater(h3_out["cems_hybrid_tau"]["r"], h3_out["eia_monthly"]["r"])

        # Neural operator: preserves 40-dim mosartwmpy schema & beats UNet2d and FNO2d at 8x8
        self.assertEqual(h_ops["forcing_dim_mosartwmpy_compatible"], 40)
        chron = h_ops["chronological_2024_2025"]
        tpo_cems = chron["ThermalPondOperator_40f_HourlyCEMS"]
        unet_cems = chron["UNet2d_40f_HourlyCEMS"]
        fno_cems = chron["FNO2d_40f_HourlyCEMS"]
        self.assertEqual(tpo_cems["n_params"], 28064)
        self.assertLess(tpo_cems["combined_by_res"]["8x8"]["water_rmse_c"], unet_cems["combined_by_res"]["8x8"]["water_rmse_c"])
        self.assertLess(tpo_cems["combined_by_res"]["8x8"]["water_rmse_c"], fno_cems["combined_by_res"]["8x8"]["water_rmse_c"])

        # Figure 8 exists
        self.assertTrue(Path("docs/figures/conus_08_epacamd_cems_hourly.png").exists())

        # CEMS-upgraded 40-dim checkpoints exist, match SHA-256, load cleanly, and run at 64 & 8
        ckpts = h_ops.get("checkpoints", {})
        if ckpts:
            import torch
            from thermal.conus_fleet import sha256_file
            from thermal.operators_2d import ThermalPondOperator, load_pretrained_thermal_pond_operator

            for key, variant in (("diurnal_7ch_cems", "diurnal_v2_cems"), ("zeroshot_4ch_cems", "zeroshot_diurnal_v2_cems")):
                meta = ckpts[key]
                cp = Path(meta["path"])
                self.assertTrue(cp.exists(), f"Missing CEMS checkpoint {cp}")
                self.assertEqual(sha256_file(cp), meta["sha256"])
                m, ckpt_meta = load_pretrained_thermal_pond_operator(variant)
                self.assertIsInstance(m, ThermalPondOperator)
                self.assertEqual(ckpt_meta["config"]["forcing_dim"], 40)
                in_ch = ckpt_meta["config"]["in_channels"]
                with torch.no_grad():
                    for res_sz in (64, 8):
                        s = torch.randn(2, in_ch, res_sz, res_sz)
                        s[:, 0] = (torch.rand(2, res_sz, res_sz) > 0.3).float()
                        out = m(s, forcing=torch.zeros(2, 40), anchor=torch.full((2, 1, res_sz, res_sz), 28.0))
                        self.assertEqual(tuple(out.shape), (2, 1, res_sz, res_sz))
                        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
