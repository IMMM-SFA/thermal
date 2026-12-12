from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from thermal.ecostress import (
    DIURNAL_BIN_LABELS,
    compute_local_solar_hour,
    decode_ecostress_c2_qa,
    diurnal_bin_from_solar_hour,
    ecostress_kelvin_to_celsius,
    landsat_patch_utm_transform,
    parse_cmr_granule_record,
    select_diurnal_stratified_candidates,
)


class TestECOSTRESSPipeline(unittest.TestCase):
    def test_local_solar_hour_and_diurnal_bins(self):
        # At lon = -90 deg (-6h solar offset): 18:00 UTC -> 12:00 local solar time
        h_noon = compute_local_solar_hour(pd.Timestamp("2024-07-01T18:00:00Z"), -90.0)
        self.assertAlmostEqual(h_noon, 12.0, places=4)
        self.assertEqual(diurnal_bin_from_solar_hour(h_noon), "afternoon_12_18")

        # 09:00 UTC at -90 deg -> 03:00 local solar time (pre-dawn night)
        h_night = compute_local_solar_hour(pd.Timestamp("2024-07-01T09:00:00Z"), -90.0)
        self.assertAlmostEqual(h_night, 3.0, places=4)
        self.assertEqual(diurnal_bin_from_solar_hour(h_night), "night_00_06")

        # 16:30 UTC at -90 deg -> 10:30 local solar time (Landsat morning window)
        h_morn = compute_local_solar_hour(pd.Timestamp("2024-07-01T16:30:00Z"), -90.0)
        self.assertAlmostEqual(h_morn, 10.5, places=4)
        self.assertEqual(diurnal_bin_from_solar_hour(h_morn), "morning_06_12")

        # 02:00 UTC at -90 deg -> 20:00 local solar time (evening wrap-around)
        h_eve = compute_local_solar_hour(pd.Timestamp("2024-07-02T02:00:00Z"), -90.0)
        self.assertAlmostEqual(h_eve, 20.0, places=4)
        self.assertEqual(diurnal_bin_from_solar_hour(h_eve), "evening_18_24")

    def test_ecostress_kelvin_to_celsius_and_bounds(self):
        raw = np.array([300.15, 273.15, np.nan, 0.0, 500.0, 315.15], dtype=np.float32)
        c = ecostress_kelvin_to_celsius(raw)
        self.assertAlmostEqual(float(c[0]), 27.0, places=4)
        self.assertAlmostEqual(float(c[1]), 0.0, places=4)
        self.assertTrue(np.isnan(c[2]))
        self.assertTrue(np.isnan(c[3]))
        self.assertTrue(np.isnan(c[4]))
        self.assertAlmostEqual(float(c[5]), 42.0, places=4)

    def test_decode_ecostress_c2_qa(self):
        cloud = np.array([0, 0, 1, 0, 0, 0, 255], dtype=np.uint8)
        # Mandatory bits 0-1: 33472->0 (good), 33473->1 (nominal), 33472->0, 2->bad, 15->3(bad), 65535->3(nodata), 0->good
        qc = np.array([33472, 33473, 33472, 2, 15, 65535, 0], dtype=np.uint16)
        err = np.array([1.2, 2.5, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        ok = decode_ecostress_c2_qa(cloud, qc, lst_err=err, max_lst_err_k=4.0)
        self.assertEqual(ok.tolist(), [True, True, False, False, False, False, False])

        # High uncertainty pixel (> 4.0 K) must be rejected
        err_hi = np.array([4.5, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        ok2 = decode_ecostress_c2_qa(cloud, qc, lst_err=err_hi, max_lst_err_k=4.0)
        self.assertEqual(ok2.tolist(), [False, True, False, False, False, False, False])

    def test_landsat_patch_utm_transform_consistency(self):
        from pyproj import Transformer

        lat, lon, epsg, dx_m = 41.22158, -88.22282, 32616, 90
        tr = landsat_patch_utm_transform(lat, lon, epsg, dx_m, patch_size=64)
        self.assertAlmostEqual(tr.a, float(dx_m), places=4)
        self.assertAlmostEqual(tr.e, -float(dx_m), places=4)
        # Center of 64x64 patch should lie within 1 pixel of true UTM centroid
        cx_patch, cy_patch = tr * (32.0, 32.0)
        tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        cx_true, cy_true = tf.transform(lon, lat)
        self.assertLess(abs(cx_patch - cx_true), dx_m)
        self.assertLess(abs(cy_patch - cy_true), dx_m)

    def test_parse_cmr_granule_record_and_stratification(self):
        sample_item = {
            "umm": {
                "GranuleUR": "ECOv002_L2T_LSTE_33652_005_16TCL_20240612T200452_0711_01",
                "TemporalExtent": {"RangeDateTime": {"BeginningDateTime": "2024-06-12T20:04:52.020Z"}},
                "DataGranule": {"DayNightFlag": "Day"},
                "RelatedUrls": [
                    {"Type": "GET DATA", "URL": "https://example.org/g_LST.tif"},
                    {"Type": "GET DATA", "URL": "https://example.org/g_cloud.tif"},
                    {"Type": "GET DATA", "URL": "https://example.org/g_QC.tif"},
                    {"Type": "GET DATA", "URL": "https://example.org/g_LST_err.tif"},
                ],
            }
        }
        rec = parse_cmr_granule_record(sample_item, lon_deg=-88.22)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["mgrs_tile"], "16TCL")
        self.assertEqual(rec["diurnal_bin"], "afternoon_12_18")
        self.assertEqual(rec["year"], 2024)
        self.assertIn("LST_err", rec["urls"])

        # Synthetic candidate pool spanning 2019-2025, 4 quarters, 4 diurnal bins
        pool = []
        idx = 0
        for yr in range(2019, 2026):
            for q in range(4):
                for b in DIURNAL_BIN_LABELS:
                    pool.append({"granule_id": f"G_{idx}", "year": yr, "quarter": q, "diurnal_bin": b})
                    idx += 1
        sel = select_diurnal_stratified_candidates(pool, max_candidates=40, test_year_start=2024, test_fraction=0.30)
        self.assertEqual(len(sel), 40)
        bins_present = {r["diurnal_bin"] for r in sel}
        self.assertEqual(bins_present, set(DIURNAL_BIN_LABELS))
        n_test = sum(1 for r in sel if r["year"] >= 2024)
        self.assertEqual(n_test, 12)

    def test_diurnal_40dim_forcing_and_multires_thermal_pond_operator(self):
        import torch
        from thermal.conus_dataset import _extract_forcing_matrix
        from thermal.operators_2d import ThermalPondOperator

        row_base = {
            "AirTemp_inst_C": 32.0, "WetBulb_inst_C": 24.0, "T_eq_inst_C": 31.0, "K_s_inst": 38.0,
            "Shortwave_inst_Wm2": 650.0, "Wind_inst_ms": 3.0,
            "AirTemp_24h_C": 28.0, "WetBulb_24h_C": 23.0, "T_eq_24h_C": 29.0, "K_s_24h": 35.0,
            "Shortwave_24h_Wm2": 260.0, "Wind_24h_ms": 3.2,
            "AirTemp_72h_C": 27.5, "WetBulb_72h_C": 22.5, "T_eq_72h_C": 28.5, "K_s_72h": 34.0,
            "Shortwave_72h_Wm2": 250.0, "AirTemp_168h_C": 27.0, "T_eq_168h_C": 28.0,
            "doy_sin": 0.0, "doy_cos": -1.0,
            "q_reject_effective_mwth": 3200.0, "actual_heat_flux_w_m2": 310.0,
            "effective_pond_flux_w_m2": 300.0, "pond_area_km2": 10.3, "pond_depth_m": 3.5,
            "is_once_through_pond": 0.0, "has_helper_tower": 0.0, "river_flush_fraction": 0.05,
            "total_complex_capacity_mw": 2360.0, "primary_fuel_group": "NUC",
            "first_law_t_lake_c": 36.5, "first_law_k_s_eff_w_m2_k": 55.0, "dx_m": 90.0,
            "local_solar_hour": 14.5, "sensor": "ecostress",
        }
        row_night = dict(row_base, AirTemp_inst_C=22.0, Shortwave_inst_Wm2=0.0, local_solar_hour=3.0)
        row_ls = dict(row_base, Shortwave_inst_Wm2=500.0, local_solar_hour=10.5, sensor="landsat")
        df = pd.DataFrame([row_base, row_night, row_ls])

        X34, n34 = _extract_forcing_matrix(df, include_diurnal=False)
        X40, n40 = _extract_forcing_matrix(df, include_diurnal=True)
        self.assertEqual(X34.shape, (3, 34))
        self.assertEqual(X40.shape, (3, 40))
        self.assertEqual(n40[34:], [
            "solar_hour_sin", "solar_hour_cos", "is_daytime",
            "skin_warm_proxy", "diurnal_air_anom_c", "is_ecostress",
        ])
        # Daytime afternoon vs nighttime vs Landsat flags
        self.assertEqual(float(X40[0, 36]), 1.0)  # is_daytime afternoon
        self.assertEqual(float(X40[1, 36]), 0.0)  # is_daytime night
        self.assertGreater(float(X40[0, 37]), float(X40[1, 37]))  # skin_warm_proxy > 0 daytime vs 0 night
        self.assertEqual(float(X40[0, 39]), 1.0)  # is_ecostress
        self.assertEqual(float(X40[2, 39]), 0.0)  # landsat

        # Verify 28,064-param multi-sensor ThermalPondOperator runs at 64, 32, 16, 8
        model = ThermalPondOperator(in_channels=7, forcing_dim=40, modes=8, width=20, n_layers=3).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 28064)
        f_t = torch.from_numpy(X40)
        with torch.no_grad():
            for res in (64, 32, 16, 8):
                s = torch.randn(3, 7, res, res)
                s[:, 0] = (torch.rand(3, res, res) > 0.3).float()
                a = torch.full((3, 1, res, res), 30.0)
                out = model(s, forcing=f_t, anchor=a)
                self.assertEqual(tuple(out.shape), (3, 1, res, res))
                self.assertTrue(torch.isfinite(out).all())

    def test_exp_g_results_and_exported_diurnal_checkpoints(self):
        import json
        from pathlib import Path
        import torch
        from thermal.conus_fleet import sha256_file
        from thermal.operators_2d import ThermalPondOperator, load_pretrained_thermal_pond_operator

        res_p = Path("data/conus_cooling_ponds/conus_study_results.json")
        if not res_p.exists():
            self.skipTest("CONUS study results JSON not generated yet.")
        res = json.loads(res_p.read_text())
        if "exp_g_ecostress_diurnal_fusion" not in res:
            self.skipTest("Exp G ECOSTRESS diurnal fusion not run yet.")

        exp_g = res["exp_g_ecostress_diurnal_fusion"]
        chron = exp_g["chronological_2024_2025"]
        geo_ls = chron["ThermalPondOperator_LandsatOnly"]
        geo_fu = chron["ThermalPondOperator_Landsat+ECOSTRESS"]
        unet_fu = chron["UNet2d_Landsat+ECOSTRESS"]
        fno_fu = chron["FNO2d_Landsat+ECOSTRESS"]

        # Fused ThermalPondOperator beats Landsat-only on combined, ECOSTRESS, and Landsat at 64x64 and 8x8
        self.assertLess(geo_fu["combined_by_res"]["64x64"]["water_rmse_c"], geo_ls["combined_by_res"]["64x64"]["water_rmse_c"])
        self.assertLess(geo_fu["combined_by_res"]["8x8"]["water_rmse_c"], geo_ls["combined_by_res"]["8x8"]["water_rmse_c"])
        self.assertLess(geo_fu["ecostress_by_res"]["8x8"]["water_rmse_c"], geo_ls["ecostress_by_res"]["8x8"]["water_rmse_c"])
        self.assertLess(geo_fu["landsat_by_res"]["8x8"]["water_rmse_c"], geo_ls["landsat_by_res"]["8x8"]["water_rmse_c"])
        # Beats UNet2d and FNO2d at 8x8 MOSART-WM scale
        self.assertLess(geo_fu["combined_by_res"]["8x8"]["water_rmse_c"], unet_fu["combined_by_res"]["8x8"]["water_rmse_c"])
        self.assertLess(geo_fu["combined_by_res"]["8x8"]["water_rmse_c"], fno_fu["combined_by_res"]["8x8"]["water_rmse_c"])
        # Beats Landsat-only across every diurnal bin
        for b in DIURNAL_BIN_LABELS:
            self.assertLess(
                geo_fu["ecostress_by_diurnal_8"][b]["water_rmse_c"],
                geo_ls["ecostress_by_diurnal_8"][b]["water_rmse_c"],
            )
        # Beats Landsat-only on 5-fold complex-grouped zero-shot CV
        zs = exp_g["cross_plant_zero_shot_fused"]
        self.assertLess(
            zs["ThermalPondOperator_ZeroShot_Fused"]["combined"]["water_rmse_c"],
            zs["ThermalPondOperator_ZeroShot_LandsatOnly"]["combined"]["water_rmse_c"],
        )
        # Figure 7 exists
        self.assertTrue(Path("docs/figures/conus_07_ecostress_diurnal_fusion.png").exists())

        # Both packaged v2 checkpoints exist, match SHA-256, load via helper, and run at 64 & 8
        for key, variant in (("diurnal_7ch", "diurnal_v2"), ("zeroshot_4ch", "zeroshot_diurnal_v2")):
            meta = exp_g["checkpoints"][key]
            cp = Path(meta["path"])
            self.assertTrue(cp.exists(), f"Missing checkpoint {cp}")
            self.assertEqual(sha256_file(cp), meta["sha256"])
            m, ckpt_meta = load_pretrained_thermal_pond_operator(variant)
            self.assertIsInstance(m, ThermalPondOperator)
            in_ch = ckpt_meta["config"]["in_channels"]
            f_dim = ckpt_meta["config"]["forcing_dim"]
            self.assertEqual(len(ckpt_meta["forcing_names"]), f_dim)
            with torch.no_grad():
                for res_sz in (64, 8):
                    s = torch.randn(2, in_ch, res_sz, res_sz)
                    s[:, 0] = (torch.rand(2, res_sz, res_sz) > 0.3).float()
                    out = m(s, forcing=torch.zeros(2, f_dim), anchor=torch.full((2, 1, res_sz, res_sz), 28.0))
                    self.assertEqual(tuple(out.shape), (2, 1, res_sz, res_sz))
                    self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
