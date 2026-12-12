from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from thermal.conus_dataset import (
    bfs_shore_distance,
    downsample_batch_masked,
    evaluate_predictions_np,
    powerhouse_proximity_map,
)
from thermal.conus_fleet import (
    cluster_pond_complexes,
    haversine_km,
    sha256_file,
    solve_first_law_pond_equilibrium_general,
)
from thermal.pond_physics import solve_potential_flow_2d
from thermal.satellite_thermal import item_covers_bounds, select_stratified_items


class TestCONUSFleetAndArchive(unittest.TestCase):
    def test_complex_clustering_groups_colocated_plants_without_leakage(self):
        df = pd.DataFrame(
            {
                "plant_id_eia": [3611, 7097, 6181, 6022, 6026],
                "state": ["TX", "TX", "TX", "IL", "IL"],
                # Calaveras Lake cluster (<0.5 km apart) vs Braidwood & LaSalle (~37 km apart)
                "latitude": [29.3080, 29.3097, 29.3085, 41.2435, 41.2455],
                "longitude": [-98.3242, -98.3203, -98.3230, -88.2286, -88.6691],
            }
        )
        cids = cluster_pond_complexes(df, radius_km=5.0)
        self.assertEqual(cids.iloc[0], cids.iloc[1])
        self.assertEqual(cids.iloc[1], cids.iloc[2])
        self.assertNotEqual(cids.iloc[3], cids.iloc[4])
        self.assertEqual(cids.nunique(), 3)
        self.assertLess(haversine_km(29.3080, -98.3242, 29.3097, -98.3203), 1.0)

    def test_general_first_law_equilibrium_physics(self):
        t_air = np.array([25.0, 25.0], dtype=np.float32)
        t_eq = np.array([26.0, 26.0], dtype=np.float32)
        k_s = np.array([32.0, 32.0], dtype=np.float32)
        wind = np.array([3.0, 3.0], dtype=np.float32)

        t_zero, _ = solve_first_law_pond_equilibrium_general(
            t_air, t_eq, k_s, wind, np.array([0.0, 0.0]), 8.0e6, False, 4e5, 2e4, 0.05
        )
        t_rc_load, _ = solve_first_law_pond_equilibrium_general(
            t_air, t_eq, k_s, wind, np.array([1500.0, 3000.0]), 8.0e6, False, 4e5, 2e4, 0.05
        )
        t_oc_load, _ = solve_first_law_pond_equilibrium_general(
            t_air, t_eq, k_s, wind, np.array([1500.0, 3000.0]), 8.0e6, True, 8e5, 6e5, 0.75
        )
        # Zero plant load -> equilibrium temperature
        self.assertAlmostEqual(float(t_zero[0]), 26.0, places=2)
        # Higher heat load -> warmer lake
        self.assertGreater(float(t_rc_load[1]), float(t_rc_load[0]))
        self.assertGreater(float(t_rc_load[0]), float(t_zero[0]))
        # Once-through river-flushed pond runs cooler than closed pond at identical heat load
        self.assertLess(float(t_oc_load[1]), float(t_rc_load[1]))

    def test_stratified_item_selection_and_swath_coverage(self):
        items = []
        for yr in range(2018, 2026):
            for mo in (1, 4, 7, 10):
                for cc in (1.0, 8.0, 15.0):
                    items.append(
                        SimpleNamespace(
                            id=f"item_{yr}_{mo}_{cc}",
                            datetime=datetime(yr, mo, 15),
                            properties={"eo:cloud_cover": cc},
                        )
                    )
        picked = select_stratified_items(items, max_scenes=32)
        self.assertEqual(len(picked), 32)
        years = {it.datetime.year for it in picked}
        self.assertEqual(years, set(range(2018, 2026)))
        # Should pick the lowest cloud cover (1.0%) in each (year, quarter) bucket
        self.assertTrue(all(it.properties["eo:cloud_cover"] == 1.0 for it in picked))

        # Swath polygon containment check
        poly_item = SimpleNamespace(
            geometry={
                "type": "Polygon",
                "coordinates": [[[-90.0, 40.0], [-87.0, 40.0], [-87.0, 42.0], [-90.0, 42.0], [-90.0, 40.0]]],
            }
        )
        self.assertTrue(item_covers_bounds(poly_item, [-88.5, 41.0, -88.2, 41.3]))
        self.assertFalse(item_covers_bounds(poly_item, [-90.5, 41.0, -89.8, 41.3]))

    def test_potential_flow_returns_monotonic_geodesic_phi(self):
        w = torch.zeros((1, 24, 24), dtype=torch.float32)
        w[:, 2:22, 2:22] = 1.0
        w[:, 2:16, 11:13] = 0.0  # central baffle dike
        out = torch.zeros_like(w)
        inp = torch.zeros_like(w)
        out[:, 4:7, 4:7] = 1.0
        inp[:, 4:7, 17:20] = 1.0

        vx, vy, phi = solve_potential_flow_2d(w, out, inp, n_iters=180, return_phi=True)
        self.assertEqual(tuple(phi.shape), (1, 24, 24))
        self.assertTrue(torch.isfinite(phi).all())
        # Zero on land/dike
        self.assertEqual(float(phi[w < 0.5].abs().max().item()), 0.0)
        # Outfall potential strictly exceeds intake potential
        phi_out = float(phi[out > 0.5].mean().item())
        phi_in = float(phi[inp > 0.5].mean().item())
        self.assertGreater(phi_out, phi_in)
        self.assertGreater(float(vx.abs().max().item() + vy.abs().max().item()), 0.0)

    def test_curated_conus_archive_and_provenance_integrity(self):
        cur = Path("data/conus_cooling_ponds")
        cat_p = cur / "plant_catalog.csv"
        if not cat_p.exists():
            self.skipTest("CONUS curated archive not built yet.")

        cat = pd.read_csv(cat_p)
        cplx = pd.read_csv(cur / "pond_complexes.csv")
        self.assertGreaterEqual(len(cat), 85)
        self.assertGreaterEqual(len(cplx), 80)
        self.assertEqual(int(cat["latitude"].isna().sum()), 0)
        self.assertEqual(int(cat["summer_capacity_mw"].isna().sum()), 0)
        self.assertGreaterEqual(int((cat["fleet_tier"] == "tier1_primary_active").sum()), 70)

        prov_p = cur / "DATA_PROVENANCE.json"
        if prov_p.exists():
            prov = json.loads(prov_p.read_text())
            for entry in prov.get("curated_datasets", []):
                fp = cur / entry["filename"]
                self.assertTrue(fp.exists(), f"Missing curated dataset {fp}")
                self.assertEqual(sha256_file(fp), entry["sha256"], f"SHA-256 mismatch for {fp}")

    def test_geometry_channels_and_land_free_coarse_downsampling(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[16:48, 16:48] = True
        sd = bfs_shore_distance(mask)
        self.assertEqual(float(sd[~mask].max()), 0.0)
        self.assertAlmostEqual(float(sd[mask].max()), 1.0, places=5)
        self.assertGreater(float(sd[32, 32]), float(sd[16, 16]))

        prox = powerhouse_proximity_map(41.24, -88.23, 41.24, -88.23, utm_epsg=32616, dx_m=60.0, size=64)
        self.assertEqual(prox.shape, (64, 64))
        self.assertGreater(float(prox[31:33, 31:33].mean()), 0.95)
        self.assertLess(float(prox[0, 0]), 0.4)

        # Masked coarsening must NEVER leak land temperatures (-999 C) into water (+30 C)
        target = torch.where(torch.from_numpy(mask), torch.tensor(30.0), torch.tensor(-999.0))[None, None]
        wmask = torch.from_numpy(mask.astype(np.float32))[None, None]
        anchor = torch.full_like(target, 28.0)
        spatial = torch.cat([wmask, torch.from_numpy(sd)[None, None]], dim=1)
        for sz in (32, 16, 8):
            sc, tc, wc, ac = downsample_batch_masked(spatial, target, wmask, anchor, sz)
            self.assertEqual(tuple(tc.shape), (1, 1, sz, sz))
            water_vals = tc[wc > 0.5]
            self.assertGreater(water_vals.numel(), 0)
            self.assertTrue(torch.allclose(water_vals, torch.full_like(water_vals, 30.0), atol=1e-4))

        m_perf = evaluate_predictions_np(target.numpy(), target.numpy(), wmask.numpy())
        self.assertAlmostEqual(m_perf["water_rmse_c"], 0.0, places=5)
        self.assertAlmostEqual(m_perf["intake_p15_mae_c"], 0.0, places=5)

    def test_conus_study_results_and_figures_integrity(self):
        res_p = Path("data/conus_cooling_ponds/conus_study_results.json")
        if not res_p.exists():
            self.skipTest("CONUS study results JSON not generated yet.")
        res = json.loads(res_p.read_text())
        for key in (
            "exp_a_rankine_fleet",
            "exp_b_cross_sensor",
            "exp_c_first_law_and_retirements",
            "exp_d_cross_plant_zero_shot",
            "exp_e_chronological_and_resolution",
            "exp_f_climate_vulnerability",
        ):
            self.assertIn(key, res)

        # All 6 paired Tier 3 retired complexes must cool post-retirement
        ret = res["exp_c_first_law_and_retirements"]["tier3_retirement_experiments"]
        self.assertEqual(ret["n_paired_retired_complexes"], 6)
        self.assertGreater(ret["pooled_delta_excess_med_c"], 1.5)
        self.assertTrue(all(r["delta_excess_med_c"] > 0.0 for r in ret["complexes"]))

        # ThermalPondOperator beats First-Law, Ridge, UNet, and FNO on unseen-plant CV and 8x8 coarse transfer
        ov_d = res["exp_d_cross_plant_zero_shot"]["overall_zero_shot"]
        self.assertLess(ov_d["ThermalPondOperator_CONUS_ZeroShot"]["water_rmse_c"], ov_d["EIA_FirstLaw_ZeroML"]["water_rmse_c"])
        self.assertLess(ov_d["ThermalPondOperator_CONUS_ZeroShot"]["water_rmse_c"], ov_d["GlobalMetadataWeatherRidge"]["water_rmse_c"])

        m_e = res["exp_e_chronological_and_resolution"]["models"]
        geo_8 = m_e["ThermalPondOperator_CONUS_SimToReal"]["metrics_by_res"]["8x8"]["water_rmse_c"]
        unet_8 = m_e["UNet2d_CONUS_SimToReal"]["metrics_by_res"]["8x8"]["water_rmse_c"]
        fno_8 = m_e["FNO2d_CONUS_SimToReal"]["metrics_by_res"]["8x8"]["water_rmse_c"]
        self.assertLess(geo_8, unet_8)
        self.assertLess(geo_8, fno_8)

        for fig_name in (
            "conus_01_fleet_atlas_and_area_audit.png",
            "conus_02_rankine_nuclear_and_fossil_validation.png",
            "conus_03_cross_sensor_landsat_vs_eia923.png",
            "conus_04_first_law_and_retirement_experiments.png",
            "conus_05_cross_plant_and_resolution_shootout.png",
            "conus_06_climate_heatwave_fleet_vulnerability.png",
        ):
            self.assertTrue((Path("docs/figures") / fig_name).exists(), f"Missing figure {fig_name}")


if __name__ == "__main__":
    unittest.main()
