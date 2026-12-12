from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from thermal.river_data import chronological_split_with_gap, deduplicate_usgs_columns
from thermal.satellite_thermal import (
    MPCConfig,
    compute_shore_distance_map,
    landsat_dn_to_celsius,
    qa_clear_and_water_masks,
    utm_epsg_from_latlon,
)


class TestSatelliteAndRiverDataPipeline(unittest.TestCase):
    def test_landsat_single_scaling_from_dn_and_kelvin_guard(self):
        # Raw Landsat Collection 2 DN for ~30.0 C (303.15 K):
        # (303.15 - 149.0) / 0.00341802 = 45099.2
        raw_dn = np.array([[0, 45099, 48000]], dtype=np.float32)
        c_from_dn = landsat_dn_to_celsius(raw_dn, already_kelvin=False)
        self.assertTrue(np.isnan(c_from_dn[0, 0]))  # DN==0 must be NaN!
        self.assertAlmostEqual(float(c_from_dn[0, 1]), 30.0, delta=0.1)
        self.assertAlmostEqual(float(c_from_dn[0, 2]), 39.9, delta=0.2)

        # Auto-detection guard: if passed Kelvin (~303 K), NEVER double-scale to -123 C!
        kelvin = np.array([[295.15, 303.15, 313.15]], dtype=np.float32)
        c_from_k = landsat_dn_to_celsius(kelvin, already_kelvin=None)
        self.assertAlmostEqual(float(c_from_k[0, 0]), 22.0, delta=0.05)
        self.assertAlmostEqual(float(c_from_k[0, 1]), 30.0, delta=0.05)
        self.assertAlmostEqual(float(c_from_k[0, 2]), 40.0, delta=0.05)

    def test_qa_mask_rejects_nan_fill_cloud_and_identifies_water(self):
        # Bit 7 (128) + Bit 6 Clear (64) = 192 (clear water)
        # Bit 6 Clear (64) = 64 (clear land)
        # Bit 3 Cloud (8) + Bit 7 Water (128) = 136 (cloudy water)
        # Bit 0 Fill (1) = 1 (fill)
        # NaN -> must NOT be clear!
        qa = np.array([[192.0, 64.0, 136.0, 1.0, np.nan, 0.0]], dtype=np.float64)
        clear, water = qa_clear_and_water_masks(qa)
        np.testing.assert_array_equal(clear[0], [True, True, False, False, False, False])
        np.testing.assert_array_equal(water[0], [True, False, True, False, False, False])

    def test_utm_auto_epsg_and_config_hash_isolation(self):
        # Illinois (41.37, -88.25) is UTM Zone 16N -> EPSG:32616
        self.assertEqual(utm_epsg_from_latlon(41.37, -88.25), 32616)
        # Southern hemisphere Sydney (-33.86, 151.21) -> Zone 56S -> EPSG:32756
        self.assertEqual(utm_epsg_from_latlon(-33.86, 151.21), 32756)

        cfg_a = MPCConfig(lat=41.225, lon=-88.215, start_date="2023-01-01", end_date="2023-12-31")
        cfg_b = MPCConfig(lat=41.368, lon=-88.248, start_date="2023-01-01", end_date="2023-12-31")
        self.assertEqual(cfg_a.resolved_epsg(), 32616)
        self.assertNotEqual(cfg_a.config_hash(), cfg_b.config_hash())

    def test_shore_distance_map(self):
        mask = np.zeros((16, 16), dtype=bool)
        mask[4:12, 4:12] = True
        dist = compute_shore_distance_map(mask)
        self.assertEqual(float(dist[0, 0]), 0.0)
        self.assertGreater(float(dist[8, 8]), float(dist[4, 8]))
        self.assertAlmostEqual(float(dist.max()), 1.0, places=4)

    def test_usgs_column_deduplication_and_sentinel_removal(self):
        idx = pd.date_range("2023-07-01", periods=4, freq="1h")
        raw = pd.DataFrame(
            {
                "00010": [22.0, -999999.0, 23.0, 24.0],
                "00010_btm": [21.5, 22.0, 22.5, 23.5],
                "00010_cd": ["A", "A", "A", "A"],
                "00060": [3000.0, 3100.0, 3200.0, 3300.0],
            },
            index=idx,
        )
        clean = deduplicate_usgs_columns(raw)
        self.assertListEqual(sorted(clean.columns.tolist()), ["Discharge_cfs", "Temp_C"])
        self.assertTrue(np.isnan(clean["Temp_C"].iloc[1]))
        self.assertAlmostEqual(float(clean["Temp_C"].iloc[0]), 22.0)

    def test_chronological_split_enforces_gap(self):
        split = chronological_split_with_gap(1000, train_frac=0.65, val_frac=0.15, gap=24)
        self.assertEqual(int(split.val[0] - split.train[-1]), 25)
        self.assertEqual(int(split.test[0] - split.val[-1]), 25)
        self.assertEqual(len(set(split.train).intersection(set(split.val))), 0)
        self.assertEqual(len(set(split.val).intersection(set(split.test))), 0)


if __name__ == "__main__":
    unittest.main()
