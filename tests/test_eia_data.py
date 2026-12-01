from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from thermal.eia_data import (
    ILLINOIS_PLANT_EIA_MAP,
    f_to_c,
    get_plant_cooling_metadata,
    load_conus_cooling_pond_catalog,
    load_illinois_nuclear_operational_monthly,
    match_plant_ops_to_overpass_timestamps,
)


class TestEIADataIntegration(unittest.TestCase):
    def test_fahrenheit_to_celsius(self):
        self.assertAlmostEqual(float(f_to_c(32.0)), 0.0, places=5)
        self.assertAlmostEqual(float(f_to_c(95.0)), 35.0, places=5)

    def test_cached_eia860_923_and_nrc_loaders(self):
        cache = Path("artifacts/eia_cache")
        if not (cache / "_core_eia860__cooling_equipment.parquet").exists():
            self.skipTest("EIA cache not populated locally.")

        cat = load_conus_cooling_pond_catalog(cache_dir=str(cache))
        self.assertGreater(len(cat), 50)
        self.assertIn("cooling_type_1", cat.columns)

        bw = get_plant_cooling_metadata(6022, cache_dir=str(cache))
        dr = get_plant_cooling_metadata(869, cache_dir=str(cache))
        self.assertEqual(bw.cooling_type_1, "RC")
        self.assertFalse(bw.is_once_through_pond)
        self.assertEqual(dr.cooling_type_1, "OC")
        self.assertTrue(dr.is_once_through_pond)
        # Dresden once-through helper system must have much higher river flush fraction than closed Braidwood
        self.assertGreater(dr.river_flush_fraction, bw.river_flush_fraction * 5.0)

        ops = load_illinois_nuclear_operational_monthly(cache_dir=str(cache))
        self.assertGreater(len(ops), 300)
        self.assertSetEqual(set(ops["plant_id_eia"].unique()), {204, 869, 6022, 6026})

        matched, _ = match_plant_ops_to_overpass_timestamps(
            "Braidwood",
            [pd.Timestamp("2023-07-22"), pd.Timestamp("2023-08-23")],
            cache_dir=str(cache),
        )
        self.assertEqual(len(matched), 2)
        self.assertIn("effective_pond_flux_w_m2", matched.columns)
        self.assertGreater(float(matched["nrc_power_3d_frac"].iloc[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
