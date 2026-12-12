"""Unit and round-trip integrity tests for ``thermal.data_package``."""

from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from thermal.data_package import (
    DEFAULT_CKPT_DIR,
    DEFAULT_CURATED_DIR,
    DEFAULT_RAW_DIR,
    build_fair_data_package,
    sha256_file,
    unpack_fair_data_package,
    verify_fair_data_package_archive,
    verify_local_archive_integrity,
)
from thermal.operators_2d import ThermalPondOperator


class TestFAIRDataPackage(unittest.TestCase):
    """Test FAIR data-package build, stream verification, unpack, and tamper detection."""

    def _make_mini_archive(self, root: Path) -> tuple[Path, Path, Path]:
        curated = root / "data" / "conus_cooling_ponds"
        raw = root / "data" / "archive" / "raw"
        ckpts = root / "thermal" / "checkpoints"
        curated.mkdir(parents=True)
        (raw / "pudl_v2026.11.0").mkdir(parents=True)
        (raw / "landsat_scenes").mkdir(parents=True)
        ckpts.mkdir(parents=True)

        # Mini curated CSV
        df = pd.DataFrame(
            {
                "pond_complex_id": ["CPLX_IL_06022", "CPLX_TX_06145"],
                "pond_center_lat": [41.24, 32.30],
                "pond_center_lon": [-88.21, -97.78],
                "state": ["IL", "TX"],
            }
        )
        cx_path = curated / "pond_complexes.csv"
        df.to_csv(cx_path, index=False)

        # Mini raw files
        raw_p = raw / "pudl_v2026.11.0" / "sample.parquet"
        raw_p.write_bytes(b"PAR1dummy_parquet_bytes")
        raw_ls = raw / "landsat_scenes" / "scene_001.npz"
        raw_ls.write_bytes(b"PK\x03\x04dummy_npz_payload")

        # Mini provenance JSON matching real DATA_PROVENANCE.json schema
        prov = {
            "schema_version": "1.2.0",
            "created_utc": "2026-12-12T00:00:00+00:00",
            "study_title": "Mini Test Archive",
            "spatial_coverage": "CONUS",
            "temporal_coverage": {"start_date": "2018-01-01", "end_date": "2025-12-31"},
            "fleet_summary": {
                "total_plants": 2,
                "unique_pond_complexes": 2,
                "states_covered": ["IL", "TX"],
            },
            "primary_data_sources": [{"id": "eia860", "name": "EIA-860"}],
            "curated_datasets": [
                {
                    "filename": "pond_complexes.csv",
                    "size_bytes": cx_path.stat().st_size,
                    "row_count": 2,
                    "columns": list(df.columns),
                    "sha256": sha256_file(cx_path),
                }
            ],
            "raw_archive_inventory": {
                "pudl_v2026.11.0": {
                    "file_count": 1,
                    "total_bytes": raw_p.stat().st_size,
                    "files": [
                        {
                            "filename": "sample.parquet",
                            "size_bytes": raw_p.stat().st_size,
                            "sha256": sha256_file(raw_p),
                        }
                    ],
                },
                "landsat_scenes": {
                    "file_count": 1,
                    "total_bytes": raw_ls.stat().st_size,
                    "tree_sha256": "dummy",
                },
            },
        }
        (curated / "DATA_PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

        # 4 lightweight mock checkpoints matching real packaging contract
        m = ThermalPondOperator(in_channels=4, forcing_dim=40, modes=4, width=8, n_layers=1)
        for name in (
            "thermal_pond_conus_diurnal_v2.pt",
            "thermal_pond_conus_zeroshot_diurnal_v2.pt",
            "thermal_pond_conus_diurnal_v2_cems.pt",
            "thermal_pond_conus_zeroshot_diurnal_v2_cems.pt",
        ):
            torch.save(
                {
                    "model_class": "ThermalPondOperator",
                    "state_dict": m.state_dict(),
                    "config": {
                        "in_channels": 4,
                        "forcing_dim": 40,
                        "modes": 4,
                        "width": 8,
                        "n_layers": 1,
                    },
                    "sensors": ["landsat-8", "ecostress-c2"],
                    "operational_forcing": ["epacamd-cems-hourly-hybrid_tau"],
                    "n_train_scenes": 10,
                    "n_test_scenes": 4,
                },
                ckpts / name,
            )

        return curated, raw, ckpts

    def test_build_verify_unpack_roundtrip_and_no_readme_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out_dir = Path(tmp) / "pkg_out"
            unpack_dir = Path(tmp) / "fresh_repo"
            unpack_dir.mkdir(parents=True)
            # Pre-existing repo README.md must NOT be overwritten by unpack
            (unpack_dir / "README.md").write_text("REPO README SENTINEL\n", encoding="utf-8")

            curated, raw, ckpts = self._make_mini_archive(root)
            res = build_fair_data_package(
                out_dir=out_dir,
                curated_dir=curated,
                raw_dir=raw,
                ckpt_dir=ckpts,
                repo_root=root,
                compresslevel=1,
            )
            tar_path = Path(res["archive_path"])
            self.assertTrue(tar_path.exists())
            self.assertEqual(res["payload_files"], 8)  # 2 curated + 2 raw + 4 ckpts

            # Verify sidecars & datapackage.json metadata
            dp = json.loads((out_dir / "datapackage.json").read_text(encoding="utf-8"))
            self.assertEqual(dp["profile"], "tabular-data-package")
            self.assertEqual(dp["version"], "1.2.0")
            self.assertEqual(dp["spatial_coverage"]["n_states"], 2)
            self.assertEqual(dp["archive_summary"]["total_payload_files"], 8)

            # Stream-verify archive integrity
            ver = verify_fair_data_package_archive(tar_path)
            self.assertEqual(ver["status"], "OK")
            self.assertEqual(ver["files_verified"], 8)

            # Unpack into fresh repo & ensure repo README.md stays untouched
            unp = unpack_fair_data_package(tar_path, target_dir=unpack_dir, verify_extracted=True)
            self.assertEqual(unp["status"], "OK")
            self.assertEqual(unp["files_verified"], 8)
            self.assertEqual(
                (unpack_dir / "README.md").read_text(encoding="utf-8"),
                "REPO README SENTINEL\n",
            )
            self.assertTrue((unpack_dir / "README_DATAPACKAGE.md").exists())
            self.assertTrue((unpack_dir / "data/archive/raw/pudl_v2026.11.0/sample.parquet").exists())

            # Tampering with .sha256 sidecar must raise ValueError
            sha_sidecar = out_dir / f"{tar_path.name}.sha256"
            sha_sidecar.write_text(f"{'0' * 64}  {tar_path.name}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_fair_data_package_archive(tar_path)

            # Corrupting a file inside a rebuilt tar must also be caught
            sha_sidecar.unlink()
            tampered = Path(tmp) / "tampered.tar.gz"
            with tarfile.open(tar_path, "r:gz") as tin, tarfile.open(tampered, "w:gz") as tout:
                for m in tin:
                    fh = tin.extractfile(m)
                    assert fh is not None
                    data = fh.read()
                    if m.name.endswith("sample.parquet"):
                        data = b"CORRUPTED_BYTES"
                        m.size = len(data)
                    import io

                    tout.addfile(m, io.BytesIO(data))
            with self.assertRaises(ValueError):
                verify_fair_data_package_archive(tampered)

    def test_real_local_archive_integrity_if_present(self) -> None:
        if not DEFAULT_RAW_DIR.exists():
            self.skipTest("Local git-ignored data/archive/raw/ not present in this checkout")
        info = verify_local_archive_integrity(
            curated_dir=DEFAULT_CURATED_DIR,
            raw_dir=DEFAULT_RAW_DIR,
            ckpt_dir=DEFAULT_CKPT_DIR,
        )
        self.assertEqual(info["schema_version"], "1.2.0")
        self.assertGreaterEqual(info["curated_verified"], 12)
        self.assertGreaterEqual(info["raw_files_verified"], 4700)
        self.assertGreaterEqual(len(info["checkpoints_found"]), 4)


if __name__ == "__main__":
    unittest.main()
