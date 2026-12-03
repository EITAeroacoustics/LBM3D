"""Check the equal-width package and full T34 matrix comparison gate."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T43_v13_v14_equal_bits import compare, sha256_file  # noqa: E402


class EqualWidthBitwiseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.results = []
        for version in (13, 14):
            case = self.root / f"v{version}"
            package = case / "package"
            nested = package / "InitialMacros"
            nested.mkdir(parents=True)
            (nested / "Header").write_bytes(b"same initial macro field\n")
            (package / "Complete").write_text(f"LBM3D_CASE_V{version}\n")
            header = (
                f"LBM3D_CASE_V{version}\n"
                "dimensionless\n"
                "2 3 0 0 0 0\n"
                "0 0 0\n"
                "1 0.1 0 0 1\n"
                + ("12\n" if version == 13 else "12 12\n")
                + "0 384 0 192 0 192\n"
            )
            (package / "Header").write_text(header)
            runs = []
            for steps in (0, 1, 2, 10):
                for ranks in (1, 2, 4):
                    log = case / f"step{steps}-rank{ranks}.log"
                    log.write_text(
                        "".join(
                            f"REFINED_SURFEL_LOAD step={step} "
                            "force=1,0,0 torque=0,0,0\n"
                            for step in range(1, steps + 1)
                        )
                    )
                    runs.append(
                        {
                            "steps": steps,
                            "ranks": ranks,
                            "level_steps": [steps * (1 << level) for level in range(6)],
                            "fluid_volume": 1.0,
                            "fluid_mass": 1.0,
                            "field_sha256": f"{steps:064x}",
                            "level_sha256": [f"{steps:064x}"] * 6,
                            "last_load": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                            if steps
                            else None,
                            "ledger": [],
                            "log": str(log),
                        }
                    )
            result = case / "result.json"
            result.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "package_version": f"LBM3D_CASE_V{version}",
                        "package": str(package),
                        "package_header_sha256": sha256_file(package / "Header"),
                        "contract_sha256": "a" * 64,
                        "layout_sha256": "b" * 64,
                        "level_cells": [1] * 6,
                        "field_bytes": 6 * 19 * 4,
                        "collect_loads": True,
                        "requested_steps": [0, 1, 2, 10],
                        "runs": runs,
                    }
                )
            )
            self.results.append(result)

    def test_equal_packages_fields_and_loads_pass(self) -> None:
        result = compare(*self.results)
        self.assertEqual(result["runs_compared"], 12)
        self.assertEqual(result["package_files_compared"], 1)
        self.assertEqual(result["sponge_width_cells"], 12)

    def test_nested_package_content_difference_is_rejected(self) -> None:
        package = self.root / "v14" / "package"
        (package / "InitialMacros" / "Header").write_bytes(b"different field\n")
        with self.assertRaisesRegex(ValueError, "package contents differ"):
            compare(*self.results)

    def test_one_load_bit_difference_is_rejected(self) -> None:
        log = self.root / "v14" / "step2-rank4.log"
        log.write_text(
            log.read_text().replace("force=1,0,0", "force=1.0000000000000002,0,0", 1)
        )
        with self.assertRaisesRegex(ValueError, "Surfel loads differ"):
            compare(*self.results)

    def test_same_version_rank_load_difference_is_rejected(self) -> None:
        for version in (13, 14):
            log = self.root / f"v{version}" / "step2-rank4.log"
            log.write_text(
                log.read_text().replace(
                    "force=1,0,0", "force=1.0000000000000002,0,0", 1
                )
            )
        with self.assertRaisesRegex(ValueError, "Surfel loads differ across ranks"):
            compare(*self.results)


if __name__ == "__main__":
    unittest.main()
