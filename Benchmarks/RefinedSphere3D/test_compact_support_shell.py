"""Check compact shell support before running the expensive V13 preprocess."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T38_l4_surface_shell import support_cells  # noqa: E402
from T38_l4_surface_shell import occupied  # noqa: E402
from T41_l5_package_support import required_blocks  # noqa: E402
from T44_compact_support_shell import (  # noqa: E402
    check_reviewed_physics,
    record_fingerprints,
    retile_level,
    rewritten_inputs,
    source_case,
    support_blocks,
)
from test_l5_package_support import write_package  # noqa: E402


class CompactSupportShellTest(unittest.TestCase):
    def test_reviewed_physics_rejects_changed_inputs_and_header(self) -> None:
        values = {
            "geometry.is_periodic": "0 1 1",
            "sphere.inlet_outlet": "1",
            "sphere.ux": "0.1",
            "sponge.x_min.thickness_cells": "12",
            "sponge.x_max.thickness_cells": "12",
            "sphere.wake_perturbation_amplitude": "0.01",
        }
        header = [
            "LBM3D_CASE_V17",
            "dimensionless",
            "2 3 0 0 0 0",
            "0 0 0",
            "1 0.1 0 0 1",
            "0 0",
            "1 2",
            "((0,0,0) (11,95,95) (0,0,0)) 0 0 0.15",
            "((180,0,0) (191,95,95) (0,0,0)) 0 1 0.15",
            "0 384 0 192 0 192",
        ]
        check_reviewed_physics(values, header)
        for key, altered in (
            ("geometry.is_periodic", "1 1 1"),
            ("sphere.inlet_outlet", "0"),
            ("sphere.ux", "0.2"),
            ("sphere.uy", "0.01"),
            ("sphere.outlet_density", "1.01"),
            ("sponge.x_min.thickness_cells", "10"),
            ("sphere.wake_perturbation_amplitude", "0.02"),
        ):
            with self.subTest(input=key):
                with self.assertRaisesRegex(ValueError, "Re=250"):
                    check_reviewed_physics(values | {key: altered}, header)
        for line, altered in (
            (2, "0 3 0 0 0 0"),
            (3, "0.01 0 0"),
            (4, "1 0.2 0 0 1"),
            (5, "1 0"),
            (6, "1 1"),
            (9, "0 380 0 192 0 192"),
        ):
            with self.subTest(header_line=line):
                changed = header.copy()
                changed[line] = altered
                with self.assertRaisesRegex(ValueError, "Header"):
                    check_reviewed_physics(values, changed)

    def test_record_fingerprint_tracks_source_records_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, _ = write_package(Path(directory))
            surfel = package / "Level5" / "Surfels" / "Box_0"
            second_surfel = surfel.with_name("Box_1")
            second_surfel.write_text("another Surfel box\n")
            transport = package / "ReflectedTransport" / "Level_5" / "Box_0"
            paths = {"L5_surfels": [second_surfel, surfel], "L5_transport": [transport]}
            original = record_fingerprints(package, paths)
            self.assertEqual(original["L5_surfels"]["file_count"], 2)
            self.assertEqual(
                original["L5_surfels"],
                record_fingerprints(package, {"L5_surfels": [surfel, second_surfel]})[
                    "L5_surfels"
                ],
            )
            (package / "InitialMacros").write_text("unrelated initial field")
            self.assertEqual(record_fingerprints(package, paths), original)
            transport.write_text(transport.read_text() + "changed\n")
            changed = record_fingerprints(package, paths)
            self.assertEqual(changed["L5_surfels"], original["L5_surfels"])
            self.assertNotEqual(changed["L5_transport"], original["L5_transport"])

    def test_actual_v13_records_include_direct_and_even_aa_slots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, _ = write_package(Path(directory))
            transport = package / "ReflectedTransport" / "Level_5" / "Box_0"
            transport.write_text(
                transport.read_text()
                .replace("T 512 512 512 2", "T 512 512 512 1")
                .replace("N 511 512 512", "N 510 512 512")
            )
            valid, guards, cuts, records = support_cells(
                package, finest_level=5, fine_width=0.03125
            )
            # S q=1 produces direct +x; T q=1 produces the even AA -x slot.
            self.assertIn((513, 512, 512), valid)
            self.assertIn((511, 512, 512), valid)
            self.assertIn((512, 512, 512), cuts)
            self.assertEqual(records["gradients"], 1)
            self.assertEqual(
                support_blocks(valid, guards), required_blocks(valid, guards, 4)
            )

    def test_buffer_crosses_four_cell_block_boundaries(self) -> None:
        required = support_blocks({(4, 8, 12)}, set())
        self.assertEqual(required, required_blocks({(4, 8, 12)}, set(), 4))
        self.assertEqual(len(required), 8)
        self.assertIn((0, 1, 2), required)
        self.assertIn((1, 2, 3), required)

    def test_incomplete_package_is_rejected_before_record_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, _ = write_package(Path(directory))
            (package / "Complete").unlink()
            with self.assertRaises(FileNotFoundError):
                source_case(package)

    def test_input_rewrite_changes_only_package_and_layout(self) -> None:
        source = (
            "case.kind = sphere_static\n"
            "package.path = /old/package\n"
            "refinement.layout_file = /old/layout\n"
            "amr.max_grid_size = 32\n"
        )
        rewritten = rewritten_inputs(source, Path("/new/package"), Path("/new/layout"))
        self.assertIn("package.path = /new/package\n", rewritten)
        self.assertIn("refinement.layout_file = /new/layout\n", rewritten)
        self.assertIn("amr.max_grid_size = 32\n", rewritten)
        resized = rewritten_inputs(
            source, Path("/new/package"), Path("/new/layout"), 64
        )
        self.assertIn("amr.max_grid_size = 64\n", resized)
        with self.assertRaisesRegex(ValueError, "one package and one layout"):
            rewritten_inputs(
                source + "package.path = /duplicate\n", Path("/p"), Path("/l")
            )

    def test_parent_retile_preserves_all_covered_cells(self) -> None:
        boxes = [
            (0, 0, 0, 4, 4, 4),
            (4, 0, 0, 8, 4, 4),
            (0, 4, 0, 2, 6, 2),
        ]
        merged = retile_level(boxes, 64)
        self.assertLess(len(merged), len(boxes))
        self.assertEqual(occupied(merged), occupied(boxes))
        self.assertTrue(
            all(max(box[3 + d] - box[d] for d in range(3)) <= 64 for box in merged)
        )


if __name__ == "__main__":
    unittest.main()
