"""Static checks for the fixed-physical-patch six-level grid suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T38_l4_surface_shell import FROZEN_LAYOUT, read_layout  # noqa: E402
from T34_sparse_sphere_bits import manifest_geometry  # noqa: E402
from T41_l5_package_support import check_layout, level_counts  # noqa: E402
from T45_three_grid_static import (  # noqa: E402
    SPECS,
    base_boxes_from_header,
    common_refined_boxes,
    generate,
    physical_box_sets,
    physical_hashes,
    scale_refined_boxes,
    sponge_cells,
)


HEADERS = HERE / "l0_probe_headers"
EXPECTED_LEVEL_HASHES = [
    "4cd716db0aa260cd3f96cf236bfc5b71c115084bd43e3cffe9df67a0600bc4b0",
    "8be26713de5c9d49adaaca0b1bd99b52fa1e32717386ea102e011634855324e6",
    "9071f201c5064efec07b2eadc615ba608db322fb36517e64e35f8b4232aa17ca",
    "c463d58658983c26c932be6ef9f2c0fae20404a99b04ccc541ba1d6d3e11aad6",
    "a691118d94b17fcdbbc3026379925cee6ab32123433950471f61e6054b8139b7",
]


class ThreeGridStaticTest(unittest.TestCase):
    def test_physical_sponge_width_is_fixed(self) -> None:
        self.assertEqual(
            [sponge_cells(width) for _, width, _, _ in SPECS.values()],
            [6, 9, 12],
        )

    def test_actual_amrex_l0_probes_fill_each_domain(self) -> None:
        for name, (_, _, cells, _) in SPECS.items():
            with self.subTest(name=name):
                boxes = base_boxes_from_header(HEADERS / f"{name}.Header", cells)
                self.assertEqual(
                    level_counts([boxes]), [cells[0] * cells[1] * cells[2]]
                )
                self.assertTrue(
                    all(
                        max(box[d + 3] - box[d] for d in range(3)) <= 32
                        for box in boxes
                    )
                )

    def test_corrupt_l0_header_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "Header"
            header.write_text(
                (HEADERS / "D96.Header").read_text().replace("(12 0", "(13 0")
            )
            with self.assertRaisesRegex(ValueError, "Invalid AMReX BoxArray header"):
                base_boxes_from_header(header, SPECS["D96"][2])

    def test_all_five_refined_physical_box_sets_match_exactly(self) -> None:
        # The static construction uses L1-L4 from a reviewed B source. The
        # frozen L4 file supplies an independent minimal parent-layout fixture.
        source = read_layout(FROZEN_LAYOUT, expected_levels=5) + [[(0, 0, 0, 8, 8, 8)]]
        common = common_refined_boxes(source)
        reference = None
        for name, (factor, width, cells, edge) in SPECS.items():
            with self.subTest(name=name):
                levels = scale_refined_boxes(common, factor)
                levels[0] = base_boxes_from_header(HEADERS / f"{name}.Header", cells)
                check_layout(levels, cells, edge)
                physical = physical_box_sets(levels, width)
                if reference is None:
                    reference = physical
                self.assertEqual(physical, reference)
                self.assertEqual(physical_hashes(physical), EXPECTED_LEVEL_HASHES)

    @unittest.skipUnless(
        os.environ.get("LBM3D_L5_COMPLETED_B_CASE")
        and os.environ.get("LBM3D_L5_COMPLETED_B_T41_AUDIT"),
        "Set completed B case and T41 audit paths for full static generation",
    )
    def test_full_generation_from_completed_b(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "three_grid"
            report = generate(
                Path(os.environ["LBM3D_L5_COMPLETED_B_CASE"]),
                Path(os.environ["LBM3D_L5_COMPLETED_B_T41_AUDIT"]),
                {name: HEADERS / f"{name}.Header" for name in SPECS},
                output,
            )
            self.assertEqual(report["status"], "static_candidate_only")
            self.assertTrue(report["physical_patch_exactly_shared"])
            for name in SPECS:
                case = json.loads((output / name / "manifest.json").read_text())
                self.assertEqual(case["status"], "prepared_not_run")
                self.assertEqual(case["cells_per_diameter"], int(name[1:]))
                self.assertEqual(case["physical_sponge_width"], 24)
                self.assertEqual(
                    case["x_min_sponge_thickness_cells"],
                    sponge_cells(SPECS[name][1]),
                )
                self.assertEqual(
                    case["physical_refined_box_sha256_by_level"],
                    report["physical_refined_box_sha256_by_level"],
                )
                case_dir = output / name
                volume, viscosity = manifest_geometry(
                    case_dir / "manifest.json",
                    (case_dir / "inputs").read_text(),
                    case_dir / "inputs",
                    case_dir / "refinement_layout.txt",
                )
                self.assertEqual(volume, 384 * 192 * 192)
                self.assertAlmostEqual(viscosity, 0.0048)


if __name__ == "__main__":
    unittest.main()
