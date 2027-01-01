"""Static checks for the fixed-physical-patch six-level grid suite."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T33_sparse_sphere import input_text  # noqa: E402
from sphere_layout_reference import covered_blocks, level_counts, read_layout  # noqa: E402
from T34_sparse_sphere_bits import (  # noqa: E402
    input_values,
    manifest_geometry,
    sha256_file,
)
from T41_l5_package_support import check_layout  # noqa: E402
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


class ThreeGridStaticTest(unittest.TestCase):
    def test_physical_sponge_width_is_fixed(self) -> None:
        self.assertEqual(
            [sponge_cells(width) for _, width, _, _ in SPECS.values()],
            [6, 9, 12],
        )

    def test_actual_amrex_l0_probe_fills_d96_domain(self) -> None:
        cells = SPECS["D96"][2]
        boxes = base_boxes_from_header(HEADERS / "D96-V25.Header", cells)
        self.assertEqual(level_counts([boxes]), [cells[0] * cells[1] * cells[2]])
        self.assertTrue(
            all(max(box[d + 3] - box[d] for d in range(3)) <= 32 for box in boxes)
        )

    def test_corrupt_l0_header_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected a dimensionless uniform L0"):
            base_boxes_from_header(HEADERS / "D96.Header", SPECS["D96"][2])
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "Header"
            header.write_text(
                (HEADERS / "D96-V25.Header").read_text().replace("(12 0", "(13 0")
            )
            with self.assertRaisesRegex(ValueError, "Invalid AMReX BoxArray header"):
                base_boxes_from_header(header, SPECS["D96"][2])

    @staticmethod
    def compact_source():
        # A compact L4 patch exercises all five AMReX parent guards.
        root_cells = SPECS["D96"][2]
        source = [[(0, 0, 0, *root_cells)]]
        for level in range(1, 6):
            center = 24 << level
            half_width = max(8, 2 << level)
            source.append([(center - half_width,) * 3 + (center + half_width,) * 3])
        return source

    def test_all_five_refined_physical_box_sets_match_exactly(self) -> None:
        # Keep the historical 2:3:4 resolution ratio on D48/D72/D96.
        root_cells = SPECS["D96"][2]
        source = self.compact_source()
        with patch("T45_three_grid_static.read_layout", return_value=source[:5]):
            common = common_refined_boxes(source)
        # The finest patch spans [88,104) on every axis. Parent guards
        # and snapping to the eight-cell lattice expand its half-widths.
        for level, half_width in enumerate((16, 16, 24, 40, 64), start=1):
            center = 24 << level
            cells = range((center - half_width) // 8, (center + half_width) // 8)
            self.assertEqual(
                covered_blocks(common[level], 8), set(product(cells, repeat=3))
            )
        reference = physical_box_sets(common, SPECS["D96"][1])
        for diameter, edge in ((48, 4), (72, 2), (96, 4)):
            factor = Fraction(diameter, 96)
            cells = tuple(int(count * factor) for count in root_cells)
            with self.subTest(diameter=diameter):
                levels = scale_refined_boxes(common, factor)
                levels[0] = [(0, 0, 0, *cells)]
                check_layout(levels, cells, edge)
                physical = physical_box_sets(levels, Fraction(384, cells[0]))
                self.assertEqual(physical, reference)

    def test_d96_manifest_and_local_stl(self) -> None:
        # Supply the parent patch directly. The original B case exceeds D96.
        _, width, cells, edge = SPECS["D96"]
        levels = self.compact_source()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = HEADERS / "D96-V25.Header"
            inputs = input_text(
                root / "package", root / "layout", 5, stl_file=root / "mesh"
            )
            inputs = inputs.replace("192 96 96", "96 48 48").replace(
                "n_levels = 4", "n_levels = 6"
            )
            source = (levels, inputs, {"layout_sha256": "a" * 64})
            with (
                patch.dict(SPECS, D96=(Fraction(1), width, cells, edge), clear=True),
                patch("T45_three_grid_static.source_case", return_value=source),
                patch("T45_three_grid_static.read_layout", return_value=levels[:5]),
            ):
                output = root / "suite"
                report = generate(root, header, {"D96": header}, output)
            self.assertEqual(report["status"], "static_candidate_only")
            self.assertTrue(report["physical_patch_exactly_shared"])
            case = output / "D96"
            manifest = case / "manifest.json"
            values = json.loads(manifest.read_text())
            self.assertEqual(values["status"], "prepared_not_run")
            self.assertEqual(values["cells_per_diameter"], 96)
            self.assertEqual(values["physical_sponge_width"], 24)
            self.assertEqual(values["x_min_sponge_thickness_cells"], 6)
            self.assertEqual(
                values["stl_file_sha256"], sha256_file(case / "sphere.stl")
            )
            saved = read_layout(case / "refinement_layout.txt", expected_levels=6)
            self.assertEqual(
                values["physical_refined_box_sha256_by_level"],
                physical_hashes(physical_box_sets(saved, width)),
            )
            text = (case / "inputs").read_text()
            self.assertEqual(
                input_values(text, "surface.stl_file", str), (str(case / "sphere.stl"),)
            )
            volume, viscosity = manifest_geometry(
                manifest, text, case / "inputs", case / "refinement_layout.txt"
            )
            self.assertEqual(volume, 384 * 192 * 192)
            self.assertAlmostEqual(viscosity, 0.0048)


if __name__ == "__main__":
    unittest.main()
