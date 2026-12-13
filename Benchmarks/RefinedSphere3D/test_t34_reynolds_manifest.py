"""Check that the sphere bitwise gate uses each case's declared Reynolds number."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T34_sparse_sphere_bits import manifest_geometry, sha256_file, reviewed_box_wake  # noqa: E402


from generate_d96_box_wake import generate  # noqa: E402
from T33_sparse_sphere import layout_counts  # noqa: E402


class SphereManifestReynoldsTest(unittest.TestCase):
    def test_amrex_d96_regions_do_not_generate_python_grids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            generate(case, tagged=True)
            text = (case / "preprocess.inputs").read_text()
            self.assertNotIn("refinement.layout_file", text)
            self.assertFalse((case / "refinement_layout.txt").exists())
            self.assertIn("refinement.mode = regions", text)
            self.assertNotIn("parent_boxes", text)
            self.assertIn("refinement.wake1.lower_corner = 120 80 80", text)
            self.assertIn("refinement.body4.upper_corner = 104 104 104", text)
            self.assertTrue((case / "sphere.stl").is_file())

    def test_six_face_box_wake(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case"
            generate(case)
            text = (case / "inputs").read_text()
            layout = case / "refinement_layout.txt"
            self.assertEqual(
                layout_counts(layout), [1769472, 233472, 575488, 1277952, 2097152]
            )
            boundaries = (2, 3, 4, 4, 4, 4)
            faces = {}
            for axis in "xyz":
                for side in ("min", "max"):
                    face = f"{axis}_{side}"
                    self.assertIn(f"sponge.{face}.thickness_cells = 12\n", text)
                    self.assertIn(f"sponge.{face}.maximum_strength = 0.15\n", text)
                    faces[face] = {"thickness_cells": 12, "maximum_strength": 0.15}
            self.assertTrue(reviewed_box_wake(text, boundaries, faces, layout))
            self.assertFalse(reviewed_box_wake(text, (2, 3, 0, 0, 0, 0), faces, layout))
            faces.pop("y_max")
            self.assertFalse(reviewed_box_wake(text, boundaries, faces, layout))

    def test_runtime_viscosity_follows_manifest_reynolds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            layout = root / "layout"
            manifest_path = root / "manifest.json"
            text = """geometry.prob_lo = 0 0 0
geometry.prob_hi = 384 192 192
geometry.is_periodic = 0 1 1
amr.n_cell = 192 96 96
amr.max_grid_size = 32
amr.blocking_factor = 2
refinement.n_levels = 6
sphere.center_x = 96
sphere.center_y = 96
sphere.center_z = 96
sphere.radius = 6
sphere.ux = 0.1
sphere.subdivisions = 5
sphere.inlet_outlet = 1
sponge.x_min.thickness_cells = 12
sponge.x_max.thickness_cells = 12
sphere.wake_perturbation_amplitude = 0
case.kind = sphere_static
"""
            inputs.write_text(text)
            layout.write_text("reviewed layout\n")
            manifest = {
                "status": "prepared_not_run",
                "input_sha256": sha256_file(inputs),
                "layout_sha256": sha256_file(layout),
                "prob_lo": [0, 0, 0],
                "prob_hi": [384, 192, 192],
                "base_cells": [192, 96, 96],
                "sphere_center": [96, 96, 96],
                "sphere_diameter": 12,
                "speed": 0.1,
                "sphere_subdivisions": 5,
                "x_min_sponge_thickness_cells": 12,
                "x_max_sponge_thickness_cells": 12,
                "periodic": [0, 1, 1],
                "level_count": 6,
                "wake_perturbation_amplitude": 0,
                "coarse_width": 2,
            }
            for reynolds in (100, 250, 300):
                with self.subTest(reynolds=reynolds):
                    manifest["reynolds"] = reynolds
                    manifest["runtime_viscosity_required"] = 1.2 / reynolds
                    manifest_path.write_text(json.dumps(manifest))
                    volume, viscosity = manifest_geometry(
                        manifest_path, text, inputs, layout
                    )
                    self.assertEqual(volume, 384 * 192 * 192)
                    self.assertAlmostEqual(viscosity, 1.2 / reynolds)
            manifest["runtime_viscosity_required"] = 0.0048
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(
                ValueError, "invalid domain volume or viscosity"
            ):
                manifest_geometry(manifest_path, text, inputs, layout)


if __name__ == "__main__":
    unittest.main()
