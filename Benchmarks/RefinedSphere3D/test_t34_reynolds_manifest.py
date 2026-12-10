"""Check that the sphere bitwise gate uses each case's declared Reynolds number."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T34_sparse_sphere_bits import manifest_geometry, sha256_file  # noqa: E402


class SphereManifestReynoldsTest(unittest.TestCase):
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
