"""Exercise six-level V14 inputs in the sparse sphere analysis scripts."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T33_sparse_sphere import layout_counts  # noqa: E402
from T34_sparse_sphere_bits import (  # noqa: E402
    input_sponge_widths,
    reviewed_small_sphere_geometry,
)
from T35_re250_sparse import case_settings  # noqa: E402
from T36_near_wall import prepare  # noqa: E402


class V14ScriptInputsTest(unittest.TestCase):
    def test_reviewed_small_sphere_accepts_equal_v14_widths(self) -> None:
        text = (
            "geometry.prob_lo = 0 0 0\n"
            "geometry.prob_hi = 32 32 32\n"
            "geometry.is_periodic = 0 1 1\n"
            "amr.n_cell = 32 32 32\n"
            "amr.blocking_factor = 2\n"
            "amr.max_grid_size = 32\n"
            "refinement.n_levels = 4\n"
            "sphere.radius = 0.75\n"
            "sphere.center_x = 16\n"
            "sphere.center_y = 16\n"
            "sphere.center_z = 16\n"
            "sphere.subdivisions = 2\n"
            "sphere.ux = 0.02\n"
            "sphere.inlet_outlet = 1\n"
            "sphere.sponge_width_cells = 2\n"
            "sphere.outlet_sponge_width_cells = 2\n"
        )
        self.assertTrue(reviewed_small_sphere_geometry(text))
        self.assertFalse(
            reviewed_small_sphere_geometry(
                text.replace(
                    "sphere.outlet_sponge_width_cells = 2",
                    "sphere.outlet_sponge_width_cells = 1",
                )
            )
        )

    def test_six_level_v14_analysis_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            package = case / "package"
            surfels = package / "Level5" / "Surfels"
            surfels.mkdir(parents=True)
            (package / "Header").write_text(
                "LBM3D_CASE_V14\ndimensionless\n2 3 0 0 0 0\n0 0 0\n"
                "1 0.1 0 0 1\n12 6\n0 384 0 192 0 192\n"
            )
            (package / "Complete").write_text("LBM3D_CASE_V14\n")
            (surfels / "Box_0").write_text(
                "LBM3D_SURFELS_V2 0 1 0\n0 1 1 0.5 0.5 1.5 1.5\n"
            )
            layout = case / "layout.txt"
            layout.write_text(
                "LBM3D_REFINEMENT_LAYOUT_V1\n6 6\n"
                + "".join(f"{level} 0 0 0 1 1 1\n" for level in range(6))
            )
            self.assertEqual(layout_counts(layout), [1] * 6)
            inputs = case / "inputs"
            inputs.write_text(
                f"package.path = {package}\n"
                f"refinement.layout_file = {layout}\n"
                "case.kind = sphere_static\n"
                "sphere.inlet_outlet = 1\n"
                "sphere.radius = 1.8\n"
                "sphere.ux = 0.1\n"
                "sphere.center_x = 2\n"
                "sphere.center_y = 2.5\n"
                "sphere.center_z = 1.5\n"
                "sphere.wake_perturbation_amplitude = 0.01\n"
                "sphere.subdivisions = 5\n"
                "sphere.sponge_width_cells = 12\n"
                "sphere.outlet_sponge_width_cells = 6\n"
                "package.reflected_transport = 1\n"
                "geometry.is_periodic = 0 1 1\n"
                "geometry.prob_lo = 0 0 0\n"
                "geometry.prob_hi = 384 192 192\n"
                "amr.n_cell = 192 96 96\n"
                "refinement.n_levels = 6\n"
            )
            self.assertEqual(input_sponge_widths(inputs.read_text()), (12, 6))
            self.assertEqual(case_settings(inputs)["level_cells"], [1] * 6)
            inputs.write_text(
                inputs.read_text().replace("sphere.ux = 0.1", "sphere.ux = 0.2")
            )
            with self.assertRaisesRegex(ValueError, "package Header"):
                case_settings(inputs)
            inputs.write_text(
                inputs.read_text().replace("sphere.ux = 0.2", "sphere.ux = 0.1")
            )
            args = argparse.Namespace(
                package=package,
                sample_input=case / "points.csv",
                metadata=case / "metadata.json",
                center=(2.0, 2.5, 1.5),
                prob_lo=(0.0, 0.0, 0.0),
                radius=1.8,
                cell_width=1.0,
                speed=0.1,
            )
            prepare(args)
            self.assertEqual(json.loads(args.metadata.read_text())["finest_level"], 5)


if __name__ == "__main__":
    unittest.main()
