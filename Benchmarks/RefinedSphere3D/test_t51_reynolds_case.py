"""Check the distinct initial-state provenance of Re=100 and Re=300 cases."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T34_sparse_sphere_bits import input_values, sha256_file  # noqa: E402
from T51_reynolds_case import MANIFEST_KEYS, prepare  # noqa: E402


class ReynoldsCaseTest(unittest.TestCase):
    def test_zero_perturbation_reprocess_and_reused_perturbation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "D96"
            source.mkdir()
            package = source / "package"
            package.mkdir()
            (package / "Complete").write_text("LBM3D_CASE_V17\n")
            (package / "Header").write_text("LBM3D_CASE_V17\n")
            layout = source / "refinement_layout.txt"
            layout.write_text("reviewed layout\n")
            inputs = source / "inputs"
            settings = {
                "geometry.prob_lo": "0 0 0",
                "geometry.prob_hi": "384 192 192",
                "geometry.is_periodic": "0 1 1",
                "amr.n_cell": "192 96 96",
                "amr.max_grid_size": "32",
                "amr.blocking_factor": "2",
                "refinement.n_levels": "6",
                "refinement.layout_file": str(layout),
                "package.path": str(package),
                "sphere.center_x": "96",
                "sphere.center_y": "96",
                "sphere.center_z": "96",
                "sphere.radius": "6",
                "sphere.ux": "0.1",
                "sphere.subdivisions": "5",
                "sphere.inlet_outlet": "1",
                "sponge.x_min.thickness_cells": "12",
                "sponge.x_max.thickness_cells": "12",
                "sphere.wake_perturbation_amplitude": "0.01",
                "case.kind": "sphere_static",
            }
            inputs.write_text(
                "".join(f"{key} = {value}\n" for key, value in settings.items())
            )
            manifest = {
                "status": "prepared_not_run",
                "input_sha256": sha256_file(inputs),
                "layout_sha256": sha256_file(layout),
                "reynolds": 250,
                "runtime_viscosity_required": 0.0048,
                "wake_perturbation_amplitude": 0.01,
                "coverage_mode": "solver_contract",
                "l5_block_edge": 32,
                "support_buffer_cells": 2,
                "package_version_requested": "LBM3D_CASE_V17",
                "prob_lo": [0, 0, 0],
                "prob_hi": [384, 192, 192],
                "base_cells": [192, 96, 96],
                "sphere_center": [96, 96, 96],
                "sphere_radius": 6,
                "sphere_diameter": 12,
                "sphere_subdivisions": 5,
                "speed": 0.1,
                "x_min_sponge_thickness_cells": 12,
                "x_max_sponge_thickness_cells": 12,
                "periodic": [0, 1, 1],
                "coarse_width": 2,
                "finest_cell_width": 0.0625,
                "level_count": 6,
                "level_cells": [1] * 6,
                "level_boxes": [1] * 6,
                "weighted_cell_updates_per_coarse_step": 63,
            }
            self.assertLessEqual(set(MANIFEST_KEYS), set(manifest))
            (source / "manifest.json").write_text(json.dumps(manifest))
            for reynolds in (100, 300):
                with self.subTest(reynolds=reynolds):
                    case = root / f"Re{reynolds}"
                    report = prepare(source, case, reynolds)
                    text = (case / "inputs").read_text()
                    actual_package = Path(
                        input_values(text, "package.path", str)[0]
                    ).resolve()
                    expected_package = case / "package" if reynolds == 100 else package
                    self.assertEqual(actual_package, expected_package)
                    self.assertEqual(
                        report["package_preprocess_required"], reynolds == 100
                    )
                    self.assertEqual(
                        report["wake_perturbation_amplitude"],
                        0.0 if reynolds == 100 else 0.01,
                    )
                    self.assertAlmostEqual(
                        report["runtime_viscosity_required"], 1.2 / reynolds
                    )


if __name__ == "__main__":
    unittest.main()
