"""Static one-factor checks for the six-level sphere sensitivity generator."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T38_l4_surface_shell import read_layout  # noqa: E402
from T34_sparse_sphere_bits import manifest_geometry  # noqa: E402
from generate_l5_sensitivity_cases import (  # noqa: E402
    BASE_PROB_LO,
    VARIANTS,
    extend_l3,
    generate,
    input_settings,
    load_baseline,
    physical_boxes,
    translate_levels,
    variant,
)


class L5SensitivityTest(unittest.TestCase):
    def test_local_l3_tube_changes_only_uncovered_cells(self) -> None:
        base = [[], [], [], [(0, 0, 0, 16, 16, 16)], [], []]
        moved = extend_l3(base, (8, 0, 0, 24, 16, 16))
        self.assertEqual(moved[3][0], base[3][0])
        self.assertEqual(moved[3][1:], [(16, 0, 0, 24, 16, 16)])
        self.assertTrue(all(moved[level] == base[level] for level in (0, 1, 2, 4, 5)))

    def test_index_translation_preserves_physical_fine_boxes(self) -> None:
        base = [[(0, 0, 0, 32, 32, 32)]] * 6
        shifted = translate_levels(base, (224, 96, 96), (32, 0, 0))
        for level in range(1, 6):
            self.assertEqual(
                physical_boxes(shifted[level], (-64, 0, 0), level),
                physical_boxes(base[level], BASE_PROB_LO, level),
            )
        lateral, changes, factor, prob_lo = variant("lateral_period_256", base)
        self.assertEqual(prob_lo, (0, -32, -32))
        self.assertEqual(changes["amr.n_cell"], "192 128 128")
        self.assertEqual(factor["kind"], "transverse_period")
        for level in range(1, 6):
            self.assertEqual(
                physical_boxes(lateral[level], prob_lo, level),
                physical_boxes(base[level], BASE_PROB_LO, level),
            )

    def test_duplicate_input_key_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate input setting"):
            input_settings("sphere.radius = 6\nsphere.radius = 7\n")

    @unittest.skipUnless(
        os.environ.get("LBM3D_L5_STATIC_BASELINE"),
        "Set LBM3D_L5_STATIC_BASELINE to test a generated SAT B4 candidate",
    )
    def test_full_static_generation_from_sat_candidate(self) -> None:
        baseline = Path(os.environ["LBM3D_L5_STATIC_BASELINE"])
        base_levels, base_source, _ = load_baseline(baseline)
        base_settings = input_settings(base_source)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sensitivity"
            reports = generate(baseline, output)
            self.assertEqual(tuple(reports), VARIANTS)
            for name in VARIANTS:
                case = output / name
                report = json.loads((case / "manifest.json").read_text())
                levels = read_layout(case / "refinement_layout.txt", 6)
                settings = input_settings((case / "inputs").read_text())
                self.assertEqual(report["status"], "prepared_not_run")
                domain_volume, viscosity = manifest_geometry(
                    case / "manifest.json",
                    (case / "inputs").read_text(),
                    case / "inputs",
                    case / "refinement_layout.txt",
                )
                self.assertGreater(domain_volume, 0.0)
                self.assertAlmostEqual(viscosity, 0.0048)
                self.assertEqual(
                    report["level_cells"][-1],
                    sum(
                        (box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2])
                        for box in base_levels[5]
                    ),
                )
                self.assertEqual(report["sphere_center"], [96.0, 96.0, 96.0])
                prob_lo = tuple(map(int, settings["geometry.prob_lo"].split()))
                self.assertEqual(
                    physical_boxes(levels[5], prob_lo, 5),
                    physical_boxes(base_levels[5], BASE_PROB_LO, 5),
                )
                changed_keys = {
                    key
                    for key in settings
                    if settings[key] != base_settings[key]
                    and key not in ("package.path", "refinement.layout_file")
                }
                self.assertEqual(
                    changed_keys, set(report["input_changes_excluding_paths"])
                )
                self.assertEqual(
                    report["l5_sampled_ray_thickness"]["missing_surface_rays"], 0
                )


if __name__ == "__main__":
    unittest.main()
