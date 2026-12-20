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
from sphere_layout_reference import read_layout  # noqa: E402
from T34_sparse_sphere_bits import input_sponge_thicknesses, manifest_geometry  # noqa: E402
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

    def test_sponge_and_tessellation_change_one_factor_each(self) -> None:
        base = [[(0, 0, 0, 32, 32, 32)] for _ in range(6)]
        sponge, sponge_changes, sponge_factor, _ = variant("outlet_sponge_6", base)
        mesh, mesh_changes, mesh_factor, _ = variant("sphere_subdivisions_6", base)
        self.assertEqual(sponge, base)
        self.assertEqual(mesh, base)
        self.assertEqual(sponge_changes, {"sponge.x_max.thickness_cells": "6"})
        self.assertEqual(mesh_changes, {"sphere.subdivisions": "6"})
        self.assertEqual(sponge_factor["kind"], "outlet_sponge_thickness")
        self.assertEqual(mesh_factor["kind"], "sphere_tessellation")

    # The archived six-level B4 baseline has h=0.0625 (D192). Keep its
    # generator check outside discovery even if a local baseline is set.
    @unittest.skipUnless(
        os.environ.get("LBM3D_L5_STATIC_BASELINE"),
        "Set LBM3D_L5_STATIC_BASELINE to test a reviewed B4 candidate",
    )
    def historical_full_static_generation_from_reviewed_candidate(self) -> None:
        baseline = Path(os.environ["LBM3D_L5_STATIC_BASELINE"])
        base_levels, base_source, base_manifest = load_baseline(baseline)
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
                self.assertEqual(
                    report["coverage_mode"],
                    base_manifest.get("coverage_mode", "all_support_buffer"),
                )
                self.assertEqual(
                    report["l5_max_box_edge"],
                    base_manifest.get("l5_max_box_edge", 32),
                )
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
                    if settings[key] != base_settings.get(key)
                    and key not in ("package.path", "refinement.layout_file")
                }
                self.assertEqual(
                    changed_keys, set(report["input_changes_excluding_paths"])
                )
                self.assertEqual(
                    report["l5_sampled_ray_thickness"]["missing_surface_rays"], 0
                )
                if name == "outlet_sponge_6":
                    self.assertEqual(
                        input_sponge_thicknesses((case / "inputs").read_text()), (12, 6)
                    )
                    self.assertEqual(
                        report["package_version_requested"], "LBM3D_CASE_V24"
                    )
                if name == "sphere_subdivisions_6":
                    self.assertEqual(settings["sphere.subdivisions"], "6")
                    self.assertEqual(report["sphere_subdivisions"], 6)


if __name__ == "__main__":
    unittest.main()
