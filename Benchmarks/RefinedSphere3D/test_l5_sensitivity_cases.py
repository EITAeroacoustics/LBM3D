"""Static one-factor checks for the six-level sphere sensitivity generator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_l5_sensitivity_cases import (  # noqa: E402
    BASE_PROB_LO,
    extend_l3,
    input_settings,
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
        self.assertEqual(input_settings("ignored\n\n path = a=b \n"), {"path": "a=b"})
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


if __name__ == "__main__":
    unittest.main()
