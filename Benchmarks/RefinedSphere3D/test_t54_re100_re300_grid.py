"""Check the frozen Re=100/300 D144-to-D192 grid limits."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T54_re100_re300_grid import evaluate  # noqa: E402


def cases(reynolds: int) -> dict[str, dict]:
    values = (
        {
            "cd_mean": 1.0852,
            "wake_length_from_rear_in_diameter": 0.8735,
        }
        if reynolds == 100
        else {"cd_mean": 0.656, "cl_mean_magnitude": 0.069, "strouhal": 0.137}
    )
    physical = {
        "prob_lo": [0, 0, 0],
        "prob_hi": [384, 192, 192],
        "sphere_diameter": 12,
    }
    result = {}
    for name in ("D96", "D144", "D192"):
        result[name] = {
            "physical_box_hashes": ["same"] * 5,
            "physical": copy.deepcopy(physical),
            "source_b_layout_sha256": "source-layout",
            "solver_sha256": "solver",
            "stability_passed": True,
            "fixed_scalar_status": "automatic_subset_passed",
            "values": values.copy(),
        }
    return result


class Re100Re300GridTest(unittest.TestCase):
    def test_both_frozen_grid_limits_pass(self) -> None:
        for reynolds in (100, 300):
            with self.subTest(reynolds=reynolds):
                report = evaluate(cases(reynolds), reynolds)
                self.assertEqual(report["status"], "grid_scalar_subset_passed")
                self.assertEqual(report["full_p2_ibm_acceptance"], "not_assessed")

    def test_grid_limit_and_geometry_mismatch_fail(self) -> None:
        reynolds = 100
        grid = cases(reynolds)
        grid["D144"]["values"]["wake_length_from_rear_in_diameter"] = 0.94
        report = evaluate(grid, reynolds)
        self.assertFalse(
            report["D144_to_D192"]["wake_length_from_rear_in_diameter"]["passed"]
        )
        grid = cases(300)
        grid["D144"]["values"]["strouhal"] = 0.15
        report = evaluate(grid, 300)
        self.assertFalse(report["D144_to_D192"]["strouhal"]["passed"])
        grid = copy.deepcopy(cases(300))
        grid["D144"]["physical"]["prob_hi"][1] = 256
        report = evaluate(grid, 300)
        self.assertFalse(report["shared_physical_grid_and_solver"])
        self.assertEqual(report["status"], "grid_scalar_subset_failed")

    def test_only_required_grids_need_stable_tail(self) -> None:
        grid = cases(100)
        grid["D96"]["stability_passed"] = False
        self.assertFalse(evaluate(grid, 100)["required_grids_stable"])
        grid = cases(300)
        grid["D96"]["stability_passed"] = False
        self.assertTrue(evaluate(grid, 300)["required_grids_stable"])


if __name__ == "__main__":
    unittest.main()
