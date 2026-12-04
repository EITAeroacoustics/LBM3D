"""Check the frozen Re=100/300 scalar limits and evidence linkage."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T53_re100_re300_fixed_gates import assess  # noqa: E402


def trial(reynolds: int) -> dict:
    start, end = (100.0, 150.0) if reynolds == 100 else (140.0, 200.0)
    return {
        "status": "trial_complete",
        "case": {"reynolds": reynolds},
        "summary": {
            "completed_tstar": end,
            "window": {
                "start_tstar": start,
                "end_tstar": end,
                "cd_mean": 1.0852 if reynolds == 100 else 0.656,
                "cd_half_window_difference": 0.001,
            },
        },
    }


def re100_diagnostic() -> dict:
    ring = {
        "status": "assessed",
        "matched_radius_groups": [
            {
                "axial_peak_to_peak_over_u": 0.005,
                "radial_peak_to_peak_over_u": 0.005,
                "azimuthal_peak_to_peak_over_u": 0.005,
                "maximum_absolute_swirl_over_u": 0.005,
            }
        ],
    }
    return {
        "status": "diagnostic_complete",
        "evidence": {"t35_result_sha256": "trial-sha"},
        "stationarity_indicators": {
            "cd_half_window_relative_difference": 0.001,
            "mean_lift_vector_half_window_difference": 0.001,
        },
        "mean_lift_vector_magnitude": 0.003,
        "cd_relative_reference_difference": 0.01,
        "reattachment_relative_reference_difference": 0.02,
        "axisymmetry_rings": [copy.deepcopy(ring) for _ in range(6)],
    }


def re300_diagnostic() -> dict:
    return {
        "status": "diagnostic_complete",
        "evidence": {"t35_result_sha256": "trial-sha"},
        "window": {"minimum_samples_per_measured_cycle_at_max_gap": 30},
        "complete_cycle_count": 6,
        "period_coefficient_of_variation": 0.02,
        "first_to_last_half_cl_amplitude_relative_change": 0.04,
        "relative_reference_difference": {
            "cd_mean": 0.01,
            "cl_mean_magnitude": 0.02,
            "strouhal": 0.03,
        },
    }


class Re100Re300GatesTest(unittest.TestCase):
    def test_passing_scalar_subsets_remain_partial_acceptance(self) -> None:
        for reynolds, diagnostic in (
            (100, re100_diagnostic()),
            (300, re300_diagnostic()),
        ):
            with self.subTest(reynolds=reynolds):
                result = assess(trial(reynolds), diagnostic, "trial-sha", reynolds)
                self.assertEqual(result["status"], "automatic_subset_passed")
                self.assertEqual(result["full_p2_ibm_acceptance"], "not_assessed")

    def test_predeclared_window_and_evidence_are_required(self) -> None:
        case = trial(100)
        case["summary"]["window"]["start_tstar"] = 110.0
        result = assess(case, re100_diagnostic(), "trial-sha", 100)
        self.assertEqual(result["status"], "automatic_subset_failed")
        with self.assertRaisesRegex(ValueError, "different T35"):
            assess(trial(100), re100_diagnostic(), "other-sha", 100)

    def test_wall_symmetry_and_period_drift_fail_their_limits(self) -> None:
        axis = re100_diagnostic()
        axis["axisymmetry_rings"][2]["matched_radius_groups"][0][
            "maximum_absolute_swirl_over_u"
        ] = 0.02
        result = assess(trial(100), axis, "trial-sha", 100)
        self.assertFalse(result["checks"]["maximum_absolute_swirl_over_u"]["passed"])
        periodic = re300_diagnostic()
        periodic["period_coefficient_of_variation"] = 0.08
        result = assess(trial(300), periodic, "trial-sha", 300)
        self.assertFalse(result["checks"]["period_coefficient_of_variation"]["passed"])


if __name__ == "__main__":
    unittest.main()
