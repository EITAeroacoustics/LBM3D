"""Check signed Re=300 period extraction against known waveforms."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from T48_re300_periodic import analyze, load_rows  # noqa: E402
from T35_re250_sparse import sha256_file  # noqa: E402


def synthetic_rows(duration: float, amplitude_growth: float = 0.0) -> list[dict]:
    axis = (math.cos(0.7), math.sin(0.7))
    rows = []
    for index in range(int(duration / 0.1) + 1):
        time = index * 0.1
        phase = 2.0 * math.pi * 0.137 * time
        amplitude = 0.016 * (1.0 + amplitude_growth * time / duration)
        rows.append(
            {
                "coarse_step": index + 1,
                "tstar": time,
                "cd": (
                    0.656
                    + 0.0035 * math.sin(phase + 0.2)
                    + 0.00035 * math.sin(2.0 * phase)
                ),
                "cl_y": 0.055 + amplitude * axis[0] * math.sin(phase),
                "cl_z": 0.042 + amplitude * axis[1] * math.sin(phase),
            }
        )
    return rows


def result_for(rows: list[dict]) -> dict:
    selected = [row for row in rows if row["tstar"] >= 5.0]
    return {
        "status": "trial_complete",
        "case": {"reynolds": 300},
        "summary": {
            "completed_tstar": rows[-1]["tstar"],
            "window": {
                "start_tstar": 5.0,
                "end_tstar": rows[-1]["tstar"],
                "sample_count": len(selected),
                "cd_mean": sum(row["cd"] for row in selected) / len(selected),
                "cl_y_mean": sum(row["cl_y"] for row in selected) / len(selected),
                "cl_z_mean": sum(row["cl_z"] for row in selected) / len(selected),
            },
        },
    }


class Re300PeriodTest(unittest.TestCase):
    def test_principal_axis_uses_fluctuation_not_mean_lift_direction(self) -> None:
        rows = synthetic_rows(60.0)
        report = analyze(result_for(rows), rows)
        self.assertEqual(report["status"], "diagnostic_complete")
        self.assertGreaterEqual(report["complete_cycle_count"], 5)
        self.assertAlmostEqual(report["measured"]["strouhal"], 0.137, delta=0.001)
        self.assertAlmostEqual(
            report["measured"]["cl_oscillation_amplitude"], 0.016, delta=0.001
        )
        axis = report["mean_lift_and_oscillation"]["oscillation_axis"]
        self.assertAlmostEqual(axis[0], math.cos(0.7), delta=0.01)
        self.assertAlmostEqual(axis[1], math.sin(0.7), delta=0.01)
        mean = report["mean_lift_and_oscillation"]["mean_lift_vector"]
        self.assertGreater(abs(axis[0] * mean[1] - axis[1] * mean[0]), 0.001)
        self.assertEqual(
            report["lift_amplitude_reference_comparison"]["status"],
            "not_comparable_mean_and_oscillation_axes",
        )
        self.assertIsNone(
            report["relative_reference_difference"]["cl_oscillation_amplitude"]
        )

    def test_aligned_mean_and_oscillation_axes_can_compare_lift_amplitude(self) -> None:
        rows = synthetic_rows(60.0)
        aligned_mean = (0.069 * math.cos(0.7), 0.069 * math.sin(0.7))
        for row in rows:
            row["cl_y"] += aligned_mean[0] - 0.055
            row["cl_z"] += aligned_mean[1] - 0.042
        report = analyze(result_for(rows), rows)
        self.assertEqual(
            report["lift_amplitude_reference_comparison"]["status"],
            "comparable",
        )
        self.assertIsNotNone(
            report["relative_reference_difference"]["cl_oscillation_amplitude"]
        )

    def test_incomplete_cycle_window_is_not_reported_as_complete(self) -> None:
        rows = synthetic_rows(30.0)
        report = analyze(result_for(rows), rows)
        self.assertEqual(report["status"], "insufficient_cycles")
        self.assertLess(report["complete_cycle_count"], 5)

    def test_window_must_end_at_run_completion(self) -> None:
        rows = synthetic_rows(60.0)
        result = result_for(rows)
        result["summary"]["window"]["end_tstar"] = 50.0
        with self.assertRaisesRegex(ValueError, "final-tail"):
            analyze(result, rows)

    def test_sparse_samples_cannot_alias_a_fast_wave_into_reference_st(self) -> None:
        rows = []
        for index in range(61):
            time = 2.0 * index
            phase = 2.0 * math.pi * 0.363 * time
            rows.append(
                {
                    "coarse_step": index + 1,
                    "tstar": time,
                    "cd": (
                        0.656
                        + 0.0035 * math.sin(phase)
                        + 0.00035 * math.sin(2.0 * phase)
                    ),
                    "cl_y": 0.069 + 0.016 * math.sin(phase),
                    "cl_z": 0.0,
                }
            )
        report = analyze(result_for(rows), rows)
        self.assertGreaterEqual(report["complete_cycle_count"], 5)
        self.assertAlmostEqual(report["measured"]["strouhal"], 0.137, delta=0.005)
        self.assertEqual(report["status"], "undersampled_loads")

    def test_amplitude_drift_is_visible_in_report(self) -> None:
        rows = synthetic_rows(60.0, amplitude_growth=0.5)
        report = analyze(result_for(rows), rows)
        self.assertGreater(
            report["first_to_last_half_cl_amplitude_relative_change"], 0.15
        )
        self.assertEqual(report["full_p2_ibm_acceptance"], "not_assessed")

    def test_tampered_load_csv_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loads.csv"
            path.write_text("coarse_step,tstar,cd,cl_y,cl_z\n1,0,1,0,0\n")
            digest = sha256_file(path)
            path.write_text(path.read_text().replace(",1,", ",2,"))
            with self.assertRaisesRegex(ValueError, "differs"):
                load_rows(path, digest)


if __name__ == "__main__":
    unittest.main()
