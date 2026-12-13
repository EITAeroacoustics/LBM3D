"""Exercise fixed Re=250 gates and the exact attached-wall alpha cutoff."""

import argparse
import copy
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from Benchmarks.RefinedSphere3D.T36_near_wall import analyze, sha256_file
from Benchmarks.RefinedSphere3D.T40_re250_fixed_gates import assess, load_fluctuations


def trial_and_wall() -> tuple[dict, dict]:
    trial = {
        "status": "trial_complete",
        "case": {"reynolds": 250.0},
        "evidence": {
            "package_header_sha256": "a" * 64,
            "input_sha256": "b" * 64,
            "layout_sha256": "c" * 64,
        },
        "summary": {
            "completed_tstar": 150.0,
            "window": {
                "start_tstar": 100.0,
                "end_tstar": 150.0,
                "sample_count": 301,
                "cd_mean": 0.701,
                "cd_half_window_difference": 0.003,
                "cl_y_mean": -0.059,
                "cl_z_mean": 0.0,
                "cl_vector_mean_magnitude": 10.0,
                "cl_y_half_window_difference": 0.001,
                "cl_z_half_window_difference": 0.0,
            },
        },
    }
    near_wall = {
        "status": "diagnostic_only",
        "t35_result_sha256": "d" * 64,
        "package_header_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "layout_sha256": "c" * 64,
        "normal_x_max": -0.2,
        "alpha_ge_001": {
            "cut_cell_count": 10,
            "fluid_volume": 2.0,
            "negative_fluid_volume": 0.0,
        },
    }
    return trial, near_wall


class Re250FixedGateTest(unittest.TestCase):
    def test_passes_only_automatic_subset(self) -> None:
        trial, wall = trial_and_wall()
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_passed")
        self.assertEqual(report["full_p2_ibm_acceptance"], "not_assessed")
        self.assertEqual(report["checks"]["cl_reference_relative_error"]["value"], 0.0)

    def test_unfiltered_fluctuations_and_csv_identity(self) -> None:
        trial, wall = trial_and_wall()
        trial["runtime"] = {"load_interval": 1}
        trial["summary"]["completed_coarse_steps"] = 300
        self.assertEqual(
            assess(trial, wall, "d" * 64)["status"], "automatic_subset_passed"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loads.csv"
            archive = path.with_suffix(".csv.gz")
            for drag, transverse in ((0.0, 0.0), (0.01, 0.0), (0.0, 0.003)):
                rows = ["coarse_step,tstar,cd,cl_y,cl_z"]
                for step in range(1, 301):
                    sign = (-1) ** step if step >= 250 else 0
                    rows.append(
                        f"{step},{step / 2},{0.701 + sign * drag},0.059,{sign * transverse}"
                    )
                path.write_text("\n".join(rows) + "\n")
                trial["evidence"]["loads_csv_sha256"] = sha256_file(path)
                archive.write_bytes(gzip.compress(path.read_bytes()))
                screen = load_fluctuations(trial, path)
                self.assertEqual(load_fluctuations(trial, archive), screen)
                self.assertEqual(screen["large_fluctuations"], bool(drag or transverse))
                self.assertEqual(
                    [block["samples"] for block in screen["blocks"]], [50] * 4
                )
            path.write_text(path.read_text().replace("0.059", "0.058"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_fluctuations(trial, path)
            path.write_text("\n".join(rows[:201] + rows[202:]))
            with self.assertRaisesRegex(ValueError, "time order"):
                load_fluctuations(trial, path)
            trial["runtime"]["load_interval"] = 10
            with self.assertRaisesRegex(ValueError, "every coarse step"):
                load_fluctuations(trial, archive)

    def test_rejects_mismatched_run(self) -> None:
        trial, wall = trial_and_wall()
        wall["t35_result_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "t35_result_sha256 mismatch"):
            assess(trial, wall, "d" * 64)

    def test_rejects_mismatched_package_input_or_layout(self) -> None:
        trial, wall = trial_and_wall()
        for name in ("package_header_sha256", "input_sha256", "layout_sha256"):
            with self.subTest(name=name):
                mismatch = copy.deepcopy(wall)
                mismatch[name] = "0" * 64
                with self.assertRaisesRegex(ValueError, f"{name} mismatch"):
                    assess(trial, mismatch, "d" * 64)

    def test_short_window_is_incomplete(self) -> None:
        trial, wall = trial_and_wall()
        trial["summary"]["window"]["start_tstar"] = 15.0
        trial["summary"]["window"]["end_tstar"] = 20.0
        trial["summary"]["completed_tstar"] = 20.0
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_incomplete")
        self.assertIsNone(report["checks"]["cd_reference_relative_error"]["passed"])
        self.assertTrue(
            report["checks"]["attached_negative_fluid_volume_fraction"]["passed"]
        )

    def test_protocol_extension_window_is_eligible(self) -> None:
        trial, wall = trial_and_wall()
        trial["summary"]["window"]["start_tstar"] = 150.0
        trial["summary"]["window"]["end_tstar"] = 200.0
        trial["summary"]["completed_tstar"] = 200.0
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_passed")
        self.assertTrue(report["window"]["matches_fixed_window"])
        trial["summary"]["window"]["start_tstar"] = 100.0
        trial["summary"]["window"]["end_tstar"] = 150.0
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_incomplete")
        trial["summary"]["completed_tstar"] = 150.0 + 5.0e-11
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_passed")
        trial["summary"]["completed_tstar"] = 150.01
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_incomplete")
        trial["summary"]["window"]["start_tstar"] = 125.0
        trial["summary"]["window"]["end_tstar"] = 175.0
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_incomplete")

    def test_vector_steadiness_and_strict_negative_fraction(self) -> None:
        trial, wall = trial_and_wall()
        trial["summary"]["window"]["cl_z_half_window_difference"] = 0.003
        wall["alpha_ge_001"]["negative_fluid_volume"] = 0.02
        report = assess(trial, wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_failed")
        self.assertFalse(report["checks"]["cl_half_window_vector_difference"]["passed"])
        self.assertFalse(
            report["checks"]["attached_negative_fluid_volume_fraction"]["passed"]
        )

    def test_old_summary_does_not_fake_attached_gate(self) -> None:
        trial, wall = trial_and_wall()
        old_wall = copy.deepcopy(wall)
        del old_wall["alpha_ge_001"]
        report = assess(trial, old_wall, "d" * 64)
        self.assertEqual(report["status"], "automatic_subset_incomplete")

    def test_alpha_equal_001_is_in_attached_region(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "samples.csv"
            samples.write_text(
                "point,level,i,j,k,rho,ux,uy,uz\n"
                "0,3,0,0,0,1,0,-0.1,0\n"
                "1,3,1,0,0,1,0,0.1,0\n"
            )
            metadata = {
                "package_header_sha256": "a" * 64,
                "input_sha256": "b" * 64,
                "layout_sha256": "c" * 64,
                "sample_points_input_sha256": "d" * 64,
                "sample_count": 2,
                "finest_level": 3,
                "cell_width": 1.0,
                "speed": 0.1,
                "region": "front attached hemisphere",
                "records": [
                    {
                        "cell": [0, 0, 0],
                        "fluid_fraction": 0.01,
                        "radial_normal": [-0.5, 0, 0],
                        "streamwise_tangent": [0, 1, 0],
                        "cut_point": 0,
                        "reference_point": None,
                    },
                    {
                        "cell": [1, 0, 0],
                        "fluid_fraction": 0.009,
                        "radial_normal": [-0.5, 0, 0],
                        "streamwise_tangent": [0, 1, 0],
                        "cut_point": 1,
                        "reference_point": None,
                    },
                ],
            }
            metadata_path = root / "metadata.json"
            metadata_path.write_text(json.dumps(metadata))
            trial = {
                "status": "trial_complete",
                "evidence": {
                    **{
                        name: metadata[name]
                        for name in (
                            "package_header_sha256",
                            "input_sha256",
                            "layout_sha256",
                            "sample_points_input_sha256",
                        )
                    },
                    "sample_points_output_sha256": sha256_file(samples),
                },
            }
            trial_path = root / "trial.json"
            trial_path.write_text(json.dumps(trial))
            output = root / "nearwall.json"
            analyze(
                argparse.Namespace(
                    metadata=metadata_path,
                    t35_result=trial_path,
                    sample_output=samples,
                    summary=output,
                    normal_x_max=-0.2,
                )
            )
            report = json.loads(output.read_text())
            small = report["alpha_lt_001"]
            self.assertEqual(small["cut_cell_count"], 1)
            self.assertEqual(small["minimum_density"], 1.0)
            self.assertEqual(small["minimum_tangent_speed_over_u"], 1.0)
            attached = report["alpha_ge_001"]
            self.assertEqual(attached["cut_cell_count"], 1)
            self.assertEqual(attached["negative_fluid_volume_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
