"""Offline input, sweep and scalar-log checks for the capacity probe."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from T02_capacity_gate import assess_log, arena_mb, full_field_files


N = 536
CELLS = N**3


def metric(
    step: int, *, min_f: str = "0.01", mean_rho: str = "1.0", minima: bool = True
) -> str:
    row = (
        f"LBM_METRICS step={step} time={step} cells={CELLS} "
        f"mean_rho={mean_rho} mean_kinetic=0.00001 "
        "nonfinite=0"
    )
    return row + (" min_rho=0.999 min_f=" + min_f if minima else "")


def log(steps: int, *, online: bool, final_minima: bool = True) -> str:
    rows = [
        "LBM_STORAGE mode=aa f_ncomp=19 f_ngrow=1 f_bytes=4 "
        "f_representation=rest_deviation "
        "macro_ncomp=0 macro_ngrow=0",
        "LBM STEP 1 ends. TIME = 1",
    ]
    if online:
        rows.extend(
            (
                metric(1),
                f"LBM STEP {steps // 2} ends. TIME = {steps // 2}",
                metric(steps // 2),
            )
        )
    rows.extend(
        (
            f"LBM STEP {steps} ends. TIME = {steps}",
            "LBM_PRECISION real_bytes=8",
            metric(steps, minima=final_minima),
        )
    )
    rows.extend(
        (
            "[The         Arena] max space (MB) allocated spread across MPI: "
            "[31000 ... 31000]",
            "[The         Arena] max space (MB) used      spread across MPI: "
            "[30000 ... 30000]",
            "AMReX (26.11) finalized",
        )
    )
    return "\n".join(rows) + "\n"


class CapacityInputsTest(unittest.TestCase):
    def test_generator(self):
        script = Path(__file__).with_name("make_inputs.py")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grid"
            for mode, steps, stop in (("physics", 72, "64"), ("capacity", 10, "1.e30")):
                subprocess.run(
                    [sys.executable, "-B", script, mode, "72", path], check=True
                )
                rows = path.read_text().splitlines()
                self.assertIn("amr.n_cell = 72 72 72", rows)
                self.assertIn(f"max_step = {steps}", rows)
                self.assertIn(f"stop_time = {stop}", rows)
                path.unlink()
            failed = subprocess.run(
                [sys.executable, "-B", script, "capacity", "65", path],
                capture_output=True,
            )
            self.assertEqual(failed.returncode, 2)
            self.assertIn(b"blocking factor", failed.stderr)
            self.assertFalse(path.exists())

    def test_sweep_plan(self):
        script = Path(__file__).with_name("T03_single_gpu_limit.py")
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            command = [
                sys.executable,
                "-B",
                script,
                "unused",
                script.parent,
                run,
                "--preprocess",
                "unused",
                "--plan-only",
                "--min-n",
                "64",
                "--max-n",
                "72",
            ]
            plan = json.loads(subprocess.check_output(command))
            self.assertEqual(plan["grids"], [64, 72])
            self.assertEqual(plan["cells"], [64**3, 72**3])
            self.assertEqual((plan["pilot_steps"], plan["sustained_steps"]), (10, 100))
            failed = subprocess.run([*command, "--step-n", "16"], capture_output=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn(b"multiples of 8", failed.stderr)
            self.assertFalse(run.exists())


class CapacityParserTest(unittest.TestCase):
    def assess(self, output: str, steps: int, online: bool) -> dict:
        return assess_log(output, N, steps, 1.0e-8, online)

    def test_pilot_accepts_final_scalar_metrics(self):
        result = self.assess(log(10, online=False), 10, False)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["final_min_f"], 0.01)
        self.assertEqual(result["arena_max_used_mb"], 30000)

    def test_missing_final_minima_are_incomplete(self):
        result = self.assess(log(10, online=False, final_minima=False), 10, False)
        self.assertEqual(result["status"], "incomplete")

    def test_sustained_accepts_online_diagnostics(self):
        result = self.assess(log(100, online=True), 100, True)
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["online_metric_steps"], [1, 50])

    def test_accepts_metrics_before_progress_log(self):
        output = log(100, online=True)
        for step in (1, 50, 100):
            progress = f"LBM STEP {step} ends. TIME = {step}"
            output = output.replace(
                progress + "\n" + metric(step), metric(step) + "\n" + progress
            )
        self.assertEqual(self.assess(output, 100, True)["status"], "passed")

    def test_final_only_diagnostics_are_incomplete_for_sustained_run(self):
        result = self.assess(log(100, online=False), 100, True)
        self.assertEqual(result["status"], "incomplete")
        self.assertTrue(any("online LBM_METRICS" in item for item in result["missing"]))

    def test_nonpositive_population_fails(self):
        output = log(100, online=True).replace(metric(50), metric(50, min_f="-0.01"))
        result = self.assess(output, 100, True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("nonpositive population", result["problems"])

    def test_metric_mass_drift_fails(self):
        output = log(100, online=True).replace(
            metric(50), metric(50, mean_rho="1.0001")
        )
        result = self.assess(output, 100, True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("LBM_METRICS mass drift exceeds tolerance", result["problems"])

    def test_wrong_final_step_fails(self):
        result = self.assess(log(100, online=True), 101, True)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("final step 101" in item for item in result["problems"]))

    def test_nonfinite_metric_fails(self):
        output = log(100, online=True).replace(
            "mean_kinetic=0.00001", "mean_kinetic=nan", 1
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")

    def test_wrong_precision_fails(self):
        output = log(100, online=True).replace(
            "LBM_PRECISION real_bytes=8", "LBM_PRECISION real_bytes=4"
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")

    def test_unexpected_storage_fails(self):
        output = log(100, online=True).replace(
            "LBM_STORAGE mode=aa", "LBM_STORAGE mode=invalid"
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")

    def test_resident_macro_allocation_fails(self):
        output = log(100, online=True).replace("macro_ncomp=0", "macro_ncomp=4")
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")

    def test_distribution_width_mismatch_fails(self):
        output = log(100, online=True).replace(
            "f_bytes=4 f_representation=rest_deviation",
            "f_bytes=8 f_representation=physical",
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")
        self.assertEqual(
            assess_log(output, N, 100, 1.0e-8, True, 8)["status"], "passed"
        )

    def test_repeated_precision_row_fails(self):
        output = log(100, online=True).replace(
            "LBM_PRECISION real_bytes=8",
            "LBM_PRECISION real_bytes=8\nLBM_PRECISION real_bytes=8",
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "failed")

    def test_missing_arena_is_incomplete(self):
        output = log(100, online=True)
        output = "\n".join(
            line for line in output.splitlines() if "[The         Arena]" not in line
        )
        self.assertEqual(self.assess(output, 100, True)["status"], "incomplete")

    def test_metrics_appended_after_run_are_not_online(self):
        output = log(100, online=True)
        early = metric(50)
        output = output.replace(early + "\n", "")
        output += early + "\n"
        result = self.assess(output, 100, True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("LBM_METRICS step 50 was not emitted online", result["problems"])

    def test_arena_and_full_field_detection(self):
        self.assertEqual(
            arena_mb("[The Arena] space allocated (MB): 123\n", "allocated"), 123
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "plt00010").mkdir()
            (root / "plotfile100").mkdir()
            self.assertEqual(full_field_files(root), ["plotfile100", "plt00010"])


if __name__ == "__main__":
    unittest.main()
