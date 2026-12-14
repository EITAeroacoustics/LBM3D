"""Check timing and mapping comparisons with an existing T16 report."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from Benchmarks.SquareDuctScaling.T16_square_duct_scaling import (
    make_inputs,
    performance_eligible,
    pure_step_timing,
)

from Benchmarks.SquareDuctScaling.compare_scaling import compare


class ScalingComparisonTest(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[2] / "Benchmarks/SquareDuctScaling"
        self.old = json.loads(
            (folder / "cell_collision_20261212_n128.json").read_text()
        )
        # Synthetic qualification for the comparison unit tests only.
        self.archived = copy.deepcopy(self.old)
        self.old.update(
            turbulence_model="laminar",
            wall_model="resolved",
            resource_isolation="exclusive",
            isolation_evidence="test allocation",
            performance_eligible=True,
        )
        self.new = copy.deepcopy(self.old)

    def test_isolation_is_independent_of_completed_windows(self):
        self.assertTrue(performance_eligible(self.old))
        for changes in (
            {"status": "failed"},
            {"repeats": 1},
            {"resource_isolation": "unconfirmed"},
            {"resource_isolation": "shared"},
            {"isolation_evidence": " "},
            {"isolation_evidence": None},
        ):
            candidate = dict(self.new, **changes)
            self.assertFalse(performance_eligible(candidate))
            with self.assertRaises(ValueError):
                compare(self.old, candidate)
        for candidate in (
            self.archived,
            dict(self.new, performance_eligible=False),
            dict(self.new, performance_eligible="true"),
        ):
            with self.assertRaisesRegex(ValueError, "exclusive resources"):
                compare(candidate, self.old)
            rows = compare(candidate, self.old, inspect_only=True)
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["performance_eligible"] is False for row in rows))
        with self.assertRaisesRegex(ValueError, "10\\+50"):
            compare(
                self.archived, dict(self.archived, timed_steps=49), inspect_only=True
            )

    def test_inspection_preserves_model_checks(self):
        for mismatch in (
            {"turbulence_model": "smagorinsky"},
            {"wall_model": "spalding"},
            {"smagorinsky_cs": 0.1},
            {"wall_model": None},
        ):
            for inspect in (False, True):
                with self.assertRaisesRegex(ValueError, "laminar"):
                    compare(self.old, dict(self.new, **mismatch), inspect_only=inspect)

    def test_replay_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs"
            make_inputs(path, 128, 128, 64, 64)
            template = (
                Path(__file__).resolve().parents[2] / "Examples/SquareDuctScaling"
            )
            for name in ("preprocess.inputs", "run.inputs"):
                self.assertEqual(
                    (path / name).read_text(), (template / name).read_text()
                )
            slab = Path(folder) / "slab"
            make_inputs(slab, 512, 1024, 64, 512)
            pre = (slab / "preprocess.inputs").read_text()
            self.assertIn("grid.cell_counts = 512 1024 512", pre)
            self.assertIn("grid.max_block_size_cells = 512 64 512", pre)

    def test_pure_step_output(self):
        content = (
            "CASE PACKAGE mapping=automatic\nLBM_TIMING_START step=10\n"
            "LBM_SINGLE_LEVEL_TIMING steps=50 elapsed_max_s=0.5 sec_per_step=0.01\n"
            "CASE PACKAGE completed step=60\nAMReX (26.11) finalized\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            log.write_text(content)
            self.assertEqual(pure_step_timing(log, content), (0.5, 0.01))
            for changed in (
                content.replace("step=10\n", "step=10\nsaving fields\n"),
                content.replace("0.5 ", "1.5 "),
                content + content,
            ):
                with self.assertRaises(RuntimeError):
                    pure_step_timing(log, changed)
            for name in ("center.h5", "probe.csv", "state_30"):
                output = log.with_name(name)
                output.touch()
                with self.assertRaisesRegex(RuntimeError, "unexpected solver output"):
                    pure_step_timing(log, content)
                output.unlink()

    def test_step_time_and_efficiency(self):
        for run in self.new["modes"]["weak"]["runs"]:
            run["sec_per_step"] *= 0.8
        rows = compare(self.old, self.new)
        for row in rows:
            expected = 20 if row["mode"] == "weak" else 0
            self.assertAlmostEqual(row["saved_percent"], expected)
            if row["gpus"] > 1:
                self.assertAlmostEqual(
                    row["before_efficiency"], row["after_efficiency"]
                )

    def test_mpi_only(self):
        with self.assertRaisesRegex(ValueError, "different mpi_options"):
            compare(self.old, self.new, compare_mpi=True)
        self.new["mpi_options"] += " --mca pml ucx"
        with self.assertRaisesRegex(ValueError, "different mpi_options"):
            compare(self.old, self.new)
        self.assertEqual(len(compare(self.old, self.new, compare_mpi=True)), 6)
        for key in ("solver_sha256", "preprocess_sha256", "gpu_maps"):
            changed = dict(self.new)
            changed[key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare(self.old, changed, compare_mpi=True)

    def test_mapping_or_window_mismatch(self):
        self.new["modes"]["strong"]["y_slab_owners"]["2"].reverse()
        with self.assertRaisesRegex(ValueError, "y_slab_owners"):
            compare(self.old, self.new)
        self.new["timed_steps"] = 49
        with self.assertRaisesRegex(ValueError, "10\\+50"):
            compare(self.old, self.new)
