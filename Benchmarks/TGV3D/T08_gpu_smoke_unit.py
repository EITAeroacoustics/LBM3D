"""Check smoke logs, launchers and field streams without a GPU."""

import hashlib
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import compare_field_summary as compact
from T08_gpu_smoke import SUMMARY_FIELDS, compare_backends, parse_metrics


def smoke_log(ranks, steps):
    rows = [
        f"MPI initialized with {ranks} MPI processes",
        f"LBM_RUN_CONTROL max_step={steps}",
        f"LBM_RUN package=case ranks={ranks} boxes=8 cells=64,64,64 dt=1",
        "LBM_STORAGE mode=aa f_ncomp=19 f_ngrow=1 f_bytes=4 "
        "f_representation=rest_deviation macro_ncomp=0 macro_ngrow=0",
    ]
    rows.extend(
        f"LBM_METRICS step={step} time={step} cells=262144 mean_rho=1 "
        "mean_kinetic=0.00005 nonfinite=0 min_rho=0.99 min_f=0.02 max_ma=0.034"
        for step in range(1 if steps else 0, steps + 1)
    )
    rows.extend(
        [
            "LBM_PRECISION real_bytes=8",
            f"CASE PACKAGE completed step={steps} time={steps}",
            "AMReX (26.11) finalized",
        ]
    )
    return "\n".join(rows) + "\n"


class SmokeMetrics(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "run.log"

    def parse(self, log, steps=10, ranks=4, cs=None):
        self.path.write_text(log)
        return parse_metrics(self.path, steps, ranks, cs)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1,0,2", clear=True)
    def test_dns_launch(self):
        from T07_dns_re1600 import run_case

        with patch("subprocess.run") as launch:
            launch.return_value.returncode = 0
            for grid, gpu, expected in [
                (128, None, "3"),
                (256, 1, "1"),
                (512, 1, "3,1,0,2"),
            ]:
                run_case(Path("solver"), Path("pre"), grid, self.path.parent, gpu)
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env["LBM_GPU_MAP"], expected)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], expected)
            launch.reset_mock()
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1"),
                self.assertRaises(SystemExit),
            ):
                run_case(Path("solver"), Path("pre"), 512, self.path.parent, None)
            launch.assert_not_called()

    def test_serial_device_constraints(self):
        from rank_gpu import single_gpu_env

        parent = {"CUDA_VISIBLE_DEVICES": "4,2,3", "LBM_GPU_MAP": "2,4"}
        self.assertEqual(single_gpu_env(parent)["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(single_gpu_env(parent, 4)["LBM_GPU_MAP"], "4")
        with self.assertRaises(ValueError):
            single_gpu_env(parent, 3)
        with self.assertRaises(SystemExit):
            single_gpu_env({"CUDA_VISIBLE_DEVICES": "2,4"}, 1)
        self.assertEqual(parent["LBM_GPU_MAP"], "2,4")

    def test_zero_even_odd(self):
        for ranks, steps in ((1, 0), (2, 10), (4, 11)):
            result = self.parse(smoke_log(ranks, steps), steps, ranks)
            self.assertEqual(result["samples"], max(1, steps))
            self.assertEqual(result["initial"]["step"], 1 if steps else 0)
            self.assertEqual(result["final"]["time"], steps)

    def test_field_frames_at_exit(self):
        from T11_mpi_bitwise import read_field

        fd, writer = os.pipe()
        self.addCleanup(os.close, fd)
        self.addCleanup(os.close, writer)
        os.set_blocking(fd, False)
        process = Mock()
        process.poll.return_value = None
        args = fd, process, 3

        # Simulate a writer finishing immediately after select times out.
        def finish(*_):
            os.write(writer, b"abcaxxabc!")
            process.poll.return_value = 0
            return [], [], []

        with patch("select.select", side_effect=finish):
            size, digest, field, mismatch = read_field(*args, None, exit_error="short")
        self.assertEqual((size, field, mismatch), (3, b"abc", None))
        self.assertEqual(digest, hashlib.sha256(b"abc").hexdigest())
        self.assertEqual(
            read_field(*args, field, exit_error="short"),
            (3, hashlib.sha256(b"axx").hexdigest(), None, 1),
        )
        self.assertEqual(
            read_field(*args, None, capture_reference=False, exit_error="short"),
            (3, digest, None, None),
        )
        with self.assertRaisesRegex(RuntimeError, "short"):
            read_field(*args, None, exit_error="short")
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            read_field(*args, None, deadline=0, exit_error="short")

    def test_wall_fifo_closed_on_launch_failure(self):
        core = Path(__file__).resolve().parents[2] / "Tests/Core"
        with patch.object(sys, "path", [str(core), *sys.path]):
            from T13_wall_boundary import run_with_fields

        self.check_launch_failure(
            run_with_fields, ["solver"], self.path.parent, "0", 4, None
        )

    def check_launch_failure(self, run, *args, **kwargs):
        with (
            patch("os.set_blocking") as fifo,
            patch("subprocess.Popen", side_effect=FileNotFoundError) as start,
            self.assertRaises(FileNotFoundError),
        ):
            run(*args, **kwargs)
        with self.assertRaises(OSError):
            os.fstat(fifo.call_args.args[0])
        return start.call_args.kwargs["env"]

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,3"}, clear=True)
    def test_launchers_preserve_allocation(self):
        from T11_mpi_bitwise import run

        root = self.path.parent
        for n, expected in [(1, "5"), (2, "5,3")]:
            with patch("subprocess.run", side_effect=self.cuda_launch) as launch:
                compact.run(
                    Path("solver"),
                    root,
                    n,
                    "mpirun",
                    "",
                    Path("rank_gpu.py"),
                    frozenset(),
                    two_gpu=True,
                )
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], expected)
                self.assertEqual(env["LBM_GPU_MAP"], expected)
            env = self.check_launch_failure(
                run, Path("solver"), root, 0, n, None, root, two_gpu=True
            )
            self.assertEqual(
                env["CUDA_VISIBLE_DEVICES" if n == 1 else "LBM_GPU_MAP"], expected
            )

    @staticmethod
    def cuda_launch(cmd, **kwargs):
        kwargs["stdout"].write("Initializing CUDA...\n# solver_backend=cuda\n")
        return subprocess.CompletedProcess(cmd, 0)

    @patch.dict(os.environ, {}, clear=True)
    def test_portable_rank_defaults(self):
        from T11_mpi_bitwise import run

        with patch("subprocess.run", side_effect=self.cuda_launch):
            result = compact.run(
                Path("solver"),
                self.path.parent,
                2,
                "mpi",
                "--bind-to core",
                None,
                frozenset(),
            )
        self.assertEqual(result["visible_devices"], "0,1")
        self.assertEqual(
            result["command"][:5], ["mpi", "--bind-to", "core", "-np", "2"]
        )
        for ranks in (0, 5):
            with self.assertRaises(ValueError):
                run(Path("solver"), self.path.parent, 0, ranks, None, self.path.parent)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1", LBM_GPU_MAP="3,1")
    def test_cpu_launch_and_backend_mismatch(self):
        def launch(cmd, **kwargs):
            kwargs["stdout"].write("# solver_backend=cpu\n")
            return subprocess.CompletedProcess(cmd, 0)

        args = (
            Path("solver"),
            self.path.parent,
            2,
            "mpi",
            "",
            Path("rank_gpu.py"),
            frozenset(),
        )
        with patch("subprocess.run", side_effect=launch) as start:
            result = compact.run(*args, cpu=True)
            self.assertEqual(result["command"][:4], ["mpi", "-np", "2", "solver"])
            env = start.call_args.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertNotIn("LBM_GPU_MAP", env)
            with self.assertRaisesRegex(RuntimeError, "backend mismatch"):
                compact.run(*args)
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(RuntimeError, "backend mismatch"):
                compact.run(*args, cpu=True)
            with self.assertRaisesRegex(RuntimeError, "backend mismatch"):
                compact.run(*args)

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=True)
    def test_reject_ambiguous_backend(self):
        for tags in ([], ["cpu"], ["unknown"], ["cuda", "cpu"], ["cuda", "cuda"]):

            def launch(cmd, **kwargs):
                kwargs["stdout"].write("Initializing CUDA...\n")
                for tag in tags:
                    kwargs["stdout"].write(f"# solver_backend={tag}\n")
                return subprocess.CompletedProcess(cmd, 0)

            with self.subTest(tags=tags), patch("subprocess.run", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "backend mismatch"):
                    compact.run(
                        Path("solver"),
                        self.path.parent,
                        1,
                        "mpi",
                        "",
                        None,
                        frozenset(),
                    )

    def test_cpu_reference(self):
        meta = dict(preprocess_sha256="p", input_sha256="i", smagorinsky_cs=None)
        metrics = dict.fromkeys(("initial", "final"), {"max_ma": 0.01})

        def run(total=1.0, bits="12"):
            return {"metrics": metrics, "fields": {"0:0": [total, 1, 0, 1, bits, "34"]}}

        cpu = dict(meta, runs={"4:10": run()})
        cuda = dict(meta, backend="cuda", status="passed", binary_sha256="g")
        compare_backends(cpu, dict(cuda, runs={"1:10": run()}))
        self.assertTrue(cpu["cuda_comparisons"]["4:10"]["position_hashes_match"])
        for change in (
            {"runs": {}},
            {"runs": {"1:10": run(bits="13")}},
            {"runs": {"1:10": run(total=1.000001)}},
            {"status": "failed"},
            {"backend": "cpu"},
            {"smagorinsky_cs": 0.1},
        ):
            with self.assertRaises(ValueError):
                compare_backends(cpu, dict(cuda, **change))

    def test_model_identity(self):
        laminar = smoke_log(4, 10)
        closure = "CLOSURE v1 filter_width_ratio=1 (default) [h]\n"
        for cs in (0.0, 0.1):
            model = f"TURBULENCE model=smagorinsky cs={cs:.17g} wall=resolved\n"
            les = model + closure + laminar
            with self.subTest(cs=cs):
                self.assertEqual(self.parse(les, cs=cs), self.parse(laminar))
                with self.assertRaisesRegex(ValueError, "expected laminar"):
                    self.parse(les)
                for invalid in (
                    laminar,
                    model + laminar,
                    model + les,
                    les.replace(f"cs={cs:.17g}", "cs=0.12"),
                    les.replace("wall=resolved", "wall=spalding"),
                    les.replace("ratio=1", "ratio=2"),
                ):
                    with self.assertRaisesRegex(ValueError, "expected Smagorinsky"):
                        self.parse(invalid, cs=cs)

    def test_wrong_rank_count(self):
        with self.assertRaisesRegex(ValueError, "4 ranks"):
            self.parse(smoke_log(2, 10))

    def test_launcher_and_profile_tail(self):
        log = smoke_log(4, 10)
        self.assertEqual(self.parse(log + "Profiler elapsed: 0.1 s\n"), self.parse(log))
        with self.assertRaisesRegex(ValueError, "abnormal MPI termination"):
            self.parse(log + "node localhost exiting improperly.\n")

    def test_bad_metadata_or_sample(self):
        log = smoke_log(4, 10)
        for original, replacement in (
            ("4 MPI processes", "2 MPI processes"),
            ("ranks=4", "ranks=2"),
            ("ranks=4", "ranks=2 ranks=4"),
            ("64,64,64", "32,64,128"),
            ("dt=1", "dt=0.5"),
            ("dt=1", ""),
            ("step=1 time=1 ", "step=1.9 time=1 "),
            ("step=2 time=2 ", "step=1 time=1 "),
            ("time=3 ", "time=3.5 "),
            ("cells=262144", "cells=262143"),
            ("min_f=0.02", "min_f=nan"),
            ("min_f=0.02", "min_f=-1 min_f=0.02"),
            ("min_rho=0.99", ""),
            ("max_ma=0.034", ""),
            ("max_ma=0.034", "max_ma=nan"),
            ("max_ma=0.034", "max_ma=0"),
            ("max_ma=0.034", "max_ma=0.3"),
            ("completed step=10", "completed step=9"),
            ("completed step=10 time=10", "completed step=10 time=11"),
        ):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.parse(log.replace(original, replacement, 1))

    def test_missing_repeated_or_reordered_records(self):
        rows = smoke_log(4, 10).splitlines(keepends=True)
        for index in range(2, len(rows)):
            for count in (0, 2):
                changed = rows.copy()
                changed[index] *= count
                with (
                    self.subTest(index=index, count=count),
                    self.assertRaises(ValueError),
                ):
                    self.parse("".join(changed))
        for first, second in ((2, 4), (4, 5), (-4, -2), (-2, -1)):
            changed = rows.copy()
            changed[first], changed[second] = changed[second], changed[first]
            with (
                self.subTest(first=first, second=second),
                self.assertRaises(ValueError),
            ):
                self.parse("".join(changed))


class SmokeSummaries(unittest.TestCase):
    def setUp(self):
        self.rows = [
            f"FIELD_SUMMARY lev=0 comp={component} sum=-5e-06 norm2=3.5 "
            "min=-2 max=1 hash0=0 hash1=18446744073709551615"
            for component in range(25)
            if component not in (4, 5)
        ]

    def parse(self, rows):
        text = smoke_log(4, 10) + "\n".join(rows) + "\n"
        return compact.parse_summaries(Path("run.log"), text, SUMMARY_FIELDS)

    def test_preserve_components_statistics_and_hashes(self):
        fields = self.parse(self.rows)
        self.assertEqual(len(fields), 23)
        self.assertEqual(
            fields["0:24"], ["-5e-06", "3.5", "-2", "1", "0", "18446744073709551615"]
        )
        other = self.parse(reversed(self.rows))
        self.assertEqual(fields, other)
        other["0:6"][1] = "4.5"
        self.assertEqual(compact.max_numeric_difference(fields, other), 1)

    def test_missing_repeated_and_substituted_components(self):
        with self.assertRaisesRegex(RuntimeError, "missing FIELD_SUMMARY.*0:24"):
            self.parse(self.rows[:-1])
        with self.assertRaisesRegex(RuntimeError, "duplicate FIELD_SUMMARY 0:2 "):
            self.parse([self.rows[2], *self.rows])
        for label in ("lev=1 comp=24", "lev=0 comp=4", "lev=0 comp=5", "lev=0 comp=25"):
            bad = self.rows[-1].replace("lev=0 comp=24", label)
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(RuntimeError, "unexpected FIELD_SUMMARY"),
            ):
                self.parse([*self.rows[:-1], bad])

    def test_invalid_record_before_complete_set_is_not_ignored(self):
        for token, invalid in (
            ("sum=-5e-06", "sum=nan"),
            ("norm2=3.5", "norm2=1e500"),
            ("min=-2", "min=2"),
            ("norm2=3.5", "norm2=-3.5"),
            ("FIELD_SUMMARY", "garbled FIELD_SUMMARY"),
            ("hash0=0", "hash0=-1"),
            ("hash0=0", "hash0=18446744073709551616"),
            ("hash1=18446744073709551615", ""),
        ):
            bad = self.rows[2].replace(token, invalid)
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(
                    RuntimeError, r"(malformed|invalid) FIELD_SUMMARY.*run\.log:"
                ),
            ):
                self.parse([bad, *self.rows])


if __name__ == "__main__":
    unittest.main()
