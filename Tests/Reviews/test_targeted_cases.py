"""Verify target filtering and rank matrices using local stand-ins only."""

from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tests/Core"))
import T10_lifecycle_contract as lifecycle  # noqa: E402
import T18_halo_exchange as halo  # noqa: E402
import T17_final_state as final  # noqa: E402
import T19_mixed_boundary_package as mixed  # noqa: E402
import T23_face_boundaries as faces  # noqa: E402
import T75_checkpoint as checkpoint  # noqa: E402
import T82_probe_checkpoint as probes  # noqa: E402
import installed_cases  # noqa: E402
import smagorinsky_inputs as smag  # noqa: E402


class RestartLoads(unittest.TestCase):
    def test_vectors_and_sample_identity(self):
        line = "LBM_IBM_LOAD step=2 force=1,2,3 torque=4,5,6"
        self.assertEqual(checkpoint.loads(line), {2: (1, 2, 3, 4, 5, 6)})
        for bad in (
            line.replace(",3 torque=", " torque=3,"),
            line.replace("4,5,6", "4,inf,6"),
            line.replace("force=", "torque="),
            line + "\n" + line,
        ):
            with self.assertRaises(ValueError):
                checkpoint.loads(bad)


class TargetedCases(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,3,7,1"))
        os.environ.pop("LBM_GPU_MAP", None)
        self.launch = stack.enter_context(patch.object(subprocess, "run"))
        stack.enter_context(
            patch.object(subprocess, "Popen", side_effect=AssertionError)
        )

    def test_model_workers_keep_all_checks_and_private_outputs(self):
        def record(binary, folder, *args, error=None, device=None):
            if binary == "pre":
                (folder / "package").mkdir()
                return ""
            self.assertTrue((folder / "package").is_dir())
            if not error and smag.MODEL in args[1].read_text():
                identity = "TURBULENCE model=smagorinsky"
                if (
                    folder.parent.name == "RefinedSphere3D"
                    and smag.LES in args[1].read_text()
                ):
                    identity += " type_ii_tau=positive_molecular_v1"
                return identity
            return ""

        def exercise(count):
            with patch.object(smag, "invoke", side_effect=record) as invoke:
                smag.run("pre", "solve", self.work / str(count), gpus=count)
            calls = []
            owners = {}
            for call in invoke.call_args_list:
                binary, folder, *args = call.args
                if binary == "pre":
                    continue
                if isinstance(args[-1], Path):
                    args[-1] = args[-1].read_text()
                device = call.kwargs["device"]
                self.assertEqual(owners.setdefault(folder, device), device)
                calls.append((tuple(args), call.kwargs["error"]))
            self.assertEqual(len(invoke.call_args_list), 28)
            return calls, set(owners.values())

        for count in (1, 4):
            (self.work / str(count)).mkdir()
        serial, _ = exercise(1)
        concurrent, devices = exercise(4)
        self.assertCountEqual(serial, concurrent)
        self.assertEqual(devices, {"5", "3", "7", "1"})
        with patch.dict(os.environ, LBM_GPU_MAP="5,2"):
            with self.assertRaises(SystemExit):
                smag.run("pre", "solve", self.work, gpus=2)

    def test_model_worker_failure_is_not_lost(self):
        with patch.object(
            smag, "invoke", side_effect=[None] + [RuntimeError("bad check")] * 7
        ):
            with self.assertRaisesRegex(RuntimeError, "bad check"):
                smag.run("pre", "solve", self.work, ["invalid"], 2)

    def test_final_plane_does_not_allocate_probe_batch(self):
        work = self.work / "planes"
        errors = [
            "lbm3d.sample_plane_axis must be 0, 1, or 2.",
            "lbm3d.sample_plane_index lies outside the domain.",
            "lbm3d.sample_plane_position must lie inside the physical domain.",
        ]

        def execute(command, **kwargs):
            env = kwargs["env"]
            if "-np" in command:
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5,3,7,1")
                self.assertEqual(env["LBM_GPU_MAP"], "5,3,7,1")
                return subprocess.CompletedProcess(command, 0, "")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "5")
            return subprocess.CompletedProcess(command, 1, errors.pop(0))

        self.launch.side_effect = execute
        with patch.object(sys, "argv", ["T17", __file__, str(work), "--only", "plane"]):
            with patch.object(
                final,
                "plane_rows",
                return_value=[dict(j=8, rho=1, ux=0, uy=0, uz=0)] * 256,
            ):
                final.main()
        self.assertEqual(self.launch.call_count, 4)
        self.assertFalse((work / "batched_points.csv").exists())
        report = json.loads((work / "result.json").read_text())
        self.assertEqual(report["status"], "selected_passed")

    def test_thin_cases_keep_parity_ranks_and_rejections(self):
        work = self.work / "thin"

        def execute(cmd, **kwargs):
            if cmd[1].endswith("inputs") and kwargs.get("check"):
                package = Path(cmd[1]).parent / "package"
                package.mkdir()
                types = (
                    "2 3 4 4 0 0"
                    if package.parent.name == "open_far_field_two_cell_y"
                    else "0 0 4 4 5 5"
                )
                (package / "Header").write_text(
                    f"LBM3D_CASE_V25\nunits\n{types}\n0\n0 0 0\n"
                )
                (package / "Complete").write_text("LBM3D_CASE_V25\n")
                return subprocess.CompletedProcess(cmd, 0)
            return subprocess.CompletedProcess(
                cmd,
                1,
                "at least two distinct"
                if "single_cell" in cmd[1]
                else "at least two cells along x",
                "",
            )

        self.launch.side_effect = execute
        with (
            patch.object(
                sys, "argv", ["T19", __file__, __file__, str(work), "--only", "thin"]
            ),
            patch.object(
                mixed, "run", side_effect=lambda *a, **kw: ({}, bytearray())
            ) as runs,
            patch.object(mixed, "check_uniform", return_value=0.0),
        ):
            mixed.main()
        summary = json.loads((work / "result.json").read_text())
        self.assertTrue(summary["single_cell_far_field_rejected"])
        self.assertTrue(summary["single_cell_x_open_box_rejected"])
        self.assertEqual(runs.call_count, 36)
        self.assertEqual(
            [call.args[2:4] for call in runs.call_args_list],
            [(step, rank) for step in (0, 1, 2, 10) for rank in (1, 2, 4)] * 3,
        )

    def test_shared_face_scenario_only_runs_once(self):
        def prepare(command, cwd, **kwargs):
            package = cwd / "package"
            package.mkdir()
            (package / "Complete").write_text("LBM3D_CASE_V25")

        self.launch.side_effect = prepare
        for options, count, preflight, outlets in (
            ([], 11, True, [1, 2]),
            (["--only", "input"], 0, True, []),
            (["--only", "reflection"], 4, False, []),
            (["--only", "inlet", "--only", "far-field"], 11, False, [1, 2]),
        ):
            with (
                patch.object(sys, "argv", ["T23", __file__, __file__, *options]),
                patch.object(faces, "check_inlet_directions") as directions,
                patch.object(faces, "run", return_value=({}, b"")) as run,
                patch.object(faces, "check_inlet"),
                patch.object(faces, "outlet_after_two_steps", return_value=range(19)),
                patch.object(faces, "face_populations", return_value=range(19)) as read,
                patch.object(faces, "check_uniform"),
                patch.object(faces, "check_far_incoming"),
            ):
                faces.main()
                self.assertEqual(run.call_count, count * 9)
                self.assertEqual(
                    [call.args[2] for call in read.call_args_list], outlets
                )
                self.assertEqual(directions.called, preflight)

    def test_lifecycle_subset_union_and_allocation(self):
        def execute(command, stdout, **kwargs):
            mode = command[2].split("=")[1]
            message = lifecycle.CASES.get(mode, "")
            print("LAST_AA_STEP_REACHED", "LBM STEP 1 ends.", message, file=stdout)
            return subprocess.CompletedProcess(command, int(bool(message)))

        self.launch.side_effect = execute
        argv = ["T10", __file__, str(self.work / "run")]
        with (
            patch.object(sys, "argv", [*argv, "--only", "mpi"]),
            self.assertRaises(SystemExit),
        ):
            lifecycle.main()
        self.launch.assert_not_called()
        with patch.object(
            sys,
            "argv",
            [*argv, "--only", "control", "--only", "control", "--second-gpu", "3"],
        ):
            lifecycle.main()
        report = json.loads((self.work / "run/result.json").read_text())
        self.assertEqual(report["status"], "selected_passed")
        cases = report["cases"]
        self.assertEqual(len(cases), 13)
        self.assertTrue(
            {
                "step_limit",
                "restart_time_before",
                "restart_time_equal",
                "wall_restart_limit",
            }
            <= cases.keys()
        )
        self.assertEqual(self.launch.call_count, len(cases))

    def test_checkpoint_sections(self):
        self.assertEqual(
            checkpoint.selected_sections(None, False),
            {"model", "restart", "integrity"},
        )
        self.assertEqual(
            checkpoint.selected_sections(None, True),
            {"restart", "integrity"},
        )
        self.assertEqual(
            checkpoint.selected_sections(["restart", "restart", "model"], False),
            {"restart", "model"},
        )
        with self.assertRaises(ValueError):
            checkpoint.selected_sections(["model"], True)

    def test_checkpoint_selects_layout_and_checks_integrity(self):
        for options, expected in (
            ([], [False, True]),
            (["--only", "refined"], [True]),
            (["--core-only"], [False, True]),
            (["--core-only", "--only", "single"], [False]),
            (["--two-gpu"], [False, True]),
            (["--native-aa"], [False, True]),
        ):
            with (
                patch.object(sys, "argv", ["T75", __file__, __file__, *options]),
                patch.object(checkpoint, "check") as check,
            ):
                checkpoint.main()
                self.assertEqual([c.args[3] for c in check.call_args_list], expected)
                for call in check.call_args_list:
                    self.assertIn("integrity", call.kwargs["sections"])
                    self.assertEqual(call.kwargs["native_aa"], "--native-aa" in options)
                    self.assertEqual(call.kwargs["core_only"], "--core-only" in options)
                    self.assertEqual(call.kwargs["two_gpu"], "--two-gpu" in options)

    def test_checkpoint_compares_every_byte_and_record(self):
        rows = [("AA_0/Box_0", b"abc"), ("AA_1/Box_0", b"xyz")]

        def compare(left, right):
            with patch.object(
                checkpoint,
                "aa_records",
                side_effect=[iter_stream(left), iter_stream(right)],
            ):
                checkpoint.compare_checkpoints(self.work / "a", self.work / "b")

        def iter_stream(records):
            yield from records

        compare(rows, rows)
        for other in [
            [],
            rows[:1],
            rows + [("extra", b"a")],
            [rows[0], ("AA_1/Box_0", b"xyZ")],
            [rows[0], ("AA_1/Box_1", b"xyz")],
        ]:
            with self.subTest(other=other), self.assertRaises(AssertionError):
                compare(rows, other)
        with self.assertRaises(AssertionError):
            compare([], [])

    def test_installed_package_hash_is_bounded_and_ordered(self):
        class Rows:
            nbytes = 3 * (1 << 19)

            def __len__(self):
                return 3

            def __getitem__(self, key):
                if key.stop - key.start > 2:
                    raise AssertionError("Read beyond the batch size")
                return b"abc"[key]

        self.assertEqual(
            installed_cases.dataset_digest(Rows()), hashlib.sha256(b"abc").hexdigest()
        )

    def test_control_only_keeps_preflight_and_run_failures(self):
        def execute(command, cwd, **kwargs):
            if "-np" not in command:
                return subprocess.CompletedProcess(command, 0)
            inputs = (cwd / "test.inputs").read_text()
            reason = (
                "relaxation time" if "1e-30" in inputs else "overflow the finest-level"
            )
            return subprocess.CompletedProcess(command, 1, reason)

        self.launch.side_effect = execute
        with patch.object(
            sys, "argv", ["T82", __file__, __file__, "--only", "control"]
        ):
            probes.main()
        commands = [call.args[0] for call in self.launch.call_args_list]
        self.assertEqual(len(commands), 5)
        self.assertEqual(
            [cmd[-2] for cmd in commands[1:]], ["--check-config", "--config"] * 2
        )

    def test_reject_outside_allocation_before_launch(self):
        for driver, options in ((lifecycle, ["--gpu", "0"]), (halo, [])):
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="5,3"),
                patch.object(
                    sys, "argv", ["check", __file__, str(self.work / "run"), *options]
                ),
                self.assertRaises(SystemExit),
            ):
                driver.main()
            self.launch.assert_not_called()
            self.assertFalse((self.work / "run").exists())

    def test_channel_install_keeps_both_initial_conditions(self):
        for name, chain in (
            ("h35.inputs", "Re5200"),
            ("reverse.inputs", "Re5200/reverse"),
        ):
            for path in (self.work / "W22" / name, self.work / chain / "pre.inputs"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
        installed_cases.check_channel_inputs(self.work)
        path.write_text("h35.inputs")
        with self.assertRaises(AssertionError):
            installed_cases.check_channel_inputs(self.work)

    def test_fixed_stl_keeps_both_inputs(self):
        (self.work / "FixedSTL").mkdir()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "installed",
                    __file__,
                    __file__,
                    str(self.work),
                    "--reference",
                    __file__,
                    __file__,
                    "--only",
                    "FixedSTL",
                ],
            ),
            patch.object(installed_cases, "check") as check,
        ):
            installed_cases.main()
        self.assertEqual(
            [call.args[3] for call in check.call_args_list], ["FixedSTL"] * 2
        )
        self.assertEqual(check.call_args_list[0].args[-1], "external.inputs")
        self.assertEqual(check.call_args_list[1].args[-2].name, "native.inputs")
