"""Exercise user_config target selection without launching MPI or a solver."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from Tests.Core import user_config


class UserConfigSelectionTest(unittest.TestCase):
    def test_launch_isolation_and_rank_selection(self):
        env = {"CUDA_VISIBLE_DEVICES": "3,1", "LBM_GPU_MAP": "1,3"}
        prefix, child = user_config.launch_prefix(env, 1, gpu=True)
        self.assertEqual(prefix, [])
        self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(child["LBM_GPU_MAP"], "1")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3,1")
        prefix, child = user_config.launch_prefix(env, 2, gpu=True, unbound=True)
        self.assertEqual(prefix[:5], ["mpirun", "--bind-to", "none", "-np", "2"])
        self.assertEqual(Path(prefix[-1]).name, "rank_gpu.py")
        self.assertEqual(child, env)
        self.assertEqual(user_config.launch_prefix({}, 1, gpu=False), ([], {}))
        with self.assertRaises(SystemExit):
            user_config.launch_prefix(env, 4, gpu=True)

    def exercise(self, *targets, two_gpu=False):
        """Record launches and supply only the declared output of each fixture."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name) / "case"
        shutil.copytree(user_config.ROOT / "Examples/UniformFlow", work)
        calls = []
        slice_ranks = []

        def launch(binary, name, ranks=1, check=True, error=None):
            text = (work / name).read_text()
            calls.append((binary, name, ranks, check, error))
            if error:
                # Mirror the context supplied by the real parser. The MPI
                # regression independently checks error text and publication.
                partial = work / "centerline.csv.partial"
                return f"{error}\n{text}\n{partial.name if partial.exists() else ''}"
            if check:
                return "# default_write_driver=mpio"
            if binary == "preprocess":
                self.assertEqual(name, "preprocess.inputs")
                package = work / "package"
                package.mkdir()
                (package / "Header").write_text("LBM3D_CASE_V24\n")
                (package / "Complete").touch()
            elif name == "test.inputs":
                (work / f"centerline-{ranks}.csv").write_text(
                    "coarse_step,rho,ux,uy,uz\n"
                    + "".join(f"{step},1,0.02,0,0\n" * 3 for step in range(10, 101, 10))
                )
                (work / f"exaflow-solve-{ranks}.inputs").write_text(
                    "# completed step=105"
                )
                return "completed step=105 stop=max_steps"
            elif name == "restart.inputs":
                self.assertIn("restart.path = state_100", text)
                self.assertTrue((work / "state_100/Complete").exists())
                (work / "continuation_150").mkdir()
                (work / "continuation_150/Complete").touch()
                (work / "centerline-resumed.csv").write_text(
                    "coarse_step\n"
                    + "".join(f"{step}\n" * 3 for step in range(110, 151, 10))
                )
                return "completed step=150"
            else:
                self.assertEqual(name, "resume.inputs")
                if "restart.path = state_1\nrun.stop_simulation_time = 1\n" in text:
                    return "LBM_RESTART path=state_1 step=1\n# completed step=1 stop=stop_time"
                if "plane.output = resumed_slice" in text:
                    slice_ranks.append(ranks)
                    self.assertIn("restart.path = state_1\nrun.max_steps = 9", text)
                    self.assertIn("log.metrics_interval_steps = 2", text)
                    self.assertIn("series.interval_steps = 4", text)
                    self.assertTrue((work / "state_1/Complete").exists())
                    root = ET.Element("Xdmf")
                    series = ET.SubElement(ET.SubElement(root, "Domain"), "Grid")
                    log = []
                    for step in (1, 4, 8, 9):
                        grid = ET.SubElement(series, "Grid")
                        ET.SubElement(grid, "Time", Value=str(step))
                        for field in ("rho", "velocity"):
                            attr = ET.SubElement(grid, "Attribute", Name=field)
                            item = ET.SubElement(attr, "DataItem")
                            item.text = f"resumed_slice.h5:/Step_{step}/{field}"
                        log.append(f"LBM_SERIES coarse_step={step} time={step}")
                    ET.ElementTree(root).write(work / "resumed_slice.xdmf")
                    (work / "resumed_slice.h5").write_bytes(b"stub")
                    for step in (2, 4, 6, 8, 9):
                        log.append(f"LBM_METRICS step={step} time={step}")
                    return "\n".join(log)
                if "checkpoint.prefix = state" in text:
                    end = text.split("run.max_steps = ")[1].splitlines()[0]
                    folder = work / f"state_{end}"
                    (folder / "AA_0").mkdir(parents=True)
                    (folder / "AA_0/State.h5").touch()
                    (folder / "Complete").touch()
                else:
                    self.assertIn("run.mapping = weighted_sfc", text)
                    return "LBM_RESTART path=state_1 step=1\ncompleted step=3"

        with patch.object(user_config.subprocess, "run", side_effect=AssertionError):
            user_config.check_uniform(
                work, launch, "preprocess", "solve", set(targets), two_gpu=two_gpu
            )
        self.assertEqual(slice_ranks, [2] if "restart" in targets else [])
        return calls

    def test_continuation_skips_backend_and_preserves_rank_change(self):
        calls = self.exercise("continuation")
        self.assertEqual(
            calls,
            [
                ("preprocess", "preprocess.inputs", 2, False, None),
                ("solve", "resume.inputs", 2, False, None),
                ("solve", "restart.inputs", 1, True, None),
                ("solve", "restart.inputs", 1, False, None),
            ],
        )

    def test_restart_includes_continuation_once(self):
        calls = self.exercise("restart")
        self.assertEqual(self.exercise("restart", "continuation"), calls)
        # Preserve all original launches plus the two wall-limit collisions,
        # each rejected both during preflight and on normal startup.
        self.assertEqual(len(calls), 29 + 4 + 4 + 1)  # One sparse slice restart.
        self.assertEqual(self.exercise("restart", "restart-time"), calls)
        self.assertEqual(calls[:7], self.exercise("restart-time"))
        errors = [call[-1] for call in calls if call[-1]]
        self.assertEqual(len(errors), 18 + 4 + 2)
        self.assertEqual(errors[:2], ["stop_time precedes restart time."] * 2)
        for target in ("busy_1", "state_2"):
            matches = [
                (ranks, check)
                for _, _, ranks, check, error in calls
                if error == f"protected): {target}"
            ]
            self.assertEqual(
                matches, [(2, True), (2, False)] * (2 if target == "busy_1" else 1)
            )
        # Unknown global and checkpoint driver names must be rejected.
        self.assertEqual(errors.count("select auto, mpio or subfiling"), 2)
        self.assertEqual(calls[-1], ("solve", "restart.inputs", 1, False, None))

    def test_two_gpu_probe_records_match_selected_runs(self):
        calls = self.exercise("probes", two_gpu=True)
        self.assertEqual(
            [
                r
                for _, name, r, check, _ in calls
                if name == "test.inputs" and not check
            ],
            [1, 2],
        )

    def test_probe_group_shares_package_without_losing_ranks(self):
        calls = self.exercise("probes", "continuation")
        self.assertEqual(sum(binary == "preprocess" for binary, *_ in calls), 1)
        ranks = [
            rank
            for _, name, rank, check, _ in calls
            if name == "test.inputs" and not check
        ]
        self.assertEqual(ranks, [1, 2, 4])
        self.assertEqual(
            [
                (rank, check)
                for _, _, rank, check, error in calls
                if error == "Diagnostic outputs overlap"
            ],
            [(2, True), (2, False)] * 2,
        )
        self.assertEqual(calls[-1], ("solve", "restart.inputs", 1, False, None))

    def test_cli_coalesces_duplicates_and_labels_partial_coverage(self):
        options = ["--only", "fields", "--only", "probe-fault", "--only", "fields"]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["test", __file__, __file__, *options]),
            patch.object(user_config, "check_uniform") as uniform,
            patch.object(user_config.subprocess, "run", side_effect=AssertionError),
            redirect_stdout(output),
        ):
            user_config.main()
        uniform.assert_called_once()
        self.assertEqual(uniform.call_args.args[-1], {"fields", "probe-fault"})
        self.assertEqual(
            output.getvalue(), "USER_CONFIG_SELECTED_PASS targets=fields,probe-fault\n"
        )

    def test_unknown_target_exits_before_launch(self):
        with (
            patch.object(sys, "argv", ["test", __file__, __file__, "--only", "typo"]),
            patch.object(user_config.subprocess, "run", side_effect=AssertionError),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            user_config.main()
        self.assertEqual(error.exception.code, 2)
