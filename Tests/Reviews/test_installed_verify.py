"""Failure propagation and rank/phase coverage without MPI hardware."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "Tools/verification/exaflow_verify.py"
SPEC = importlib.util.spec_from_file_location("exaflow_verify", SCRIPT)
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)

PACKAGE_HEADER = "LBM3D_CASE_V24\nsphere metadata\n"


class VerificationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "results"
        for program in (
            "bin/exaflow",
            "bin/exaflow_preprocess",
            "verification/bin/exaflow",
            "verification/bin/lbm3d_compare_state",
        ):
            path = self.root / program
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def execute(self, name, launch_config=None):
        args = verify.argparse.Namespace(
            output=self.out,
            case=name,
            grid=128,
            repeats=1,
            resource_isolation=None,
            isolation_evidence=None,
            launch_config=launch_config,
        )
        verify.execute(self.root, args)

    def result(self):
        return json.loads((self.out / "summary.json").read_text())

    def test_reuse_rejected(self):
        self.out.mkdir()
        report = self.out / "summary.json"
        report.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.execute("duct")
        self.assertEqual(report.read_text(), "keep")

    def test_nonzero_after_success_and_false_success(self):
        def launch(command, work, log, env):
            path = work / "duct"
            path.mkdir()
            verify.save(path / "result.json", {"status": "passed"})
            raise subprocess.CalledProcessError(6, command)

        with (
            patch.object(verify, "run", launch),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            self.execute("duct")
        self.assertEqual(self.result()["status"], "failed")
        self.assertEqual(self.result()["cases"]["duct"]["status"], "failed")

        def report_failure(command, work, log, env):
            path = work / "tgv"
            path.mkdir()
            verify.save(path / "result.json", {"status": "failed"})

        self.out = self.root / "other"
        with patch.object(verify, "run", report_failure), self.assertRaises(ValueError):
            self.execute("tgv")
        self.assertEqual(self.result()["status"], "failed")

    def replay(self, case, result, launch_config=None):
        def launch(command, work, log, env):
            if case == "scaling":
                self.assertIn(self.root / "verification/bin/exaflow", command)
                if launch_config:
                    self.assertEqual(
                        command[command.index("--launch-config") + 1],
                        launch_config.resolve(),
                    )
            path = work / case
            path.mkdir()
            verify.save(path / "result.json", result)

        with patch.object(verify, "run", launch):
            self.execute(case, launch_config)

    def reject(self, case, result):
        with self.assertRaises(ValueError):
            self.replay(case, result)
        report = self.result()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["cases"][case]["status"], "failed")
        self.out = self.out.with_name(self.out.name + "-next")

    def test_truncated_status_and_wrong_programs(self):
        for result in (None, [], {"status": "passed"}):
            self.reject("tgv", result)
        checksum = verify.sha256(self.root / "bin/exaflow")
        result = {
            "status": "passed",
            "binary_sha256": checksum,
            "preprocess_sha256": checksum,
            "runs": {
                f"{r}:{s}": {"metrics": {"samples": s}}
                for r in (1, 2, 4)
                for s in (10, 11)
            },
            "comparisons": {
                f"{r}:{s}": {"position_hashes_match": True}
                for r in (2, 4)
                for s in (10, 11)
            },
        }
        self.reject("tgv", result)
        result["runs"]["1:0"] = {"metrics": {}}
        self.reject("tgv", result)
        result["runs"]["1:0"]["metrics"]["samples"] = 1
        self.reject("tgv", dict(result, comparisons={}))
        self.reject("tgv", dict(result, binary_sha256="other"))
        self.reject("tgv", dict(result, preprocess_sha256="other"))
        self.replay("tgv", result)
        self.assertEqual(self.result()["status"], "passed")

    def test_duct_requires_grid_and_rank_coverage(self):
        checksum = verify.sha256(self.root / "bin/exaflow")
        result = {
            "status": "passed",
            "binary_sha256": checksum,
            "preprocess_sha256": checksum,
            "runs": {f"n{n}_r1": {"metrics": {"nx": n}} for n in (16, 32, 64)},
            "convergence": {
                key: {"orders": [2, 2]}
                for key in ("relative_l2", "steady_relative_l2", "speed_relative_l2")
            },
        }
        self.reject("duct", result)
        result["runs"].update(
            n32_r2={"metrics": {"nx": 32}}, n32_r4={"metrics": {"nx": 32}}
        )
        self.reject("duct", dict(result, convergence=[]))
        self.replay("duct", result)
        self.assertEqual(self.result()["status"], "passed")

    def test_timing_keeps_eligibility_separate(self):
        result = {
            "status": "passed",
            "solver_sha256": verify.sha256(self.root / "verification/bin/exaflow"),
            "preprocess_sha256": verify.sha256(self.root / "bin/exaflow_preprocess"),
            "performance_eligible": False,
            "mpi_options": "",
            "resource_isolation": "unconfirmed",
            "isolation_evidence": "",
            "repeats": 1,
            "warmup_steps": 10,
            "timed_steps": 20,
            "modes": {
                mode: {
                    "grid_size": 128,
                    "runs": [
                        {"gpus": r, "repeat": 1, "sec_per_step": 0.001}
                        for r in (1, 2, 4)
                    ],
                }
                for mode in ("strong", "weak")
            },
        }
        for field, value in (
            ("performance_eligible", "false"),
            ("performance_eligible", True),
            ("solver_sha256", "other"),
            ("repeats", 3),
            ("warmup_steps", 0),
            ("timed_steps", 25),
            ("modes", {"strong": result["modes"]["strong"]}),
        ):
            self.reject("scaling", {**result, field: value})
        runs = result["modes"]["weak"]["runs"]
        runs.append(runs[0])
        self.reject("scaling", result)
        runs.pop()
        runs[0]["sec_per_step"] = 0
        self.reject("scaling", result)
        runs[0]["sec_per_step"] = 0.001
        self.replay("scaling", result)
        self.assertEqual(self.result()["status"], "passed")
        self.assertFalse(self.result()["cases"]["scaling"]["performance_eligible"])
        profile = SCRIPT.parents[2] / "Benchmarks/SquareDuctScaling/workstation.json"
        launch = json.loads(profile.read_text())
        self.out = self.root / "wrong-mpi"
        with self.assertRaisesRegex(ValueError, "mpi_options"):
            self.replay("scaling", {**result, **launch, "mpi_options": ""}, profile)
        self.out = self.root / "ucx"
        self.replay("scaling", {**result, **launch}, profile)
        self.assertEqual(
            self.result()["cases"]["scaling"]["mpi_options"], launch["mpi_options"]
        )

    @staticmethod
    def snapshot(path, step, ranks, bad_clock=False, replace=None):
        content = (
            f"LBM3D_RESTART_HDF5_2 {step} 4 mpio storage=1\n"
            + "".join(f"{ranks * 10 + level}\n" for level in range(4))
            + "".join(
                f"{level} {(step << level) + int(bad_clock and level == 3)}\n"
                for level in range(4)
            )
            + "D3Q19 BGK EQ3 AA dimensionless coarse_fine=chen2006_v1 static=11\n"
            + "dt 0 1\ndt 1 0.5\ndt 2 0.25\ndt 3 0.125\n"
            + PACKAGE_HEADER
        )
        if replace:
            content = content.replace(*replace)
        content = content.encode()
        (path / "Header").write_bytes(content)
        (path / "Complete").write_text(
            f"LBM3D_RESTART_HDF5_2 {verify.header_checksum(content)}\n"
        )

    def run_sphere(self, restart):
        template = self.root / "share/exaflow/RefinedSphere3D"
        template.mkdir(parents=True)
        (template / "run.inputs").write_text(
            "package.directory = package\nplane.output = center\n"
        )
        pairs = []

        def launch(command, work, log, env):
            if command[0] != "mpirun":
                pairs.append(command[2].relative_to(work).as_posix())
                level = int(command[2].parent.name[-1])
                ranks = int(command[2].relative_to(work).parts[0][1:])
                self.assertEqual(
                    command[3:], [str(10 + level), str(ranks * 10 + level)]
                )
            elif command[-2:] == ["--config", "preprocess.inputs"]:
                (work / "package").mkdir()
                (work / "package/Header").write_text(PACKAGE_HEADER)
            elif command[-2:] == ["--config", "run.inputs"]:
                (work / "center.xdmf").touch()
                for step in (1, 2):
                    path = work / f"state_{step}"
                    path.mkdir()
                    self.snapshot(path, step, int(work.name[1:]))
            elif command[-1] not in ("run.inputs", "preprocess.inputs"):
                self.assertEqual(command[:3], ["mpirun", "-np", "1"])
                self.assertEqual(
                    command[-3:-1], [self.root / "bin/exaflow", "--check-config"]
                )
                inputs = (work / command[-1]).read_text()
                self.assertIn("package.directory = ../package\n", inputs)
                self.assertNotIn("checkpoint.prefix", inputs)
                self.assertFalse((work / "center.xdmf").exists())
                path = inputs.split("restart.path = ")[1].strip()
                self.assertTrue((work / path / "Header").is_file())
                restart(command, path, log)

        with patch.object(verify, "run", launch):
            self.execute("sphere")
        return pairs

    @staticmethod
    def diagnostics(path):
        step = path[-1]
        return (
            f"LBM_RESTART path={path} step={step} driver=mpio\n"
            f"# plan mapping=automatic coarse_fine=chen2006_v1 restart={path} "
            f"restart_step={step} read_driver=mpio\n# CONFIG_OK solve\n"
        )

    def test_all_levels_and_phases(self):
        paths = []

        def preflight(command, path, log):
            paths.append(path)
            log.write(self.diagnostics(path))

        pairs = self.run_sphere(preflight)
        self.assertCountEqual(
            paths, [f"../r{r}/state_{s}" for r in (1, 2, 4) for s in (1, 2)]
        )
        expected = {
            f"r{ranks}/state_{step}/AA_{level}/State.h5"
            for ranks in (2, 4)
            for step in (1, 2)
            for level in range(4)
        }
        self.assertCountEqual(pairs, expected)
        self.assertFalse(list(self.out.rglob("state_*")))
        report = json.loads((self.out / "sphere/result.json").read_text())
        report["restart_preflights"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete sphere restart"):
            verify.check_result("sphere", report, {}, None)

    def test_reader_rejection_beats_success_diagnostics(self):
        def reject(command, path, log):
            log.write(self.diagnostics(path))
            if path == "../r4/state_2":
                raise subprocess.CalledProcessError(7, command)

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_sphere(reject)
        self.assertEqual(self.result()["cases"]["sphere"]["status"], "failed")
        self.assertFalse((self.out / "sphere/result.json").exists())

    def test_zero_exit_requires_current_restart_diagnostics(self):
        path = "../r1/state_1"
        good = self.diagnostics(path)
        for message in (
            "",
            good.replace("r1/", "r2/"),
            good.replace("step=1", "step=2"),
            good.replace("driver=mpio", "driver=retired"),
            good.replace("coarse_fine=chen2006_v1", "coarse_fine=previous"),
            good.replace("restart_step=1", "restart_step=1 restart_step=2"),
            good.replace("# CONFIG_OK solve", ""),
            good + good,
        ):
            with self.subTest(message=message), tempfile.TemporaryFile("w+") as log:
                log.write(good)
                with (
                    patch.object(
                        verify, "run", side_effect=lambda *args: log.write(message)
                    ),
                    self.assertRaisesRegex(ValueError, "restart diagnostics"),
                ):
                    verify.check_restart([], self.root, "", 1, 1, log, {})

    def test_wrong_checkpoint_phase_rejected(self):
        self.snapshot(self.root, 2, 1)
        with self.assertRaises(ValueError):
            verify.check_snapshot(self.root, 1, PACKAGE_HEADER)
        self.snapshot(self.root, 1, 1, bad_clock=True)
        with self.assertRaises(ValueError):
            verify.check_snapshot(self.root, 1, PACKAGE_HEADER)

    def test_retired_checkpoint_driver_always_rejected(self):
        self.snapshot(self.root, 1, 1, replace=("mpio storage=1", "subfiling"))
        with self.assertRaises(ValueError):
            verify.check_snapshot(self.root, 1, PACKAGE_HEADER, driver="subfiling")
        with self.assertRaises(ValueError):
            verify.check_snapshot(self.root, 1, PACKAGE_HEADER)

    def test_wrong_metadata_rejected_with_recomputed_marker(self):
        for change in (
            ("mpio storage=1", "mpio"),
            ("mpio storage=1", "mpio storage=2"),
            ("coarse_fine=chen2006_v1", ""),
            ("coarse_fine=chen2006_v1", "coarse_fine=chen2006_v2"),
            ("static=11", "coarse_fine=previous static=11"),
            ("dt 3 0.125", "dt 3 0.25"),
            ("dt 1 0.5\n", ""),
            (PACKAGE_HEADER, ""),
            (PACKAGE_HEADER, PACKAGE_HEADER.rstrip()),
            ("sphere metadata", "other geometry"),
        ):
            with self.subTest(change=change):
                self.snapshot(self.root, 1, 1, replace=change)
                with self.assertRaises(ValueError):
                    verify.check_snapshot(self.root, 1, PACKAGE_HEADER)

    def test_stale_marker_rejected(self):
        self.snapshot(self.root, 1, 1)
        with (self.root / "Header").open("ab") as stream:
            stream.write(b"extra metadata\n")
        with self.assertRaises(ValueError):
            verify.check_snapshot(self.root, 1, PACKAGE_HEADER)
