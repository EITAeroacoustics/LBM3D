"""Check timing and mapping comparisons with an existing T16 report."""

import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from Benchmarks.TGV3D.rank_gpu import assigned_device, checked_affinity, local_core
from Benchmarks.SquareDuctScaling.T16_square_duct_scaling import (
    HERE,
    Launch,
    RANK_WRAPPER,
    check_duct_work,
    check_slab_halo,
    device_placement,
    grid_boxes,
    grid_options,
    make_inputs,
    performance_eligible,
    pure_step_timing,
    reflecting_work,
    run_command,
    run_mode,
    sha256,
    solver_mapping,
    timing_summary,
)

from Benchmarks.SquareDuctScaling.compare_scaling import (
    check_device_placement,
    check_windows,
    check_workstation,
    compare,
    verify_files,
)


class ScalingSetupTest(unittest.TestCase):
    @staticmethod
    def fake_duct_command(command, *, cwd, stdout, **kwargs):
        ranks = int(command[command.index("-n") + 1])
        solver = command[-1].endswith("run.inputs")
        stage = "solve" if solver else "preprocess"
        print(
            f'# exaflow test stage={stage} ranks={ranks} input={command[-1]} cwd="{cwd}"',
            file=stdout,
        )
        if not solver:
            (cwd / "package").mkdir()
            (cwd / "package/Header").write_text(
                "".join(f"((0,{y},0) (7,{y + 7},7) (0,0,0))\n" for y in range(0, 32, 8))
            )
            print(
                Path(command[-1]).read_text(),
                "CASE PACKAGE written=package",
                sep="\n",
                file=stdout,
            )
        else:
            print(
                "turbulence.model = laminar\nwall.model = resolved\nCASE PACKAGE mapping=weighted_sfc",
                f"LBM_RUN package=package ranks={ranks} boxes=4 cells=8,32,8",
                sep="\n",
                file=stdout,
            )
            per_rank = 4 // ranks
            for rank in range(ranks):
                ids = ",".join(str(rank * per_rank + i) for i in range(per_rank))
                print(
                    f"CASE_MAPPING rank={rank} boxes={per_rank} cells={512 * per_rank} box_ids={ids}",
                    file=stdout,
                )
                print(
                    f"LBM_PROFILE_DEVICE rank={rank} device_id=0 visible_devices={rank} hardware=node|GPU uuid={rank + 1:032x}",
                    file=stdout,
                )
                print(
                    f"LBM_REFLECTING_PLAN rank={rank} cells={224 * per_rank} groups={2 * per_rank} group_size=128",
                    file=stdout,
                )
            halo = 576 if ranks > 1 else 0
            print(
                f"LBM_HALO_EXCHANGE active=1 pattern=aa rank0_local_values=0/0 rank0_send_values={halo}/0 rank0_recv_values={halo}/0",
                file=stdout,
            )
            print(
                "LBM_TIMING_START step=10\nLBM_SINGLE_LEVEL_TIMING steps=20 elapsed_max_s=0.2 sec_per_step=0.01\nCASE PACKAGE completed step=30 time=1",
                file=stdout,
            )
        print("AMReX (26.11) finalized", file=stdout)
        return subprocess.CompletedProcess(command, 0)

    def test_launch_records_exit_before_rejecting_teardown(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = root / "preprocess-1ranks.log"

            def fail(command, *, stdout, **kwargs):
                print("AMReX (26.11) finalized\nexiting improperly", file=stdout)
                return subprocess.CompletedProcess(command, status)

            for status, error in ((0, ValueError), (1, RuntimeError)):
                with patch("subprocess.run", fail), self.assertRaises(error):
                    run_command(["mpirun"], log, {}, root)
                lines = (root / "commands.jsonl").read_text().splitlines()
                self.assertEqual(json.loads(lines[-1])["exit_code"], status)

    def test_relocated_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = argparse.Namespace(
                grid_config=HERE / "grids.json",
                grid=8,
                strong_y_factor=4,
                max_grid_size=8,
                max_grid_size_xz=8,
                repeats=3,
                preprocess="exaflow_preprocess",
                solver="exaflow",
                run_root=root,
            )
            launch = Launch(**json.loads((HERE / "workstation.json").read_text()))
            with (
                patch("subprocess.run", self.fake_duct_command),
                patch.dict(os.environ, {}, clear=True),
                patch("sys.stdout"),
            ):
                mode = run_mode(args, "strong", root, launch)
            report = dict(**asdict(launch), modes={"strong": mode})
            moved = root / "moved"
            moved.mkdir()
            (root / "strong").rename(moved / "strong")
            verify_files(report, moved)
            path = moved / "strong/4gpu-r1/run.log"
            text = path.read_text()
            four = next(run for run in mode["runs"] if run["gpus"] == 4)
            pre = moved / "strong/preprocess-1ranks.log"
            for target in (pre, path):
                original = target.read_text()
                for message in (
                    "finwait timeout fired",
                    "exiting improperly",
                    "TERMINATED WITHOUT SYNC",
                ):
                    target.write_text(original + message + "\n")
                    with (
                        self.subTest(stage=target.name, message=message),
                        patch.dict(four, log_sha256=sha256(path)),
                        self.assertRaisesRegex(ValueError, "MPI exit"),
                    ):
                        verify_files(report, moved)
                target.write_text(original)
            published = pre.read_text()
            pre.write_text(published.replace("finalized", "unfinished"))
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                verify_files(report, moved)
            pre.write_text(published)
            for changed, reason in (
                (text.replace("cells=512", "cells=511", 1), "cell count"),
                (text.replace("box_ids=1", "box_ids=0"), "more than once"),
                (text.replace("rank=1 boxes", "rank=0 boxes", 1), "rank-to-box"),
                (text.replace("boxes=4 cells", "boxes=5 cells"), "incomplete"),
                (
                    text.replace("box_ids=0", "box_ids=x")
                    .replace("box_ids=1", "box_ids=0")
                    .replace("box_ids=x", "box_ids=1"),
                    "mapping changed",
                ),
            ):
                path.write_text(changed)
                with (
                    self.subTest(reason=reason),
                    patch.dict(four, log_sha256=sha256(path)),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    verify_files(report, moved)
            path.write_text(text)
            run = mode["runs"][0]
            with patch.dict(run, elapsed_max_s=0.4, sec_per_step=0.02):
                with self.assertRaisesRegex(ValueError, "timing"):
                    verify_files(report, moved)
            with patch.dict(mode["device_placement"]["1"][0], host="other"):
                with self.assertRaisesRegex(ValueError, "device"):
                    verify_files(report, moved)
            with patch.dict(mode, grid_size=16):
                with self.assertRaisesRegex(ValueError, "grid mismatch"):
                    verify_files(report, moved)
            with patch.dict(report, mpirun="srun"):
                with self.assertRaisesRegex(ValueError, "command"):
                    verify_files(report, moved)
            with patch.dict(report["gpu_maps"], {"1": "2"}):
                with self.assertRaisesRegex(ValueError, "command"):
                    verify_files(report, moved)
            for name, reason in (
                ("1gpu-r1/run.log", "log_sha256"),
                ("inputs-1gpu/run.inputs", "input_sha256"),
                ("inputs-4gpu/preprocess.inputs", "input_sha256"),
                ("commands.jsonl", "command"),
            ):
                path = moved / "strong" / name
                original = path.read_text()
                edited = (
                    original.replace('"exit_code": 0', '"exit_code": 1', 1)
                    if name == "commands.jsonl"
                    else original + "\n"
                )
                path.write_text(edited)
                with (
                    self.subTest(path=name),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    verify_files(report, moved)
                path.write_text(original)

    def test_scheduler_keeps_its_mask_and_launcher(self):
        launch = Launch(mpirun="srun", mpi_options="--cpu-bind=cores")
        for ranks in (1, 2, 4):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-xyz"}):
                cmd, env = launch.command(ranks, solver=True)
                self.assertEqual(cmd, ["srun", "--cpu-bind=cores", "-n", str(ranks)])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-xyz")
                self.assertNotIn("LBM_GPU_MAP", env)
        with patch.dict(os.environ, {}, clear=True):
            cmd, env = Launch().command(4, solver=True)
            self.assertEqual(cmd, ["mpirun", "-n", "4"])
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)

    def test_workstation_baseline(self):
        self.check_baseline("exaflow_core_20261215")

    def test_v24_workstation_baseline(self):
        self.check_baseline("v24_4329fc5f")
        root = Path(__file__).parent
        before, after = (
            json.loads((root / folder / "256.json").read_text())
            for folder in ("exaflow_core_20261215", "v24_4329fc5f")
        )
        with self.assertRaisesRegex(ValueError, "different preprocess_sha256"):
            compare(before, after)

    def check_baseline(self, folder):
        directory = Path(__file__).parent / folder
        identities = set()
        for grid in (128, 256, 512):
            with self.subTest(grid=grid):
                report = json.loads((directory / f"{grid}.json").read_text())
                self.assertTrue(performance_eligible(report))
                check_workstation(report)
                self.assertEqual(report["warmup_steps"], 10)
                self.assertEqual(report["timed_steps"], 20)
                self.assertEqual(report["repeats"], 3)
                identities.add((report["preprocess_sha256"], report["solver_sha256"]))
                for name, mode in report["modes"].items():
                    self.assertEqual(mode["grid_size"], grid)
                    check_windows(mode, name)
                    check_device_placement(mode, name)
        self.assertEqual(len(identities), 1)

    def test_archived_workstation_windows(self):
        directory = Path(__file__).parent / "t16_ucx_20261215"
        for grid in (128, 256, 512):
            with self.subTest(grid=grid):
                report = json.loads((directory / f"{grid}.json").read_text())
                self.assertEqual(report["timed_steps"], 50)
                self.assertTrue(performance_eligible(report))
                check_workstation(report)
                for name, mode in report["modes"].items():
                    self.assertEqual(mode["grid_size"], grid)
                    check_windows(mode, name, report["timed_steps"])
                    check_device_placement(mode, name)

    def test_workstation_ucx_binding(self):
        launch = Launch(**json.loads((HERE / "workstation.json").read_text()))
        mpi = "mpirun --mca pml ucx --mca pml_ucx_tls any --mca btl ^uct".split()
        with patch.dict(os.environ, {}, clear=True):
            for ranks, devices in ((1, "0"), (2, "0,2"), (4, "0,1,2,3")):
                binding = []
                if ranks > 1:
                    binding = [
                        "--map-by",
                        f"ppr:{ranks // 2}:numa",
                        "--bind-to",
                        "numa",
                    ]
                expected = [*mpi, *binding, "-n", str(ranks)]
                pre, cpu_env = launch.command(ranks, solver=False)
                self.assertEqual(pre, expected)
                self.assertNotIn("LBM_GPU_MAP", cpu_env)
                cmd, env = launch.command(ranks, solver=True)
                self.assertEqual(
                    cmd, [*expected, "python3", str(RANK_WRAPPER), "--require-unbound"]
                )
                self.assertEqual(env["LBM_GPU_MAP"], devices)
            with self.assertRaises(ValueError):
                Launch(gpu_maps={"2": "0,0"}).command(2, solver=True)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1"}):
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                launch.command(2, solver=True)
        # Some launchers assign a mask in the MPI child only.
        result = subprocess.run(
            [
                sys.executable,
                str(RANK_WRAPPER),
                "--require-unbound",
                sys.executable,
                "-V",
            ],
            env={**env, "OMPI_COMM_WORLD_LOCAL_RANK": "0", "CUDA_VISIBLE_DEVICES": "3"},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CUDA_VISIBLE_DEVICES", result.stderr)

    def test_local_core_respects_mask_and_smt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu in (2, 3, 6):
                path = root / f"cpu{cpu}/topology"
                path.mkdir(parents=True)
                (path / "thread_siblings_list").write_text(f"{cpu % 4},{cpu % 4 + 4}")
            allowed = {0, 2, 3, 6}
            self.assertEqual(local_core(0, allowed, "1-3,6", root), 2)
            self.assertEqual(local_core(1, allowed, "1-3,6", root), 3)
            self.assertEqual(local_core(2, allowed, "1-3,6", root), 2)
            with self.assertRaisesRegex(ValueError, "no local CPU"):
                local_core(0, {0}, "1-3", root)
        launch = Launch(gpu_maps={"2": "2,0"}, bind_local_core=True)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(launch.command(2, solver=True)[0][-1], "--bind-local-core")
            self.assertNotIn("--bind-local-core", launch.command(2, solver=False)[0])

    def test_affinity_rejects_missing_ranks_and_shared_physical_cores(self):
        a = "LBM_AFFINITY rank=0 host=node pci=03 cpu=2 siblings=2,6\n"
        b = "LBM_AFFINITY rank=1 host=node pci=04 cpu=3 siblings=3,7\n"
        self.assertEqual(len(checked_affinity(b + a, 2)), 2)
        for text in (a, a + a, a + b.replace("04", "03"), a + b.replace("3,7", "2,6")):
            with self.assertRaises(ValueError):
                checked_affinity(text, 2)

    def test_active_gpu_map_stays_inside_allocation(self):
        env = dict(
            OMPI_COMM_WORLD_LOCAL_SIZE="2",
            OMPI_COMM_WORLD_LOCAL_RANK="1",
            CUDA_VISIBLE_DEVICES="0,2",
        )
        self.assertEqual(assigned_device(env), "2")
        self.assertEqual(assigned_device(dict(env, CUDA_VISIBLE_DEVICES="0, 2")), "2")
        self.assertEqual(assigned_device(dict(env, LBM_GPU_MAP="2,0,1")), "0")
        for invalid in ("0,1", "0,0", "0", "0,", ""):
            with self.subTest(mapping=invalid), self.assertRaises(SystemExit):
                assigned_device(dict(env, LBM_GPU_MAP=invalid))
        with self.assertRaises(SystemExit):
            assigned_device(dict(env, CUDA_VISIBLE_DEVICES="", LBM_GPU_MAP="0,2"))

    def test_grid_presets_and_overrides(self):
        args = argparse.Namespace(
            grid_config=HERE / "grids.json",
            grid=128,
            max_grid_size=None,
            max_grid_size_xz=None,
            strong_y_factor=None,
        )
        for args.grid in (128, 256):
            self.assertEqual(grid_options(args, "strong"), (4, 64, 64))
        args.grid = 512
        self.assertEqual(grid_options(args, "strong"), (2, 64, 512))
        self.assertEqual(grid_options(args, "weak"), (2, 64, 64))
        with tempfile.TemporaryDirectory() as folder:
            args.grid_config = Path(folder) / "other.json"
            args.grid_config.write_text(
                json.dumps(
                    {
                        "defaults": {"strong_y_factor": 4, "max_grid_size": 32},
                        "grids": {},
                    }
                )
            )
            self.assertEqual(grid_options(args, "strong"), (4, 32, 32))
            args.strong_y_factor, args.max_grid_size, args.max_grid_size_xz = 2, 64, 128
            self.assertEqual(grid_options(args, "strong"), (2, 64, 128))
            args.max_grid_size_xz = 24
            with self.assertRaises(ValueError):
                grid_options(args, "strong")

    def test_realized_devices(self):
        def line(rank, host, digit):
            return (
                f"LBM_PROFILE_DEVICE rank={rank} device_id=0 visible_devices=unset "
                f"hardware={host}|GPU|8.0|64 uuid={digit * 32}\n"
            )

        first = line(0, "a", "a")
        second = line(1, "b", "b")
        self.assertEqual(device_placement(second + first, 2)[0]["host"], "a")
        for invalid in (first, first + first, first + line(1, "a", "a")):
            with self.assertRaises(ValueError):
                device_placement(invalid, 2)

    def test_uneven_reflecting_patches(self):
        log = (
            "LBM_REFLECTING_PLAN rank=1 cells=64 groups=1 group_size=128\n"
            "LBM_REFLECTING_PLAN rank=0 cells=129 groups=2 group_size=128\n"
            "LBM_REFLECTING_PLAN rank=2 cells=0 groups=0 group_size=128\n"
        )
        work = reflecting_work(log, 3)
        self.assertEqual(work["groups_max_over_mean"], 2)
        self.assertAlmostEqual(work["cells_max_over_mean"], 3 * 129 / 193)
        self.assertEqual(work["per_rank"][0]["active_fraction"], 129 / 256)
        self.assertEqual(work["per_rank"][1]["active_fraction"], 0.5)
        self.assertIsNone(work["per_rank"][2]["active_fraction"])
        for invalid in (
            log + log,
            log.replace("129", "257"),
            log.replace("rank=2", "rank=3"),
        ):
            with self.assertRaises(ValueError):
                reflecting_work(invalid, 3)

    def test_non_slab_wall_counts_against_geometry(self):
        # Split a 5x2x5 domain into x bands of widths 1, 2, 2.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Header"
            path.write_text(
                "((0,0,0) (0,1,4) (0,0,0))\n"
                "((1,0,0) (2,1,4) (0,0,0))\n"
                "((3,0,0) (4,1,4) (0,0,0))\n"
            )
            boxes = grid_boxes(path)
        work = {"per_rank": [{"cells": 14}, {"cells": 10}, {"cells": 8}]}
        check_duct_work(work, boxes, [1, 2, 0], 5)
        with self.assertRaisesRegex(ValueError, "reflecting cells"):
            check_duct_work(work, boxes, [0, 1, 2], 5)


class ScalingComparisonTest(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[2] / "Benchmarks/SquareDuctScaling"
        self.old = json.loads(
            (folder / "cell_collision_20261212_n128.json").read_text()
        )
        # Synthetic qualification for the comparison unit tests only.
        self.archived = copy.deepcopy(self.old)
        self.old["timed_steps"] = 20
        for name, mode in self.old["modes"].items():
            # The old 128-wide fixture has no wall records. Each y slice has
            # 508 wall cells, with 512 strong or 128*ranks weak slices.
            mode["reflecting_work"] = {
                str(n): {
                    "per_rank": [
                        {"cells": 508 * (512 // n if name == "strong" else 128)}
                        for _ in range(n)
                    ]
                }
                for n in (1, 2, 4)
            }
            for run in mode["runs"]:
                run["elapsed_max_s"] = run["sec_per_step"] * 20
        self.old.update(
            resource_isolation="exclusive",
            isolation_evidence="test allocation",
            performance_eligible=True,
            turbulence_model="laminar",
            wall_model="resolved",
            mpirun="mpirun",
            rank_options={},
        )
        for mode in self.old["modes"].values():
            mode["device_placement"] = {
                str(n): [{"host": "node0", "uuid": f"{i + 1:032x}"} for i in range(n)]
                for n in (1, 2, 4)
            }
        self.new = copy.deepcopy(self.old)

    def test_workstation_requires_ucx_and_consistent_physical_devices(self):
        self.old.update(json.loads((HERE / "workstation.json").read_text()))
        for mode in self.old["modes"].values():
            devices = mode["device_placement"]
            devices["2"] = [devices["4"][0], devices["4"][2]]
        check_workstation(self.old)

        # Matching launch options in both reports do not establish the profile.
        for key, value in (("mpi_options", ""), ("rank_options", {}), ("gpu_maps", {})):
            with (
                patch.dict(self.old, {key: value}),
                self.assertRaisesRegex(ValueError, key),
            ):
                check_workstation(self.old)
        devices = self.old["modes"]["weak"]["device_placement"]
        with (
            patch.dict(devices, {"2": devices["4"][:2]}),
            self.assertRaisesRegex(ValueError, "GPU mismatch"),
        ):
            check_workstation(self.old)
        with (
            patch.dict(
                self.old["modes"]["strong"]["device_placement"]["4"][3], host="node1"
            ),
            self.assertRaisesRegex(ValueError, "one host"),
        ):
            check_workstation(self.old)
        del self.old["modes"]["weak"]
        with self.assertRaisesRegex(ValueError, "both modes"):
            check_workstation(self.old)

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
            dict(self.new, performance_eligible=False),
            dict(self.new, performance_eligible="true"),
        ):
            with self.assertRaisesRegex(ValueError, "exclusive resources"):
                compare(candidate, self.old)
            rows = compare(candidate, candidate, inspect_only=True)
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["performance_eligible"] is False for row in rows))
        with self.assertRaisesRegex(ValueError, "10\\+20"):
            compare(self.old, dict(self.old, timed_steps=49), inspect_only=True)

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

    def test_mapping_without_hardware(self):
        rows = (
            "CASE_MAPPING rank=1 boxes=1 cells=8 box_ids=1\n"
            "CASE_MAPPING rank=0 boxes=2 cells=16 box_ids=0,2\n"
        )
        self.assertEqual(solver_mapping(rows, 2, 3), [0, 1, 0])
        for invalid in (
            rows.replace("0,2", "0,1"),
            rows.replace("0,2", "0,3"),
            rows.replace("boxes=2", "boxes=1"),
            rows.replace("rank=1", "rank=0"),
            rows.replace("box_ids=1", "box_ids=x"),
        ):
            with self.assertRaises(ValueError):
                solver_mapping(invalid, 2, 3)

    def test_periodic_slab_halo(self):
        # For a 2x2 cross section each end carries four axial and eight
        # diagonal values, including the periodic seam on a two-rank run.
        log = (
            "LBM_HALO_EXCHANGE active=1 pattern=aa rank0_local_values=4/19 "
            "rank0_send_values=24/76 rank0_recv_values=24/76\n"
        )
        for ranks in (2, 4):
            self.assertEqual(check_slab_halo(log, 2, ranks)["send"], 24)
        self.assertEqual(check_slab_halo(log.replace("24", "0"), 2, 1)["recv"], 0)
        for invalid in (
            "",
            log * 2,
            log.replace("24/", "23/", 1),
            log.replace("recv_values=24", "recv_values=25"),
        ):
            with self.assertRaises(ValueError):
                check_slab_halo(invalid, 2, 4)
        with self.assertRaises(ValueError):
            check_slab_halo(log, 2, 1)

    def test_pure_step_output(self):
        content = (
            "turbulence.model = laminar\nwall.model = resolved\n"
            "CASE PACKAGE mapping=weighted_sfc\nLBM_TIMING_START step=10\n"
            "LBM_SINGLE_LEVEL_TIMING steps=20 elapsed_max_s=0.2 sec_per_step=0.01\n"
            "CASE PACKAGE completed step=30\nAMReX (26.11) finalized\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            log.write_text(content)
            self.assertEqual(pure_step_timing(log, content), (0.2, 0.01))
            legacy = content.replace("weighted_sfc", "automatic")
            self.assertEqual(
                pure_step_timing(log, legacy, expected_mapping="automatic"), (0.2, 0.01)
            )
            for changed in (
                content.replace("laminar", "smagorinsky"),
                content.replace("resolved", "spalding"),
                content.replace("resolved", "eb_spalding"),
                content.replace("wall.model = resolved\n", ""),
                content + "TURBULENCE model=smagorinsky cs=0.1 wall=resolved\n",
            ):
                with self.assertRaisesRegex(RuntimeError, "without wall functions"):
                    pure_step_timing(log, changed)
            for changed in (
                content.replace("step=10\n", "step=10\nsaving fields\n"),
                content.replace("0.2 ", "1.5 "),
                content.replace("step=30", "step=600"),
                content.replace("step=30", "step=30.0"),
                content.replace("weighted_sfc", "automatic"),
                content.replace("weighted_sfc", "weighted_knapsack"),
                content.replace("0.01", "0.01oops"),
                content + "CASE PACKAGE completed step=600\n",
                content + "AMReX (26.11) finalized\n",
                "LBM_TIMING_START step=1\n" + content,
                "run.max_steps = 600\n" + content,
                "AMReX (26.11) finalized\n" + content.split("AMReX")[0],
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
        mode = self.new["modes"]["weak"]
        for run in mode["runs"]:
            run["sec_per_step"] *= 0.8
            run["elapsed_max_s"] *= 0.8
        mode["summary"] = timing_summary(mode["runs"], "weak")
        rows = compare(self.old, self.new)
        for row in rows:
            expected = 20 if row["mode"] == "weak" else 0
            self.assertAlmostEqual(row["saved_percent"], expected)
            self.assertAlmostEqual(row["paired_change_percent"], -expected)
            self.assertEqual(row["slower_pairs"], 0)
            self.assertFalse(row["recheck"])
            if row["gpus"] > 1:
                self.assertAlmostEqual(
                    row["before_efficiency"], row["after_efficiency"]
                )

    def test_paired_recheck_when_medians_hide_two_slow_windows(self):
        for report, times in ((self.old, [1, 5, 8]), (self.new, [2, 4, 9])):
            mode = report["modes"]["weak"]
            for run in mode["runs"]:
                if run["gpus"] == 4:
                    run["sec_per_step"] = times[run["repeat"] - 1] / 1000
                    run["elapsed_max_s"] = 20 * run["sec_per_step"]
            mode["summary"] = timing_summary(mode["runs"], "weak")
        row = next(
            r
            for r in compare(self.old, self.new)
            if r["mode"] == "weak" and r["gpus"] == 4
        )
        self.assertGreater(row["saved_percent"], 0)
        self.assertAlmostEqual(row["paired_change_percent"], 12.5)
        self.assertEqual(row["slower_pairs"], 2)
        self.assertTrue(row["recheck"])
        self.new["bind_local_core"] = True
        with self.assertRaisesRegex(ValueError, "CPU binding"):
            compare(self.old, self.new)

    def test_excess_uses_each_versions_single_gpu_time(self):
        for name, mode in self.new["modes"].items():
            for run in mode["runs"]:
                run["sec_per_step"] = 0.004 if run["gpus"] == 1 else 0.003
                run["elapsed_max_s"] = run["sec_per_step"] * 20
            mode["summary"] = timing_summary(mode["runs"], name)
        for row in compare(self.old, self.new):
            if row["gpus"] == 4:
                expected = 2 if row["mode"] == "strong" else -1
                self.assertAlmostEqual(row["after_excess_ms"], expected)

    def test_diagnostic_mode_requires_current_metadata(self):
        for key in ("mpirun", "rank_options", "wall_model", "turbulence_model"):
            report = dict(self.old)
            del report[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare(report, report, inspect_only=True)
        del self.new["modes"]["strong"]["device_placement"]
        with self.assertRaisesRegex(ValueError, "device_placement"):
            compare(self.new, self.new, inspect_only=True)

    def test_modern_model_pair_is_mandatory(self):
        self.assertEqual(len(compare(self.old, self.new)), 6)
        for key, value in (
            ("wall_model", "spalding"),
            ("wall_model", "eb_spalding"),
            ("turbulence_model", "smagorinsky"),
        ):
            changed = dict(self.new, **{key: value})
            with self.assertRaisesRegex(ValueError, key):
                compare(self.old, changed)
            with self.assertRaisesRegex(ValueError, key):
                compare(changed, changed)
            del changed[key]
            with self.assertRaisesRegex(ValueError, key):
                compare(self.old, changed)
        with self.assertRaisesRegex(ValueError, "turbulence_model"):
            compare(self.old, dict(self.new, smagorinsky_cs=0.1), inspect_only=True)

    def test_archived_models_are_rejected_even_for_inspection(self):
        legacy = dict(
            self.archived,
            timed_steps=20,
            resource_isolation="exclusive",
            isolation_evidence="synthetic",
            performance_eligible=True,
        )
        with self.assertRaisesRegex(ValueError, "turbulence_model"):
            compare(legacy, legacy)
        with self.assertRaisesRegex(ValueError, "turbulence_model"):
            compare(legacy, legacy, inspect_only=True)
        for key, bad in (
            ("wall_model", "spalding"),
            ("turbulence_model", "smagorinsky"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare(self.old, dict(self.new, **{key: bad}), inspect_only=True)

    def test_launcher_and_actual_binding_must_match(self):
        for field, value in (
            ("rank_options", {"4": "--bind-to core"}),
            ("mpirun", "srun"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare(self.old, dict(self.new, **{field: value}))
        for field in ("mpirun", "rank_options"):
            missing = dict(self.old)
            del missing[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                compare(missing, missing)
        self.new["modes"]["weak"]["device_placement"]["4"].reverse()
        with self.assertRaisesRegex(ValueError, "different device_placement"):
            compare(self.old, self.new)

    def test_identical_invalid_device_tables_are_rejected(self):
        mode = self.new["modes"]["weak"]
        devices = mode.pop("device_placement")
        with self.assertRaisesRegex(ValueError, "device_placement"):
            compare(self.new, self.new)
        first, second = devices["2"]
        for bad in (
            None,
            {},
            {"2": [first, second]},
            dict(devices, **{"2": [first]}),
            dict(devices, **{"2": [first, first]}),
        ):
            mode["device_placement"] = bad
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "device_placement"),
            ):
                compare(self.new, self.new)
        mode["device_placement"] = devices
        for bad in (
            None,
            {},
            dict(first, host=" "),
            dict(first, uuid=0),
            dict(first, uuid="x" * 32),
        ):
            devices["2"][0] = bad
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "device_placement"),
            ):
                compare(self.new, self.new)

    def test_mpi_comparison_requires_different_launch_arguments(self):
        self.old["mpi_options"] = "--mca pml ucx"
        for options in ("--mca pml ucx ", "--mca pml 'ucx'"):
            self.new["mpi_options"] = options
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "different mpi_options"),
            ):
                compare(self.old, self.new, compare_mpi=True)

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
        self.new["timed_steps"] = 50
        with self.assertRaisesRegex(ValueError, "10\\+20"):
            compare(self.old, self.new)

    def test_invalid_workload_on_either_side(self):
        for name in ("strong", "weak"):
            mode = self.new["modes"][name]
            for row, field in (
                (mode, "cells_per_gpu_at_four_ranks"),
                (mode["reflecting_work"]["2"]["per_rank"][0], "cells"),
            ):
                with (
                    self.subTest(name=name, field=field),
                    patch.dict(row, {field: row[field] - 1}),
                ):
                    for pair in (
                        (self.old, self.new),
                        (self.new, self.old),
                        (self.new, self.new),
                    ):
                        with self.assertRaisesRegex(ValueError, "cell"):
                            compare(*pair)

    def test_matching_inconsistent_reports_are_rejected(self):
        mode = self.new["modes"]["strong"]
        for field, changed in (
            ("runs", list(reversed(mode["runs"]))),
            ("runs", mode["runs"] + [dict(mode["runs"][0], gpus=3)]),
            ("summary", {}),
            ("y_slab_owners", {**mode["y_slab_owners"], "2": [0, 0]}),
        ):
            with self.subTest(field=field), patch.dict(mode, {field: changed}):
                with self.assertRaises(ValueError):
                    compare(self.new, self.new)
        for value in (0, float("nan"), 20, None):
            with patch.dict(mode["runs"][0], elapsed_max_s=value):
                with self.assertRaisesRegex(ValueError, "elapsed"):
                    compare(self.new, self.new)
