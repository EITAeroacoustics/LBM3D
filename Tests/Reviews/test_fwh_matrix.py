"""Check selection and device limits without loading MPI or CUDA."""

from argparse import Namespace
from importlib.util import find_spec
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from Tests.FWH.run_matrix import GROUPS, plan, preflight


def options(*targets, gpus="2,3"):
    return Namespace(
        targets=targets,
        runtime=Path("runtime"),
        post=None,
        build=Path("build"),
        report=Path("new.json"),
        gpus=gpus,
    )


class TestFwhMatrix(unittest.TestCase):
    def test_group_union(self):
        jobs = plan(options("cpu", "archive", "resume", "reader"))
        self.assertEqual(
            [key for key, *_ in jobs],
            ["reference", "reader", "axis", "restart", "integrity", "trust"],
        )
        self.assertEqual(jobs, plan(options("resume", "archive", "cpu")))

    def test_entry_points_and_limits(self):
        jobs = plan(options(*GROUPS))
        self.assertEqual(len(jobs), 15)
        for key, level, command, _ in jobs:
            if level != "Q2":
                self.assertTrue(Path(command[1]).is_file())
                continue
            self.assertTrue(Path(command[2]).is_file())
            if key in ("series", "restart"):
                self.assertIn("--light", command)
                self.assertIn("--hooks", command)
            if key == "sampling":
                self.assertEqual(command[command.index("--max-ranks") + 1], "2")
            if key in ("sampling", "series", "restart"):
                self.assertEqual(command[command.index("--gpus") + 1], "2,3")

    def test_device_guard(self):
        for ids in (None, "2", "2,2", "2,3,4", "-1,3", "2,02"):
            args = options("composite", gpus=ids)
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "GPU|gpus"):
                preflight(args, plan(args))

    def test_reject_non_entries(self):
        for name in ("frequency", "positive", "interface", "all", "typo"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                plan(options(name))

    def test_existing_report(self):
        args = options("surface")
        args.report = Path(__file__)
        with self.assertRaisesRegex(ValueError, "new file"):
            preflight(args, plan(args))

    def test_preview_device_mapping(self):
        script = Path(__file__).resolve().parents[1] / "FWH/run_matrix.py"
        result = subprocess.check_output(
            [sys.executable, "-B", script, "reference", "composite", "--gpus", "3,2"],
            text=True,
        )
        cpu, gpu, status = result.splitlines()
        self.assertIn("CUDA_VISIBLE_DEVICES= LBM_GPU_MAP=", cpu)
        self.assertIn("CUDA_VISIBLE_DEVICES=3,2 LBM_GPU_MAP=3,2", gpu)
        self.assertEqual(status, "PLAN ONLY")

    @unittest.skipUnless(
        find_spec("h5py") and find_spec("numpy"), "FW-H reader dependencies"
    )
    def test_publish_once(self):
        folder = Path(__file__).resolve().parents[1] / "FWH"
        with patch.object(sys, "path", [str(folder), *sys.path]):
            publish = runpy.run_path(str(folder / "check_seams.py"))["publish_report"]
        with TemporaryDirectory() as work:
            target = Path(work) / "result.json"
            with self.assertRaises(ValueError):
                publish(target, {"value": float("nan")})
            self.assertEqual(list(Path(work).iterdir()), [])
            publish(target, {"trial": 1})
            with self.assertRaises(FileExistsError):
                publish(target, {"trial": 2})
            self.assertEqual(json.loads(target.read_text()), {"trial": 1})
            alias = Path(work) / "alias"
            alias.symlink_to(target)
            with self.assertRaises(FileExistsError):
                publish(alias, {"trial": 3})
            self.assertEqual(json.loads(target.read_text()), {"trial": 1})
