"""Exercise T61 through T34 with a local FIFO writer in place of MPI."""

import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import T34_sparse_sphere_bits as sphere  # noqa: E402
import T61_side_far_field_sphere as side  # noqa: E402
from T27_fixed_refinement import run_stream  # noqa: E402


class SphereDigestsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "case"
        self.failure = None

    def launch(self, command, **options):
        if "stdout" in options:
            package = self.output / "package"
            package.mkdir()
            (package / "Complete").write_text("LBM3D_CASE_V24\n")
            (package / "Header").write_text(
                "LBM3D_CASE_V24\ndimensionless\n2 3 5 5 5 5\n0 0 0\n0 1 1\n"
                "1 0.02 0 0\nAMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0\n0\n0 32 0 32 0 32\n"
            )
            return
        self.assertEqual(Path(command[1]).name, "T34_sparse_sphere_bits.py")
        with patch.object(sys, "argv", command[1:]):
            sphere.main()

    def writer(self, command, gpu_map, size, log, timeout, fifo, **options):
        rank_count = int(command[2])
        steps = options["observation"]["steps"]
        self.assertEqual(options["level_bytes"], [76, 152, 228, 304])
        ticks = ",".join(str(steps << level) for level in range(4))
        status = 19 if self.failure == "exit" else 0
        tail = 255 if self.failure == "field" and rank_count == 2 else steps
        program = (
            f"import os\nwith open(os.environ[{fifo!r}], 'wb') as f:\n"
            f"    f.write(bytes([{steps}])*{size - 1} + bytes([{tail}]))\n"
            f"print('HIERARCHY_FIELD_BITS levels=4 cells=1,2,3,4 bytes={size}')\n"
            f"print('REFINED_SURFEL_CHECK ranks={rank_count} surfels=1 "
            f"level_steps={ticks} time={steps} coarse_dt=1 "
            "fluid_volume=32766 fluid_mass=32766')\n"
            f"for i in range({rank_count}):\n"
            "    print(f'REFINED_SURFEL_EXIT rank={i} pid={100+i} teardown_us=10')\n"
            f"print('REFINED_SURFEL_PASS')\nraise SystemExit({status})"
        )
        return run_stream(
            [sys.executable, "-B", "-c", program],
            gpu_map,
            size,
            log,
            5,
            fifo,
            **options,
        )

    def run_case(self):
        argv = ["T61", __file__, __file__, str(self.output), "--side-symmetry"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(side.subprocess, "run", self.launch),
            patch.object(sphere, "eb_solid_volume", return_value=2.0),
            patch.object(sphere, "layout_counts", return_value=[1, 2, 3, 4]),
            patch.object(sphere, "run_stream", self.writer),
            redirect_stdout(io.StringIO()),
        ):
            side.main()

    def report(self):
        return json.loads((self.output / "bitwise/result.json").read_text())

    def test_all_steps_and_ranks(self):
        self.run_case()
        report = self.report()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(
            [(row["steps"], row["ranks"]) for row in report["runs"]],
            [(step, ranks) for step in (0, 1, 2, 10) for ranks in (1, 2, 4)],
        )
        for row in report["runs"]:
            cell = bytes([row["steps"]]) * (19 * 4)
            self.assertEqual(row["field_sha256"], hashlib.sha256(cell * 10).hexdigest())
            self.assertEqual(
                row["level_sha256"],
                [hashlib.sha256(cell * count).hexdigest() for count in range(1, 5)],
            )

    def test_rank_teardown(self):
        root = "REFINED_SURFEL_EXIT rank=0 pid=100 teardown_us=50\n"
        peer = "REFINED_SURFEL_EXIT rank=1 pid=101 teardown_us=10\n"
        trace = {"ranks": {"0": {"pid": "100"}, "1": {"pid": "101"}}}
        self.assertEqual(
            sphere.surfel_exits(peer + root, 2, trace)["1"]["teardown_us"], 10
        )
        for log in (
            root,
            root + root,
            root + peer + peer,
            root + peer.replace("101", "102"),
            root + peer + "pmix:client finwait timeout fired\n",
        ):
            with self.assertRaises(ValueError):
                sphere.surfel_exits(log, 2, trace)

    def test_last_population_byte_mismatch(self):
        self.failure = "field"
        with self.assertRaisesRegex(ValueError, "Rank-dependent"):
            self.run_case()
        report = self.report()
        first = report["runs"][0]["level_sha256"]
        failed = report["failed_run"]["level_sha256"]
        self.assertEqual(first[:-1], failed[:-1])
        self.assertNotEqual(first[-1], failed[-1])

    def test_complete_field_and_marker_with_nonzero_exit(self):
        self.failure = "exit"
        with self.assertRaisesRegex(RuntimeError, "contract failed"):
            self.run_case()
        report = self.report()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failed_run"]["launcher_status"], 19)
        self.assertEqual(report["failed_run"]["received_bytes"], report["field_bytes"])
