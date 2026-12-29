"""Check paired field replay and C-order hashing without requiring HDF5 or a GPU."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from Tests.Core import field_io_benchmark as bench
from Tests.Core.field_io_benchmark import frame_summary, sync_outputs, update_digest


class FieldDigestTest(unittest.TestCase):
    def test_failed_launcher_retains_inputs_and_status(self):
        launch = {
            "mpirun": "mpirun",
            "mpi_options": "",
            "rank_options": {},
            "gpu_maps": {"2": "1,0"},
        }
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            exe = root / "solver"
            exe.write_bytes(b"test")
            for label, error in [
                ("exit", subprocess.CalledProcessError(1, "mpirun")),
                ("timeout", subprocess.TimeoutExpired("mpirun", 30)),
                ("missing", FileNotFoundError("mpirun")),
            ]:
                if label == "missing":
                    exe.unlink()
                with (
                    patch.dict(sys.modules, {"h5py": MagicMock()}),
                    patch.object(
                        bench.runpy, "run_path", return_value={"archive": None}
                    ),
                    patch.object(bench.subprocess, "run", side_effect=error),
                    self.assertRaises(type(error)) as raised,
                ):
                    bench.measure(exe, root, root, label, 2, launch, bench.VOLUME)
                self.assertIs(raised.exception, error)
                failed = root / (label + ".failed")
                self.assertIn(bench.VOLUME, (failed / "run.inputs").read_text())
                record = json.loads((failed / "failure.json").read_text())
                self.assertEqual(record["gpu_map"], "1,0")
                self.assertEqual(
                    record["command"][-3:], [str(exe), "--config", "run.inputs"]
                )
                self.assertEqual(record["returncode"], 1 if label == "exit" else None)
                if label == "missing":
                    self.assertIn("binary_hash_error", record)
                else:
                    self.assertEqual(
                        record["binary_sha256"], hashlib.sha256(b"test").hexdigest()
                    )

    def test_post_launch_failure_retains_completed_process_status(self):
        launch = {
            "mpirun": "mpirun",
            "mpi_options": "",
            "rank_options": {},
            "gpu_maps": {"2": "0,2"},
        }
        done = "CASE PACKAGE completed step=30 time=30\n"
        final = "AMReX (26.11) finalized\n"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            exe = root / "solver"
            exe.write_bytes(b"test")
            for label, text, error in [
                ("mpi", done + final + "exiting improperly", ValueError),
                ("sync", done + final, OSError),
                ("early", final + done, ValueError),
                ("missing", done, ValueError),
                ("wrong", done.replace("step=30", "step=3") + final, ValueError),
                ("double", done + done + final, ValueError),
                ("read", done + final, AssertionError),
            ]:

                def run(cmd, *, cwd, stdout, **kwargs):
                    (cwd / "volume.h5").write_bytes(b"field")
                    stdout.write(text)
                    return subprocess.CompletedProcess(cmd, 0)

                with (
                    self.subTest(label=label),
                    patch.dict(sys.modules, {"h5py": MagicMock()}),
                    patch.object(
                        bench.runpy, "run_path", return_value={"archive": None}
                    ),
                    patch.object(bench.subprocess, "run", run),
                    patch.object(bench, "sync_outputs", side_effect=OSError("sync")),
                    self.assertRaises(error),
                ):
                    bench.measure(
                        exe,
                        root,
                        root,
                        label,
                        2,
                        launch,
                        bench.VOLUME,
                        sync=label == "sync",
                    )
                failed = root / (label + ".failed")
                record = json.loads((failed / "failure.json").read_text())
                self.assertEqual(record["returncode"], 0)
                self.assertEqual((failed / "volume.h5").read_bytes(), b"field")
                self.assertEqual((root / (label + ".log")).read_text(), text)

    def test_frame_summary(self):
        with self.assertRaises(ValueError):
            frame_summary([1] * 11)
        for count, p95, p99 in [(20, 19, 20), (501, 476, 496)]:
            times = [999] * 11 + list(range(count, 0, -1))
            stats = frame_summary(times)
            self.assertEqual(stats["p95_ms"], p95 * 1000)
            self.assertEqual(stats["p99_ms"], p99 * 1000)
            self.assertEqual(stats["max_ms"], count * 1000)
            self.assertEqual(stats["mean_ms"], (count + 1) * 500)

    def test_file_selection_trace(self):
        a = (
            "FIELD_TRACE rank=0 file=volume.h5 writes=2 empty=0 bytes=64 "
            "segments=3 selection_bytes=64 min_segment_bytes=8 max_segment_bytes=32\n"
        )
        b = (
            "FIELD_TRACE rank=1 file=volume.h5 writes=2 empty=2 bytes=0 "
            "segments=0 selection_bytes=0 min_segment_bytes=0 max_segment_bytes=0\n"
        )
        log = b + a + a + b
        sizes = {"volume.h5": [64, 64]}
        trace = bench.selection_trace(log, 2, sizes)["volume.h5"]
        self.assertEqual(trace[0][1]["segments"], 3)
        self.assertEqual(trace[1][0]["empty"], 2)
        for invalid in (
            log[: -len(b)],
            log.replace("segments=3", "segments=1"),
            log.replace("empty=2", "empty=1"),
            log.replace("selection_bytes=64", "selection_bytes=63"),
        ):
            with self.assertRaises(AssertionError):
                bench.selection_trace(invalid, 2, sizes)
        with self.assertRaises(AssertionError):
            bench.selection_trace(log, 2, {"volume.h5": [56, 72]})

    def test_complete_rows_and_short_tail(self):
        for rows, width in ((0, 8), (1, 8), (9, 256 * 1024), (2, (1 << 20) + 1)):
            with self.subTest(rows=rows, width=width):
                data = [bytes([i]) * width for i in range(rows)]
                field = MagicMock(size=rows * width, nbytes=rows * width)
                field.__len__.return_value = rows

                def read(key):
                    batch = data if key is Ellipsis else data[key]
                    self.assertLessEqual(len(batch) * width, max(width, 1 << 20))
                    return memoryview(b"".join(batch))

                field.__getitem__.side_effect = read
                actual = hashlib.sha256(b"field")
                update_digest(actual, field)
                expected = hashlib.sha256(b"field" + b"".join(data))
                self.assertEqual(actual.digest(), expected.digest())
                if not rows:
                    field.__getitem__.assert_not_called()

    def test_sync_closed_outputs_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ["y.h5", "y.xdmf"]
            for name in [*files, "run.inputs", "other.log", "y.h5.tmp"]:
                (root / name).write_bytes(b"test")
            with patch("os.fsync") as sync:
                duration, size = sync_outputs(root)
            self.assertEqual(sync.call_count, len(files) + 1)
            self.assertEqual(
                size, sum((root / f).stat().st_blocks * 512 for f in files)
            )
            self.assertGreaterEqual(duration, 0)
            with patch("os.fsync", side_effect=OSError):
                with self.assertRaises(OSError):
                    sync_outputs(root)


class FieldLaunchTest(unittest.TestCase):
    def test_duplicate_rank_counts_rejected_before_creating_results(self):
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "results"
            args = ["bench", "a", "b", "package", str(output), "--ranks", "2", "2"]
            with (
                patch.object(sys, "argv", args),
                patch.object(sys, "stderr"),
                self.assertRaises(SystemExit),
            ):
                bench.main()
            self.assertFalse(output.exists())

    def test_options_preserve_mapping_and_placement(self):
        source = bench.ROOT / "Benchmarks/SquareDuctScaling/workstation.json"
        profile = json.loads(source.read_text())
        with patch.dict(
            "os.environ", {"CUDA_VISIBLE_DEVICES": "2,3", "LBM_GPU_MAP": "2,3"}
        ):
            default = bench.launch_profile([1, 2])
            custom = bench.launch_profile([1, 2], "--mca btl ^uct,ofi")
        self.assertEqual(default["mpi_options"], profile["mpi_options"])
        self.assertEqual(default["gpu_maps"], {"1": "2", "2": "2,3"})
        self.assertEqual(default["rank_options"]["1"], "--bind-to none")
        self.assertEqual(default["rank_options"]["2"], profile["rank_options"]["2"])
        self.assertEqual(custom, dict(default, mpi_options="--mca btl ^uct,ofi"))
