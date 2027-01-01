"""Exercise the field FIFO and launcher evidence without MPI or a GPU."""

import hashlib
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from T27_fixed_refinement import gpu_maps, parse_macros, run_stream


class StreamTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "launcher.log"
        self.observation = {}

    def run_writer(self, body, timeout=5, *, size=4, level_bytes=None):
        script = (
            "import os, signal, time\n"
            "print(os.environ['LBM_GPU_MAP'], flush=True)\n"
            "out = open(os.environ['FIELD_FIFO'], 'wb', buffering=0)\n" + body
        )
        return run_stream(
            [sys.executable, "-B", "-c", script],
            "0,1",
            size,
            self.log,
            timeout,
            "FIELD_FIFO",
            observation=self.observation,
            level_bytes=level_bytes,
        )

    def check_result(self, field, status, timed_out=False):
        self.assertEqual(self.observation["launcher_status"], status)
        self.assertEqual(self.observation["received_bytes"], len(field))
        self.assertEqual(
            self.observation["field_sha256"], hashlib.sha256(field).hexdigest()
        )
        self.assertEqual(self.observation["timed_out"], timed_out)
        pid = self.observation["launcher_pid"]
        if status is None:
            self.assertIsNone(pid)
        else:
            self.assertGreater(pid, 0)
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)

    @patch.dict(os.environ, clear=True)
    def test_gpu_maps_respect_active_allocation(self):
        self.assertEqual(
            gpu_maps(1, 2, 4), {"rank1": "0", "rank2": "0,2", "rank4": "0,1,2,3"}
        )
        os.environ["LBM_GPU_MAP"] = "3,1"
        self.assertEqual(gpu_maps(2)["rank2"], "3,1")
        os.environ["CUDA_VISIBLE_DEVICES"] = "1,3"
        self.assertEqual(gpu_maps(1, 2), {"rank1": "3", "rank2": "3,1"})
        for mapping in ("0,2", "1,1", "1", ""):
            with (
                patch.dict(os.environ, LBM_GPU_MAP=mapping),
                self.assertRaises(SystemExit),
            ):
                gpu_maps(1, 2)
        del os.environ["LBM_GPU_MAP"]
        self.assertEqual(gpu_maps(2)["rank2"], "1,3")
        with self.assertRaises(SystemExit):
            gpu_maps(1, 2, 4)

    def test_complete(self):
        result = self.run_writer("out.write(b'abcd')")
        self.assertEqual(result, (0, "0,1\n", b"abcd"))
        self.check_result(b"abcd", 0)

    def test_multiblock_without_observation(self):
        size = 1024 * 1024 + 1
        script = f"import os; open(os.environ['FIELD_FIFO'], 'wb').write(b'x'*{size})"
        result = run_stream(
            [sys.executable, "-B", "-c", script], "0", size, self.log, 5, "FIELD_FIFO"
        )
        self.assertEqual(result, (0, "", b"x" * size))

    def test_complete_nonzero(self):
        result = self.run_writer("out.write(b'abcd')\nraise SystemExit(17)")
        self.assertEqual(result, (17, "0,1\n", b"abcd"))
        self.check_result(b"abcd", 17)

    def test_level_digests_without_materializing_field(self):
        # A write can cross multiple levels. A level can span several reads.
        parts = [b"ab", b"", b"x" * (1024 * 1024 + 1), b"yz", b""]
        field = b"".join(parts)
        with patch("T27_fixed_refinement.io") as streams:
            result = self.run_writer(
                "out.write(b'ab' + b'x' * (1024 * 1024 + 1) + b'yz')",
                size=len(field),
                level_bytes=list(map(len, parts)),
            )
            streams.BytesIO.assert_not_called()
        self.assertEqual(result, (0, "0,1\n", b""))
        self.check_result(field, 0)
        self.assertEqual(
            self.observation["level_sha256"],
            [hashlib.sha256(part).hexdigest() for part in parts],
        )

    def test_level_digests_keep_exit_status_and_invalid_lengths(self):
        result = self.run_writer(
            "out.write(b'abcd')\nraise SystemExit(19)", level_bytes=[1, 3]
        )
        self.assertEqual(result, (19, "0,1\n", b""))
        self.check_result(b"abcd", 19)
        for data, error in (
            (b"ab", "before stream completed"),
            (b"abcde", "Excess stream data"),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(RuntimeError, error):
                self.run_writer(f"out.write({data!r})", level_bytes=[1, 3])
            self.check_result(data, 0)
            self.assertNotIn("level_sha256", self.observation)

    def test_reject_invalid_levels_before_launch(self):
        with patch("subprocess.Popen") as launch:
            for levels in ([], [1, 2], [-1, 5], [2.5, 1.5]):
                with self.subTest(levels=levels), self.assertRaises(ValueError):
                    self.run_writer("", level_bytes=levels)
            launch.assert_not_called()

    def test_truncated(self):
        with self.assertRaisesRegex(RuntimeError, "before stream completed"):
            self.run_writer("out.write(b'ab')\nraise SystemExit(3)")
        self.check_result(b"ab", 3)

    def test_late_excess(self):
        with self.assertRaisesRegex(RuntimeError, "Excess stream data"):
            self.run_writer("out.write(b'abcd')\ntime.sleep(0.05)\nout.write(b'e')")
        self.check_result(b"abcde", 0)

    def test_timeout_while_reading(self):
        with self.assertRaisesRegex(RuntimeError, "Timed out reading"):
            self.run_writer("out.write(b'ab')\ntime.sleep(30)", timeout=0.5)
        self.check_result(b"ab", -signal.SIGTERM, timed_out=True)

    def test_timeout_after_close(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_writer(
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "out.write(b'abcd')\nout.close()\ntime.sleep(30)",
                timeout=0.5,
            )
        self.check_result(b"abcd", -signal.SIGKILL, timed_out=True)

    def test_launch_failure_closes_fifo(self):
        opened = []
        original_open = os.open

        def track_fifo(path, *args, **kwargs):
            fd = original_open(path, *args, **kwargs)
            if Path(path).name == "field.fifo":
                opened.append(fd)
            return fd

        with patch("os.open", track_fifo), self.assertRaises(FileNotFoundError):
            run_stream(
                [str(self.log.parent / "missing")],
                "0",
                4,
                self.log,
                5,
                "FIELD_FIFO",
                observation=self.observation,
            )
        self.assertEqual(len(opened), 1)
        with self.assertRaises(OSError):
            os.fstat(opened[0])
        self.check_result(b"", None)


class MacroStreamTest(unittest.TestCase):
    @staticmethod
    def box(x, rho):
        return struct.pack("<6i4d", x, 0, 0, x, 0, 0, rho, 2.0, 3.0, 4.0)

    def test_density_only_keeps_box_and_level_offsets(self):
        raw = (
            struct.pack("<i", 1)
            + self.box(0, 1.1)
            + struct.pack("<i", 2)
            + self.box(1, 1.2)
            + self.box(0, 1.3)
        )
        full = parse_macros(raw, (1, 2))
        self.assertEqual([component[0] for component in full[0]], [1.1, 2, 3, 4])
        self.assertEqual(list(full[1][0]), [1.3, 1.2] + [0] * 6)
        density = parse_macros(raw, (1, 2), density_only=True)
        self.assertEqual(density, [[fields[0]] for fields in full])

    def test_check_skipped_velocity_bytes_and_bounds(self):
        raw = struct.pack("<i", 1) + self.box(0, 1.0)
        for malformed in (
            raw[:-1],
            raw + b"x",
            struct.pack("<i", 1) + self.box(1, 1.0),
        ):
            for density in (True, False):
                with self.subTest(density=density), self.assertRaises(ValueError):
                    parse_macros(malformed, (1,), density_only=density)


if __name__ == "__main__":
    unittest.main()
