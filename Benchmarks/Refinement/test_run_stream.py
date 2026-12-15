"""Exercise the field FIFO and launcher evidence without MPI or a GPU."""

import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from T27_fixed_refinement import run_stream


class StreamTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "launcher.log"
        self.observation = {}

    def run_writer(self, body, timeout=5):
        script = (
            "import os, signal, time\n"
            "print(os.environ['LBM_GPU_MAP'], flush=True)\n"
            "out = open(os.environ['FIELD_FIFO'], 'wb', buffering=0)\n" + body
        )
        return run_stream(
            [sys.executable, "-B", "-c", script],
            "0,1",
            4,
            self.log,
            timeout,
            "FIELD_FIFO",
            observation=self.observation,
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


if __name__ == "__main__":
    unittest.main()
