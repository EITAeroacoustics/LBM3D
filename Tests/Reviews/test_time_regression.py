"""Regression timings are observations, never a replacement for child status."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[2] / "Tools/time_regression.py"


class TimingTest(unittest.TestCase):
    def test_failure_retry_and_launch_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "observations.jsonl"
            prefix = [
                sys.executable,
                TOOL,
                "--log",
                log,
                "--candidate",
                "rev",
                "--label",
                "clock",
                "--stage",
                "test",
            ]
            for rc in (7, 0):
                command = [
                    sys.executable,
                    "-c",
                    f"print('child output'); raise SystemExit({rc})",
                ]
                result = subprocess.run(
                    [*prefix, *([] if rc else ["--retry"]), "--", *command],
                    capture_output=True,
                )
                self.assertEqual(result.stdout, b"child output\n")
                self.assertEqual(result.returncode, rc)
            self.assertEqual(
                subprocess.run(
                    [*prefix, "--", Path(tmp) / "missing"], capture_output=True
                ).returncode,
                127,
            )
            rows = list(map(json.loads, log.read_text().splitlines()))
            self.assertEqual([r["returncode"] for r in rows], [7, 0, 127])
            self.assertEqual([r["retry"] for r in rows], [False, True, False])
            self.assertEqual(rows[1]["command"], command)
            for r in rows:
                self.assertGreater(r["wall_s"], 0)
                self.assertGreaterEqual(r["cpu_s"], 0)
                self.assertEqual(r["candidate"], "rev")
