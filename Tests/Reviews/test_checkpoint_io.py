"""Accounting for HDF5 payloads and remapped restart timings."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Core"))
from T77_checkpoint_io import io_summary  # noqa: E402


class CheckpointSummaryTest(unittest.TestCase):
    def test_first_step_and_driver_separation(self):
        def trial(driver, size):
            return {
                "driver": driver,
                "write": {
                    "bytes": [size, 9_000_000],
                    "write_s": [1, 3],
                    "peak_rss_kib": {"0": 40, "1": 50},
                    "files": 6,
                },
                "read": {"read_s": 2, "peak_rss_kib": {"0": 70}},
            }

        summary = io_summary(
            [trial("synthetic", 2_000_000), trial("subfiling", 4_000_000)]
        )
        self.assertEqual(summary["synthetic"]["max_rank_rss_kib"], 70)
        self.assertEqual(summary["synthetic"]["write"]["median_MB_per_second"], 2.5)
        self.assertEqual(summary["synthetic"]["read"]["median_MB_per_second"], 1)
        self.assertEqual(summary["subfiling"]["read"]["median_MB_per_second"], 2)
        self.assertEqual(summary["subfiling"]["write"]["max_seconds"], 3)
        for elapsed in (0, float("inf"), float("nan")):
            invalid = trial("synthetic", 2_000_000)
            invalid["read"]["read_s"] = elapsed
            with self.assertRaises(ValueError):
                io_summary([invalid])
