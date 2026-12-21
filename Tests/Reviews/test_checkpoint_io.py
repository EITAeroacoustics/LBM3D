"""Accounting for HDF5 payloads and remapped restart timings."""

import sys
import unittest
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Core"))
from T77_checkpoint_io import (
    archive_buffers,
    io_summary,
    checkpoint_writes,
    restart_time,
)  # noqa: E402
from resource_summary import summarize  # noqa: E402


class CheckpointSummaryTest(unittest.TestCase):
    def test_read_time_requires_each_level_once(self):
        with tempfile.TemporaryDirectory() as root:
            state = Path(root) / "state_1"
            for i in range(2):
                (state / f"AA_{i}").mkdir(parents=True)
            log = "LBM_RESTART_LEVEL path=state_1/AA_0 seconds=2\nLBM_RESTART_LEVEL path=state_1/AA_1 seconds=1"
            self.assertEqual(restart_time(log, state), 3)
            for bad in (log.replace("AA_1", "AA_0"), log.replace("=1", "=-1")):
                with self.assertRaises(ValueError):
                    restart_time(bad, state)

    def test_publication_must_match_measured_step(self):
        line = "LBM_CHECKPOINT path=resumed_2 step=2 format=hdf5 driver=subfiling bytes=20 seconds=0.5"
        self.assertEqual(checkpoint_writes(line, True), [(20, 0.5)])
        for bad in (line.replace("step=2", "step=1"), line.replace("0.5", "nan")):
            with self.assertRaises(ValueError):
                checkpoint_writes(bad, True)

    def test_staging_and_oversized_fab(self):
        limit = 32 * 2**20
        line = f"LBM_HDF5 write driver=subfiling max_batch_bytes={limit} max_block_bytes={limit + 4}"
        direct = line + " max_staging_bytes=0"
        other = line + " max_staging_bytes=64"
        self.assertEqual(
            archive_buffers(other + "\n" + direct, "write")["max_staging_bytes"], 64
        )
        for bad in (
            line,
            line + f" max_staging_bytes={limit + 1}",
            direct.replace(f"batch_bytes={limit}", "batch_bytes=0"),
        ):
            with self.assertRaises(ValueError):
                archive_buffers(direct + "\n" + bad, "write")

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


class ResourceSummaryTest(unittest.TestCase):
    def test_phase_totals(self):
        lines = [
            "LBM_RESOURCE phase=run rank=1 step=5 peak_rss_kib=7",
            "LBM_RESOURCE phase=run rank=0 step=5 peak_rss_kib=3",
            "LBM_CHECKPOINT_BUFFER phase=write rank=0 step=5 device_bytes=0",
            "LBM_CHECKPOINT_BUFFER phase=write rank=1 step=5 device_bytes=9",
        ]
        run, write = summarize(lines, 2)
        self.assertEqual(
            run["metrics"]["peak_rss_kib"], dict(max_rank=1, maximum=7, rank_sum=10)
        )
        self.assertEqual(write["metrics"]["device_bytes"]["rank_sum"], 9)
        for bad in (
            lines[:-1],
            lines + lines[:1],
            lines[:1] + [lines[1].split(" peak")[0]],
        ):
            with self.assertRaises(ValueError):
                summarize(bad, 2)

    def test_same_level_batches_and_missing_peer(self):
        lines = [
            f"FWH_BATCH rank={rank} level=0 remote_bytes={n}"
            for rank in (1, 0)
            for n in (0, 64)
        ]
        first, second = summarize(lines, 2)
        self.assertEqual(first["metrics"]["remote_bytes"]["max_rank"], 0)
        self.assertEqual(second["metrics"]["remote_bytes"]["rank_sum"], 128)
        with self.assertRaises(ValueError):
            summarize(lines[:-1], 2)

    def test_storage_does_not_double_count_layout(self):
        rows = summarize(
            [
                "LBM_STORAGE mode=aa f_bytes=4",
                "LBM_LAYOUT level=0 rank=0 cumulative_aa_bytes=4096",
                "LBM_STORAGE rank=0 level=0 aa_bytes=4096 halo_pinned_bytes=32",
            ],
            1,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["metrics"]["halo_pinned_bytes"]["rank_sum"], 32)
