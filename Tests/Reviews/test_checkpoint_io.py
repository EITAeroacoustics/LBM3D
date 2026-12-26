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
    signature,
    trial_order,
)  # noqa: E402
from resource_summary import summarize  # noqa: E402


class CheckpointSummaryTest(unittest.TestCase):
    def test_interleaved_trials(self):
        self.assertEqual(
            list(trial_order("both", 2)),
            [(0, "mpio"), (0, "subfiling"), (1, "subfiling"), (1, "mpio")],
        )
        for driver in ("mpio", "subfiling"):
            self.assertEqual(list(trial_order(driver, 2)), [(0, driver), (1, driver)])

    def test_historical_mpio_and_wrong_driver_rejected(self):
        from block_archive import digest

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            for tag, expected in (
                ("mpio", None),
                ("mpio storage=2", None),
                ("subfiling", "mpio"),
                ("mpio storage=1", "subfiling"),
            ):
                raw = f"LBM3D_RESTART_HDF5_2 1 1 {tag}\n5\n0 1\n".encode()
                (state / "Header").write_bytes(raw)
                (state / "Complete").write_text(
                    f"LBM3D_RESTART_HDF5_2 {digest(raw, 0)}\n"
                )
                with self.assertRaisesRegex(ValueError, "Invalid checkpoint identity"):
                    signature(state, expected)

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
        mpio = line.replace("subfiling", "mpio")
        self.assertEqual(checkpoint_writes(mpio, True, "mpio"), [(20, 0.5)])
        for bad in (line, mpio + "\n" + line):
            with self.assertRaises(ValueError):
                checkpoint_writes(bad, True, "mpio")
        for bad in (line.replace("step=2", "step=1"), line.replace("0.5", "nan")):
            with self.assertRaises(ValueError):
                checkpoint_writes(bad, True)

    def test_staging_and_oversized_fab(self):
        limit = 32 * 2**20
        line = f"LBM_HDF5 write driver=subfiling max_batch_bytes={limit} max_block_bytes={limit + 4}"
        direct = line + " max_staging_bytes=0"
        other = line + " max_staging_bytes=64"
        mpio = direct.replace("subfiling", "mpio")
        self.assertEqual(archive_buffers(mpio, "write", "mpio")["max_staging_bytes"], 0)
        with self.assertRaises(ValueError):
            archive_buffers(direct, "write", "mpio")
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
    def test_output_storage_by_owner(self):
        lines = [
            f"LBM_OUTPUT_STORAGE phase={phase} rank={r} host_bytes={h} pinned_bytes=0 device_bytes={d}"
            for phase in ("grid", "surface", "probes")
            for r, h, d in [(1, 0, 0), (0, 12, 8)]
        ]
        report = summarize(lines, 2)
        self.assertEqual([r["phase"] for r in report], ["grid", "surface", "probes"])
        for row in report:
            self.assertEqual(row["metrics"]["host_bytes"]["rank_sum"], 12)
            self.assertEqual(row["metrics"]["device_bytes"]["max_rank"], 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(lines[:-1], 2)

    def test_gpu_observations_and_rank_payloads(self):
        lines = [
            "LBM_PAYLOAD phase=initialize rank=1 device_bytes=5 pinned_bytes=4 ibm_device_bytes=2",
            "LBM_PAYLOAD phase=initialize rank=0 device_bytes=8 pinned_bytes=1 ibm_device_bytes=1",
            "LBM_RESOURCE phase=run rank=1 window=run gpu_uuid=b device_used_bytes=20",
            "LBM_RESOURCE phase=run rank=0 window=run gpu_uuid=a device_used_bytes=24",
            "LBM_PAYLOAD phase=run rank=0 device_bytes=11 pinned_bytes=3",
            "LBM_PAYLOAD phase=run rank=1 device_bytes=11 pinned_bytes=7",
        ]
        init, usage, run = summarize(lines, 2)
        self.assertEqual(
            [init["window"], usage["window"], run["window"]], ["init", "run", "run"]
        )
        self.assertEqual(
            init["metrics"]["device_bytes"],
            dict(max_rank=0, max_gpu_uuid="a", maximum=8, rank_sum=13),
        )
        self.assertEqual(init["metrics"]["ibm_device_bytes"]["rank_sum"], 3)
        self.assertEqual(run["metrics"]["pinned_bytes"]["max_gpu_uuid"], "b")
        self.assertEqual(run["metrics"]["device_bytes"]["max_rank"], 0)
        self.assertEqual(
            usage["metrics"]["device_used_bytes"]["by_gpu"]["b"],
            dict(max_rank=1, maximum=20),
        )
        with self.assertRaisesRegex(ValueError, "incomplete rank to GPU mapping"):
            summarize(lines[:3], 2)
        with self.assertRaisesRegex(ValueError, "GPU changed"):
            summarize(
                lines + [lines[2].replace("gpu_uuid=b", "gpu_uuid=a") + " step=2"], 2
            )

    def test_shared_device_observations_and_legacy_log(self):
        lines = [
            f"LBM_RESOURCE phase=initialize rank={rank} window=init gpu_uuid=a "
            f"device_used_bytes={used} sampled_peak_device_used_bytes=14 "
            "device_total_bytes=32 pinned_live_bytes=4"
            for rank, used in [(1, 12), (0, 10)]
        ]
        metrics = summarize(lines, 2)[0]["metrics"]
        for key in (
            "device_used_bytes",
            "sampled_peak_device_used_bytes",
            "device_total_bytes",
        ):
            self.assertNotIn("rank_sum", metrics[key])
        self.assertEqual(
            metrics["device_used_bytes"]["by_gpu"], {"a": dict(max_rank=1, maximum=12)}
        )
        self.assertEqual(metrics["sampled_peak_device_used_bytes"]["max_rank"], 0)
        self.assertEqual(metrics["pinned_live_bytes"]["rank_sum"], 8)
        legacy = [line.replace(" window=init gpu_uuid=a", "") for line in lines]
        self.assertEqual(
            summarize(legacy, 2)[0]["metrics"]["device_used_bytes"],
            dict(max_rank=1, maximum=12, rank_sum=22),
        )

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
