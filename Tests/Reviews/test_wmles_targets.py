"""Lightweight coverage checks for the batched WMLES test drivers."""

import contextlib
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from Benchmarks.ChannelWMLES.compare_mkm import compare, first_cell_average
from Benchmarks.ChannelWMLES.statistics_window import DRIVE, check_impulses, summarize
from Benchmarks.CurvedWMLES.report import audit
from Benchmarks.TGV3D.smagorinsky_decay import peak_by_offset
from Tests.Core import channel_wmles

with patch.object(
    sys, "path", [str(Path(__file__).parents[1] / "Preprocess"), *sys.path]
):
    import T71_eb_gpu as t71
    from Benchmarks.CurvedWMLES.production_check import (
        check_mpi_exit,
        check_publication,
        checked_peak,
        digest,
        loads,
    )

with patch.object(
    sys, "path", [str(Path(__file__).parents[2] / "Benchmarks/CurvedWMLES"), *sys.path]
):
    from j_fixed import check_startup


class TargetTest(unittest.TestCase):
    def test_j_startup_checks_reported_run_and_each_rank(self):
        log = (
            "REFINED_SURFEL_CHECK ranks=2 surfels=1 level_steps=60,120,240,480 "
            "time=120 coarse_dt=2 fluid_volume=1 fluid_mass=1\n"
            "REFINED_SURFEL_EXIT rank=1 pid=71 teardown_us=5\n"
            "REFINED_SURFEL_EXIT rank=0 pid=70 teardown_us=6\n"
        )
        check_startup(log, 48, 60, 2)
        for old, new in (
            ("ranks=2", "ranks=1"),
            (",480", ",479"),
            ("time=120", "time=119"),
            ("dt=2", "dt=1"),
            ("rank=1", "rank=0"),
            ("pid=70", "pid=0"),
            ("fluid_mass=1", "fluid_mass=1e999"),
            ("fluid_volume=1", "fluid_volume=0"),
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check_startup(log.replace(old, new), 48, 60, 2)
        check_mpi_exit(log)
        for message in (
            "finwait timeout fired",
            "exiting improperly",
            "TERMINATED WITHOUT SYNC",
        ):
            with self.subTest(message=message), self.assertRaises(ValueError):
                check_mpi_exit(log + message + "\n")

    def test_curved_checkpoint_publication_and_level_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            magic = "LBM3D_RESTART_HDF5_3"
            header = (
                f"{magic} 5 4 mpio storage=2\n1\n2\n3\n4\n0 5\n1 10\n2 20\n3 40\n"
                "D3Q19\ndt 0 2\ndt 1 1\ndt 2 0.5\ndt 3 0.25\n"
            )
            (path / "Header").write_text(header)
            marker = path / "Complete"
            with self.assertRaises(FileNotFoundError):
                check_publication(path, 5)
            marker.write_text(f"{magic} {digest(header.encode(), 0)}\n")
            check_publication(path, 5)
            with self.assertRaises(AssertionError):
                check_publication(path, 12)
            header = header.replace("3 40", "3 39")
            (path / "Header").write_text(header)
            with self.assertRaises(AssertionError):
                check_publication(path, 5)
            marker.write_text(f"{magic} {digest(header.encode(), 0)}\n")
            with self.assertRaises(AssertionError):
                check_publication(path, 5)

    def test_curved_restart_and_final_only_extrema(self):
        first = "LBM_COMPOSITE_EXTREMA step=6 min_rho=1 min_f=0.02 max_ma=0.25\n"
        last = first.replace("step=6", "step=7").replace("0.25", "0.28")
        self.assertEqual(checked_peak(first + last, range(6, 8)), 0.28)
        self.assertEqual(checked_peak(last, [7]), 0.28)
        for bad in (
            "",
            last + last,
            first,
            last + "LBM_MACH_PEAK step=7 max_ma=0.32\n",
            last.replace("rho=1", "rho=0"),
            last.replace("0.02", "inf"),
            last.replace("0.28", "nan"),
            last.replace("0.28", "0.3"),
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                checked_peak(first + bad, [6, 7])
        row = "LBM_IBM_LOAD step=6 force=1,2,3 torque=4,5,6\n"
        self.assertEqual(loads(row)[6].tolist(), [1, 2, 3, 4, 5, 6])
        for bad in (row * 2, row.replace(",5,6", ""), row.replace(",6", ",nan")):
            with self.assertRaises(AssertionError):
                loads(bad)

    def test_curved_subcycle_failure_and_invalid_records(self):
        states = "".join(
            f"WALL_STATE level={level} step={step} cells=8 "
            "min_f=0.02 min_rho=1 max_ma=0.2\n"
            for level in range(4)
            for step in range((1 << level) + 1)
        )
        log = (
            states + "REFINED_SURFEL_LEDGER step=1 mass_residual=0 "
            "momentum_residual=0,0,0 fluid_mass=8\n"
            "REFINED_SURFEL_LOAD step=1 force=1,0,0\nREFINED_SURFEL_PASS\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.log"
            path.write_text(log)
            self.assertTrue(audit(path, 0.1, 1)["state_and_ledger_pass"])
            # A finite violation on the half step remains reportable.
            marker = "level=3 step=4"
            left, right = log.split(marker)
            path.write_text(left + marker + right.replace("0.2\n", "0.3\n", 1))
            result = audit(path, 0.1, 1)
            self.assertFalse(result["state_and_ledger_pass"])
            self.assertEqual((result["level"], result["level_step"]), (3, 4))
            for key, value in (
                ("min_f=0.02", "min_f=nan"),
                ("min_rho=1", "min_rho=inf"),
                ("fluid_mass=8", "fluid_mass=0"),
                ("0,0,0", "0,0"),
            ):
                path.write_text(left + marker + right.replace(key, value, 1))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit(path, 0.1, 1)

    def test_tgv_offsets_retain_endpoints_and_reject_missing_samples(self):
        # A quadratic energy decay has its maximum slope at the last interior
        # sample. Neither the first step nor an aligned end may be duplicated.
        rows = [
            dict(step=t, time=t / 0.04, mean_kinetic=(100 - t**2) * 0.04**2)
            for t in range(1, 9)
        ]
        peaks = peak_by_offset(rows, 4, 4)
        self.assertEqual([p["samples"] for p in peaks], [3, 3, 4, 4])
        self.assertEqual([p["dissipation_peak_time"] for p in peaks], [4, 5, 6, 7])
        for result, expected in zip(peaks, (9, 9, 10, 11)):
            self.assertAlmostEqual(result["dissipation_peak"], expected)
        with self.assertRaises(ValueError):
            peak_by_offset(rows[:2] + rows[3:], 4, 4)

    def test_transport_and_mapping_share_ten_steps(self):
        self.assertEqual(t71.cases_for(), [(0.0, (2,)), (0.02, (1, 2, 10))])
        self.assertEqual(t71.cases_for(["mapping"]), [(0.02, (10,))])
        self.assertEqual(
            t71.cases_for(["mapping", "transport", "mapping"]),
            [(0.02, (1, 2, 10))],
        )
        with self.assertRaises(ValueError):
            t71.cases_for(["limiter"])

    def test_channel_record_order(self):
        blocks = [b"second", b"first", b"second"]
        expected = hashlib.sha256(b"".join(hashlib.sha256(b).digest() for b in blocks))
        with patch.object(
            channel_wmles, "checked_records", return_value=enumerate(blocks)
        ):
            self.assertEqual(channel_wmles.digest(None), expected.hexdigest())
            with self.assertRaises(AssertionError):
                channel_wmles.digest(None)

    def test_channel_requires_all_layers_per_rank(self):
        with (
            patch.dict(
                os.environ, CUDA_VISIBLE_DEVICES="3,1,2,0", LBM_GPU_MAP="3,1,2,0"
            ),
            patch.object(channel_wmles.subprocess, "run") as launch,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = launch.return_value
            result.returncode = 0
            result.stdout = "".join(
                f"CHANNEL_OK layer={layer} contract=1 worst=0\n"
                for layer in (1, 2, 3, 4)
            )
            channel_wmles.check(None, "cpu", "gpu", "channel", ["impulse"])
            self.assertEqual(
                [call.kwargs["env"]["LBM_GPU_MAP"] for call in launch.call_args_list],
                ["3", "3,1", "3,1,2,0"],
            )
            result.stdout = result.stdout.replace("layer=3", "layer=1")
            with self.assertRaises(AssertionError):
                channel_wmles.check(None, "cpu", "gpu", "channel", ["impulse"])


class WindowTest(unittest.TestCase):
    def test_matched_time_and_late_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "history"
            raw = self.pilot(40000, 100)
            path.write_text(
                raw.replace("BIN 40000 0 0.07", "BIN 40000 0 0.17").replace(
                    "min_f=0.02\nCHANNEL_OK", "min_f=0.01\nCHANNEL_OK"
                )
            )
            early = summarize(path, history=True, through=10)
            self.assertEqual(early["minimum_sampled_f"], 0.02)
            self.assertEqual(early["tail"]["end"], 10000)
            self.assertEqual(len(early["blocks"]), 1)
            last = summarize(path)
            self.assertLess(early["profile"][0]["u_plus"], last["profile"][0]["u_plus"])
            self.assertEqual(last["minimum_sampled_f"], 0.01)
            with self.assertRaises(ValueError):
                summarize(path, through=50)
            path.write_text(raw.replace("BIN 40000 0", "BIN 40000 1"))
            with self.assertRaises(ValueError):
                summarize(path, through=10)

    def test_observation_height_and_signed_stress(self):
        # A kink at y=1/8 gives a different center value and cell average.
        table = [(0.0, 0.0, 0.0, 0.0), (0.125, 2.0, 1.0, 0.0), (1.0, 2.0, 1.0, 0.0)]
        self.assertAlmostEqual(first_cell_average(table, 4), 1.5)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "window"
            path.write_text(self.pilot(20000, 100))
            summary = summarize(path, history=True)
            summary["profile"][0]["minus_uv_plus"] = 2.0
            summary["profile"][-1]["minus_uv_plus"] = -4.0
            result = compare(summary, table)
            probe = result["probes"]["first"]
            self.assertAlmostEqual(probe["mkm_u_plus"], 2.0)
            self.assertAlmostEqual(probe["resolved_minus_uv"], 3.0)
            self.assertEqual(result["probes"]["second"], result["probes"]["sample"])
            self.assertAlmostEqual(result["first_two_u_squared_error_share"], 0.5)
            for row in summary["profile"]:
                row["u_plus"] = 2.0
            self.assertIsNone(
                compare(summary, table)["first_two_u_squared_error_share"]
            )
            summary["profile"].reverse()
            with self.assertRaises(ValueError):
                compare(summary, table)

    def test_mach_audit_respects_cutoff_and_profile_cadence(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pilot"
            path.write_text(self.pilot(12000, 100))
            early = summarize(path, through=10)
            full = summarize(path)
            self.assertEqual(early["peak_ma"], 0.12)
            # The first peak precedes the first profile. The second falls
            # one step beyond the cutoff at ten friction times.
            path.write_text(self.pilot(12000, 100, mach_audit={99: 0.21, 10001: 0.25}))
            early["peak_ma"] = 0.21
            full["peak_ma"] = 0.25
            self.assertEqual(summarize(path, through=10), early)
            self.assertEqual(summarize(path), full)

    @staticmethod
    def pilot(steps=100, interval=1, mach_audit=None):
        # The two sides and the spanwise impulse differ. For unit cadence,
        # alternating requests distinguish old and post-update samples.
        lines = []
        for t in range(0, steps + 1, interval):
            a = 0.5 if t % 2 == 0 else 1.5
            stress = a * DRIVE
            momentum = 0.07 + (t % 2) * DRIVE / 8
            if t:
                if mach_audit is not None:
                    for step in range(t - interval + 1, t):
                        lines.append(
                            f"CHANNEL_MACH step={step} peak_Ma={mach_audit.get(step, 0.12)}"
                        )
                for j in range(8):
                    shear = stress * ({1: 0.5, 6: 1.5}.get(j, 0))
                    lines.append(f"BIN {t} {j} 0.07 0 0 0 {shear}")
            lines.append(
                f"CHANNEL step={t} peak_Ma=0.12 bulk=0.07 variance_y=0 "
                f"momentum={momentum} momentum_z={-t * DRIVE / 4} stress={stress} rho=1"
            )
            if t:
                amount = DRIVE * interval * (2 - a if interval == 1 else 1.0)
                lines.append(
                    f"CHANNEL_WALL begin={t - interval} end={t} low_x={0.5 * amount} high_x={1.5 * amount} "
                    f"low_z=0 high_z={2 * DRIVE * interval} min_f=0.02"
                )
        return "\n".join(
            [
                *lines,
                "CHANNEL_OK layer=2 contract=0 integrate=1 wide=0 asymmetric=1 box_mode=1",
            ]
        )

    def test_old_state_impulse_and_missing_record(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pilot"
            raw = self.pilot()
            path.write_text(raw)
            self.assertLess(check_impulses(path)["worst"], 1e-13)
            for old, new in (
                ("begin=0", "begin=1"),
                ("min_f=0.02", "min_f=0"),
                ("low_z=0", "low_z=1"),
                ("low_x=4e-06", "low_x=9e-06"),
                ("CHANNEL_WALL ", "IGNORED "),
                ("integrate=1", "integrate=0"),
            ):
                with self.subTest(old=old), self.assertRaises(ValueError):
                    path.write_text(raw.replace(old, new, 1))
                    check_impulses(path)

    def test_sparse_sampling_is_not_a_budget(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "window"
            path.write_text(self.pilot(20000, 100))
            summary = summarize(path, history=True)
            self.assertEqual(summary["minimum_sampled_f"], 0.02)
            for window in [summary["tail"], *summary["windows"], *summary["blocks"]]:
                self.assertAlmostEqual(window["integral"]["balance"], 0.0)
                self.assertAlmostEqual(window["integral"]["balance_z"], 0.0)
                self.assertAlmostEqual(window["estimated_balance"], -0.5)
                self.assertAlmostEqual(window["sampled_stress_error"], -0.5)

    def log(self):
        rows = []
        for t in range(0, 20001, 2000):
            if t:
                for j in reversed(range(8)):
                    rows.append(f"BIN {t} {j} {t} 0 -1 1 {j + t}")
            rows.append(
                f"CHANNEL step={t} peak_Ma=0.1 bulk=0.07 variance_y=0.1 "
                "momentum=0.07 stress=0.1 rho=1"
            )
        return "\n".join([*rows, "CHANNEL_OK layer=2 contract=0"])

    def test_history_and_final_profile_use_different_windows(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "log"
            path.write_text(self.log())
            summary = summarize(path, history=True)
            self.assertEqual(len(summary["windows"]), 5)
            self.assertEqual(summary["blocks"][0]["stress"], [6001, 6006])
            self.assertEqual(summary["blocks"][1], summary["tail"])
            self.assertEqual(summary["profile"][2]["wall_stress"], 16002)

    def test_early_profile_corruption_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "log"
            for replacement in ("BIN 2000 1 2000", "BIN 2000 2 nan", "BIN 1000 2 2000"):
                path.write_text(self.log().replace("BIN 2000 2 2000", replacement))
                with self.assertRaises(ValueError):
                    summarize(path)
