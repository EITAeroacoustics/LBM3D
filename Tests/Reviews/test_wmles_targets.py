"""Lightweight coverage checks for the batched WMLES test drivers."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from Benchmarks.ChannelWMLES.compare_mkm import compare, first_cell_average
from Benchmarks.ChannelWMLES.statistics_window import DRIVE, check_impulses, summarize
from Benchmarks.TGV3D.smagorinsky_decay import peak_by_offset
from Tests.Core import channel_wmles

with patch.object(
    sys, "path", [str(Path(__file__).parents[1] / "Preprocess"), *sys.path]
):
    import T71_eb_gpu as t71
    import wall_sampling


class TargetTest(unittest.TestCase):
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
        self.assertEqual(t71.cases_for(False), [(0.0, (2,)), (0.02, (1, 2, 10))])
        self.assertEqual(
            t71.cases_for(True),
            [(0.0, (2,)), (0.10, (1,)), (0.02, (1, 2, 10))],
        )
        self.assertEqual(t71.cases_for(True, ["mapping"]), [(0.02, (10,))])
        self.assertEqual(
            t71.cases_for(True, ["mapping", "transport", "mapping"]),
            [(0.02, (1, 2, 10))],
        )
        with self.assertRaises(ValueError):
            t71.cases_for(False, ["limiter"])

    def test_sampling_matrix_and_duplicate_selection(self):
        self.assertEqual(len(set(wall_sampling.sampling_cases(None))), 17)
        self.assertEqual(
            list(wall_sampling.sampling_cases(["gap", "corner", "gap"])),
            [("gap", 0, 4), ("corner", 0, 1), ("corner", 0, 2), ("corner", 0, 4)],
        )

    def test_rejection_must_come_from_the_expected_case(self):
        line = (
            "sampling facets=2304 rejected=2304 entries=0 local_unique=0 "
            "error=0 stress_error=0 case=1"
        )
        wall_sampling.validate(line, 1, "gap", 4, True)
        for case, rejected in ((1, False), (0, True)):
            with self.assertRaises(AssertionError):
                wall_sampling.validate(line, case, "gap", 4, rejected)

    def test_channel_requires_all_layers_per_rank(self):
        with (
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
                [call.args[0][4] for call in launch.call_args_list], ["1", "2", "4"]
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

    @staticmethod
    def pilot(steps=100, interval=1):
        # The two sides and the spanwise impulse differ. For unit cadence,
        # alternating requests distinguish old and post-update samples.
        lines = []
        for t in range(0, steps + 1, interval):
            a = 0.5 if t % 2 == 0 else 1.5
            stress = a * DRIVE
            momentum = 0.07 + (t % 2) * DRIVE / 8
            if t:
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
