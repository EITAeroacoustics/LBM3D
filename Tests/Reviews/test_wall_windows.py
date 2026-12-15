"""All-fine EB2 wall windows, including a limiter invisible to coarse sampling."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from Tools.wmles_regression import SAMPLED, SCRIPTS, supplement

with patch.object(
    sys, "path", [str(Path(__file__).parents[1] / "Preprocess"), *sys.path]
):
    from wall_feedback_window import compare_windows, read_windows
    from wall_sensitivity import (
        REJECTED,
        check_d48_response,
        execute,
        reduce_study,
        reference_errors,
    )
    from wall_window_contract import body_load, check_shear, readback, verify_launch


class SensitivityTest(unittest.TestCase):
    def test_only_completed_balance_rejection_can_finish_a_pair(self):
        with tempfile.TemporaryDirectory() as work:
            log = Path(work) / "wall.log"
            for code, line, paired in (
                (1, REJECTED, False),
                (2, REJECTED, True),
                (1, "incomplete", True),
                (1, REJECTED, True),
            ):
                cmd = [
                    sys.executable,
                    "-c",
                    f"print({line!r}); raise SystemExit({code})",
                ]
                if paired and line == REJECTED and code == 1:
                    self.assertGreater(execute(cmd, work, {}, log, paired=paired), 0)
                else:
                    with self.assertRaises(RuntimeError):
                        execute(cmd, work, {}, log, paired=paired)

    def test_d48_cannot_hide_bad_shares_by_clipping(self):
        rows = [[step, 0, "1", "3", "0", "1", "0"] for step in range(8)]
        check_d48_response(rows)
        for column, value in ((2, "0.999"), (4, "1"), (6, "1e-17")):
            modified = [row.copy() for row in rows]
            modified[6][column] = value
            with self.assertRaisesRegex(ValueError, "fine step 6"):
                check_d48_response(modified)

    def test_reference_preserves_strict_facet_tolerance(self):
        rows = [
            f"WALL_REFERENCE step={i} peak=2e-14 area=1e-10 volume=0.001 failures=0"
            for i in range(8)
        ]
        text = "\n".join(rows)
        self.assertEqual(reference_errors(text), 2e-14)
        for bad in (
            "\n".join(rows[:-1]),
            text.replace("failures=0", "failures=1", 1),
            text.replace("2e-14", "1e-10", 1),
        ):
            with self.assertRaises(ValueError):
                reference_errors(bad)

    @staticmethod
    def observations():
        lines = [
            "WALL_SUPPORT facets=3 dx=0.125 links=16 sources=8 cross_links=4 cross_sources=2",
            "WALL_DISTANCE cells=1 area=2",
            "WALL_DISTANCE cells=2 area=1",
        ]
        for step in range(8):
            lines.extend(
                [
                    f"WALL_SENSITIVITY step={step} region=0 facets=2 area=2 distance=2 "
                    "y_plus=4 peak=3 support=12 cross=0 shifted=0 changed=0 limited=0 "
                    "target=2 loss=0 height=0 interpolation=0 combined=0",
                    f"WALL_SENSITIVITY step={step} region=3 facets=1 area=1 distance=2 "
                    "y_plus=5 peak=5 support=4 cross=1 shifted=1 changed=1 limited=1 "
                    "target=1 loss=0.1 height=3 interpolation=2 combined=1",
                ]
            )
        return "\n".join(lines)

    def test_integrals_use_area_and_all_steps(self):
        data = reduce_study(self.observations(), False)
        self.assertEqual(data["all"]["area"], 3)
        self.assertEqual(data["all"]["distance"], 4 / 3)
        self.assertEqual(data["all"]["y_plus"], 3)
        self.assertEqual(data["all"]["support"], 16 / 3)
        self.assertEqual(data["all"]["cross"], 1 / 3)
        self.assertEqual(data["all"]["mean_stress"], 8)
        self.assertEqual(data["all"]["combined"], 8)
        self.assertEqual(data["regions"]["corner_multiple"]["relative_loss"], 0.1)
        with self.assertRaises(ValueError):
            reduce_study(self.observations(), True)

    def test_bad_study_is_rejected(self):
        text = self.observations()
        for old, new in (
            ("step=7", "step=6"),
            ("region=3", "region=4"),
            ("shifted=1", "shifted=2"),
            ("peak=5", "peak=4"),
            ("cross=1", "cross=nan"),
            ("cross_sources=2", "cross_sources=5"),
            ("combined=1", "combined=6"),
            ("combined=1", "combined=0"),
            ("cells=2", "cells=1"),
            ("facets=3", "facets=4"),
            ("target=1", "target=1 target=1"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                reduce_study(text.replace(old, new, 1), False)


class ShearTest(unittest.TestCase):
    @staticmethod
    def ledger():
        rows = []
        for step in range(8):
            rows.extend(
                (
                    f"WALL_FEEDBACK step={step} error=0 factor=0.5 groups=3 limited=1 requested_l1=4 withheld_l1=2",
                    f"WALL_SHEAR step={step} area=2 single=1 independent=1 limited=1 target_l1=5 baseline_l1=1 "
                    "applied_l1=3 loss_l1=2 increment_l1=2 multiple_loss=1 rms=1 peak=2 free_peak=0 normal=0 worst=1,2,3",
                    f"WALL_CONSTRAINT step={step} first_hit=0 later_hit=1 receiver=1 both=1 min_room=0.03",
                    f"WALL_REACTION step={step} correction=2 couple=1 total=3 moment=1 loads=1 error=0",
                    f"WALL_READBACK completed={step + 1} receivers=10 digest={step} min_f=0.01 max_df=1e-9 dm=-1e-11 dj=1e-10 dl=1e-11",
                )
            )
        return "\n".join(rows)

    def test_separate_ledgers(self):
        raw = self.ledger()
        self.assertEqual(len(check_shear(raw, True)), 8)
        for old, new in (
            ("completed=8", "completed=7"),
            ("receivers=10", "receivers=9"),
            ("min_f=0.01", "min_f=0"),
            ("dm=-1e-11", "dm=nan"),
            ("withheld_l1=2", "withheld_l1=1"),
            ("increment_l1=2", "increment_l1=3"),
            ("free_peak=0", "free_peak=0.1"),
            ("normal=0", "normal=1"),
            ("loads=1", "loads=0"),
            ("moment=1", "moment=nan"),
            ("both=1", "both=0"),
        ):
            with self.subTest(field=old), self.assertRaises(AssertionError):
                check_shear(raw.replace(old, new, 1), True)
        with self.assertRaises(AssertionError):
            readback(raw + "\n" + raw.splitlines()[-1], 8)

    def test_signed_load(self):
        line = "REFINED_SURFEL_LOAD step=1 force=-1,2,3 torque=4,-5,6"
        self.assertEqual(body_load(line), (-1, 2, 3, 4, -5, 6))
        with self.assertRaises(AssertionError):
            body_load(line.replace("-5", "inf"))


def segment(start, end, ranks=1, zero=False):
    lines = [
        "WINDOW_CASE sha256=" + "a" * 64,
        f"LBM_RUN_REFINED package=x version=V23 units=dimensionless ranks={ranks} levels=4 level_cells=8,8,8,8 ratio=2 nu=0.02",
        f"LBM_IBM_WINDOW_START coarse={start} fine={start * 8} width=16 loads=0",
    ]
    a = start
    while a < end:
        b = min((a // 16 + 1) * 16, end)
        for p in range(2):
            # f=3 consumes even old state 2. Two groups per substep,
            # one request of 9 with a half correction, all others 1.
            hit = not zero and a == 0 and p == 0
            n = (b - a) * 4
            lines.append(
                f"LBM_IBM_WINDOW begin={a} end={b} fine_begin={a * 8} fine_end={b * 8} "
                f"parity={p} steps={n} groups={2 * n} limited={int(hit)} first={3 if hit else 0} "
                f"minimum={0.5 if hit else 1} requested_l1={0 if zero else 2 * n + 8 * hit} "
                f"withheld_l1={4.5 * hit}"
            )
        a = b
    lines.append(
        f"CASE PACKAGE completed step={end} time=1 fine_step={8 * end} level_steps={end},{2 * end},{4 * end},{8 * end}"
    )
    return "\n".join(lines) + "\n"


class SelectionTest(unittest.TestCase):
    def test_coverage_and_package_reuse(self):
        paths = list(SCRIPTS)
        for path in paths:
            self.assertTrue((Path(__file__).parents[2] / path).is_file())
        plan = dict(
            jobs={key: ["geometry"] for key in (*SAMPLED, "wallguard-package")},
            arguments={},
            unmapped=paths + ["unknown.cpp"],
            covered={},
        )
        result = supplement(paths, plan)
        self.assertEqual(result["unmapped"], ["unknown.cpp"])
        self.assertTrue(
            {
                "channel",
                "wall-window",
                "wall71",
                "window-unit",
                "wallsampling",
                "wall-sensitivity",
                "wall-receiver",
                "wall-energy",
                "receiver-unit",
                "energy-unit",
                "wall-sampled-suite",
                "wallguard-package",
            }
            <= result["jobs"].keys()
        )
        self.assertEqual(set(result["covered"]), set(SAMPLED))
        self.assertEqual(result["arguments"]["wall-sampled-suite"], ["--sampled-suite"])

    def test_contact_change_adds_shear_checks_without_removing_core_review(self):
        path = "Source/Preprocess/EbWallGuardBuilder.H"
        plan = dict(jobs={"69": [path]}, unmapped=[path], arguments={}, covered={})
        supplement([path], plan)
        self.assertEqual(plan["unmapped"], [path])
        self.assertTrue(
            {"69", "wall71", "wallsampling-package", "wall-sensitivity", "wall-window"}
            <= plan["jobs"].keys()
        )

    def test_no_loss_of_filtered_jobs_or_other_coverage(self):
        path = "Source/Application/RunPlan.cpp"
        plan = dict(
            jobs={key: ["base"] for key in (*SAMPLED, "75")},
            unmapped=[path],
            arguments={"wallgroup": ["--only", "FixedSTL"]},
            covered={},
        )
        supplement([path], plan)
        self.assertIn("wall-window", plan["jobs"])
        self.assertIn("75", plan["jobs"])
        self.assertFalse(plan["covered"])
        self.assertEqual(plan["unmapped"], [path])
        with self.assertRaises(ValueError):
            supplement([], dict(core_only=True))


class WindowTest(unittest.TestCase):
    def test_requested_partition_and_callback_are_observed(self):
        text = segment(0, 2)
        verify_launch(text, 1, 16, 0)
        for settings in ((4, 16, 0), (1, 1, 0), (1, 16, 1), (1, 0, 0)):
            with self.assertRaises(AssertionError):
                verify_launch(text, *settings)

    def read(self, *chunks, steps=2):
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for i, chunk in enumerate(chunks):
                p = Path(root) / f"{i}.log"
                p.write_text(chunk)
                paths.append(p)
            return read_windows(paths, steps)

    def test_hidden_limit_and_weighted_loss(self):
        report, _ = self.read(segment(0, 2))
        sums = report["totals"]
        self.assertEqual(
            (sums["steps"], sums["groups"], sums["limited"], sums["first"]),
            (16, 32, 1, 3),
        )
        self.assertEqual((sums["requested"], sums["withheld"]), (40, 4.5))
        self.assertEqual(
            (sums["limited_fraction"], sums["withheld_fraction"]), (1 / 32, 4.5 / 40)
        )
        self.assertIsNone(
            self.read(segment(0, 2, zero=True))[0]["totals"]["withheld_fraction"]
        )

    def test_restart_inside_window(self):
        direct = self.read(segment(0, 200), steps=200)
        split = self.read(segment(0, 73), segment(73, 200, 4), steps=200)
        compare_windows(split, direct)
        self.assertEqual(len(split[0]["windows"]), 13)
        self.assertEqual(split[0]["windows"][-1]["parity"][1]["steps"], 32)
        self.assertEqual(split[0]["partitions"], [1, 4])

    def test_malformed_or_incomplete(self):
        raw = segment(0, 2)
        for old, new in [
            ("first=3", "first=2"),
            ("parity=1", "parity=0"),
            ("steps=8", "steps=7"),
            ("fine_end=16", "fine_end=15"),
            ("requested_l1=24", "requested_l1=nan"),
            ("minimum=0.5", "minimum=0"),
            ("groups=16", "groups=15"),
            ("limited=1", "limited=0"),
            ("loads=0", "loads=1"),
            ("LBM_IBM_WINDOW begin", "LOST begin"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.read(raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            self.read(raw + raw.splitlines()[3] + "\n")

    def test_wrong_case_overlap_gap(self):
        for second in [
            segment(0, 3),
            segment(2, 3),
            segment(1, 3).replace("a" * 64, "b" * 64),
        ]:
            with self.assertRaises(ValueError):
                self.read(segment(0, 1), second, steps=3)
