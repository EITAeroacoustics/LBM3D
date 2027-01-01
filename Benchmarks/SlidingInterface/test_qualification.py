"""Unit checks for the three matched retirement studies, without a solver."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import math

import numpy as np

from . import qualification as q


class Qualification(unittest.TestCase):
    def test_transverse_relaxation(self):
        default = list(q.jobs("transverse"))
        self.assertEqual(default, list(q.jobs("transverse", 1, 0)))
        changed = list(q.jobs("transverse", 0.500144, 0.16))
        for old, new in zip(default, changed, strict=True):
            self.assertEqual(old[:3], new[:3])
            self.assertEqual(new[3], old[3] | dict(tau=0.500144, cs=0.16))
        for study in ("meridian", "tones", "vortex"):
            with self.assertRaises(ValueError):
                list(q.jobs(study, 0.68, 0))

    def test_filtered_group(self):
        original = list(q.jobs("meridian"))
        filtered = list(q.jobs("meridian_filtered"))
        self.assertEqual(len(filtered), 4)
        for old, new in zip(original, filtered):
            self.assertEqual(old[:3], new[:3])
            self.assertEqual(
                new[3], old[3] | ({"ring_filter": 1} if old[1] != "ref" else {})
            )

    def test_identity(self):
        for name, count in (("sphere", 3), ("vortex", 6), ("tones", 18)):
            jobs = list(q.jobs(name))
            self.assertEqual(len(jobs), count)
            self.assertEqual(len({(g, k) for g, k, *_ in jobs}), count)
            for _, k, c, e in jobs:
                self.assertEqual(c["coupled"], int(k != "ref"))
                self.assertFalse(c["coupled"] and c["cubic"])
                self.assertEqual(e["side_points"], 20 if k == "unified" else 40)
                self.assertEqual(
                    e["disk_points"],
                    e["side_points"] if name == "sphere" and c["coupled"] else 0,
                )
                self.assertEqual(c["spin"], 0.001)
                if name == "tones":
                    self.assertIn(e["wavelength"], q.TONES)

    def test_caps(self):
        jobs = list(q.jobs("caps"))
        self.assertEqual([j[1] for j in jobs], ["ref", "rings", "compact", "polar"])
        for (_, case, cfg, extra), points in zip(jobs, [0, 40, 20, 20]):
            self.assertEqual(cfg["coupled"], int(case != "ref"))
            self.assertEqual((cfg["shape"], cfg["cubic"], cfg["steps"]), (2, 0, 6284))
            self.assertEqual(extra["side_points"], 40)
            self.assertEqual(extra["disk_points"], points)
            self.assertEqual(extra.get("polar", 0), int(case == "polar"))
            self.assertEqual(extra["pressure_trace"], 1)

    def test_gradient_pairs_and_turns(self):
        jobs = list(q.jobs("gradient"))
        self.assertEqual(
            [j[1] for j in jobs], ["ref", "rings", "compact", "polar", "gradient"]
        )
        for _, case, cfg, extra in jobs:
            self.assertEqual(
                (cfg["steps"], cfg["cubic"], extra["side_points"]), (12568, 0, 40)
            )
            self.assertEqual(extra.get("gradient", 0), int(case == "gradient"))
            self.assertEqual(extra.get("polar", 0), int(case in ("gradient", "polar")))
        t = np.arange(12569)
        x = np.cos(2 * np.pi * 21 * t / q.N)
        ref = np.tile(x[:, None], (1, len(q.SENSORS)))
        changed = ref.copy()
        changed[10521:, 0] *= 1.1
        with patch.object(q, "trace", side_effect=[ref] * 4 + [changed]):
            result = q.caps(Path("."), "gradient")
        self.assertFalse(result["passed"])
        first, second = result["turns"]
        self.assertTrue(first["passed"])
        self.assertEqual(len(second["pairs"]), 6)
        for name, pair in second["pairs"].items():
            self.assertEqual(pair["failed_bands"], int(name.startswith("gradient_vs_")))
            self.assertEqual(
                [w["start"] for w in pair["probes"]["y+"]["windows"]], [6797, 10521]
            )

    def test_side_controls(self):
        jobs = list(q.jobs("curvature"))
        self.assertEqual(
            [x[1] for x in jobs],
            ["ref", "rings", "gradient", "side20", "side_curvature"],
        )
        for i, (_, _, cfg, extra) in enumerate(jobs):
            self.assertEqual((cfg["steps"], cfg["cubic"]), (12568, 0))
            self.assertEqual(extra["side_points"], 40 if i < 3 else 20)
            self.assertEqual(extra.get("gradient", 0), int(i >= 2))
            self.assertNotIn("side_gradient", extra)
            self.assertEqual(extra.get("side_curvature", 0), int(i == 4))
        x = np.cos(2 * np.pi * 21 * np.arange(12569) / q.N)
        ref = np.tile(x[:, None], (1, len(q.SENSORS)))
        changed = ref.copy()
        changed[10521:, 0] *= 1.1
        with patch.object(q, "trace", side_effect=[ref] * 4 + [changed]):
            result = q.caps(Path("."), "curvature")
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["against_controls"],
            dict(side20=True, side_curvature=False),
        )

    def test_meridian(self):
        jobs = list(q.jobs("meridian"))
        self.assertEqual([j[1] for j in jobs], ["ref", "pair", "spatial", "normal"])
        for i, (_, _, cfg, extra) in enumerate(jobs):
            self.assertEqual(
                (cfg["shape"], cfg["steps"], cfg["coupled"]), (1, 12568, int(i != 0))
            )
            self.assertEqual(extra.get("surface", 0), (0, 0, 2, 1)[i])
            self.assertEqual("side_points" in extra, i < 2)
            self.assertEqual(extra["disk_points"], 0)

    def test_transverse_controls(self):
        jobs = list(q.jobs("transverse"))
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({(g, k) for g, k, _, _ in jobs}), 24)
        for _, k, cfg, extra in jobs:
            self.assertEqual(bool(cfg["coupled"]), k != "ref")
            self.assertEqual(bool(extra["ring_filter"]), k == "filtered")
            self.assertEqual(extra["surface"], int(k != "ref"))
            self.assertEqual(abs(extra["amplitude"]), 0.0001)
        angle = np.arange(257) * math.tau * (0.04 + 1 / math.sqrt(3)) / 16
        y = np.cos(angle)[:, None] * np.ones((1, 6))
        self.assertNotIn("passed", q.wave_response(y, y, 16))
        weak = q.wave_response(y, 0.98 * y, 16)
        self.assertNotIn("passed", weak)
        self.assertAlmostEqual(weak["gain_db"], 20 * math.log10(0.98))
        delayed = np.cos(angle[:, None] - math.radians(2)) * np.ones((1, 6))
        shift = q.wave_response(y, delayed, 16)
        self.assertNotIn("passed", shift)
        self.assertAlmostEqual(shift["phase_deg"], -2.0)
        with self.assertRaises(ValueError):
            q.wave_response(0 * y, y, 16)

    def test_trace(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample"
            path.write_text("SI_PRESSURE 0 1 2\nSI_PRESSURE 1 3 4\n")
            self.assertEqual(q.trace(path, 1, 2).shape, (2, 2))
            for end in ("1 3 nan", "2 3 4", "0 3 4", "1 3"):
                path.write_text("SI_PRESSURE 0 1 2\nSI_PRESSURE " + end + "\n")
                with self.assertRaises(ValueError):
                    q.trace(path, 1, 2)

    def test_psd(self):
        t = np.arange(q.N)
        x = 3 + 2 * np.cos(2 * np.pi * 21 * t / q.N)
        s = q.spectrum(x)
        self.assertEqual(s.argmax(), 21)
        self.assertAlmostEqual(np.linalg.norm(s), math.sqrt(2), places=6)
        extra = q.spectrum(x + 0.2 * np.sin(2 * np.pi * 38 * t / q.N))
        result = q.band_metrics([s, s, extra])
        self.assertIn(38, result["extra_bins"])
        self.assertIsNone(result["bands"][-1]["delta_db"])
        self.assertEqual(result["bands"][1]["old_db"], 0)
        with self.assertRaises(ValueError):
            q.spectrum(x[1:])

    def test_sphere_screen(self):
        t = np.arange(q.STEPS["sphere"] + 1)
        x = np.cos(2 * np.pi * 21 * t / q.N)
        ref = np.tile(x[:, None], (1, len(q.SENSORS)))

        def compare(new):
            with patch.object(q, "trace", side_effect=[ref, ref, new]):
                return q.sphere(Path("."))

        self.assertTrue(compare(ref)["passed"])
        changed = ref.copy()
        changed[q.WINDOWS[1] :, 0] *= 1.1
        result = compare(changed)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_bands"], 1)
        weak = np.tile(np.cos(2 * np.pi * t / q.N)[:, None], (1, len(q.SENSORS)))
        with patch.object(q, "trace", side_effect=[weak, weak, weak]):
            self.assertFalse(q.sphere(Path("."))["passed"])
        extra = ref + 0.02 * np.cos(2 * np.pi * 38 * t / q.N)[:, None]
        self.assertFalse(compare(extra)["passed"])
        alternating = ref + 0.02 * (-1.0) ** t[:, None]
        result = compare(alternating)
        self.assertFalse(result["passed"])
        self.assertEqual(result["probes"]["z+"]["persistent"], [q.N // 2])
        alternating[: q.WINDOWS[1]] = ref[: q.WINDOWS[1]]
        self.assertTrue(compare(alternating)["passed"])

    def test_wave(self):
        t = np.arange(769)
        period = 24 * math.sqrt(3)

        def packet(center):
            return np.exp(-0.5 * ((t - center) / 18) ** 2) * np.cos(
                2 * np.pi * t / period
            )

        a, b = packet(107), packet(156)
        zero = t * 0.0
        ref = (a, zero, b)
        case = (a, 1e-5 * packet(175), b)
        row = q.tone_metric(ref, case, 24)
        self.assertNotIn("passed", row)
        self.assertTrue(row["transmission_resolved"])
        self.assertAlmostEqual(row["transmission_db"], 0)
        self.assertAlmostEqual(row["phase_deg"], 0)
        self.assertAlmostEqual(row["reflection_l2"], 1.0e-5, places=7)
        for bad in (
            (a, case[1], 1.1 * b),
            (a, case[1], np.roll(b, 1)),
            (a, case[1], zero),
            (a, packet(768), b),
        ):
            self.assertNotIn("passed", q.tone_metric(ref, bad, 24))
        self.assertFalse(
            q.tone_metric(ref, (a, zero, zero), 24)["transmission_resolved"]
        )
        self.assertAlmostEqual(
            q.tone_metric(ref, (a, a, b), 24)["reflection_l2"], 1.0, places=4
        )

    def test_archived_wave_replay_keeps_measurements(self):
        common = dict(study="transverse", limits=q._ARCHIVED_LIMITS)
        old = dict(
            **common,
            passed=False,
            waves={"16": {"normal": {"gain_db": -2.0, "passed": False}}},
        )
        now = dict(
            **common, scope="record_only", waves={"16": {"normal": {"gain_db": -2.0}}}
        )
        q.check_replay(old, now)
        self.assertFalse(old["passed"])
        now["waves"]["16"]["normal"]["gain_db"] = 0.0
        with self.assertRaises(ValueError):
            q.check_replay(old, now)
