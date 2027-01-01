"""D24 pressure replay keeps the single-domain and method screens separate."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import sphere_pressure as sphere


class SpherePressure(unittest.TestCase):
    def setUp(self):
        self.phase = 2 * np.pi * np.arange(sphere.STEPS + 1)[:, None] / sphere.q.N
        signal = sum(np.cos(k * self.phase) for k in (8, 23, 61))
        self.ref = np.repeat(signal, 6, axis=1)

    def test_shared_bias(self):
        biased = self.ref.copy()
        biased[4237:, 1] *= 1.1
        report = sphere.compare(self.ref, biased, biased)
        self.assertTrue(report["comparison_vs_baseline"]["passed"])
        self.assertFalse(report["passed"])
        first, last = report["windows"]
        self.assertEqual(first["candidate_vs_ref"]["failed"], 0)
        self.assertEqual(last["candidate_vs_ref"]["failed"], 3)
        self.assertEqual(last["candidate_vs_ref"]["probe"], "y-")
        self.assertEqual(last["visible"], 18)
        self.assertTrue(sphere.compare(self.ref, biased, self.ref)["passed"])

    def test_zero_baseline_is_not_part_of_absolute_screen(self):
        silent = np.zeros_like(self.ref)
        report = sphere.compare(self.ref, silent, self.ref)
        self.assertTrue(report["passed"])
        self.assertFalse(report["comparison_vs_baseline"]["passed"])
        self.assertEqual(report["windows"][0]["baseline_vs_ref"]["failed"], 18)
        self.assertFalse(sphere.compare(self.ref, self.ref, silent)["passed"])

    def test_shared_extra_peak(self):
        changed = self.ref + 0.2 * np.cos(111 * self.phase)
        report = sphere.compare(self.ref, changed, changed)
        self.assertFalse(report["passed"])
        self.assertIn(111, report["persistent_vs_ref"]["z+"])

    def test_independent_wall(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "run.log"
            log.write_text("")
            sphere.wall_motion(log, 0.001, 0.001)
            with self.assertRaises(ValueError):
                sphere.wall_motion(log, 0, 0.001)
            row = "SI_WALL_SPIN 0.001\n"
            log.write_text(row)
            sphere.wall_motion(log, 0, 0.001)
            for invalid in (row * 2, "SI_WALL_SPIN nan\n", "SI_WALL_SPIN\n"):
                log.write_text(invalid)
                with self.assertRaises(ValueError):
                    sphere.wall_motion(log, 0, 0.001)
