"""Check SI06 similarity, load scales and the transverse force convention."""

import math
import unittest

from .refinement import coefficients, similarity
from .run import _load_range


class SphereStudy(unittest.TestCase):
    def test_detect_transient_after_scaled_startup(self):
        rows = [
            [4608, 1, 0, 0, -1000],
            [4624, 0, 0, 0, -23],
            [15360, -0.1, 0, 0, -145],
            [56556, 0, 0, 0, -22],
        ]
        self.assertIsNone(_load_range(rows[:1], 72))
        result = _load_range(rows, 72)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["min_torque"], rows[2])
        self.assertEqual(result["peak_axial_force"], rows[2])
        self.assertEqual(result["max_torque"], rows[-1])

    def test_matched_time_and_dimensionless_loads(self):
        for scale in (1, 2, 3):
            for sign in (-1, 1):
                cfg = similarity(scale, 6284, 0.04, sign * 0.001, 18, 0)
                self.assertAlmostEqual(cfg["steps"] * cfg["spin"], sign * 6.284)
                self.assertEqual(cfg["radius"], 18 * scale)
                force = 0.5 * math.pi * 12**2 * 0.04**2
                torque = -sign * scale * 8 * math.pi / 6 * 0.001 * 12**3
                data = coefficients(
                    24 * scale,
                    cfg["inflow"],
                    cfg["spin"],
                    [128 * scale**2, 0, force, -sign * force, torque],
                )
                self.assertAlmostEqual(data["Re_D"], 5.76)
                self.assertAlmostEqual(data["Re_spin"], 0.864)
                self.assertAlmostEqual(data["torque"], 1)
                self.assertAlmostEqual(data["force"][1], 1)
                self.assertAlmostEqual(data["force"][2], -sign)

    def test_no_flow_uses_viscous_scale(self):
        for scale in (1, 2, 3):
            cfg = similarity(scale, 512, 0, -0.001, 24, 0)
            data = coefficients(
                24 * scale, cfg["inflow"], cfg["spin"], [128 * scale**2, 0, 0.024, 0, 0]
            )
            self.assertEqual(data["Re_D"], 0)
            self.assertAlmostEqual(data["force"][1], 1)
            self.assertEqual(cfg["radius"], 24 * scale)
