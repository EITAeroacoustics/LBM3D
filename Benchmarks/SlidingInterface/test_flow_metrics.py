"""Independent manufactured checks for the rotating-flow diagnostics."""

import math
import unittest

import numpy as np

from .flow_metrics import _wall_history, annulus, vortex


class FlowTests(unittest.TestCase):
    def test_wall_sums_before_time_average(self):
        rows = [
            [t, side, 0, side * t, -t, -side, 1 - side]
            for t in (1, 2, 16, 17)
            for side in (1, 0)
        ]
        history = _wall_history(rows[::-1], 17, True)
        np.testing.assert_array_equal(history[-1], [0, 17, -34, -1, 1])
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                _wall_history(invalid, 17, True)

    def test_fixed_disk_curl(self):
        z, y = np.indices((160, 192)) + 0.5
        y, z = y - 96, z - 80
        a, b = y - 55, z - 8
        disk = a * a + b * b <= 400
        field = np.stack(
            (y, z, np.ones_like(y), np.zeros_like(y), 0.06 - 0.001 * b, 0.001 * a),
            axis=-1,
        )
        field[y * y + z * z < 32**2, 4:] = np.nan  # Never difference across the seam.
        result = vortex(field)
        self.assertAlmostEqual(result["peak"], 0.002)
        self.assertAlmostEqual(result["centroid_y"], 55)
        self.assertAlmostEqual(result["centroid_z"], 8)
        self.assertAlmostEqual(result["circulation"], 0.002 * disk.sum())
        self.assertAlmostEqual(result["energy"], 0.5e-6 * (a * a + b * b)[disk].sum())

    def test_couette_sign_and_length(self):
        # Independent coefficients from the imposed two tangential speeds.
        coeff = np.linalg.solve([[10, 0.1], [36, 1 / 36]], [0.01, 0])
        radii = np.array([10.5, 21.5, 22.5, 35.5])
        speed = coeff[0] * radii + coeff[1] / radii
        values = np.zeros((len(radii), 6))
        values[:, 1] = radii
        values[:, 4] = -speed
        torque = 2 * math.pi * 10**2 * 4 * (2 * coeff[1] / 100) / 6
        result = annulus(values, -torque, torque)
        self.assertLess(result["tangential_relative_l2"], 1e-14)
        self.assertAlmostEqual(result["inner_ratio"], 1)
        self.assertAlmostEqual(result["outer_ratio"], 1)
        self.assertEqual(result["net_over_steady"], 0)
