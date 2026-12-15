"""Independent point and surface checks for the periodic sliding reference."""

import math
import unittest
from fractions import Fraction

from . import frame
from .cylinder import Cylinder, mapping_metrics, overlaps, transfer


class FrameTests(unittest.TestCase):
    def test_quarter_turn_and_reverse(self):
        point = (9.0, 2.0, -3.0)
        inertial = (0.04, 0.01, 0.02)
        for sign in (1, -1):
            phase = sign * math.pi / 2
            omega = sign * 0.01
            local = (0.04, -sign * 0.01, -sign * 0.03)
            actual = frame.relative(inertial, point, phase, omega)
            inverse = frame.absolute(local, point, phase, omega)
            self.assertLess(math.dist(actual, local), 1e-16)
            self.assertLess(math.dist(inverse, inertial), 1e-16)

    def test_guo_populations_and_half_steps(self):
        point = (9.0, 2.0, -3.0)
        local = (0.04, -0.01, -0.03)
        # At omega=0.01, Coriolis gives (-6, 2) and centrifugal (2, -3)
        # in units of 1e-4 on the y,z plane.
        impulse = (0.0, -0.0004, -0.0001)
        self.assertLess(
            math.dist(frame._impulse(1, local, point, 0.01), impulse), 1e-18
        )
        before = (0.04, -0.0098, -0.02995)
        after = (0.04, -0.0102, -0.03005)
        for post, momentum in ((False, before), (True, after)):
            value = frame._recover(1, momentum, point, 0.01, post=post)
            self.assertLess(math.dist(value, local), 1e-16)
        # q=9 gives cu=0.05, cf=0.0004, u^2=0.0026 and u.F=0.000007.
        self.assertEqual(frame.DIRECTIONS[9], (1, -1, 0))
        eq = frame.equilibrium(1, local)
        source = frame._guo(local, impulse)
        self.assertAlmostEqual(eq[9], 1.1573275 / 36, delta=1e-16)
        self.assertAlmostEqual(source[9], 0.001359 / 36, delta=1e-19)

    def test_uniform_inertial_states(self):
        # Include tau=1 to catch reconstruction by division by 1 - 1/tau.
        for omega in (0.0, -0.007, 0.007):
            for velocity in ((0, 0, 0), (0.02, 0, 0), (0.02, -0.01, 0.03)):
                for nu in (0.06, 1 / 6):
                    with self.subTest(omega=omega, velocity=velocity, nu=nu):
                        metrics = frame.audit_collision(
                            velocity, (1.5, -3, 5), -0.41, omega, nu
                        )
                        for name, value in metrics.items():
                            if name.startswith("min_"):
                                self.assertGreater(value, 0, name)
                            else:
                                self.assertLessEqual(value, 2e-15, name)

    def test_invalid_collision_data(self):
        for nu in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                frame.audit_collision((0, 0, 0), (1, 2, 3), 0, 0, nu)


def clipped_arcs(count, turns):
    """Intersect every pair in exact turns, lifting the outer ring across the seam."""
    for inner in range(count):
        left = Fraction(inner, count) + turns % 1
        right = left + Fraction(1, count)
        for outer in range(2 * count):
            start = max(left, Fraction(outer, count))
            end = min(right, Fraction(outer + 1, count))
            if start < end:
                yield (inner, outer % count), (start, end)


class CylinderTests(unittest.TestCase):
    def test_common_end_planes_and_areas(self):
        cylinder = Cylinder(x_low=5, x_high=10, radius=3.0, rings=2)
        bands = list(cylinder.bands())
        side = [band for band in bands if band.face == "side"]
        self.assertEqual([band.x for band in side], [-2, -1, 0, 1, 2])
        self.assertTrue(all(band.count == 12 for band in side))
        self.assertAlmostEqual(
            sum(band.area_per_radian * math.tau for band in side), 30 * math.pi
        )
        for face, index in (("low", 5), ("high", 10)):
            cap = [band for band in bands if band.face == face]
            self.assertEqual([band.count for band in cap], [4, 12])
            for band in cap:
                self.assertEqual(band.x + cylinder.center[0], index)
                self.assertAlmostEqual(
                    band.width * band.area_per_radian, 9 * math.pi / 16
                )

    def test_invalid_geometry(self):
        for options in (
            {"x_low": 5.5},
            {"x_high": 32},
            {"radius": 16},
            {"rings": 0},
            {"sectors_at_center": 6},
        ):
            with self.assertRaises(ValueError):
                Cylinder(**options)

    def test_exact_intersections(self):
        count = 12
        for turns in (
            Fraction(0),
            Fraction(1, count),
            Fraction(-1, 2 * count),
            Fraction(17, 13),
            Fraction(-5, 7),
            Fraction(1, 2**65),
            Fraction(-1, 2**65),
        ):
            with self.subTest(turns=turns):
                reference = dict(clipped_arcs(count, turns))
                pieces = list(overlaps(count, turns))
                self.assertEqual(pieces, list(overlaps(count, turns - 3)))
                for piece in pieces:
                    left, right = reference.pop((piece.inner, piece.outer))
                    for endpoint, exact in (
                        (piece.start, left),
                        (piece.start + piece.width, right),
                    ):
                        diff = math.remainder(
                            endpoint - float(exact) * math.tau, math.tau
                        )
                        self.assertLess(abs(diff), 4e-15)
                    # Test the width separately, including sub-ulp positive overlaps.
                    width = float(right - left) * math.tau
                    self.assertAlmostEqual(piece.width / width, 1.0, delta=5e-16)
                    self.assertEqual(piece.fraction, float(count * (right - left)))
                self.assertFalse(reference)

    def test_negative_turn_and_adjoint(self):
        pieces = list(overlaps(4, Fraction(-1, 16)))
        pulse = [1, 0, 0, 0]
        self.assertEqual(transfer(pulse, pieces), [0.75, 0, 0, 0.25])
        self.assertEqual(transfer(pulse, pieces, to_inner=True), [0.75, 0.25, 0, 0])
        inner = [2, -1, 4, 5]
        outer = [-2, 4, 3, 1]
        forward = transfer(inner, pieces)
        reverse = transfer(outer, pieces, to_inner=True)
        self.assertEqual(sum(forward), sum(inner))
        self.assertEqual(sum(reverse), sum(outer))
        self.assertEqual(
            sum(a * b for a, b in zip(forward, outer)),
            sum(a * b for a, b in zip(inner, reverse)),
        )

    def test_half_pitch_modes(self):
        cylinder = Cylinder(rings=2)
        for turns in (Fraction(1, 24), Fraction(-1, 24)):
            metrics = mapping_metrics(cylinder, turns)["12"]
            self.assertEqual(metrics["subarcs"], 24)
            self.assertEqual(metrics["row_sum_error"], 0)
            self.assertEqual(metrics["column_sum_error"], 0)
            for mode in (1, 2, 4):
                result = metrics["modes"][str(mode)]
                self.assertAlmostEqual(
                    result["gain"], math.cos(mode * math.pi / 12), delta=2e-15
                )
                self.assertAlmostEqual(result["phase_error_rad"], 0, delta=1e-14)
