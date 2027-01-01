"""Geometry, angular response, and complete Cartesian-to-ring transfer."""

from fractions import Fraction
from math import log2, pi, tau
import unittest

import numpy as np

from .cylinder import overlaps
from .revolution import fit, reconstruct, segment, shift, sphere, swept_areas


class SweptSurfaceTests(unittest.TestCase):
    def test_fixed_overlap_and_integer_shift(self):
        for start in (Fraction(1, 4), Fraction(-5, 16), Fraction(-1, 2**65)):
            expected = np.zeros((8, 8))
            for piece in overlaps(8, start):
                expected[piece.outer, piece.inner] = piece.fraction
            np.testing.assert_array_equal(swept_areas(8, 8, 8, start, 0), expected)

    def test_crossings(self):
        # A half-cell either side of zero leaves a triangle of mean area
        # 1/8 on each adjacent sector. A single midpoint would give identity.
        h = swept_areas(4, 4, 4, Fraction(7, 8), Fraction(1, 4))
        np.testing.assert_array_equal(h[:, 0], [0.75, 0.125, 0, 0.125])
        h = swept_areas(4, 4, 4, Fraction(7, 8), Fraction(3, 4))
        np.testing.assert_allclose(
            h[:, 0], [7 / 24, 1 / 3, 7 / 24, 1 / 12], rtol=0, atol=1e-15
        )
        np.testing.assert_allclose(
            swept_areas(6, 3, 5, Fraction(-1, 7), -2), 6 / 15, rtol=0, atol=1e-15
        )

    def test_unequal_area_adjoint_and_mass(self):
        area = next(segment((0, 2), (3, 4), 1, 1)).area
        ni, no = 5, 8
        ai, ao = area / ni, area / no
        for start, advance in (
            (Fraction(-1, 7), Fraction(1, 8)),
            (Fraction(3, 5), Fraction(-13, 8)),
        ):
            h = swept_areas(area, ni, no, start, advance)
            self.assertTrue((h >= 0).all())
            np.testing.assert_allclose(h.sum(axis=0), ai, atol=1e-12, rtol=0)
            np.testing.assert_allclose(h.sum(axis=1), ao, atol=1e-12, rtol=0)
            reverse = swept_areas(area, no, ni, -start, -advance)
            np.testing.assert_allclose(h.T, reverse, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                h,
                swept_areas(area, ni, no, start + advance, -advance),
                atol=1e-12,
                rtol=0,
            )
            u, v = np.linspace(0.5, 1, ni), np.linspace(-1, 1, no)
            outer, inner = h @ u / ao, reverse @ v / ai
            self.assertAlmostEqual(ao * (outer @ v), ai * (u @ inner), delta=1e-12)
            mass = ai * u
            self.assertAlmostEqual(((h / ai) @ mass).sum(), mass.sum(), delta=1e-12)

    def test_oblique_axis(self):
        origin = np.array([3.0, -5.0, 7.0])
        axis = np.array([2.0, 1.0, -2.0]) / 3
        e1 = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
        e2 = np.cross(axis, e1)
        for band in (
            *sphere(2, 5, 0.8),
            *segment((0, 1), (2, 3), 4, 0.8),
            *segment((0, 0), (0, 2), 3, 0.8),
        ):
            x, n = band.embed(origin, axis, e1, e2, -pi / 2)
            np.testing.assert_allclose(
                x[0], origin + band.axial * axis - band.radius * e2, atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(n @ axis, band.normal[0], atol=1e-12, rtol=0)
            speed = np.cross(-0.37 * axis, x - origin)
            np.testing.assert_allclose((speed * n).sum(axis=1), 0, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            band.embed(origin, axis, e1, -e2)


def response(n, cubic):
    errors = []
    theta = tau * np.arange(n) / n
    for mode in (1, 2, 4):
        wave = np.exp(1j * mode * theta)
        for delta in (0.25, 0.5, 0.75, -0.25, -0.5, -0.75):
            value = shift(wave, delta, cubic)
            exact = wave * np.exp(1j * mode * delta * tau / n)
            ratio = np.vdot(exact, value) / n
            errors.append(
                [
                    np.linalg.norm(value - exact) / np.sqrt(n),
                    abs(abs(ratio) - 1),
                    abs(np.angle(ratio)),
                ]
            )
    return np.max(errors, axis=0)


def traces(xyz):
    x, y, z = xyz.T
    return np.column_stack(
        (
            np.ones_like(x),
            x,
            y,
            z,
            np.sin(2 * x + 3 * y - 2 * z) + 0.2 * np.cos(4 * y + z),
        )
    )


def spatial(n, cubic, quadratic=True):
    """One-sided Cartesian samples -> ring -> rotated Cartesian ghost sites."""
    h = tau / n
    phase = 0.37 * h
    angles = np.arange(n) * h
    sites = np.column_stack((np.full(n, 0.31), np.cos(angles), np.sin(angles)))
    offsets = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    neighbours = (np.rint(sites / h)[:, None, :] + offsets) * h
    delta = (neighbours - sites[:, None, :]) / h
    stencil = np.linalg.norm(neighbours[:, :, 1:], axis=2) <= 1.0
    score = np.where(stencil, np.sum(delta**2, axis=2), np.inf)
    rows = np.arange(n)[:, None]
    indices = np.argsort(score)[:, :56]
    if not stencil[rows, indices].all():
        raise AssertionError("insufficient inner support")
    points = neighbours[rows, indices]
    fitted = fit(delta[rows, indices], quadratic) @ traces(
        points.reshape(-1, 3)
    ).reshape(n, 56, -1)
    np.testing.assert_allclose(
        fitted[:, 0, :4], traces(sites)[:, :4], atol=2e-13, rtol=0
    )
    # Every destination is a true Cartesian site inside the donor by < 1 lattice unit.
    ij = np.indices((2 * n + 1, 2 * n + 1)).reshape(2, -1).T - n
    yz = h * ij
    radius = np.linalg.norm(yz, axis=1)
    y, z = yz[(radius <= 1) & (radius > 1 - h)].T
    rotated = np.column_stack(
        (
            np.full_like(y, round(0.31 / h) * h),
            y * np.cos(phase) - z * np.sin(phase),
            y * np.sin(phase) + z * np.cos(phase),
        )
    )
    # Evaluate each polynomial about its own node before interpolating around the ring.
    value = reconstruct(
        sites, fitted, rotated, np.arctan2(rotated[:, 2], rotated[:, 1]), h, cubic
    )
    error = abs(value - traces(rotated))
    np.testing.assert_allclose(error[:, :4], 0, atol=2e-13, rtol=0)
    return np.sqrt(np.mean(error[:, -1] ** 2)), np.max(error[:, -1])


class Revolution(unittest.TestCase):
    def test_areas_and_normals(self):
        cases = [
            (segment((-2, 3), (3, 3), 7, 0.7), tau * 3 * 5),
            (segment((-2, 0), (-2, 3), 4, 0.7), pi * 9),
            (segment((3, 3), (3, 0), 4, 0.7), pi * 9),
            (segment((0, 1), (4, 4), 9, 0.7), pi * 5 * 5),
            (sphere(3, 16, 0.7), 4 * pi * 9),
        ]
        for bands, expected in cases:
            area = 0
            for b in bands:
                area += b.area
                xyz = b.points(-0.3)
                self.assertGreater(b.radius, 0)
                self.assertAlmostEqual(np.linalg.norm(b.normal), 1)
                velocity = np.column_stack((-xyz[:, 2], xyz[:, 1]))
                self.assertLess(abs((velocity * xyz[:, 1:]).sum(axis=1)).max(), 1e-12)
            self.assertAlmostEqual(area / expected, 1, delta=1e-12)

    def test_rows_and_columns(self):
        for delta in (0, 1, -2, 0.125, -0.5, 15.75, -16.0000000000001):
            for cubic in (False, True):
                a = shift(np.eye(16), delta, cubic)
                np.testing.assert_allclose(
                    a.T, shift(np.eye(16), -delta, cubic), atol=1e-14
                )
                np.testing.assert_allclose(a.sum(axis=1), 1, atol=1e-14, rtol=0)
                if not cubic:
                    self.assertTrue((a >= 0).all())
                if delta == int(delta):
                    np.testing.assert_array_equal(
                        a, np.eye(16)[(np.arange(16) + int(delta)) % 16]
                    )

    def test_convergence(self):
        linear, high = (
            np.array([response(n, flag) for n in (32, 64, 128)])
            for flag in (False, True)
        )
        self.assertGreaterEqual(log2(high[-2, 0] / high[-1, 0]), 3.5)
        self.assertTrue((high < linear).all())
        coarse, fine = (
            np.array([spatial(n, flag) for n in (64, 128, 256)])
            for flag in (False, True)
        )
        self.assertGreaterEqual(log2(fine[-2, 0] / fine[-1, 0]), 1.8)
        self.assertLess(fine[-1, 0], coarse[-1, 0])

    def test_reject(self):
        with self.assertRaises(ValueError):
            list(segment((0, 0), (0, 0), 3, 0.25))
        with self.assertRaises(ValueError):
            list(sphere(-1, 5, 1))
        with self.assertRaises(ValueError):
            fit(np.ones((1, 8, 2)))
        with self.assertRaises(ValueError):
            shift(np.ones(3), 0.5)


if __name__ == "__main__":
    for cubic in (False, True):
        for n in (32, 64, 128):
            print(
                "cubic",
                cubic,
                "N",
                n,
                "mode L2/amplitude/phase",
                response(n, cubic),
                "linear spatial",
                spatial(2 * n, cubic, False),
                "quadratic spatial",
                spatial(2 * n, cubic),
            )
    unittest.main()
