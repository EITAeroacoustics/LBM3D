"""Analytic surfaces of revolution and two distinct periodic transfer operators.

Coordinates are axial, radial cosine, radial sine in a common orthonormal
frame. No search, spatial field, or phase history is held by an angular map.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, cos, floor, hypot, isfinite, lcm, pi, sin, tau

import numpy as np


@dataclass(frozen=True)
class Band:
    axial: float
    radius: float
    area: float
    normal: tuple[float, float]  # axial and radial at the meridian midpoint
    count: int

    def points(self, phase=0.0):
        angle = np.arange(self.count) * (tau / self.count) + phase
        return np.column_stack(
            (
                np.full(self.count, self.axial),
                self.radius * np.cos(angle),
                self.radius * np.sin(angle),
            )
        )

    def embed(self, origin, axis, e1, e2, phase=0.0):
        """World points and unit normals for a right-handed orthonormal frame."""
        origin = np.asarray(origin, dtype=float)
        basis = np.array([axis, e1, e2], dtype=float)
        if (
            origin.shape != (3,)
            or basis.shape != (3, 3)
            or not isfinite(phase)
            or not np.isfinite(origin).all()
            or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-12, rtol=0)
            or np.linalg.det(basis) < 0
        ):
            raise ValueError(
                "Expected a finite origin and right-handed orthonormal basis"
            )
        local = self.points(phase)
        normal = local.copy()
        normal[:, 0] = self.normal[0]
        normal[:, 1:] *= self.normal[1] / self.radius
        return origin + local @ basis, normal @ basis


def swept_areas(area, inner, outer, start, advance):
    """Small dense reference for mean common areas H[outer, inner] over one step.

    start and signed advance are in turns of the inner grid relative to the
    outer grid. Supply Fraction values for exact alignment. Each angular edge
    starts at index/count. H maps inner averages to outer integrals, and H.T
    does the reverse. This integrates geometry only, with states held fixed.
    """
    if (
        not isfinite(area)
        or area <= 0
        or not isfinite(start)
        or not isfinite(advance)
        or type(inner) is not int
        or type(outer) is not int
        or min(inner, outer) < 1
    ):
        raise ValueError("Expected positive area and counts, finite start and advance")
    # In tick coordinates every edge coincidence occurs at an integer shift.
    # Between coincidences all common lengths are affine in time, so evaluating
    # once at the segment midpoint gives their exact integrals.
    ticks = lcm(inner, outer)
    di, do = ticks // inner, ticks // outer
    first = Fraction(start) * ticks
    travel = Fraction(advance) * ticks
    lo = min(first, first + travel) % ticks
    duration = abs(travel)
    cycles, tail = divmod(duration, ticks)
    scale = duration or 1
    # One full turn distributes each source area uniformly over outer cells.
    result = np.full((outer, inner), float(cycles * ticks / scale / (outer * inner)))
    if duration and not tail:
        return area * result
    stop = lo + tail
    while True:
        hi = min(stop, floor(lo) + 1)
        shift_ticks = (lo + hi) / 2
        weight = (hi - lo) / scale if duration else 1
        for source in range(inner):
            left = shift_ticks + source * di
            right = left + di
            for target in range(floor(left / do), ceil(right / do)):
                overlap = min(right, (target + 1) * do) - max(left, target * do)
                result[target % outer, source] += float(weight * overlap / ticks)
        if hi == stop:
            return area * result
        lo = hi


def _band(x, r, area, normal, spacing):
    if not all(map(isfinite, (x, r, area, spacing))) or min(r, area, spacing) <= 0:
        raise ValueError("Expected a finite ring with positive area and spacing")
    # Fourfold alignment is optional for the algorithm, useful for Cartesian tests.
    return Band(x, r, area, normal, 4 * max(1, ceil(tau * r / (4 * spacing))))


def segment(start, end, strips, spacing):
    """Straight meridian, outward normal for increasing x on the cylinder.

    The end disks run from the axis outwards at low x and inwards at high x.
    No sample is on the axis, including the finite innermost disk.
    """
    x, r = start
    dx, dr = end[0] - x, end[1] - r
    length = hypot(dx, dr)
    if (
        not isfinite(length)
        or length <= 0
        or min(r, end[1]) < 0
        or type(strips) is not int
        or strips < 1
    ):
        raise ValueError("Invalid meridian segment")
    for i in range(strips):
        t = (i + 0.5) / strips
        radius = r + dr * t
        yield _band(
            x + dx * t,
            radius,
            tau * radius * length / strips,
            (-dr / length, dx / length),
            spacing,
        )


def sphere(radius, strips, spacing, low=-pi / 2, high=pi / 2):
    """Spherical zone, with exact strip areas including the two polar caps."""
    if not (-pi / 2 <= low < high <= pi / 2 and type(strips) is int and strips > 0):
        raise ValueError("Invalid spherical zone")
    width = (high - low) / strips
    for i in range(strips):
        t = low + (i + 0.5) * width
        area = 2 * tau * radius**2 * cos(t) * sin(width / 2)
        yield _band(radius * sin(t), radius * cos(t), area, (sin(t), cos(t)), spacing)


def weights(alpha, cubic=True):
    """Point evaluation at alpha. Never use the signed cubic weights for mass."""
    if not cubic:
        return 1 - alpha, alpha
    a = alpha
    return (
        -a * (1 - a) * (2 - a) / 6,
        (1 + a) * (1 - a) * (2 - a) / 2,
        (1 + a) * a * (2 - a) / 2,
        -(1 + a) * a * (1 - a) / 6,
    )


def shift(values, cells, cubic=True):
    """Output k reads local donor k + cells. For uniform arcs the linear
    variant also maps piecewise constant arc averages by exact overlap.
    """
    values = np.asarray(values)
    count = len(values)
    if count < (4 if cubic else 2) or not isfinite(cells):
        raise ValueError("Invalid shift or ring resolution")
    whole = floor(cells)
    alpha = cells - whole
    if not alpha:
        return np.roll(values, -whole, axis=0)
    return sum(
        w * np.roll(values, -whole - j, axis=0)
        for j, w in enumerate(weights(alpha, cubic), -int(cubic))
    )


def fit(offsets, quadratic=False):
    """Map samples on a fixed, one-sided stencil to local polynomial coefficients.

    offsets has shape (points, neighbours, dimensions) in lattice units.
    Compute a weighted SVD only during plan construction. Reject ill-conditioned
    supports rather than silently reducing the requested polynomial degree.
    """
    x = np.asarray(offsets, dtype=float)
    if x.ndim != 3 or x.shape[2] not in (2, 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D or 3D stencils")
    columns = [np.ones(x.shape[:-1]), *np.moveaxis(x, -1, 0)]
    if quadratic:
        columns += [
            x[..., i] * x[..., j]
            for i in range(x.shape[2])
            for j in range(i, x.shape[2])
        ]
    design = np.stack(columns, axis=-1)
    if x.shape[1] < design.shape[-1]:
        raise ValueError("Insufficient support")
    root_w = 1 / (0.25 + np.sum(x * x, axis=-1, keepdims=True))
    u, s, vh = np.linalg.svd(design * root_w, full_matrices=False)
    invalid = np.flatnonzero(s[:, -1] <= 1.0e-10 * s[:, 0])
    if invalid.size:
        raise ValueError(f"Rank-deficient or ill-conditioned stencil {invalid[0]}")
    return (
        (vh.transpose(0, 2, 1) / s[:, None, :])
        @ u.transpose(0, 2, 1)
        * root_w.transpose(0, 2, 1)
    )


def reconstruct(sites, coefficients, targets, angles, spacing, cubic=True):
    """Evaluate from a uniform ring of local fits in the donor frame.

    angles is the donor azimuth in radians, measured from the first site.
    The angular kernel blends predictions at the *same* physical location.
    """
    coord = np.asarray(angles) * (len(sites) / tau)
    base = np.floor(coord).astype(int)
    dimensions = sites.shape[1]
    result = np.zeros((len(targets), coefficients.shape[-1]))
    for j, weight in enumerate(blend(coord - base, cubic), -int(cubic)):
        idx = (base + j) % len(sites)
        d = (targets - sites[idx]) / spacing
        cols = [np.ones(len(d)), *d.T]
        if coefficients.shape[1] > 1 + dimensions:
            cols += [
                d[:, i] * d[:, k]
                for i in range(dimensions)
                for k in range(i, dimensions)
            ]
        result += weight[:, None] * np.einsum("ip,pij->pj", cols, coefficients[idx])
    return result


def blend(alpha, cubic):
    """Nonnegative partition of unity for full local predictors, not samples."""
    if not cubic:
        return weights(alpha, False)
    a = alpha
    return (
        (1 - a) ** 3 / 6,
        (4 - 6 * a * a + 3 * a**3) / 6,
        (1 + 3 * a + 3 * a * a - 3 * a**3) / 6,
        a**3 / 6,
    )
