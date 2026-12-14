"""A02-8. Exact arithmetic for local sphere Taylor fields, not a flow solver."""

from fractions import Fraction
import itertools
import unittest


HALF = Fraction(1, 2)
RADIUS = 3
SPIN = Fraction(1, 1000)
TAUS = (Fraction(4, 5), Fraction(1), Fraction(13, 10))
ZERO = (0, 0, 0)
AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
FRAME = ((15, 20, 0), (-12, 9, 20), (16, -12, 15))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return tuple(a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def add(x, u, scale=1):
    return tuple(a + scale * b for a, b in zip(x, u, strict=True))


def times(scalar, vector):
    return add(ZERO, vector, scalar)


def lattice(rotated=False):
    for c in itertools.product((-1, 0, 1), repeat=3):
        length = dot(c, c)
        if length <= 2:
            w = Fraction(1, (3, 18, 36)[length])
            if rotated:
                c = tuple(Fraction(dot(row, c), 25) for row in FRAME)
            yield c, w


# Wall point at (0,0,-R) relative to the center. Offsets below are relative
# to that point, z is positive into the solid. Spin about negative y.
def velocity(point, pressure=False):
    x, y, z = point
    rigid = (RADIUS - z, 0, x)
    tangent = (
        3 * z + (6 * z * z - 3 * (x * x + y * y)) * HALF / RADIUS,
        0,
        3 * z * x * Fraction(1, RADIUS),
    )
    if pressure:
        # Another solenoidal wall jet: T=diag(1,0), b_extra=(1,0,-1).
        tangent = add(tangent, (z * x + HALF * z * z, 0, -HALF * z * z))
    return times(SPIN, add(rigid, tangent))


def density_gradient(tau, pressure):
    return times((tau - HALF) * SPIN, (1, 0, -1)) if pressure else ZERO


def equilibrium(point, c, tau, pressure):
    return (
        1
        + dot(density_gradient(tau, pressure), point)
        + 3 * dot(c, velocity(point, pressure))
    )


def population(point, c, tau, pressure, post=False):
    # Central differences give exact first and second derivatives here.
    center = equilibrium(point, c, tau, pressure)
    right = equilibrium(add(point, c), c, tau, pressure)
    left = equilibrium(add(point, c, -1), c, tau, pressure)
    factor = tau - int(post)
    return (
        center
        - factor * HALF * (right - left)
        + factor * (tau - HALF) * (right + left - 2 * center)
    )


def cubic(c, pressure):
    # Contract the sphere Taylor Hessian independently of population().
    x, _, z = c
    value = (15 * z * z - 3 * dot(c, c)) * x * Fraction(1, RADIUS)
    if pressure:
        value += 2 * z * x * x + z * z * x - z**3
    return value * SPIN


def jump(point, c, time, tau, pressure):
    first = tau - 1 + time
    second = HALF * (first**2 + tau * (tau - 1))
    return (
        -6 * dot(c, velocity(point, pressure))
        + 2 * first * dot(c, density_gradient(tau, pressure))
        - 6 * second * cubic(c, pressure)
    )


def symmetric_gradient(point, tau, pressure):
    # Average a two-point cubature, retaining its nonzero covariance.
    offset = (Fraction(1, 5), Fraction(-1, 7), Fraction(1, 6))
    strain = [[0] * 3 for _ in range(3)]
    for c, w in lattice(rotated=True):
        for sign in (-1, 1):
            pos = add(point, offset, sign)
            noneq = population(pos, c, tau, pressure) - equilibrium(
                pos, c, tau, pressure
            )
            for i, j in itertools.product(range(3), repeat=2):
                strain[i][j] -= 3 * HALF * w * c[i] * c[j] * noneq / tau
    return strain


def curl_step(potential, point, width):
    total = ZERO
    for c, weight in lattice():
        total = add(
            total, cross(c, potential(add(point, c, HALF * width))), 6 * weight / width
        )
    return total


def circulation(edge_strength, start, direction, width):
    """A diagonal and the two half-weighted return paths along its axes."""
    active = [k for k in range(3) if direction[k]]
    result = {}

    def edge(point, c, amount):
        for key, value in (
            ((point, c), amount),
            ((add(point, c, width), times(-1, c)), -amount),
        ):
            result[key] = result.get(key, 0) + value

    value = edge_strength(add(start, direction, HALF * width), direction)
    edge(start, direction, value)
    for axis in active:
        side = times(direction[axis], AXES[axis])
        edge(start, side, -HALF * value)
        edge(add(start, side, width), add(direction, side, -1), -HALF * value)
    return result


class CurvedShear(unittest.TestCase):
    def test_sphere_taylor_and_torque(self):
        # The six coordinate poles integrate quadratic surface polynomials
        # exactly after division by the sphere area. Set the viscosity to 1.
        omega = (0, -SPIN, 0)
        torque = ZERO
        for axis in AXES:
            for sign in (-1, 1):
                outward = times(sign, axis)
                shear = times(3, cross(omega, outward))
                torque = add(
                    torque, cross(times(RADIUS, outward), shear), Fraction(-1, 6)
                )
        self.assertEqual(torque, times(-2 * RADIUS, omega))
        for z in (Fraction(-1, 2), Fraction(-1, 4)):
            ratio = 1 - z / RADIUS
            exact = SPIN * RADIUS / ratio**2
            quadratic = velocity((0, 0, z))[0]
            self.assertEqual(
                exact - quadratic,
                SPIN * RADIUS * (z / RADIUS) ** 3 * (4 - 3 * z / RADIUS) / ratio**2,
            )

    def test_bgk_moments_and_streaming(self):
        point = (Fraction(1, 4), Fraction(-1, 3), Fraction(-1, 2))
        for tau, pressure, rotated in itertools.product(
            TAUS, (False, True), (False, True)
        ):
            mass = 0
            momentum = ZERO
            for c, w in lattice(rotated):
                before = population(point, c, tau, pressure)
                eq = equilibrium(point, c, tau, pressure)
                after = before - (before - eq) / tau
                mass += w * before
                momentum = add(momentum, c, w * before)
                self.assertEqual(after, population(add(point, c), c, tau, pressure))
                self.assertEqual(after, population(point, c, tau, pressure, True))
                neg = times(-1, c)
                odd = HALF * (
                    before
                    - eq
                    - population(point, neg, tau, pressure)
                    + equilibrium(point, neg, tau, pressure)
                )
                self.assertEqual(
                    odd,
                    3 * tau * (tau - HALF) * cubic(c, pressure)
                    - tau * dot(c, density_gradient(tau, pressure)),
                )
            self.assertEqual(mass, 1 + dot(point, density_gradient(tau, pressure)))
            self.assertEqual(momentum, velocity(point, pressure))

    def test_recover_hessian_from_cell_stress(self):
        start = (0, 0, -1)
        tau = Fraction(4, 5)
        for pressure in (False, True):
            base = symmetric_gradient(start, tau, pressure)
            samples = [
                symmetric_gradient(add(start, axis, HALF), tau, pressure)
                for axis in AXES
            ]

            def derivative(i, j, k):
                return 2 * (samples[k][i][j] - base[i][j])

            for i, j, k in itertools.product(range(3), repeat=3):
                recovered = HALF * (
                    derivative(i, j, k) + derivative(i, k, j) - derivative(j, k, i)
                )
                second = (
                    velocity(add(AXES[j], AXES[k]), pressure)[i]
                    - velocity(AXES[j], pressure)[i]
                    - velocity(AXES[k], pressure)[i]
                    + velocity(ZERO, pressure)[i]
                )
                self.assertEqual(recovered, second)
            wall = [base[i][2] + derivative(i, 2, 2) for i in (0, 1)]
            self.assertEqual(wall, [3 * SPIN, 0])

    def test_directional_obstruction(self):
        # The harmonic jet has a nonzero odd kinetic component invisible
        # to all moments through second order.
        for order in (0, 1, 2):
            for axes in itertools.product(range(3), repeat=order):
                total = 0
                for c, w in lattice():
                    term = w * cubic(c, False)
                    for i in axes:
                        term *= c[i]
                    total += term
                self.assertEqual(total, 0)
        tau = Fraction(4, 5)
        diagonal = (1, 0, 1)
        extra = jump(ZERO, diagonal, HALF, tau, False) + 6 * dot(
            diagonal, velocity(ZERO)
        )
        self.assertEqual(extra, Fraction(63, 100000))
        self.assertNotEqual(
            jump(ZERO, diagonal, HALF, tau, False),
            sum(jump(ZERO, axis, HALF, tau, False) for axis in (AXES[0], AXES[2])),
        )

    def test_substep_reversals(self):
        # Every subset of allowed times on an auxiliary straight line.
        # These are algebraic choices, not claims of EB2 connectivity.
        start = (Fraction(1, 8), 0, Fraction(-1, 4))
        initial = (1, 0, 1)
        for tau, n in itertools.product(TAUS, (1, 2, 4, 8)):
            for mask in range(1 << n):
                point = start
                c = initial
                previous = 0
                amount = population(start, c, tau, True, True)
                for step in range(n):
                    if mask & (1 << step):
                        time = (step + HALF) / n
                        point = add(point, c, time - previous)
                        amount += jump(point, c, time, tau, True)
                        c = times(-1, c)
                        previous = time
                        self.assertGreater(amount, 0)
                end = add(point, c, 1 - previous)
                self.assertEqual(amount, population(end, c, tau, True))

    def test_shared_link_budget(self):
        site = (Fraction(-1, 3), Fraction(1, 5), Fraction(-3, 4))
        for tau, n, pressure in itertools.product(TAUS, (1, 2, 4), (False, True)):
            for step in range(n):
                time = (step + HALF) / n
                total = 0
                for c, w in lattice(rotated=True):
                    midpoint = add(site, c, HALF / n)
                    value = jump(midpoint, c, time, tau, pressure)
                    self.assertEqual(
                        value, -jump(midpoint, times(-1, c), time, tau, pressure)
                    )
                    total += w * value
                self.assertEqual(total, 0)

    def test_same_wall_shear_different_curvature(self):
        # Perturbation u=(zx,-zy,0) vanishes on the wall to second
        # order and is solenoidal and harmonic. Its derivative at B is zero.
        def perturbation(r):
            x, y, z = r
            return (z * x, -z * y, 0)

        def derivative(r, c):
            return times(
                HALF, add(perturbation(add(r, c)), perturbation(add(r, c, -1)), -1)
            )

        self.assertEqual(perturbation(ZERO), ZERO)
        laplacian = ZERO
        for axis in AXES:
            self.assertEqual(derivative(ZERO, axis), ZERO)
            laplacian = add(
                laplacian, add(perturbation(axis), perturbation(times(-1, axis)))
            )
        self.assertEqual(laplacian, ZERO)
        for site in (ZERO, (1, 2, -3), (0, 0, -1)):
            self.assertEqual(sum(derivative(site, c)[i] for i, c in enumerate(AXES)), 0)
        c = (1, 0, 1)
        self.assertEqual(dot(c, add(perturbation(c), perturbation(times(-1, c)))), 2)

    def test_time_and_displacement_differ(self):
        # Consecutive reversals on one link have the same contact point.
        # The temporal coefficient nevertheless changes at each substep.
        c = (1, 0, 1)
        tau = TAUS[0]
        first = jump(ZERO, c, Fraction(1, 4), tau, False)
        second = jump(ZERO, times(-1, c), Fraction(3, 4), tau, False)
        self.assertNotEqual(first + second, 0)

    def test_discrete_curl_reference(self):
        # Curl of (0, 0, x^2*y) is the solenoidal quadratic (x^2,-2*x*y,0).
        # The second potential need not reproduce any continuum solution.
        site = (Fraction(1, 3), Fraction(-1, 7), Fraction(2, 5))

        def varying(r):
            x, y, z = r
            return (y**5 * z, x**3 + z**4, y * z**2 - x**4)

        for width in (Fraction(1), Fraction(1, 4)):

            def corrected(r):
                x, y, _ = r
                return (0, 0, x * x * y - width**2 * y / 12)

            x, y, _ = site
            self.assertEqual(curl_step(corrected, site, width), (x * x, -2 * x * y, 0))
            total = 0
            for c, w in lattice():
                midpoint = add(site, c, HALF * width)
                total += 6 * w * dot(c, curl_step(varying, midpoint, width))
            self.assertEqual(total, 0)

    def test_odd_circulations(self):
        # For a constant harmonic patch, diagonal strengths determine
        # all three axial values. With variable amplitudes the exact
        # divergence condition must still hold at every affected vertex.
        width = Fraction(1, 2)
        diagonals = [
            c for c, _ in lattice() if dot(c, c) == 2 and next(v for v in c if v) > 0
        ]
        self.assertEqual(len(diagonals), 6)
        for constant in (True, False):

            def strength(point, c):
                factor = 1 if constant else 1 + point[0] + point[1] * point[2]
                return factor * cubic(c, False) / 36

            ledger = {}
            for d in diagonals:
                for point in itertools.product((-width, 0, width), repeat=3):
                    for key, value in circulation(strength, point, d, width).items():
                        ledger[key] = ledger.get(key, 0) + value
            sums = {}
            for (point, c), amount in ledger.items():
                self.assertEqual(ledger[add(point, c, width), times(-1, c)], -amount)
                sums[point] = sums.get(point, 0) + amount
            self.assertTrue(all(value == 0 for value in sums.values()))
            if constant:
                for c, w in lattice():
                    self.assertEqual(ledger.get((ZERO, c), 0), w * cubic(c, False))

    def test_covariance_and_source_angular_momentum(self):
        # A nonsymmetric two-point rule has nonzero third centered moment.
        # Initial angular momentum computed at the centroid alone loses
        # the covariance of the position and post-collision momentum.
        tau = TAUS[0]
        center = (0, 0, -1)
        displacement = (Fraction(1, 4), 0, Fraction(1, 8))
        rule = ((1, Fraction(2, 3)), (-2, Fraction(1, 3)))
        source = ZERO
        expected = ZERO
        average = ZERO
        for scale, volume in rule:
            offset = times(scale, displacement)
            point = add(center, offset)
            average = add(average, velocity(point), volume)
            expected = add(expected, cross(offset, velocity(point)), volume)
            for c, w in lattice():
                source = add(
                    source,
                    cross(offset, c),
                    volume * w * population(point, c, tau, False, True),
                )
        self.assertEqual(source, expected)
        self.assertNotEqual(source, ZERO)
        self.assertNotEqual(average, velocity(center))

    def test_two_wall_tangential_gradients(self):
        # z*(-y,x,0) is invisible in the symmetric gradient on the entire
        # normal line. Its off-axis half-link velocity need not vanish.
        for z in (0, -1, Fraction(-1, 2)):
            for c, _ in lattice(rotated=True):
                x, y, _ = c
                self.assertEqual(dot(c, (-z * y, z * x, 0)), 0)
        x, y, z = (Fraction(1, 3), Fraction(1, 4), Fraction(-1, 5))
        self.assertNotEqual(dot((1, 0, 1), (-z * y, z * x, 0)), 0)

    def test_continuous_divergence_is_insufficient(self):
        for n in (1, 2, 4):
            residual = 0
            for c, w in lattice():
                x, y, _ = times(HALF / n, c)
                field = (x**5, -5 * x**4 * y, 0)
                residual += 6 * w * dot(c, field)
            self.assertEqual(residual, Fraction(-1, 24 * n**5))


if __name__ == "__main__":
    unittest.main()
