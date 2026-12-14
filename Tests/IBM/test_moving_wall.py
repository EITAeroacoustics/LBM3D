"""CPU reference for local D3Q19 moving-wall constraints, independent of GPU routes."""

from fractions import Fraction
import itertools
import math
import unittest


def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def cross(left, right):
    return tuple(
        left[i] * right[j] - left[j] * right[i] for i, j in ((1, 2), (2, 0), (0, 1))
    )


def subtract(left, right):
    return tuple(a - b for a, b in zip(left, right, strict=True))


def equilibrium(direction, velocity):
    projection = dot(direction, velocity)
    speed2 = dot(velocity, velocity)
    weight = {0: 1 / 3, 1: 1 / 18, 2: 1 / 36}[dot(direction, direction)]
    return weight * (
        1
        + 3 * projection
        + 4.5 * projection**2
        + 4.5 * projection**3
        - 1.5 * speed2
        - 4.5 * speed2 * projection
    )


def reverse(direction):
    return tuple(-component for component in direction)


def scatter(incoming, volumes, mass, velocity):
    """Flat x wall. Constrain mass jointly while retaining two shear moments.

    Test only: no active-set repair of infeasible or negative populations.
    """
    if (
        velocity[0] != 0
        or not incoming
        or not (len(incoming) == len(volumes) == len(mass))
    ):
        raise ValueError("expected a tangent wall and aligned nonempty records")
    if any(not math.isfinite(volume) or volume <= 0 for volume in volumes):
        raise ValueError("nonpositive support")
    delta = [
        volume * (equilibrium(reverse(q), velocity) - equilibrium(q, velocity))
        for q, volume in zip(incoming, volumes, strict=True)
    ]
    rows = [[1, -q[1], -q[2]] for q in incoming]
    system = [
        [
            math.fsum(v * row[i] * row[j] for v, row in zip(volumes, rows, strict=True))
            for j in range(3)
        ]
        + [0.0]
        for i in range(3)
    ]
    system[0][-1] = -math.fsum(delta)
    scale = math.fsum(volumes)
    for i in range(3):
        pivot = max(range(i, 3), key=lambda k: abs(system[k][i]))
        system[i], system[pivot] = system[pivot], system[i]
        divisor = system[i][i]
        if abs(divisor) <= 64 * math.ulp(scale):
            raise ValueError("insufficient independent outgoing directions")
        system[i] = [x / divisor for x in system[i]]
        for k in range(3):
            if k != i:
                system[k] = [
                    x - system[k][i] * y
                    for x, y in zip(system[k], system[i], strict=True)
                ]
    multipliers = [row[-1] for row in system]
    outgoing = [
        base + change + volume * dot(row, multipliers)
        for base, change, volume, row in zip(mass, delta, volumes, rows, strict=True)
    ]
    if any(not math.isfinite(value) or value < 0 for value in outgoing):
        raise ValueError("invalid outgoing mass")
    return outgoing


def impulse(direction, source, target, velocity):
    return tuple(
        (source + target) * speed - (source - target) * wall
        for speed, wall in zip(direction, velocity, strict=True)
    )


class MovingWallTest(unittest.TestCase):
    directions = [
        (1, y, z) for y, z in itertools.product((-1, 0, 1), repeat=2) if y * z == 0
    ]

    def test_comoving_equilibrium(self):
        for speed in (0.0, 0.02, -0.02):
            velocity = (0, speed, -speed / 2)
            incoming = [equilibrium(q, velocity) for q in self.directions]
            result = scatter(self.directions, [1.0] * 5, incoming, velocity)
            for q, value in zip(self.directions, result, strict=True):
                self.assertAlmostEqual(value, equilibrium(reverse(q), velocity), 15)
            if not speed:
                self.assertEqual(result, incoming)

    def test_joint_redistribution(self):
        volumes = [0.1, 0.2, 0.5, 0.6, 0.8]
        mass = [
            v * equilibrium(q, (0, 0, 0))
            for v, q in zip(volumes, self.directions, strict=True)
        ]
        for speed in (0.02, -0.02):
            velocity = (0, speed, 0)
            result = scatter(self.directions, volumes, mass, velocity)
            self.assertAlmostEqual(math.fsum(result), math.fsum(mass), 15)
            # Unequal directional supports have a static tangential impulse.
            # Compare the wall-induced increment against the prescribed moment.
            shear = math.fsum(
                impulse(q, a, b, velocity)[1] - impulse(q, a, a, (0, 0, 0))[1]
                for q, a, b in zip(self.directions, mass, result, strict=True)
            )
            self.assertLess(shear * speed, 0)
            expected = math.fsum(
                v
                * q[1]
                * (equilibrium(reverse(q), velocity) - equilibrium(q, velocity))
                for v, q in zip(volumes, self.directions, strict=True)
            )
            self.assertAlmostEqual(shear, expected, 15)

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            scatter(self.directions[:2], [1, 1], [1, 1], (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "mass"):
            scatter(self.directions, [1] * 5, [0] * 5, (0, 0.05, 0))

    def test_partial_support_conflict(self):
        # A full-rank local solve can still be physically inconsistent.
        # The desired co-moving populations do not conserve group mass
        # unless the weighted incoming directions balance tangentially.
        volumes = [0.1, 0.2, 0.5, 0.6, 0.8]
        velocity = (0, 0.02, 0)
        incoming = [
            v * equilibrium(q, velocity)
            for v, q in zip(volumes, self.directions, strict=True)
        ]
        desired = [
            v * equilibrium(reverse(q), velocity)
            for v, q in zip(volumes, self.directions, strict=True)
        ]
        balanced = scatter(self.directions, volumes, incoming, velocity)
        self.assertAlmostEqual(math.fsum(balanced), math.fsum(incoming), 15)
        self.assertAlmostEqual(
            math.fsum(incoming) - math.fsum(desired), 0.7 * velocity[1] / 6, 15
        )
        self.assertGreater(
            max(abs(a - b) for a, b in zip(balanced, desired, strict=True)), 1e-4
        )

    def test_rotating_contacts(self):
        # Contact mass exchanges sum to zero, but the velocities differ.
        # Account for both the linear and angular relative-velocity terms.
        for speed in (0.0, 0.02, -0.02):
            omega = (0.0, 0.0, speed)
            contacts = [
                ((0.0, 1.0, 0.0), (1, 1, 0), 1.0, 0.9),
                ((0.0, 2.0, 0.0), (1, -1, 0), 1.0, 1.1),
            ]
            correction = []
            moments = []
            shifted = []
            origin = (0.5, 0.25, 0.0)
            for point, q, source, target in contacts:
                wall = cross(omega, point)
                absolute = impulse(q, source, target, (0.0, 0.0, 0.0))
                relative = impulse(q, source, target, wall)
                difference = subtract(relative, absolute)
                correction.append(difference[0])
                moments.append(cross(point, difference)[2])
                shifted.append(cross(subtract(point, origin), difference)[2])
            self.assertAlmostEqual(math.fsum(correction), -0.1 * speed)
            self.assertAlmostEqual(math.fsum(moments), 0.3 * speed)
            self.assertAlmostEqual(
                math.fsum(shifted),
                math.fsum(moments) + origin[1] * math.fsum(correction),
            )

    def test_repeated_contact(self):
        direction = (1, 1, 0)
        first = (0.5, 0.5, 0)
        second = (-0.5, -0.5, 0)
        origin = (0.25, 0.1, 0.2)
        zero = (0, 0, 0)
        for final in (1.0, 1.02):
            # An individual path can exchange mass with other directions.
            initial = 1.0
            middle = 0.98
            first_impulse = impulse(direction, initial, middle, zero)
            second_impulse = impulse(reverse(direction), middle, final, zero)
            net = subtract(first_impulse, reverse(second_impulse))
            for value, want in zip(net, direction, strict=True):
                self.assertAlmostEqual(value, (initial - final) * want)
            torque = subtract(
                cross(subtract(first, origin), first_impulse),
                reverse(cross(subtract(second, origin), second_impulse)),
            )
            for value, want in zip(
                torque, cross(subtract(first, origin), net), strict=True
            ):
                self.assertAlmostEqual(value, want)

    def test_missing_mixed_moment(self):
        # Swapping transverse spreads between two routes preserves their
        # individual first moments AND the direction's aggregate second moment.
        # Wall motion w_x=-omega*y with rho=1+y needs route-specific products.
        wide, narrow = (0.0, 1.0), (0.5, 0.5)

        def stored(groups):
            return (
                tuple(math.fsum(group) for group in groups),
                math.fsum(y * y for group in groups for y in group),
            )

        def correction(group):
            return math.fsum((1 + y) * y for y in group) / len(group)

        self.assertEqual(stored([wide, narrow]), stored([narrow, wide]))
        self.assertNotEqual(correction(wide), correction(narrow))

    def test_half_range_flux_exact_integer_moments(self):
        # Multiply D3Q19 weights by 36. No normalized normals or roundoff.
        directions = [
            q
            for q in itertools.product((-1, 0, 1), repeat=3)
            if 0 < sum(x * x for x in q) <= 2
        ]

        def product(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        for normal in itertools.product(range(-2, 3), repeat=3):
            if not any(normal):
                continue
            for seed in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 2, -3)):
                tangent = cross(normal, seed)
                flux = [
                    (
                        max(product(q, normal), 0) * (3 - product(q, q)),
                        product(q, tangent),
                    )
                    for q in directions
                ]
                for power in (1, 3):
                    self.assertEqual(
                        sum(weight * value**power for weight, value in flux), 0
                    )

    def test_zero_linear_defect_does_not_imply_cubic_balance(self):
        # Normal (2,1,0), tangent (1,-2,0). Both incident speeds are positive.
        self.assertEqual(2 * 1 + (-2), 0)
        self.assertEqual(2 * 1**3 + (-2) ** 3, -6)
        for speed in (0.01, 0.02):
            velocity = (speed, -2 * speed, 0.0)
            difference = sum(
                volume
                * (
                    equilibrium(tuple(-x for x in q), velocity)
                    - equilibrium(q, velocity)
                )
                for q, volume in (((1, 0, 0), 2), ((0, 1, 0), 1))
            )
            self.assertAlmostEqual(difference, 3 * speed**3, places=15)

    def test_rigid_midpoint_flux_integer_identity(self):
        # Scale velocities by 1/L and weights by 36. Evaluate the complete
        # third-order odd polynomial times 36 L^3, exactly in integers.
        def product(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        scale = 128
        for spin in ((0, 0, 0), (1, 0, 0), (2, -3, 1)):
            for velocity in ((3, -1, 5), (-2, 4, 1)):
                total = 0
                for q in itertools.product((-1, 0, 1), repeat=3):
                    if not 0 < product(q, q) <= 2:
                        continue
                    increment = cross(spin, q)
                    midpoint = tuple(
                        x + y for x, y in zip(velocity, increment, strict=True)
                    )
                    s = product(q, midpoint)
                    self.assertEqual(s, product(q, velocity))
                    total += (
                        (3 - product(q, q))
                        * s
                        * (6 * scale**2 + 9 * (s * s - product(midpoint, midpoint)))
                    )
                self.assertEqual(total, 0)

    def test_rigid_axial_gap_integer_identity(self):
        # Multiply the odd equilibrium difference by 36 L^3. For pure
        # rotation its full-stencil sum still vanishes when weighted by
        # the axial lever (proportional to the squared local speed).
        def product(a, b):
            return sum(x * y for x, y in zip(a, b, strict=True))

        scale = 512
        for axis in ((1, 0, 0), (1, 1, 0), (2, -3, 1)):
            for arm in ((3, -5, 4), (-2, 4, 1), (0, 0, 0)):
                for half_width in (1, 2, 3):
                    total = 0
                    for q in itertools.product((-1, 0, 1), repeat=3):
                        if not 0 < product(q, q) <= 2:
                            continue
                        point = tuple(
                            x + half_width * y for x, y in zip(arm, q, strict=True)
                        )
                        velocity = cross(axis, point)
                        axial = product(axis, cross(point, velocity))
                        self.assertEqual(axial, product(velocity, velocity))
                        s = product(q, velocity)
                        total += (
                            (3 - product(q, q))
                            * s
                            * (6 * scale**2 + 9 * (s * s - axial))
                            * axial
                        )
                    self.assertEqual(total, 0)

    def test_positive_incident_can_fail_below_mach_limit(self):
        # A positive pair of wall equilibria does not make the additive
        # reflection rule positivity preserving for a resting incident fluid.
        direction = (0, 1, 1)
        wall = (0.0, 0.09, 0.09)
        self.assertLess(math.sqrt(3 * dot(wall, wall)), 0.3)
        incident = equilibrium(direction, (0.0, 0.0, 0.0))
        forward = equilibrium(direction, wall)
        backward = equilibrium(reverse(direction), wall)
        self.assertGreater(min(incident, forward, backward), 0.0)
        self.assertLess(incident + backward - forward, 0.0)


class MovingWallClosureTest(unittest.TestCase):
    """Algebraic witnesses only. No changes to the EB2 transport or collision."""

    def test_q16_entire_line_misses_sphere(self):
        # Frozen A02-5 counterexample. Work in the plane transverse to x.
        y, z = Fraction(-27, 10), Fraction(71, 20)
        beta = z - y
        closest2 = beta**2 / 2
        self.assertGreater(closest2, Fraction(317, 100) ** 2)
        spin = Fraction(3, 100)
        incident = Fraction(1001325, 1000000)
        s = spin * beta

        def outgoing(speed2):
            return incident - s * (6 + 9 * (s * s - speed2))

        self.assertEqual(outgoing(spin**2 * (y * y + z * z)), Fraction("-0.1527894375"))
        # For positive s the largest possible value occurs at the speed cap.
        self.assertLess(outgoing(Fraction(3, 100)), Fraction("-0.132"))
        for displacement in (
            Fraction(-1, 2),
            Fraction(0),
            Fraction(17, 40),
            Fraction(1, 2),
        ):
            arm = (0.0, float(y - displacement), float(z - displacement))
            velocity = cross((float(spin), 0.0, 0.0), arm)
            c = (0, -1, -1)
            self.assertAlmostEqual(dot(c, velocity), float(s))
            self.assertAlmostEqual(cross(arm, c)[0], float(beta))
            result = float(incident) + 36 * (
                equilibrium(reverse(c), velocity) - equilibrium(c, velocity)
            )
            self.assertAlmostEqual(result, float(outgoing(dot(velocity, velocity))))

    def test_affine_shear_reflection(self):
        # Fractions are exact for the normalized linearized BGK populations.
        # x normal, y tangential. The affine field is extended to the hit.
        speed = Fraction(1, 50)
        gradient = Fraction(1, 100)
        source = Fraction(-1, 3)

        def flow(x):
            return speed + gradient * x

        for tau in (Fraction(4, 5), Fraction(6, 5)):
            for cy in (-1, 1):
                shear = cy * gradient
                before = 1 + 3 * cy * flow(source) - 3 * tau * shear
                post = before - (before - 1 - 3 * cy * flow(source)) / tau
                for theta in (Fraction(1, 8), Fraction(1, 2), Fraction(7, 8)):
                    hit = source + theta
                    target = hit - (1 - theta)
                    expected = 1 - 3 * cy * flow(target) - 3 * tau * shear
                    self.assertEqual(post - 6 * cy * flow(hit), expected)
                    # Sampling wall speed at x=0 alone leaves this error.
                    self.assertEqual(post - 6 * cy * speed - expected, 6 * shear * hit)

    def test_positive_transport_does_not_fix_shear_response(self):
        # Same closed-group totals and equilibrium map, different perturbation
        # responses. Positive diagonal entries preserve strict positivity.
        b = (Fraction(3), Fraction(2), Fraction(1))
        d = tuple(reversed(b))

        def build(source, target):
            surplus = [max(x - y, 0) for x, y in zip(source, target, strict=True)]
            deficit = [max(y - x, 0) for x, y in zip(source, target, strict=True)]
            total = sum(surplus)
            self.assertEqual(total, sum(deficit))
            return [
                [
                    (
                        (min(x, y) if i == j else 0)
                        + (deficit[i] * surplus[j] / total if total else 0)
                    )
                    / x
                    for j, x in enumerate(source)
                ]
                for i, y in enumerate(target)
            ]

        def apply(matrix, values):
            return tuple(
                sum(a * x for a, x in zip(row, values, strict=True)) for row in matrix
            )

        matrix = build(b, d)
        self.assertEqual(apply(matrix, b), d)
        self.assertTrue(
            all(
                sum(column) == 1 and min(column) >= 0
                for column in zip(*matrix, strict=True)
            )
        )
        perturbation = (Fraction(1, 10), Fraction(-1, 10), Fraction(0))
        self.assertEqual(apply(build(b, b), perturbation), perturbation)
        shear = (1, 0, -1)
        self.assertAlmostEqual(dot(shear, perturbation), 0.1)
        self.assertAlmostEqual(dot(shear, apply(matrix, perturbation)), -1 / 30)
