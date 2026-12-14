"""Exact linear response checks, independent of EB2 route sums and LPs."""

from fractions import Fraction
import itertools
import unittest


DIRECTIONS = tuple(
    c for c in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, c)) <= 2
)


def weight(c):
    return Fraction(1, (3, 18, 36)[sum(map(abs, c))])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


class AffineShear(unittest.TestCase):
    def test_shear_before_collision(self):
        # A = rotation about z + g (x) n. Only the symmetric part
        # contributes to c^T A c. g is tangent to the oblique plane.
        normal = (Fraction(3, 5), Fraction(4, 5), 0)
        gradient = (-normal[1], normal[0], Fraction(2, 3))
        for tau in (Fraction(4, 5), Fraction(1), Fraction(13, 10)):

            def noneq(c):
                spin = (-c[1], c[0], 0)
                return (
                    -3
                    * tau
                    * weight(c)
                    * (dot(c, spin) + dot(c, gradient) * dot(c, normal))
                )

            for i in range(3):
                stress = sum(noneq(c) * c[i] * dot(c, normal) for c in DIRECTIONS)
                self.assertEqual(-3 * stress / tau, gradient[i])
                if tau == 1:
                    self.assertEqual(stress - stress / tau, 0)

    def test_fixed_nonnegative_kernel(self):
        # Unit area, half-filled cell, x<0 fluid, x=0 stationary wall.
        # Norms are per unit shear. No nonnegative column-stochastic
        # map can produce a tangential momentum larger than the input l1.
        alpha = Fraction(1, 2)
        tau = Fraction(4, 5)
        corners = ((-alpha, 1 - alpha / 2), (1 - alpha, alpha / 2))
        incoming = outgoing = 0
        for c in DIRECTIONS:
            if c[0] != 1:
                continue
            for x, fraction in corners:
                volume = alpha * fraction
                incoming += volume * weight(c) * abs(3 * c[1] * (x - (tau - 1)))
                outgoing += volume * weight(c) * 3 * c[1] ** 2 * (x + tau)
        self.assertEqual(incoming, alpha * Fraction(2, 5) / 6)
        self.assertEqual(outgoing, alpha * Fraction(11, 20) / 6)
        self.assertGreater(outgoing, incoming)

    def test_unreachable_momentum_and_shear(self):
        # Incoming from x-1 uses its average. Reflected support at the
        # target has v_x=-1, so j_y + Pi_xy is invariant under any change.
        for alpha in (Fraction(1, 2), Fraction(333, 1000)):
            gap = 0
            for c in DIRECTIONS:
                if c[0] == -1:
                    self.assertEqual(c[1] + c[0] * c[1], 0)
                if c[0] == 1:
                    error = 3 * c[1] * (1 - alpha) / 2
                    gap += weight(c) * (c[1] + c[0] * c[1]) * error
            self.assertEqual(gap, (1 - alpha) / 6)

    def test_ten_moments_are_not_a_fixed_point(self):
        # Local mass perturbation with zero moments through order two.
        def mode(c):
            return (1 if c[0] else -2) * c[1] if not c[2] else 0

        for order in (0, 1, 2):
            for axes in itertools.product(range(3), repeat=order):
                total = 0
                for c in DIRECTIONS:
                    term = mode(c)
                    for axis in axes:
                        term *= c[axis]
                    total += term
                self.assertEqual(total, 0)
        self.assertEqual(sum(c[0] ** 2 * c[1] * mode(c) for c in DIRECTIONS), 4)
        tau = Fraction(4, 5)
        self.assertEqual((1 - 1 / tau) * mode((1, 1, 0)), Fraction(-1, 4))

    def test_ordered_contacts(self):
        # Independent rational test of odd and even contact sequences.
        for hits in range(5):
            for c in DIRECTIONS:
                x = Fraction(-3, 5)
                sign = 1
                projection = c[0]
                initial = c[1] * x
                jump = 0
                previous = 0
                for j in range(hits):
                    time = Fraction(2 * j + 1, 8)
                    x += (time - previous) * sign * projection
                    jump -= 2 * sign * c[1] * x
                    previous = time
                    sign *= -1
                x += (1 - previous) * sign * projection
                self.assertEqual(sign * c[1] * x - initial - c[1] * projection, jump)


if __name__ == "__main__":
    unittest.main()
