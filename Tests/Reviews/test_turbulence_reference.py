"""CPU-only mathematical fixtures for planned LES, wall stress and VLES tests.

Run as a script to emit physical FP64 pre-collision values in project q order.
No solver bindings or production input options are required.
"""

import json
import math
import unittest

DIRECTIONS = (
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 0),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (1, 0, 1),
    (-1, 0, -1),
    (1, 0, -1),
    (-1, 0, 1),
    (0, 1, 1),
    (0, -1, -1),
    (0, 1, -1),
    (0, -1, 1),
)
AXES = range(3)


def dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def manufactured_cell(dt, shear, force, cs=0.1):
    # Prescribe physical shear du_x/dy. Add a pure xy second moment and
    # subtract half of the unprefactored Guo source from equilibrium.
    rho, nu = 1.07, 0.001
    velocity = (0.03, -0.02, 0.01)
    impulse = [value * dt for value in force]
    tau0 = 0.5 + 3 * nu / dt
    tau = tau0 + 3 * cs**2 * abs(shear) * dt
    stress = -rho * tau * shear * dt / 3
    incoming = []
    for direction in DIRECTIONS:
        weight = (12, 2, 1)[sum(abs(component) for component in direction)] / 36
        cu = dot(direction, velocity)
        equilibrium = (
            rho
            * weight
            * (
                1
                + 3 * cu
                + 4.5 * cu**2
                + 4.5 * cu**3
                - (1.5 + 4.5 * cu) * dot(velocity, velocity)
            )
        )
        source = weight * (
            3 * dot(direction, impulse) * (1 + 3 * cu) - 3 * dot(velocity, impulse)
        )
        incoming.append(
            equilibrium - source / 2 + 9 * weight * direction[0] * direction[1] * stress
        )
    return dict(
        dt=dt,
        nu=nu,
        rho=rho,
        velocity=velocity,
        impulse=impulse,
        shear=shear,
        cs=cs,
        tau0=tau0,
        tau=tau,
        incoming=incoming,
    )


def cells():
    for dt in (1 / 16, 1 / 32):
        for shear in (0.0, 0.25, -0.25):
            for force in ((0.0, 0.0, 0.0), (0.02, -0.01, 0.03)):
                yield manufactured_cell(dt, shear, force)
        yield manufactured_cell(dt, 0.25, (0.0, 0.0, 0.0), cs=0.0)


def spalding_distance(speed_plus):
    # Positive exponential tail, independent of a production Newton solver.
    x = 0.4 * speed_plus
    return speed_plus + math.exp(-2.2) * math.fsum(
        x**order / math.factorial(order) for order in range(4, 120)
    )


def wall_cases():
    nu, rho, friction = 1.0e-5, 1.07, 0.002
    for speed_plus in (0.01, 5.0, 12.0, 20.0, 25.0):
        distance_plus = spalding_distance(speed_plus)
        yield dict(
            nu=nu,
            rho=rho,
            distance=nu * distance_plus / friction,
            speed=friction * speed_plus,
            friction=friction,
            y_plus=distance_plus,
            stress_magnitude=rho * friction**2,
        )


def suppression(cutoff, integral, kolmogorov, beta, exponent):
    if cutoff >= integral:
        return 1.0
    return (
        math.expm1(-beta * cutoff / kolmogorov)
        / math.expm1(-beta * integral / kolmogorov)
    ) ** exponent


class TurbulenceReferenceTest(unittest.TestCase):
    def test_recover_tau_from_population_moments(self):
        for cell in cells():
            values = cell["incoming"]
            self.assertGreater(min(values), 0)
            rho = math.fsum(values)
            self.assertAlmostEqual(rho, cell["rho"], delta=1.0e-14)
            impulse = cell["impulse"]

            def moment(i, j):
                return math.fsum(f * c[i] * c[j] for f, c in zip(values, DIRECTIONS))

            velocity = [
                (dot(values, [c[i] for c in DIRECTIONS]) + impulse[i] / 2) / rho
                for i in AXES
            ]
            for i in AXES:
                self.assertAlmostEqual(velocity[i], cell["velocity"][i], delta=1.0e-14)
            stress = []
            for i in AXES:
                for j in AXES:
                    correction = (
                        velocity[i] * impulse[j] + velocity[j] * impulse[i]
                    ) / 2
                    stress.append(
                        moment(i, j)
                        - rho * ((i == j) / 3 + velocity[i] * velocity[j])
                        + correction
                    )
            self.assertAlmostEqual(
                stress[1],
                -rho * cell["tau"] * cell["shear"] * cell["dt"] / 3,
                delta=1.0e-14,
            )
            norm = math.sqrt(2 * dot(stress, stress))
            tau0 = cell["tau0"]
            tau = (tau0 + math.sqrt(tau0**2 + 18 * cell["cs"] ** 2 * norm / rho)) / 2
            self.assertAlmostEqual(tau, cell["tau"], delta=1.0e-14)

    def test_wall_inverse(self):
        for wall in wall_cases():
            low, high = 0.0, 1.0
            for _ in range(85):
                mid = (low + high) / 2
                speed_plus = wall["speed"] / mid
                x = 0.4 * speed_plus
                distance_plus = speed_plus + math.exp(-2.2) * (
                    math.expm1(x) - x - x * x / 2 - x**3 / 6
                )
                if distance_plus > wall["distance"] * mid / wall["nu"]:
                    low = mid
                else:
                    high = mid
            self.assertAlmostEqual(mid, wall["friction"], delta=1.0e-14)

    def test_flat_wall_impulse(self):
        # One planar face, unit lattice area, volume and step. A signed pair
        # of incoming diagonals per tangent supplies the missing impulse.
        for normal in AXES:
            for sign in (-1, 1):
                tangents = [axis for axis in AXES if axis != normal]
                target = [0.0, 0.0, 0.0]
                existing = [0.0, 0.0, 0.0]
                target[tangents[0]], target[tangents[1]] = -0.003, 0.004
                existing[tangents[0]], existing[tangents[1]] = -0.006, 0.001
                deficit = [target[i] - existing[i] for i in AXES]
                delta = [
                    dot(c, deficit) / 2 if c[normal] == sign else 0.0
                    for c in DIRECTIONS
                ]
                self.assertEqual(math.fsum(delta), 0.0)
                for i in AXES:
                    applied = dot(delta, [c[i] for c in DIRECTIONS])
                    self.assertAlmostEqual(
                        existing[i] + applied, target[i], delta=1.0e-16
                    )

    def test_scale_limits(self):
        for kolmogorov in (1.0e-6, 1.0, 1.0e12):
            factors = [
                suppression(c, 1.0, kolmogorov, 0.1, 2)
                for c in (0.0, 0.25, 0.5, 1.0, 2.0)
            ]
            self.assertEqual(factors, sorted(factors))
            self.assertEqual(factors[0], 0.0)
            self.assertEqual(factors[-2:], [1.0, 1.0])
        self.assertAlmostEqual(factors[1], 1 / 16, delta=1.0e-14)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(directions=DIRECTIONS, cells=list(cells()), wall=list(wall_cases())),
            indent=2,
            allow_nan=False,
        )
    )
