"""Hand-calculated mass, momentum, and AA-slot checks for the Surfel contract.

This is a reference ledger, not a solver or a geometry-clipping acceptance test.
Run with: python3 Tests/IBM/T18_surfel_reference.py
"""

from __future__ import annotations

import unittest
from fractions import Fraction


def reflect(
    overlaps: dict[str, Fraction],
    incoming: dict[str, Fraction],
    velocity: tuple[int, int, int],
) -> tuple[Fraction, dict[str, Fraction], tuple[Fraction, Fraction, Fraction]]:
    volume = sum(overlaps.values())
    mass = sum(overlaps[cell] * incoming[cell] for cell in overlaps)
    outgoing_density = mass / volume
    returned = {cell: overlap * outgoing_density for cell, overlap in overlaps.items()}
    impulse_on_body = tuple(2 * mass * component for component in velocity)
    return mass, returned, impulse_on_body


def linear_scatter(
    overlaps: dict[str, Fraction],
    distances: dict[str, Fraction],
    mean_population: Fraction,
    slope: Fraction,
) -> dict[str, Fraction]:
    volume = sum(overlaps.values())
    mean_distance = sum(overlaps[cell] * distances[cell] for cell in overlaps) / volume
    return {
        cell: overlap * (mean_population + slope * (distances[cell] - mean_distance))
        for cell, overlap in overlaps.items()
    }


def velocity_scatter(
    overlaps: dict[str, Fraction],
    velocities: dict[str, Fraction],
    mean_population: Fraction,
    density: Fraction,
    weight: Fraction,
    outgoing_tangent_direction: int,
) -> dict[str, Fraction]:
    volume = sum(overlaps.values())
    mean_velocity = sum(overlaps[cell] * velocities[cell] for cell in overlaps) / volume
    coefficient = (
        3
        * density
        * weight
        * outgoing_tangent_direction
        * (1 + 3 * outgoing_tangent_direction * mean_velocity)
    )
    return {
        cell: overlap
        * (mean_population + coefficient * (velocities[cell] - mean_velocity))
        for cell, overlap in overlaps.items()
    }


def zero_wall_gradient(
    overlaps: dict[str, Fraction],
    distances: dict[str, Fraction],
    velocities: dict[str, tuple[Fraction, Fraction, Fraction]],
) -> tuple[Fraction, Fraction, Fraction]:
    denominator = sum(overlaps[cell] * distances[cell] ** 2 for cell in overlaps)
    return tuple(
        sum(
            overlaps[cell] * distances[cell] * velocities[cell][component]
            for cell in overlaps
        )
        / denominator
        for component in range(3)
    )


def aa_slot(
    cell: tuple[int, int, int],
    q: int,
    velocity: tuple[int, int, int],
    opposite: int,
    completed_steps: int,
) -> tuple[tuple[int, int, int], int]:
    if completed_steps % 2 == 0:
        return cell, q
    return tuple(cell[d] - velocity[d] for d in range(3)), opposite


class SurfelContract(unittest.TestCase):
    def test_axis_aligned_plane(self) -> None:
        # A full unit prism hits a wall at x=0 with incoming c=(-1,0,0).
        mass, returned, body_impulse = reflect(
            {"cell": Fraction(1)}, {"cell": Fraction(2, 25)}, (-1, 0, 0)
        )
        self.assertEqual(mass, Fraction(2, 25))
        self.assertEqual(returned, {"cell": Fraction(2, 25)})
        self.assertEqual(body_impulse, (Fraction(-4, 25), Fraction(0), Fraction(0)))
        self.assertEqual(sum(returned.values()), mass)

    def test_oblique_plane_two_cell_prism(self) -> None:
        # The prism intersects two cells in volumes 1/4 and 3/4.
        mass, returned, body_impulse = reflect(
            {"a": Fraction(1, 4), "b": Fraction(3, 4)},
            {"a": Fraction(1, 25), "b": Fraction(2, 25)},
            (1, -1, 0),
        )
        self.assertEqual(mass, Fraction(7, 100))
        self.assertEqual(returned, {"a": Fraction(7, 400), "b": Fraction(21, 400)})
        self.assertEqual(body_impulse, (Fraction(7, 50), Fraction(-7, 50), Fraction(0)))
        self.assertEqual(sum(returned.values()), mass)

    def test_two_surfels_share_a_source_direction(self) -> None:
        # First-hit partition: 1/5 hits A, 3/10 hits B, 1/2 streams directly.
        source = Fraction(1, 10)
        prism_a = Fraction(1, 5)
        prism_b = Fraction(3, 10)
        direct = Fraction(1, 2)
        self.assertEqual(prism_a + prism_b + direct, Fraction(1))
        a_mass, a_return, a_impulse = reflect(
            {"cell": prism_a}, {"cell": source}, (-1, 0, 0)
        )
        b_mass, b_return, b_impulse = reflect(
            {"cell": prism_b}, {"cell": source}, (-1, 0, 0)
        )
        self.assertEqual(
            (a_mass, b_mass, direct * source),
            (Fraction(1, 50), Fraction(3, 100), Fraction(1, 20)),
        )
        self.assertEqual(
            sum(a_return.values()) + sum(b_return.values()) + direct * source, source
        )
        self.assertEqual(
            tuple(a_impulse[d] + b_impulse[d] for d in range(3)),
            (Fraction(-1, 10), Fraction(0), Fraction(0)),
        )

    def test_stationary_population_is_unchanged(self) -> None:
        equilibrium = Fraction(1, 18)
        _, returned, _ = reflect(
            {"a": Fraction(1, 4), "b": Fraction(3, 4)},
            {"a": equilibrium, "b": equilibrium},
            (1, -1, 0),
        )
        self.assertEqual(returned["a"] / Fraction(1, 4), equilibrium)
        self.assertEqual(returned["b"] / Fraction(3, 4), equilibrium)

    def test_linear_scatter_keeps_mass_and_first_order_profile(self) -> None:
        # An axial unit prism has two half-cell overlaps at distances 1/4, 3/4.
        overlaps = {"near": Fraction(1, 2), "far": Fraction(1, 2)}
        distances = {"near": Fraction(1, 4), "far": Fraction(3, 4)}
        returned = linear_scatter(overlaps, distances, Fraction(1, 10), Fraction(1, 50))
        self.assertEqual(
            returned, {"near": Fraction(19, 400), "far": Fraction(21, 400)}
        )
        self.assertEqual(sum(returned.values()), Fraction(1, 10))
        self.assertEqual(
            returned["far"] / overlaps["far"] - returned["near"] / overlaps["near"],
            Fraction(1, 100),
        )
        self.assertEqual(
            linear_scatter(overlaps, distances, Fraction(1, 10), Fraction(0)),
            {"near": Fraction(1, 20), "far": Fraction(1, 20)},
        )

        gradient = zero_wall_gradient(
            overlaps,
            distances,
            {
                "near": (Fraction(1, 40), Fraction(0), Fraction(0)),
                "far": (Fraction(3, 40), Fraction(0), Fraction(0)),
            },
        )
        self.assertEqual(gradient, (Fraction(1, 10), Fraction(0), Fraction(0)))

    def test_velocity_scatter_keeps_mass_for_nonuniform_velocity(self) -> None:
        overlaps = {"near": Fraction(1, 4), "far": Fraction(3, 4)}
        velocities = {"near": Fraction(1, 50), "far": Fraction(3, 50)}
        mean_population = Fraction(1, 36)
        returned = velocity_scatter(
            overlaps, velocities, mean_population, Fraction(1), Fraction(1, 36), 1
        )
        self.assertEqual(
            returned,
            {"near": Fraction(1793, 288000), "far": Fraction(2069, 96000)},
        )
        self.assertEqual(sum(returned.values()), mean_population)
        self.assertGreater(returned["far"] / overlaps["far"], mean_population)
        self.assertLess(returned["near"] / overlaps["near"], mean_population)
        reverse = velocity_scatter(
            overlaps,
            {cell: -value for cell, value in velocities.items()},
            mean_population,
            Fraction(1),
            Fraction(1, 36),
            -1,
        )
        self.assertEqual(reverse, returned)
        uniform = velocity_scatter(
            overlaps,
            {"near": Fraction(1, 50), "far": Fraction(1, 50)},
            mean_population,
            Fraction(1),
            Fraction(1, 36),
            1,
        )
        self.assertEqual(
            uniform,
            {cell: overlap * mean_population for cell, overlap in overlaps.items()},
        )

    def test_aa_physical_slot_mapping(self) -> None:
        # D3Q19 q=1 is +x and its opposite is q=2.
        cell = (4, 5, 6)
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 0), (cell, 1))
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 1), ((3, 5, 6), 2))
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 2), (cell, 1))


if __name__ == "__main__":
    unittest.main()
