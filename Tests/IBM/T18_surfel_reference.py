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

    def test_aa_physical_slot_mapping(self) -> None:
        # D3Q19 q=1 is +x and its opposite is q=2.
        cell = (4, 5, 6)
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 0), (cell, 1))
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 1), ((3, 5, 6), 2))
        self.assertEqual(aa_slot(cell, 1, (1, 0, 0), 2, 2), (cell, 1))


if __name__ == "__main__":
    unittest.main()
