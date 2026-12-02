"""Check one dynamic, collision-free Surfel transport step on a V6 sphere package.

The test is a CPU reference for the fixed no-slip volume bounce and uses no
solver state. It checks mass, body impulse, and the absence of solid-cell writes.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from T21_surfel_transport import CX, CY, CZ, OPPOSITE, Cell, load_transport


WEIGHTS = (12, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
TOLERANCE = 1.0e-9


def check_step(package: Path, cells_per_axis: int) -> tuple[float, float]:
    fluid_volume, directions, active_boxes = load_transport(package)
    if active_boxes < 2:
        raise ValueError("Surfel geometry did not cross grid boxes")

    def population(cell: Cell, q: int) -> float:
        i, j, k = cell
        center = 0.5 * cells_per_axis
        rho = 1.0 + 0.0005 * (i + j + k - 3.0 * center) / cells_per_axis
        ux = 0.01 * (j - center) / cells_per_axis
        uy = -0.008 * (k - center) / cells_per_axis
        uz = 0.006 * (i - center) / cells_per_axis
        return (WEIGHTS[q] / 36.0) * (
            rho * (1.0 + 3.0 * (CX[q] * ux + CY[q] * uy + CZ[q] * uz))
        )

    swept_volume: defaultdict[tuple[Cell, int], float] = defaultdict(float)
    for direction, supports in directions:
        for source, volume in supports:
            swept_volume[(source, direction)] += volume

    output_mass: defaultdict[tuple[Cell, int], float] = defaultdict(float)
    old_mass_terms: list[float] = []
    old_momentum_terms: list[list[float]] = [[], [], []]
    for i in range(cells_per_axis):
        for j in range(cells_per_axis):
            for k in range(cells_per_axis):
                source = (i, j, k)
                source_volume = fluid_volume.get(source, 1.0)
                if source_volume == 0.0:
                    continue
                for q in range(19):
                    value = population(source, q)
                    source_mass = source_volume * value
                    old_mass_terms.append(source_mass)
                    for axis, component in enumerate((CX[q], CY[q], CZ[q])):
                        old_momentum_terms[axis].append(source_mass * component)
                    direct_volume = source_volume - swept_volume[(source, q)]
                    if direct_volume < -TOLERANCE:
                        raise ValueError(f"Negative direct volume: {source} q={q}")
                    target = (
                        (i + CX[q]) % cells_per_axis,
                        (j + CY[q]) % cells_per_axis,
                        (k + CZ[q]) % cells_per_axis,
                    )
                    output_mass[(target, q)] += direct_volume * value

    body_momentum_terms: list[list[float]] = [[], [], []]
    for direction, supports in directions:
        swept = math.fsum(volume for _, volume in supports)
        incoming = math.fsum(
            volume * population(source, direction) for source, volume in supports
        )
        for source, volume in supports:
            output_mass[(source, OPPOSITE[direction])] += incoming * volume / swept
        for axis, component in enumerate((CX[direction], CY[direction], CZ[direction])):
            body_momentum_terms[axis].append(2.0 * incoming * component)

    for (target, q), mass in output_mass.items():
        if mass < -TOLERANCE:
            raise ValueError(f"Negative target population mass: {target} q={q}")
        if fluid_volume.get(target, 1.0) == 0.0 and abs(mass) > TOLERANCE:
            raise ValueError(f"Transport wrote into solid cell: {target} q={q}")

    mass_residual = abs(math.fsum(output_mass.values()) - math.fsum(old_mass_terms))
    body_impulse = [math.fsum(terms) for terms in body_momentum_terms]
    if max(abs(component) for component in body_impulse) <= 1.0e-6:
        raise ValueError("Dynamic test did not exercise nonzero body impulse")
    momentum_residual = max(
        abs(
            math.fsum(
                mass * (CX[q], CY[q], CZ[q])[axis]
                for (_, q), mass in output_mass.items()
            )
            - math.fsum(old_momentum_terms[axis])
            + body_impulse[axis]
        )
        for axis in range(3)
    )
    if mass_residual > TOLERANCE or momentum_residual > TOLERANCE:
        raise ValueError(
            f"Dynamic Surfel ledger failed: mass={mass_residual} "
            f"momentum={momentum_residual}"
        )
    return mass_residual, momentum_residual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("cells_per_axis", type=int)
    args = parser.parse_args()
    mass, momentum = check_step(args.package, args.cells_per_axis)
    print(f"mass_residual={mass:.3e} momentum_residual={momentum:.3e}")
