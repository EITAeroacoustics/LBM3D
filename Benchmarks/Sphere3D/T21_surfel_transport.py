"""Check convex sphere transport-volume partition and stationary balance.

This small-package geometry contract reads every Surfel box file. It is a
preprocessing test, not the distributed solver's runtime read path.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path


CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0)
CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1)
CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1)
OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
TOLERANCE = 1.0e-9
Cell = tuple[int, int, int]
DirectionalSupports = tuple[int, list[tuple[Cell, float]]]


def load_transport(
    package: Path,
) -> tuple[dict[Cell, float], list[DirectionalSupports], int]:
    fluid_volume: dict[Cell, float] = {}
    directions: list[DirectionalSupports] = []
    active_boxes = 0
    for box_file in sorted((package / "Surfels").glob("Box_*")):
        lines = iter(box_file.read_text().splitlines())
        version, _, fluid_count, direction_count = next(lines).split()
        if version != "LBM3D_SURFELS_V2":
            raise ValueError(f"Unexpected Surfel version in {box_file}")
        fluid_count = int(fluid_count)
        direction_count = int(direction_count)
        active_boxes += fluid_count + direction_count > 0
        for _ in range(fluid_count):
            record = next(lines).split()
            cell = tuple(int(value) for value in record[:3])
            if cell in fluid_volume:
                raise ValueError(f"Duplicate fluid cell {cell}")
            fluid_volume[cell] = float(record[3])
        for _ in range(direction_count):
            record = next(lines).split()
            direction = int(record[4])
            support_count = int(record[12])
            supports: list[tuple[Cell, float]] = []
            for _ in range(support_count):
                overlap = next(lines).split()
                source = tuple(int(value) for value in overlap[:3])
                supports.append((source, float(overlap[3])))
            directions.append((direction, supports))

    return fluid_volume, directions, active_boxes


def check_transport(package: Path, cells_per_axis: int) -> tuple[int, float, int]:
    fluid_volume, directions, active_boxes = load_transport(package)
    swept_volume: defaultdict[tuple[Cell, int], float] = defaultdict(float)
    for direction, supports in directions:
        for source, volume in supports:
            swept_volume[(source, direction)] += volume

    if active_boxes < 2:
        raise ValueError("Surfel geometry did not cross grid boxes")
    for (source, direction), swept in swept_volume.items():
        available = fluid_volume.get(source, 1.0)
        if swept > available + TOLERANCE:
            raise ValueError(
                f"Swept volume exceeds source fluid volume: {source} q={direction}"
            )

    max_residual = 0.0
    direct_records = 0
    for i in range(cells_per_axis):
        for j in range(cells_per_axis):
            for k in range(cells_per_axis):
                target = (i, j, k)
                target_volume = fluid_volume.get(target, 1.0)
                for direction in range(1, 19):
                    source = (
                        (i - CX[direction]) % cells_per_axis,
                        (j - CY[direction]) % cells_per_axis,
                        (k - CZ[direction]) % cells_per_axis,
                    )
                    direct = (
                        fluid_volume.get(source, 1.0)
                        - swept_volume[(source, direction)]
                    )
                    reflected = swept_volume[(target, OPPOSITE[direction])]
                    residual = abs(direct + reflected - target_volume)
                    max_residual = max(max_residual, residual)
                    if target_volume > 0.0 and (
                        fluid_volume.get(source, 1.0) != 1.0
                        or target_volume != 1.0
                        or swept_volume[(source, direction)] != 0.0
                    ):
                        direct_records += 1
    if max_residual > TOLERANCE:
        raise ValueError(f"Stationary detailed balance failed: {max_residual}")
    return active_boxes, max_residual, direct_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("cells_per_axis", type=int)
    args = parser.parse_args()
    active, residual, direct_records = check_transport(
        args.package, args.cells_per_axis
    )
    print(
        f"active_boxes={active} max_balance_residual={residual:.3e} "
        f"direct_records={direct_records}"
    )
