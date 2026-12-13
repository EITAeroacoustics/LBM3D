"""Write a small, closed nonconvex binary STL for preprocessing contracts."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

CELLS = {(0, 0, 0), (1, 0, 0), (0, 1, 0)}


def triangles(
    cells: set[tuple[int, int, int]] | None = None,
) -> list[tuple[tuple[int, int, int], ...]]:
    cells = CELLS if cells is None else cells
    faces = []
    for cell in sorted(cells):
        for axis in range(3):
            for side in (0, 1):
                neighbor = list(cell)
                neighbor[axis] += 1 if side else -1
                if tuple(neighbor) in cells:
                    continue
                first_axis = (axis + 1) % 3
                second_axis = (axis + 2) % 3
                corners = [list(cell) for _ in range(4)]
                for corner in corners:
                    corner[axis] += side
                corners[1][first_axis] += 1
                corners[2][first_axis] += 1
                corners[2][second_axis] += 1
                corners[3][second_axis] += 1
                if side == 0:
                    corners[1], corners[3] = corners[3], corners[1]
                faces.append(tuple(tuple(corners[index]) for index in (0, 1, 2)))
                faces.append(tuple(tuple(corners[index]) for index in (0, 2, 3)))
    return faces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    faces = triangles()
    with args.output.open("wb") as output:
        output.write(b"LBM3D nonconvex L-shaped contract".ljust(80, b" "))
        output.write(struct.pack("<I", len(faces)))
        for face in faces:
            coordinates = (float(value) for point in face for value in point)
            output.write(struct.pack("<12fH", 0.0, 0.0, 0.0, *coordinates, 0))


if __name__ == "__main__":
    main()
