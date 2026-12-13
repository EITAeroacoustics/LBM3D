"""Offline sphere studies use the installed AMReX layout utility.

Only record I/O, unit conversion and independent sampling stay in Python.
"""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

Box = tuple[int, int, int, int, int, int]

# L3: physical x=[104,112), y/z=[90,102) with dx=0.25.
L3_WAKE: Box = (416, 360, 360, 448, 408, 408)
# L3: physical x=[84,88), y/z=[90,102) with dx=0.25.
L3_FRONT: Box = (336, 360, 360, 352, 408, 408)
MAX_NEW_BOX_EDGE = 16


def _validate_records(levels: list[list[Box]]) -> None:
    """Check the V1 record format. AMReX validates geometry during import."""
    if not 2 <= len(levels) <= 17:
        raise ValueError("Sparse layout requires 2 to 17 levels")
    for level, boxes in enumerate(levels):
        if not boxes:
            raise ValueError(f"Empty level {level} in sparse layout")
        for box in boxes:
            if (
                len(box) != 6
                or any(type(edge) is not int for edge in box)
                or any(
                    not 0 <= box[axis] < box[axis + 3] <= 2**31 - 1 for axis in range(3)
                )
            ):
                raise ValueError(f"Invalid half-open box at level {level}: {box}")


def read_layout(path: Path, expected_levels: int = 4) -> list[list[Box]]:
    lines = path.read_text().splitlines()
    if len(lines) < 2 or lines[0] != "LBM3D_REFINEMENT_LAYOUT_V1":
        raise ValueError(f"Unexpected layout version: {path}")
    level_count, box_count = map(int, lines[1].split())
    if level_count != expected_levels or len(lines) != box_count + 2:
        raise ValueError(
            f"Expected {expected_levels} levels and {box_count} box records: {path}"
        )
    levels: list[list[Box]] = [[] for _ in range(level_count)]
    for line in lines[2:]:
        values = tuple(map(int, line.split()))
        if len(values) != 7 or not 0 <= values[0] < level_count:
            raise ValueError(f"Invalid box record: {line}")
        levels[values[0]].append(values[1:])
    _validate_records(levels)
    return levels


def _amrex(operation: str, edge: int, *levels: list[Box]) -> list[Box]:
    lines = [f"{operation} {edge} {len(levels)}"]
    for boxes in levels:
        lines.append(str(len(boxes)))
        lines.extend(" ".join(map(str, box)) for box in boxes)
    binary = os.environ.get("LBM3D_LAYOUT", "lbm3d_layout")
    try:
        run = subprocess.run(
            [binary],
            input="\n".join(lines) + "\n",
            text=True,
            capture_output=True,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "Install lbm3d_layout or set LBM3D_LAYOUT to its path"
        ) from error
    if run.returncode:
        raise ValueError(run.stderr.strip() or f"AMReX {operation} failed")
    rows = run.stdout.splitlines()
    if not rows or int(rows[0]) != len(rows) - 1:
        raise ValueError(f"Incomplete AMReX {operation} output")
    result = [tuple(map(int, row.split())) for row in rows[1:]]
    if any(len(box) != 6 for box in result):
        raise ValueError(f"Invalid AMReX {operation} box")
    return result


def tiles(box: Box, edge: int) -> list[Box]:
    return _amrex("tile", edge, [box])


def extend_region(box: Box, existing: list[Box]) -> list[Box]:
    return _amrex("extend", MAX_NEW_BOX_EDGE, [box], existing)


def volume(box: tuple[int, ...]) -> int:
    return math.prod(box[axis + 3] - box[axis] for axis in range(3))


def level_counts(levels: list[list[tuple[int, ...]]]) -> list[int]:
    return [sum(map(volume, boxes)) for boxes in levels]


def merge_blocks(
    blocks: set[tuple[int, int, int]], edge: int, max_blocks: int
) -> list[Box]:
    if not blocks:
        return []
    units = [(*cell, *(value + 1 for value in cell)) for cell in sorted(blocks)]
    return [
        tuple(value * edge for value in box)
        for box in _amrex("merge", max_blocks, units)
    ]


def fill_parent_guard(levels: list[list[Box]], child_level: int) -> int:
    parents = levels[child_level - 1]
    added = _amrex("guard", 2, levels[child_level], parents)
    parents.extend(added)
    return sum(map(volume, added))


def cover_region(boxes: list[Box], edge: int) -> list[Box]:
    return _amrex("cover", edge, boxes)


def parent_guards(children: list[Box], width: int) -> list[Box]:
    return _amrex("guard", width, children)


def covered_blocks(boxes: list[Box], edge: int) -> set[tuple[int, int, int]]:
    """Enumerate physical sample indices in the AMReX projection."""
    projected = boxes if edge == 1 or not boxes else _amrex("project", edge, boxes)
    return {
        (i, j, k)
        for x, y, z, x1, y1, z1 in projected
        for k in range(z, z1)
        for j in range(y, y1)
        for i in range(x, x1)
    }


def check_layout(levels: list[list[Box]], finest_edge: int = 1) -> None:
    _validate_records(levels)
    _amrex("check", finest_edge, *levels)


def write_layout(path: Path, levels: list[list[Box]]) -> None:
    _validate_records(levels)
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", f"{len(levels)} {sum(map(len, levels))}"]
    for level, boxes in enumerate(levels):
        lines.extend(f"{level} {' '.join(map(str, box))}" for box in boxes)
    path.write_text("\n".join(lines) + "\n")
