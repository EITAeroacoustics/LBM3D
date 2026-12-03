"""Generate experimental downstream extensions of the reviewed sphere layout.

The first variant extends L1 downstream. The second also extends L2.
Both changes move coarse/fine interfaces and alter how the initial wake
perturbation near x=114 is sampled, so they test overall layout sensitivity.
Two further variants extend L3 locally downstream or upstream from the L1/L2
candidate. They are separate sensitivity tests, not the default mesh.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE / "sphere_shell_r5_8_layout.txt"
L1_OUTPUT = HERE / "sphere_shell_wake_l1_layout.txt"
L1_L2_OUTPUT = HERE / "sphere_shell_wake_l1_l2_layout.txt"
L1_L2_L3_OUTPUT = HERE / "sphere_shell_wake_l1_l2_l3_layout.txt"
L1_L2_L3_FRONT_OUTPUT = HERE / "sphere_shell_wake_l1_l2_l3_front_layout.txt"
Box = tuple[int, int, int, int, int, int]

# Half-open level indices. L1 has dx=1 and L2 has dx=0.5.
L1_WAKE: Box = (102, 86, 86, 180, 106, 106)
L2_WAKE: Box = (208, 176, 176, 288, 208, 208)
# L3: physical x=[104,112), y/z=[90,102) with dx=0.25.
L3_WAKE: Box = (416, 360, 360, 448, 408, 408)
# L3: physical x=[84,88), y/z=[90,102) with dx=0.25.
L3_FRONT: Box = (336, 360, 360, 352, 408, 408)
MAX_NEW_BOX_EDGE = 16


def read_layout(path: Path) -> list[list[Box]]:
    lines = path.read_text().splitlines()
    if lines[0] != "LBM3D_REFINEMENT_LAYOUT_V1":
        raise ValueError(f"Unexpected layout version: {path}")
    level_count, box_count = map(int, lines[1].split())
    if level_count != 4 or len(lines) != box_count + 2:
        raise ValueError(f"Expected four levels and {box_count} box records: {path}")
    levels: list[list[Box]] = [[] for _ in range(level_count)]
    for line in lines[2:]:
        values = tuple(map(int, line.split()))
        if len(values) != 7 or not 0 <= values[0] < level_count:
            raise ValueError(f"Invalid box record: {line}")
        box = values[1:]
        if any(box[axis] >= box[axis + 3] for axis in range(3)):
            raise ValueError(f"Empty box record: {line}")
        levels[values[0]].append(box)
    return levels


def intersection(left: Box, right: Box) -> Box | None:
    low = tuple(max(left[axis], right[axis]) for axis in range(3))
    high = tuple(min(left[axis + 3], right[axis + 3]) for axis in range(3))
    if any(low[axis] >= high[axis] for axis in range(3)):
        return None
    return (*low, *high)


def subtract(box: Box, covering: Box) -> list[Box]:
    overlap = intersection(box, covering)
    if overlap is None:
        return [box]
    x0, y0, z0, x1, y1, z1 = box
    a0, b0, c0, a1, b1, c1 = overlap
    pieces: list[Box] = [
        (x0, y0, z0, a0, y1, z1),
        (a1, y0, z0, x1, y1, z1),
        (a0, y0, z0, a1, b0, z1),
        (a0, b1, z0, a1, y1, z1),
        (a0, b0, z0, a1, b1, c0),
        (a0, b0, c1, a1, b1, z1),
    ]
    return [
        piece
        for piece in pieces
        if all(piece[axis] < piece[axis + 3] for axis in range(3))
    ]


def subtract_all(box: Box, covering: list[Box]) -> list[Box]:
    pieces = [box]
    for obstacle in covering:
        pieces = [part for piece in pieces for part in subtract(piece, obstacle)]
        if not pieces:
            break
    return pieces


def tiles(box: Box) -> list[Box]:
    x0, y0, z0, x1, y1, z1 = box
    return [
        (
            x,
            y,
            z,
            min(x + MAX_NEW_BOX_EDGE, x1),
            min(y + MAX_NEW_BOX_EDGE, y1),
            min(z + MAX_NEW_BOX_EDGE, z1),
        )
        for z in range(z0, z1, MAX_NEW_BOX_EDGE)
        for y in range(y0, y1, MAX_NEW_BOX_EDGE)
        for x in range(x0, x1, MAX_NEW_BOX_EDGE)
    ]


def with_wake(base: list[list[Box]], add_l2: bool) -> list[list[Box]]:
    levels = [boxes.copy() for boxes in base]
    for level, tube in ((1, L1_WAKE), (2, L2_WAKE)):
        if level == 2 and not add_l2:
            break
        original = levels[level].copy()
        for tile in tiles(tube):
            levels[level].extend(subtract_all(tile, original))
    return levels


def with_l3_tube(base: list[list[Box]], tube: Box) -> list[list[Box]]:
    levels = [boxes.copy() for boxes in base]
    for tile in tiles(tube):
        levels[3].extend(subtract_all(tile, base[3]))
    return levels


def check_layout(
    levels: list[list[Box]],
    base: list[list[Box]],
    preserve_levels: tuple[int, ...] = (0, 3),
) -> None:
    if any(levels[level] != base[level] for level in preserve_levels):
        raise ValueError(f"Wake variant changed preserved levels {preserve_levels}")
    for level, boxes in enumerate(levels):
        for first, box in enumerate(boxes):
            for other in boxes[first + 1 :]:
                if intersection(box, other) is not None:
                    raise ValueError(f"Level {level} has overlapping boxes")
        if level == 0:
            continue
        for child in boxes:
            if any(edge % 2 for edge in child):
                raise ValueError(f"Level {level} has an unaligned child box")
            needed = (
                child[0] // 2 - 2,
                child[1] // 2 - 2,
                child[2] // 2 - 2,
                child[3] // 2 + 2,
                child[4] // 2 + 2,
                child[5] // 2 + 2,
            )
            if subtract_all(needed, levels[level - 1]):
                raise ValueError(
                    f"Level {level} child lacks a two-parent-cell margin: {child}"
                )


def write_layout(path: Path, levels: list[list[Box]]) -> None:
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", f"4 {sum(map(len, levels))}"]
    for level, boxes in enumerate(levels):
        lines.extend(f"{level} {' '.join(map(str, box))}" for box in boxes)
    path.write_text("\n".join(lines) + "\n")


def describe(path: Path, levels: list[list[Box]]) -> None:
    print(f"{path.name} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    for level, boxes in enumerate(levels):
        width = 2.0 / (1 << level)
        cells = sum(
            (box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2]) for box in boxes
        )
        low = [min(box[axis] for box in boxes) * width for axis in range(3)]
        high = [max(box[axis + 3] for box in boxes) * width for axis in range(3)]
        print(f"  L{level}: boxes={len(boxes)} cells={cells} physical={low}..{high}")


def main() -> None:
    base = read_layout(BASE)
    check_layout(base, base)
    for output, add_l2 in ((L1_OUTPUT, False), (L1_L2_OUTPUT, True)):
        levels = with_wake(base, add_l2)
        check_layout(levels, base)
        write_layout(output, levels)
        describe(output, levels)
    wake_l1_l2 = read_layout(L1_L2_OUTPUT)
    for output, tube in (
        (L1_L2_L3_OUTPUT, L3_WAKE),
        (L1_L2_L3_FRONT_OUTPUT, L3_FRONT),
    ):
        l3_variant = with_l3_tube(wake_l1_l2, tube)
        check_layout(l3_variant, wake_l1_l2, preserve_levels=(0, 1, 2))
        write_layout(output, l3_variant)
        describe(output, l3_variant)


if __name__ == "__main__":
    main()
