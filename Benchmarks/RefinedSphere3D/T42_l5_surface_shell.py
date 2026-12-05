"""Generate a static six-level D96 sphere shell candidate and center plane.

This generator does not claim package or physics validation. T41 audits the
actual V13 Surfel and reflected-transport records after preprocessing.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path

from T33_sparse_sphere import input_text
from T38_l4_surface_shell import (
    FROZEN_LAYOUT,
    FROZEN_LAYOUT_SHA256,
    fill_parent_guard,
    merge_blocks,
    occupied,
    parent_guard,
    read_layout,
)
from generate_wake_layouts import Box


CENTER = (96.0, 96.0, 96.0)
RADIUS = 6.0
CELL_WIDTH = 0.0625
SUBDIVISIONS = 5
BLOCK_EDGE = 4
MAX_BOX_EDGE = 32
DEPENDENCY_CELLS = 3  # Surfel source -> reflected target -> streaming predecessor.
EXTRA_BUFFER_CELLS = 2
SHELL_GROW_CELLS = DEPENDENCY_CELLS + EXTRA_BUFFER_CELLS

Point = tuple[float, float, float]
Triangle = tuple[Point, Point, Point]
Block = tuple[int, int, int]


def midpoint(left: Point, right: Point) -> Point:
    point = tuple((left[d] + right[d]) * 0.5 for d in range(3))
    inverse_length = 1.0 / math.sqrt(sum(value * value for value in point))
    return tuple(value * inverse_length for value in point)


def sphere_triangles(subdivisions: int = SUBDIVISIONS) -> list[Triangle]:
    """Match the octahedron subdivision in Sphere3D/PreprocessCase.cpp."""
    if not 0 <= subdivisions <= 7:
        raise ValueError("Sphere subdivisions must be 0..7")
    faces: list[Triangle] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                face: Triangle = (
                    (float(sx), 0.0, 0.0),
                    (0.0, float(sy), 0.0),
                    (0.0, 0.0, float(sz)),
                )
                if sx * sy * sz < 0:
                    face = (face[0], face[2], face[1])
                faces.append(face)
    for _ in range(subdivisions):
        refined: list[Triangle] = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        faces = refined
    return [
        tuple(
            tuple(CENTER[d] + RADIUS * vertex[d] for d in range(3)) for vertex in face
        )
        for face in faces
    ]


def sphere_solid_volume(subdivisions: int) -> float:
    """Compute the exact enclosed volume of the reviewed triangulated sphere."""
    terms = []
    for face in sphere_triangles(subdivisions):
        a, b, c = (tuple(vertex[d] - CENTER[d] for d in range(3)) for vertex in face)
        terms.append(
            (
                a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
            )
            / 6.0
        )
    return math.fsum(terms)


def triangle_cell_bounds(
    triangle: Triangle,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    # BuildLocalSurfels scans floor(min) through floor(max), inclusively.
    lower = tuple(
        math.floor(min(point[d] for point in triangle) / CELL_WIDTH) for d in range(3)
    )
    upper = tuple(
        math.floor(max(point[d] for point in triangle) / CELL_WIDTH) for d in range(3)
    )
    return lower, upper


def triangle_intersects_cell(triangle: Triangle, cell: tuple[int, int, int]) -> bool:
    """Conservatively intersect a triangle and an L5 voxel using SAT."""
    center = tuple((value + 0.5) * CELL_WIDTH for value in cell)
    vertices = [tuple(point[d] - center[d] for d in range(3)) for point in triangle]
    edges = [
        tuple(vertices[(edge + 1) % 3][d] - vertices[edge][d] for d in range(3))
        for edge in range(3)
    ]
    face_normal = (
        edges[0][1] * edges[1][2] - edges[0][2] * edges[1][1],
        edges[0][2] * edges[1][0] - edges[0][0] * edges[1][2],
        edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0],
    )
    axes = [face_normal]
    for edge in edges:
        axes.extend(
            (
                (0.0, edge[2], -edge[1]),
                (-edge[2], 0.0, edge[0]),
                (edge[1], -edge[0], 0.0),
            )
        )
    for axis in axes:
        length_one = sum(abs(value) for value in axis)
        if length_one == 0.0:
            continue
        # Keep roundoff-scale contacts; the package auditor checks exact records.
        radius = (0.5 * CELL_WIDTH + 1.0e-10 * CELL_WIDTH) * length_one
        projections = [sum(point[d] * axis[d] for d in range(3)) for point in vertices]
        if max(projections) < -radius or min(projections) > radius:
            return False
    return True


def shell_blocks(
    triangles: list[Triangle], block_edge: int
) -> tuple[set[Block], set[tuple[int, int, int]], int]:
    surface_cells: set[tuple[int, int, int]] = set()
    candidate_cells = 0
    for triangle in triangles:
        lower, upper = triangle_cell_bounds(triangle)
        for k in range(lower[2], upper[2] + 1):
            for j in range(lower[1], upper[1] + 1):
                for i in range(lower[0], upper[0] + 1):
                    candidate_cells += 1
                    cell = (i, j, k)
                    if cell not in surface_cells and triangle_intersects_cell(
                        triangle, cell
                    ):
                        surface_cells.add(cell)
    blocks: set[Block] = set()
    for cell in surface_cells:
        block_lower = tuple(
            (cell[d] - SHELL_GROW_CELLS) // block_edge for d in range(3)
        )
        block_upper = tuple(
            (cell[d] + SHELL_GROW_CELLS) // block_edge for d in range(3)
        )
        blocks.update(
            (i, j, k)
            for k in range(block_lower[2], block_upper[2] + 1)
            for j in range(block_lower[1], block_upper[1] + 1)
            for i in range(block_lower[0], block_upper[0] + 1)
        )
    return blocks, surface_cells, candidate_cells


def validate(
    levels: list[list[Box]],
    surface_cells: set[tuple[int, int, int]],
    blocks: set[Block],
    block_edge: int,
) -> None:
    if len(levels) != 6 or not all(levels):
        raise ValueError("The candidate requires complete L0-L5 levels")
    for level, boxes in enumerate(levels):
        if level and any(any(edge % 2 for edge in box) for box in boxes):
            raise ValueError(f"L{level} box is not parent aligned")
        if level:
            missing = parent_guard(boxes) - occupied(levels[level - 1])
            if missing:
                raise ValueError(f"L{level} lacks parent guard: {len(missing)} cells")
    actual = {
        tuple(value // block_edge for value in cell) for cell in occupied(levels[5])
    }
    if actual != blocks:
        raise ValueError("L5 box coverage does not match the geometric blocks")
    for cell in surface_cells:
        if tuple(value // block_edge for value in cell) not in blocks:
            raise ValueError("A geometrically intersected cell lacks L5 coverage")


def ray_thickness(blocks: set[Block], block_edge: int) -> dict[str, float | int]:
    rays: list[Point] = [
        tuple(float(sign) if axis == d else 0.0 for axis in range(3))
        for d in range(3)
        for sign in (-1, 1)
    ]
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(2048):
        z = 1.0 - 2.0 * (index + 0.5) / 2048
        radial = math.sqrt(1.0 - z * z)
        phi = index * golden_angle
        rays.append((radial * math.cos(phi), radial * math.sin(phi), z))

    def covered(radius: float, direction: Point) -> bool:
        cell = tuple(
            math.floor((CENTER[d] + radius * direction[d]) / CELL_WIDTH)
            for d in range(3)
        )
        return tuple(value // block_edge for value in cell) in blocks

    minimum = [math.inf, math.inf]
    maximum = [0.0, 0.0]
    step = 0.25 * CELL_WIDTH
    for direction in rays:
        if not covered(RADIUS, direction):
            raise ValueError("An analytical sphere ray lacks L5 coverage")
        for side, sign in enumerate((-1.0, 1.0)):
            for sample in range(1, 257):
                if not covered(RADIUS + sign * sample * step, direction):
                    thickness = (sample - 1) * 0.25
                    minimum[side] = min(minimum[side], thickness)
                    maximum[side] = max(maximum[side], thickness)
                    break
            else:
                raise ValueError("An L5 sphere ray exceeds 64 fine cells")
    if min(minimum) < EXTRA_BUFFER_CELLS:
        raise ValueError("Less than two L5 cells surround the sphere")
    return {
        "sampled_rays": len(rays),
        "sample_step_cells": 0.25,
        "minimum_inner_cells": minimum[0],
        "minimum_outer_cells": minimum[1],
        "maximum_inner_cells": maximum[0],
        "maximum_outer_cells": maximum[1],
        "maximum_extra_inner_beyond_two_cells": maximum[0] - 2.0,
        "maximum_extra_outer_beyond_two_cells": maximum[1] - 2.0,
    }


def interior_fraction(blocks: set[Block], block_edge: int) -> dict[str, float | int]:
    radius_cells = int(round(RADIUS / CELL_WIDTH))
    center_cells = tuple(int(round(value / CELL_WIDTH)) for value in CENTER)
    squares = [(index + 0.5) ** 2 for index in range(radius_cells)]
    total = 0
    for y_squared in squares:
        for z_squared in squares:
            total += 8 * bisect.bisect_left(
                squares, radius_cells**2 - y_squared - z_squared
            )
    refined = 0
    radial_min = math.inf
    radial_max = 0.0
    for bx, by, bz in blocks:
        for k in range(bz * block_edge, (bz + 1) * block_edge):
            z_squared = (k + 0.5 - center_cells[2]) ** 2
            for j in range(by * block_edge, (by + 1) * block_edge):
                yz_squared = z_squared + (j + 0.5 - center_cells[1]) ** 2
                for i in range(bx * block_edge, (bx + 1) * block_edge):
                    distance_squared = yz_squared + (i + 0.5 - center_cells[0]) ** 2
                    refined += distance_squared < radius_cells**2
                    radial_min = min(radial_min, distance_squared)
                    radial_max = max(radial_max, distance_squared)
    return {
        "sphere_interior_l5_cell_centers": total,
        "refined_interior_l5_cell_centers": refined,
        "unrefined_interior_fraction": 1.0 - refined / total,
        "l5_cell_center_inner_radial_extent_cells": radius_cells
        - math.sqrt(radial_min),
        "l5_cell_center_outer_radial_extent_cells": math.sqrt(radial_max)
        - radius_cells,
    }


def write_layout(path: Path, levels: list[list[Box]]) -> None:
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", f"6 {sum(map(len, levels))}"]
    for level, boxes in enumerate(levels):
        lines.extend(f"{level} {' '.join(map(str, box))}" for box in boxes)
    path.write_text("\n".join(lines) + "\n")


def center_plane_vtk(path: Path, levels: list[list[Box]]) -> dict[int, int]:
    sample_y = CENTER[1] + 0.5 * CELL_WIDTH
    cells: list[tuple[int, int, int, int]] = []
    for level in (3, 4, 5):
        width = 2 ** (5 - level)
        slice_j = math.floor(sample_y / (CELL_WIDTH * width))
        child_footprint: set[tuple[int, int]] = set()
        if level < 5:
            for x0, y0, z0, x1, y1, z1 in levels[level + 1]:
                if y0 < 2 * (slice_j + 1) and y1 > 2 * slice_j:
                    child_footprint.update(
                        (i, k)
                        for k in range(z0 // 2, z1 // 2)
                        for i in range(x0 // 2, x1 // 2)
                    )
        for x0, y0, z0, x1, y1, z1 in levels[level]:
            if y0 <= slice_j < y1:
                cells.extend(
                    (width * i, width * k, width, level)
                    for k in range(z0, z1)
                    for i in range(x0, x1)
                    if (i, k) not in child_footprint
                )
    points: dict[tuple[int, int], int] = {}
    polygons: list[list[int]] = []
    for i, k, width, _ in cells:
        corners = ((i, k), (i + width, k), (i + width, k + width), (i, k + width))
        polygons.append([points.setdefault(corner, len(points)) for corner in corners])
    with path.open("w") as stream:
        stream.write("# vtk DataFile Version 3.0\n")
        stream.write("Static L3-L5 sphere-shell geometry; no flow variables\n")
        stream.write("ASCII\nDATASET UNSTRUCTURED_GRID\n")
        stream.write(f"POINTS {len(points)} double\n")
        for i, k in points:
            stream.write(
                f"{i * CELL_WIDTH:.17g} {sample_y:.17g} {k * CELL_WIDTH:.17g}\n"
            )
        stream.write(f"CELLS {len(cells)} {5 * len(cells)}\n")
        for polygon in polygons:
            stream.write("4 " + " ".join(map(str, polygon)) + "\n")
        stream.write(f"CELL_TYPES {len(cells)}\n")
        stream.write("9\n" * len(cells))
        stream.write(f"CELL_DATA {len(cells)}\n")
        stream.write("SCALARS refinement_level int 1\nLOOKUP_TABLE default\n")
        for *_, level in cells:
            stream.write(f"{level}\n")
        stream.write("SCALARS cell_width double 1\nLOOKUP_TABLE default\n")
        for _, _, width, _ in cells:
            stream.write(f"{width * CELL_WIDTH:.17g}\n")
    return {level: sum(cell[3] == level for cell in cells) for level in (3, 4, 5)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-edge", type=int, choices=(2, 4), default=BLOCK_EDGE)
    parser.add_argument(
        "--max-box-edge", type=int, choices=(32, 64), default=MAX_BOX_EDGE
    )
    args = parser.parse_args()
    if hashlib.sha256(FROZEN_LAYOUT.read_bytes()).hexdigest() != FROZEN_LAYOUT_SHA256:
        raise ValueError("The checked-in L4 parent layout has changed")
    levels = read_layout(FROZEN_LAYOUT, expected_levels=5)
    triangles = sphere_triangles()
    blocks, surface_cells, candidate_cells = shell_blocks(triangles, args.block_edge)
    levels.append(
        merge_blocks(blocks, args.block_edge, args.max_box_edge // args.block_edge)
    )
    added_parent_cells = {}
    for child_level in range(5, 0, -1):
        added_parent_cells[f"L{child_level - 1}"] = fill_parent_guard(
            levels, child_level
        )
    validate(levels, surface_cells, blocks, args.block_edge)
    thickness = ray_thickness(blocks, args.block_edge)
    interior = interior_fraction(blocks, args.block_edge)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    layout = output / "refinement_layout.txt"
    inputs = output / "inputs"
    center_plane = output / "surface_shell_center_y.vtk"
    write_layout(layout, levels)
    inputs.write_text(
        input_text(
            output / "package",
            layout,
            SUBDIVISIONS,
            reflected_transport=True,
            level_count=6,
        )
    )
    plane_counts = center_plane_vtk(center_plane, levels)
    level_cells = [
        sum(math.prod(box[d + 3] - box[d] for d in range(3)) for box in boxes)
        for boxes in levels
    ]
    manifest = {
        "status": "static_candidate_only",
        "validation_needed": "complete_V13_package_support_audit_and_GPU_tests",
        "base_layout": str(FROZEN_LAYOUT),
        "base_layout_sha256": FROZEN_LAYOUT_SHA256,
        "layout_sha256": hashlib.sha256(layout.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "center_plane_sha256": hashlib.sha256(center_plane.read_bytes()).hexdigest(),
        "support_source": "subdivision_5_triangle_voxel_SAT_plus_5_cell_Chebyshev",
        "support_dependency_cells": DEPENDENCY_CELLS,
        "support_buffer_cells": EXTRA_BUFFER_CELLS,
        "support_buffer_meaning": "two L5 cells beyond IBM/AA support",
        "sphere_triangle_count": len(triangles),
        "sphere_subdivisions": SUBDIVISIONS,
        "triangle_aabb_candidate_cells": candidate_cells,
        "geometrically_intersected_l5_cells": len(surface_cells),
        "finest_cell_width": CELL_WIDTH,
        "l5_block_edge": args.block_edge,
        "l5_max_box_edge": args.max_box_edge,
        "l5_blocks": len(blocks),
        "level_boxes": [len(boxes) for boxes in levels],
        "level_cells": level_cells,
        "added_parent_cells": added_parent_cells,
        "weighted_cell_updates_per_coarse_step": sum(
            count * 2**level for level, count in enumerate(level_cells)
        ),
        "l5_sampled_ray_thickness": thickness,
        "l5_interior": interior,
        "center_plane_effective_cells": plane_counts,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
