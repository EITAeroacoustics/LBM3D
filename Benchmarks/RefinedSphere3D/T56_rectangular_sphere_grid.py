"""Generate rectangular Re=250 sphere grids with three or four refinements."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path

from sphere_test_common import sphere_max_edge_length, write_sphere_stl


DOMAIN = ((0, 384), (0, 192), (0, 192))
THREE_REFINEMENT_REGIONS = (
    DOMAIN,
    ((72, 144), (72, 120), (72, 120)),
    ((84, 120), (84, 108), (84, 108)),
    ((88, 104), (88, 104), (88, 104)),
)
FOUR_REFINEMENT_REGIONS = (
    DOMAIN,
    ((48, 168), (48, 144), (48, 144)),
    *THREE_REFINEMENT_REGIONS[1:],
)
THREE_REFINEMENT_BLOCK_EDGES = (
    (64, 64, 64),
    (48, 48, 48),
    (48, 48, 48),
    (64, 64, 64),
)
FOUR_REFINEMENT_BLOCK_EDGES = (
    (64, 64, 64),
    (48, 64, 64),
    (48, 64, 64),
    (48, 64, 64),
    (64, 64, 64),
)
SPHERE_CENTER = (96.0, 96.0, 96.0)
SPHERE_RADIUS = 6.0


def level_boxes(
    level: int,
    regions: tuple,
    block_edges: tuple,
    base_width: int,
) -> list[tuple[int, ...]]:
    region = regions[level]
    edges = block_edges[level]
    scale = 2**level
    assert all(
        lo * scale % base_width == 0 and hi * scale % base_width == 0
        for lo, hi in region
    )
    index_ranges = [
        range(lo * scale // base_width, hi * scale // base_width, edges[axis])
        for axis, (lo, hi) in enumerate(region)
    ]
    boxes = []
    for lo in product(*index_ranges):
        hi = tuple(lo[axis] + edges[axis] for axis in range(3))
        assert all(hi[d] <= region[d][1] * scale // base_width for d in range(3))
        boxes.append((*lo, *hi))
    return boxes


def cell_count(region: tuple[tuple[int, int], ...], level: int, base_width: int) -> int:
    result = 1
    for lo, hi in region:
        result *= (hi - lo) * 2**level // base_width
    return result


def write_layout(output: Path, boxes: list[list[tuple[int, ...]]]) -> None:
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", f"{len(boxes)} {sum(map(len, boxes))}"]
    lines.extend(
        f"{level} {' '.join(map(str, box))}"
        for level, level_boxes_ in enumerate(boxes)
        for box in level_boxes_
    )
    output.write_text("\n".join(lines) + "\n")


def write_inputs(
    output: Path,
    layout: Path,
    package: Path,
    base_width: int,
    n_levels: int,
    wake_perturbation: float,
    surface_subdivisions: int,
    binary_stl: bool,
) -> float:
    stl_file = output.with_suffix(".stl")
    maximum_surface_edge = write_sphere_stl(
        stl_file,
        SPHERE_CENTER,
        SPHERE_RADIUS,
        surface_subdivisions,
        binary=binary_stl,
    )
    lines = (
        "geometry.prob_lo = 0 0 0",
        "geometry.prob_hi = 384 192 192",
        "geometry.is_periodic = 0 1 1",
        "amr.n_cell = " + " ".join(str((hi - lo) // base_width) for lo, hi in DOMAIN),
        "amr.max_level = 0",
        "amr.blocking_factor = 8",
        f"amr.max_grid_size = {64 // base_width}",
        f"refinement.n_levels = {n_levels}",
        f"refinement.layout_file = {layout}",
        "case.kind = sphere_static",
        f"surface.stl_file = {stl_file}",
        "sphere.radius = 6",
        f"sphere.subdivisions = {surface_subdivisions}",
        "sphere.center_x = 96",
        "sphere.center_y = 96",
        "sphere.center_z = 96",
        "sphere.ux = 0.1",
        "sphere.inlet_outlet = 1",
        f"sponge.x_min.thickness_cells = {24 // base_width}",
        f"sponge.x_max.thickness_cells = {24 // base_width}",
        f"sphere.wake_perturbation_amplitude = {wake_perturbation:g}",
        f"package.path = {package}",
        "amrex.the_arena_init_size = 0",
    )
    output.write_text("\n".join(lines) + "\n")
    return maximum_surface_edge


def write_center_plane(output: Path, regions: tuple, base_width: int) -> list[int]:
    """Write actual effective x-z cells at y=96, without resampling."""
    points: dict[tuple[float, float], int] = {}
    quads: list[tuple[int, int, int, int]] = []
    levels: list[int] = []
    solid: list[int] = []
    counts = [0] * len(regions)

    def point(x: float, z: float) -> int:
        key = (x, z)
        if key not in points:
            points[key] = len(points)
        return points[key]

    for level, region in enumerate(regions):
        scale = 2**level / base_width
        x_range = range(int(region[0][0] * scale), int(region[0][1] * scale))
        z_range = range(int(region[2][0] * scale), int(region[2][1] * scale))
        child = regions[level + 1] if level + 1 < len(regions) else None
        for k in z_range:
            z0, z1 = k / scale, (k + 1) / scale
            zc = (k + 0.5) / scale
            for i in x_range:
                x0, x1 = i / scale, (i + 1) / scale
                xc = (i + 0.5) / scale
                if (
                    child
                    and child[0][0] <= xc < child[0][1]
                    and child[2][0] <= zc < child[2][1]
                ):
                    continue
                quads.append(
                    (point(x0, z0), point(x1, z0), point(x1, z1), point(x0, z1))
                )
                levels.append(level)
                solid.append(int((xc - 96) ** 2 + (zc - 96) ** 2 < SPHERE_RADIUS**2))
                counts[level] += 1

    with output.open("w") as stream:
        stream.write("# vtk DataFile Version 3.0\n")
        stream.write("Rectangular sphere refinement: geometry only, no flow data\n")
        stream.write("ASCII\nDATASET UNSTRUCTURED_GRID\n")
        stream.write(f"POINTS {len(points)} double\n")
        for x, z in points:
            stream.write(f"{x:g} 96 {z:g}\n")
        stream.write(f"CELLS {len(quads)} {5 * len(quads)}\n")
        for quad in quads:
            stream.write(f"4 {' '.join(map(str, quad))}\n")
        stream.write(f"CELL_TYPES {len(quads)}\n")
        stream.write("9\n" * len(quads))
        stream.write(f"CELL_DATA {len(quads)}\n")
        stream.write("SCALARS refinement_level int 1\nLOOKUP_TABLE default\n")
        stream.write("\n".join(map(str, levels)) + "\n")
        stream.write("SCALARS cell_width double 1\nLOOKUP_TABLE default\n")
        stream.write("\n".join(str(base_width / 2**level) for level in levels) + "\n")
        stream.write("SCALARS inside_sphere int 1\nLOOKUP_TABLE default\n")
        stream.write("\n".join(map(str, solid)) + "\n")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New grid-design directory")
    parser.add_argument("--outer-level", action="store_true")
    parser.add_argument("--wake-perturbation", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.wake_perturbation) or args.wake_perturbation < 0.0:
        parser.error("--wake-perturbation must be finite and nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    regions = FOUR_REFINEMENT_REGIONS if args.outer_level else THREE_REFINEMENT_REGIONS
    block_edges = (
        FOUR_REFINEMENT_BLOCK_EDGES
        if args.outer_level
        else THREE_REFINEMENT_BLOCK_EDGES
    )
    base_width = 1
    n_levels = len(regions)
    finest_cell_width = base_width / 2 ** (n_levels - 1)
    surface_subdivisions = 5
    if args.outer_level:
        while (
            sphere_max_edge_length(SPHERE_RADIUS, surface_subdivisions)
            > finest_cell_width
        ):
            surface_subdivisions += 1
    boxes = [
        level_boxes(level, regions, block_edges, base_width)
        for level in range(n_levels)
    ]
    raw = [
        cell_count(region, level, base_width) for level, region in enumerate(regions)
    ]
    assert [len(level_boxes_) for level_boxes_ in boxes] == (
        [54, 45, 54, 54, 64] if args.outer_level else [54, 12, 12, 8]
    )
    assert [
        sum((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) for b in level_boxes_)
        for level_boxes_ in boxes
    ] == raw
    assert all(
        all(
            regions[level - 1][axis][0] + 2 * base_width / 2 ** (level - 1)
            <= regions[level][axis][0]
            and regions[level][axis][1]
            <= regions[level - 1][axis][1] - 2 * base_width / 2 ** (level - 1)
            for axis in range(3)
        )
        for level in range(1, n_levels)
    )
    layout = output / "refinement_layout.txt"
    write_layout(layout, boxes)
    maximum_surface_edge = write_inputs(
        output / "inputs",
        layout,
        output / "package",
        base_width,
        n_levels,
        args.wake_perturbation,
        surface_subdivisions,
        args.outer_level,
    )
    if args.outer_level and maximum_surface_edge > finest_cell_width:
        raise ValueError("Generated D192 STL has an edge longer than one L4 cell")
    plane_counts = write_center_plane(
        output / "center_y_actual_grid.vtk", regions, base_width
    )
    effective = [
        raw[level]
        - (
            cell_count(regions[level + 1], level, base_width)
            if level + 1 < n_levels
            else 0
        )
        for level in range(n_levels)
    ]
    assert sum(
        effective[level] * 8 ** (n_levels - 1 - level) for level in range(n_levels)
    ) == (raw[0] * 8 ** (n_levels - 1))
    assert sum(
        plane_counts[level] * 4 ** (n_levels - 1 - level) for level in range(n_levels)
    ) == ((384 // base_width) * (192 // base_width) * 4 ** (n_levels - 1))
    report = {
        "purpose": "Re=250 sphere geometry grid design; no physical flow validation",
        "base_cell_width": base_width,
        "physical_domain": DOMAIN,
        "sphere_center": SPHERE_CENTER,
        "sphere_radius": SPHERE_RADIUS,
        "sphere_subdivisions": surface_subdivisions,
        "sphere_stl_max_edge_length": maximum_surface_edge,
        "sphere_stl_max_edge_in_finest_cells": maximum_surface_edge / finest_cell_width,
        "wake_perturbation_amplitude": args.wake_perturbation,
        "refinement_regions": regions,
        "level_cell_widths": [base_width / 2**level for level in range(n_levels)],
        "boxes_per_level": [len(level_boxes_) for level_boxes_ in boxes],
        "raw_cells_per_level": raw,
        "effective_cells_per_level": effective,
        "effective_cells_total": sum(effective),
        "cell_updates_per_coarse_step": sum(
            2**level * raw[level] for level in range(n_levels)
        ),
        "sphere_diameter_finest_cells": 12 * 2 ** (n_levels - 1) // base_width,
        "sphere_surface_to_finest_interface_cells": 2
        * 2 ** (n_levels - 1)
        // base_width,
        "center_plane_effective_cells_per_level": plane_counts,
    }
    (output / "design.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
