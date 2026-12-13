"""Generate a guarded L4 sphere shell from an existing D48 sparse layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from block_archive import blocks  # noqa: E402
from sphere_test_common import eb_bounds_index, eb_sponge_faces

from T33_sparse_sphere import input_text
from sphere_layout_reference import (
    Box,
    check_layout,
    covered_blocks,
    fill_parent_guard,
    level_counts,
    merge_blocks,
    read_layout,
    write_layout,
)


HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "sphere_shell_wake_l1_l2_layout.txt"
FROZEN_LAYOUT = HERE / "sphere_surface_l4_thin_layout.txt"
FROZEN_LAYOUT_SHA256 = (
    "1788baafebd427e4a68e03700e98b6915ff157aabee3cfa9f3068f325c35ae1d"
)
CENTER = (96.0, 96.0, 96.0)
RADIUS = 6.0
FINE_WIDTH = 0.125
# Fixed D96 support case, with a physical width of 2D at each x boundary.
X_SPONGE_CELLS = (12, 12)
GUARD_CELLS = 2
ANALYTIC_BLOCK_EDGE = 4
# Match Source/Model/D3Q19.H for direct targets and predecessors.
D3Q19_DIRECTIONS = (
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


def occupied(boxes: list[Box]) -> set[tuple[int, int, int]]:
    return covered_blocks(boxes, 1)


def check_source_inputs(package: Path) -> tuple[dict[str, str], str]:
    input_path = package.parent / "inputs"
    inputs = dict(
        line.split("=", 1)
        for line in input_path.read_text().splitlines()
        if "=" in line
    )
    inputs = {key.strip(): value.strip() for key, value in inputs.items()}
    expected_inputs = {
        "geometry.prob_lo": "0 0 0",
        "geometry.prob_hi": "384 192 192",
        "geometry.is_periodic": "0 1 1",
        "amr.n_cell": "192 96 96",
        "amr.blocking_factor": "2",
        "amr.max_grid_size": "32",
        "refinement.n_levels": "5",
        "case.kind": "sphere_static",
        "sphere.radius": "6",
        "sphere.subdivisions": "5",
        "sphere.center_x": "96",
        "sphere.center_y": "96",
        "sphere.center_z": "96",
        "sphere.ux": "0.1",
        "sphere.inlet_outlet": "1",
        "sponge.x_min.thickness_cells": str(X_SPONGE_CELLS[0]),
        "sponge.x_max.thickness_cells": str(X_SPONGE_CELLS[1]),
        "sphere.wake_perturbation_amplitude": "0.01",
    }
    if any(inputs.get(key) != value for key, value in expected_inputs.items()):
        raise ValueError("Support package inputs do not match the D96 sphere case")
    if Path(inputs.get("package.path", "")).resolve() != package:
        raise ValueError("Support package inputs point to a different package")
    return inputs, hashlib.sha256(input_path.read_bytes()).hexdigest()


def check_support_case(package: Path) -> dict[str, str]:
    if (
        not (package / "Complete").is_file()
        or (package / "Complete").read_text().strip() != "LBM3D_CASE_V20"
    ):
        raise ValueError("Exact support requires a complete V20 package")
    inputs, input_hash = check_source_inputs(package)
    header_path = package / "Header"
    header = header_path.read_text().splitlines()
    if (
        len(header) < 11
        or eb_bounds_index(header) != 10
        or eb_sponge_faces(header, (package.parent / "inputs").read_text())
        != {
            face: {"thickness_cells": width, "maximum_strength": 0.15}
            for face, width in zip(("x_min", "x_max"), X_SPONGE_CELLS)
        }
        or header[:2] != ["LBM3D_CASE_V20", "dimensionless"]
        or list(map(int, header[2].split())) != [2, 3, 0, 0, 0, 0]
        or list(map(float, header[3].split())) != [0.0, 0.0, 0.0]
        or list(map(float, header[4].split())) != [1.0, 0.1, 0.0, 0.0, 1.0]
        or list(map(int, header[5].split())) != [0, 0]
        or list(map(int, header[7].split())) != [1, 2]
        or list(map(float, header[eb_bounds_index(header)].split()))
        != [0.0, 384.0, 0.0, 192.0, 0.0, 192.0]
        or header[-2:] != ["4", "1"]
    ):
        raise ValueError("Support package Header is not the five-level V20 sphere case")
    levels = read_layout(Path(inputs["refinement.layout_file"]).resolve(strict=True), 5)
    for level, boxes in enumerate(levels):
        exact_surfel_paths(package, level, len(boxes))
    exact_box_paths(package / "EB2", len(levels[4]), "L4 transport")
    return {
        "support_header_sha256": hashlib.sha256(header_path.read_bytes()).hexdigest(),
        "support_inputs_sha256": input_hash,
    }


def exact_box_paths(directory: Path, box_count: int, label: str) -> list[Path]:
    paths = blocks(directory)
    if {path.name for path in paths} != {
        f"Box_{box_id}" for box_id in range(box_count)
    }:
        raise ValueError(f"Incomplete {label} records")
    return paths


def exact_surfel_paths(package: Path, level: int, box_count: int) -> list[Path]:
    return exact_box_paths(
        package / f"Level{level}" / "Surfels", box_count, f"L{level} Surfel"
    )


def source_blocks(source_band: float, block_edge: int) -> set[tuple[int, int, int]]:
    first = math.floor((CENTER[0] - RADIUS - source_band) / FINE_WIDTH) - 1
    last = math.ceil((CENTER[0] + RADIUS + source_band) / FINE_WIDTH) + 1
    blocks: set[tuple[int, int, int]] = set()
    for k in range(first, last):
        dz = ((k + 0.5) * FINE_WIDTH - CENTER[2]) ** 2
        for j in range(first, last):
            dy = ((j + 0.5) * FINE_WIDTH - CENTER[1]) ** 2
            for i in range(first, last):
                distance = math.sqrt(
                    ((i + 0.5) * FINE_WIDTH - CENTER[0]) ** 2 + dy + dz
                )
                if abs(distance - RADIUS) > source_band:
                    continue
                for dz_guard in range(-GUARD_CELLS, GUARD_CELLS + 1):
                    for dy_guard in range(-GUARD_CELLS, GUARD_CELLS + 1):
                        for dx_guard in range(-GUARD_CELLS, GUARD_CELLS + 1):
                            blocks.add(
                                (
                                    (i + dx_guard) // block_edge,
                                    (j + dy_guard) // block_edge,
                                    (k + dz_guard) // block_edge,
                                )
                            )
    return blocks


def add_eb_support(
    path: Path,
    level: int,
    width: float,
    subdivisions: int,
    valid: set,
    guards: set,
    cuts: set,
    records: dict,
) -> None:
    """Offline support audit of one V20 block. See CaseIO/EbBlockCodec.H."""
    data = memoryview(path.read_bytes())
    position = 0

    def read(fmt: str) -> tuple:
        nonlocal position
        try:
            values = struct.unpack_from("=" + fmt, data, position)
        except struct.error as exc:
            raise ValueError(f"Truncated EB2 block {path}") from exc
        position += struct.calcsize("=" + fmt)
        return values

    if read("Q3i") != (
        0x4542325F56323001,
        level,
        subdivisions,
        int(path.name.removeprefix("Box_")),
    ):
        raise ValueError(f"Wrong V20 EB2 block identity in {path}")
    bounds = [read("2i2d") for _ in range(3)]
    if any(lo > hi or dx != width for lo, hi, _, dx in bounds):
        raise ValueError(f"Invalid EB2 block geometry in {path}")

    def check_local(cell: tuple) -> None:
        if any(not axis[0] <= x <= axis[1] for x, axis in zip(cell, bounds)):
            raise ValueError(f"Nonlocal EB2 cell in {path}")

    for _ in range(read("Q")[0]):
        cell = read("3i200x")
        check_local(cell)
        if cell in cuts:
            raise ValueError(f"Duplicate EB2 boundary in {path}")
        cuts.add(cell)
    sources = set()
    for _ in range(read("Q")[0]):
        cell = read("3i32x")
        check_local(cell)
        if cell in sources:
            raise ValueError(f"Duplicate EB2 source in {path}")
        sources.add(cell)
        guards.add(cell)
        valid.add(cell)
        active = False
        for direction in D3Q19_DIRECTIONS[1:]:
            (count,) = read("Q")
            if not count:
                continue
            if count > 27 * (subdivisions + 1):
                raise ValueError(f"Invalid EB2 route count in {path}")
            active = True
            records["sources"] += 1
            valid.add(tuple(x + e for x, e in zip(cell, direction)))
            read("80x")  # impulse support and six second moments
            for _ in range(count):
                route = read("5i96x")
                target, outgoing, reflections = route[:3], route[3], route[4]
                if not (1 <= outgoing < 19 and 0 <= reflections <= subdivisions):
                    raise ValueError(f"Invalid EB2 direction in {path}")
                velocity = D3Q19_DIRECTIONS[outgoing]
                if velocity != tuple((-1) ** reflections * e for e in direction):
                    raise ValueError(f"Invalid EB2 reflection parity in {path}")
                valid.add(target)
                valid.add(tuple(x - e for x, e in zip(target, velocity)))
                records["targets"] += 1
        if not active:
            raise ValueError(f"Empty EB2 source in {path}")
    for _ in range(read("Q")[0]):
        gradient = read("3i24xQ")
        if gradient[:3] not in sources or gradient[3] > 124:
            raise ValueError(f"Invalid EB2 gradient in {path}")
        sources.remove(gradient[:3])
        records["gradients"] += 1
        records["neighbors"] += gradient[3]
        for _ in range(gradient[3]):
            valid.add(read("3i24x"))
    if sources or position + 8 != len(data):
        raise ValueError(f"Incomplete EB2 gradients or trailing data in {path}")
    digest = 14695981039346656037
    for byte in data[:position]:
        digest = ((digest ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    if read("Q") != (digest,):
        raise ValueError(f"Wrong EB2 checksum in {path}")


def support_cells(
    package: Path, finest_level: int = 4, fine_width: float = FINE_WIDTH
) -> tuple[set, set, set, dict[str, int]]:
    """Return required AA slots, grow-by-two centers, cut cells and counts."""
    header = (package / "Header").read_text().splitlines()
    eb_bounds_index(header)
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V20" or header[
        -2:
    ] != [str(finest_level), "1"]:
        raise ValueError("Expected a complete V20 support package")
    subdivisions = int(header[6].split()[2])
    fluid = blocks(package / f"Level{finest_level}" / "Surfels")
    if not fluid:
        raise ValueError("Missing finest fluid records")
    paths = exact_box_paths(package / "EB2", len(fluid), f"L{finest_level} transport")
    valid, guards, cuts = set(), set(), set()
    records = dict.fromkeys(("sources", "targets", "gradients", "neighbors"), 0)
    for path in paths:
        add_eb_support(
            path, finest_level, fine_width, subdivisions, valid, guards, cuts, records
        )
    fluid_cuts = set()
    for path in fluid:
        with path.open() as stream:
            fields = stream.readline().split()
            if (
                len(fields) != 4
                or fields[:2] != ["LBM3D_EB2_FLUID_V20", path.name.removeprefix("Box_")]
                or fields[3] != "0"
            ):
                raise ValueError(f"Invalid V20 fluid header in {path}")
            for _ in range(int(fields[2])):
                row = stream.readline().split()
                if len(row) != 7 or not 0 <= float(row[3]) <= fine_width**3:
                    raise ValueError(f"Invalid V20 fluid cell in {path}")
                if float(row[3]) > 0:
                    fluid_cuts.add(tuple(map(int, row[:3])))
            if stream.read().strip():
                raise ValueError(f"Extra V20 fluid records in {path}")
    if cuts != fluid_cuts:
        raise ValueError("EB2 boundary and fluid records disagree")
    valid.update(cuts)
    guards.update(cuts)
    records.update(
        cut_fluid_cells=len(cuts),
        surfels=len(cuts),
        distinct_valid_cells=len(valid),
        distinct_guard_centers=len(guards),
    )
    return valid, guards, cuts, records


def effective_lower_level_cuts(
    package: Path, levels: list[list[Box]], coarse_width: float = 2.0
) -> dict[str, int]:
    # The package writer omits cells covered by the child from coarser records.
    counts = {}
    for level in range(len(levels) - 1):
        paths = exact_surfel_paths(package, level, len(levels[level]))
        cell_volume = (coarse_width / (2**level)) ** 3
        cut_count = 0
        for path in paths:
            with path.open() as stream:
                header = stream.readline().split()
                if header[0] != "LBM3D_EB2_FLUID_V20" or int(header[1]) != int(
                    path.name.removeprefix("Box_")
                ):
                    raise ValueError(f"Unexpected Surfel header in {path}")
                for _ in range(int(header[2])):
                    volume = float(stream.readline().split()[3])
                    cut_count += 0.0 < volume < cell_volume
        counts[f"L{level}"] = cut_count
    if any(counts.values()):
        raise ValueError("A coarser effective cell still cuts the sphere surface")
    return counts


def buffered_blocks(
    valid_cells: set[tuple[int, int, int]],
    guard_centers: set[tuple[int, int, int]],
    block_edge: int,
    buffer_cells: int,
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int, int]]]:
    # A Surfel source reaches reflected targets within +/-1, predecessors
    # within +/-2, and gradient neighbors within +/-1. CasePackage also
    # requires the full 5^3 grow(cell, 2) around Surfel cells and sources.
    offsets = range(-buffer_cells, buffer_cells + 1)
    required = valid_cells | {
        (cell[0] + dx, cell[1] + dy, cell[2] + dz)
        for cell in guard_centers
        for dz in offsets
        for dy in offsets
        for dx in offsets
    }
    blocks = {tuple(value // block_edge for value in cell) for cell in required}
    return required, blocks


def radial_extents(cells: set[tuple[int, int, int]]) -> dict[str, float]:
    minimum, maximum = math.inf, -math.inf
    for cell in cells:
        radius = math.dist(
            tuple((cell[d] + 0.5) * FINE_WIDTH for d in range(3)), CENTER
        )
        minimum = min(minimum, radius)
        maximum = max(maximum, radius)
    return {
        "radius_min": minimum,
        "radius_max": maximum,
        "inner_cells": (RADIUS - minimum) / FINE_WIDTH,
        "outer_cells": (maximum - RADIUS) / FINE_WIDTH,
    }


def sampled_ray_thickness(
    cells: set[tuple[int, int, int]], ray_count: int = 2048
) -> dict[str, float | int]:
    rays = [
        tuple(sign if axis == direction else 0.0 for axis in range(3))
        for direction in range(3)
        for sign in (-1.0, 1.0)
    ]
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(ray_count):
        z = 1.0 - 2.0 * (index + 0.5) / ray_count
        radial = math.sqrt(1.0 - z * z)
        phi = index * golden_angle
        rays.append((radial * math.cos(phi), radial * math.sin(phi), z))

    def occupied_at(radius: float, direction: tuple[float, float, float]) -> bool:
        cell = tuple(
            math.floor((CENTER[axis] + radius * direction[axis]) / FINE_WIDTH)
            for axis in range(3)
        )
        return cell in cells

    minimum = [math.inf, math.inf]
    missing_surface = 0
    step = 0.25 * FINE_WIDTH
    for direction in rays:
        if not occupied_at(RADIUS, direction):
            missing_surface += 1
            minimum = [0.0, 0.0]
            continue
        for side, sign in enumerate((-1.0, 1.0)):
            for sample in range(1, 97):
                if not occupied_at(RADIUS + sign * sample * step, direction):
                    minimum[side] = min(minimum[side], (sample - 1) * 0.25)
                    break
    return {
        "ray_count": len(rays),
        "radial_sample_step_cells": 0.25,
        "missing_surface_rays": missing_surface,
        "sampled_min_inner_cells": minimum[0],
        "sampled_min_outer_cells": minimum[1],
    }


def validate(
    levels: list[list[Box]],
    required_blocks: set[tuple[int, int, int]],
    block_edge: int,
    cut_fluid_cells: set[tuple[int, int, int]] | None = None,
) -> None:
    if len(levels) != 5:
        raise ValueError("Expected L0 through L4")
    check_layout(levels, block_edge)
    l4_blocks = covered_blocks(levels[4], block_edge)
    if not required_blocks <= l4_blocks:
        raise ValueError("L4 does not cover the guarded sphere support")
    if cut_fluid_cells:
        for cell in cut_fluid_cells:
            for dz in range(-2, 3):
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        block = (
                            (cell[0] + dx) // block_edge,
                            (cell[1] + dy) // block_edge,
                            (cell[2] + dz) // block_edge,
                        )
                        if block not in l4_blocks:
                            raise ValueError("L4 lacks a cut-fluid grow2 guard")


def center_plane_vtk(path: Path, levels: list[list[Box]]) -> dict[int, int]:
    # Show only the L3/L4 neighbourhood; the solver writes the final flow VTK.
    sample_y = CENTER[1] + 0.5 * FINE_WIDTH
    child_footprint = covered_blocks(levels[4], 2)
    cells = []
    for level in (3, 4):
        width = 2 if level == 3 else 1
        slice_j = math.floor(sample_y / (FINE_WIDTH * width))
        for x0, y0, z0, x1, y1, z1 in levels[level]:
            if not y0 <= slice_j < y1:
                continue
            for k in range(z0, z1):
                for i in range(x0, x1):
                    if level == 3 and (i, slice_j, k) in child_footprint:
                        continue
                    cells.append((width * i, width * k, width, level))
    points: dict[tuple[int, int], int] = {}
    polygons = []
    for i, k, width, _ in cells:
        corners = ((i, k), (i + width, k), (i + width, k + width), (i, k + width))
        polygons.append([points.setdefault(corner, len(points)) for corner in corners])
    with path.open("w") as stream:
        stream.write("# vtk DataFile Version 3.0\nL3-L4 sphere shell geometry\n")
        stream.write("ASCII\nDATASET UNSTRUCTURED_GRID\n")
        stream.write(f"POINTS {len(points)} double\n")
        for i, k in points:
            stream.write(
                f"{i * FINE_WIDTH:.17g} {sample_y:.17g} {k * FINE_WIDTH:.17g}\n"
            )
        stream.write(f"CELLS {len(cells)} {5 * len(cells)}\n")
        for polygon in polygons:
            stream.write("4 " + " ".join(map(str, polygon)) + "\n")
        stream.write(f"CELL_TYPES {len(cells)}\n")
        stream.write("9\n" * len(cells))
        stream.write(f"CELL_DATA {len(cells)}\n")
        stream.write("SCALARS refinement_level int 1\nLOOKUP_TABLE default\n")
        for _, _, _, level in cells:
            stream.write(f"{level}\n")
        stream.write("SCALARS cell_width double 1\nLOOKUP_TABLE default\n")
        for _, _, width, _ in cells:
            stream.write(f"{width * FINE_WIDTH:.17g}\n")
    return {level: sum(cell[3] == level for cell in cells) for level in (3, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--support-band", type=float, default=0.375)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--support-package", type=Path)
    source.add_argument("--frozen-layout", action="store_true")
    parser.add_argument("--block-edge", type=int, choices=(2, 4))
    args = parser.parse_args()
    if (
        args.support_package is None
        and not args.frozen_layout
        and not 0.125 <= args.support_band <= 0.5
    ):
        parser.error("Support band must be between one and four L4 cells")
    if args.frozen_layout and (
        args.base_layout != DEFAULT_LAYOUT
        or args.block_edge not in (None, 4)
        or args.support_band != 0.375
    ):
        parser.error("The frozen layout uses the default base, band and block edge 4")
    base = args.base_layout.resolve(strict=True)
    levels = read_layout(base)
    original_counts = level_counts(levels)
    support_report = {}
    cut_fluid_cells = None
    from_records = args.support_package is not None
    block_edge = args.block_edge or (
        4 if args.frozen_layout else 2 if from_records else ANALYTIC_BLOCK_EDGE
    )
    if args.frozen_layout:
        frozen_bytes = FROZEN_LAYOUT.read_bytes()
        if hashlib.sha256(frozen_bytes).hexdigest() != FROZEN_LAYOUT_SHA256:
            raise ValueError("Checked-in L4 layout differs from its frozen SHA-256")
        levels = read_layout(FROZEN_LAYOUT, expected_levels=5)
        blocks = set()
        support_report = {
            "support_source": "checked_in_frozen_layout",
            "frozen_layout_sha256": FROZEN_LAYOUT_SHA256,
            "support_buffer_cells": 2,
            "support_buffer_stencil": "Chebyshev_3d_on_surfel_sources_and_cut_cells",
        }
    elif not from_records:
        blocks = source_blocks(args.support_band, block_edge)
        support_report = {
            "support_source": "analytic_center_band",
            "support_center_band": args.support_band,
            "support_guard_cells": GUARD_CELLS,
        }
    else:
        package = args.support_package.resolve(strict=True)
        provenance = check_support_case(package)
        valid_cells, guard_centers, cut_fluid_cells, records = support_cells(package)
        # The source package already contains parent guard extensions. The
        # target base still has only L0–L3 and may have different box counts.
        source_inputs, _ = check_source_inputs(package)
        source_levels = read_layout(Path(source_inputs["refinement.layout_file"]), 5)
        lower_cuts = effective_lower_level_cuts(package, source_levels)
        if not cut_fluid_cells:
            raise ValueError("L4 has no positive cut-fluid cells")
        required, blocks = buffered_blocks(
            valid_cells, guard_centers, block_edge, buffer_cells=2
        )
        support_report = {
            "support_source": str(package),
            **provenance,
            "support_records": records,
            "effective_lower_level_cut_cells": lower_cuts,
            "all_surface_cuts_on_L4": True,
            "support_buffer_cells": 2,
            "support_buffer_stencil": "Chebyshev_3d_on_surfel_sources_and_cut_cells",
            "support_buffer_meaning": "two L4 cells beyond required IBM/AA support",
            "valid_support_radial_extents": radial_extents(valid_cells),
            "guard_center_radial_extents": radial_extents(guard_centers),
            "required_radial_extents": radial_extents(required),
        }
    max_box_edge = 32 if from_records or args.frozen_layout else 16
    if args.frozen_layout:
        counts = level_counts(levels)
        added = {
            f"L{level}": counts[level] - original_counts[level] for level in range(4)
        }
    else:
        levels.append(merge_blocks(blocks, block_edge, max_box_edge // block_edge))
        added = {}
        for child_level in (4, 3, 2, 1):
            added[f"L{child_level - 1}"] = fill_parent_guard(levels, child_level)
    validate(levels, blocks, block_edge, cut_fluid_cells)
    counts = level_counts(levels)
    l4_cells = occupied(levels[4])
    thickness = sampled_ray_thickness(l4_cells)
    if args.frozen_layout and (
        thickness["missing_surface_rays"]
        or thickness["sampled_min_inner_cells"] < 2.0
        or thickness["sampled_min_outer_cells"] < 2.0
    ):
        raise ValueError("Frozen L4 layout lacks two inner or outer cells")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    layout = output / "refinement_layout.txt"
    plane = output / "surface_shell_center_y.vtk"
    inputs = output / "inputs"
    if args.frozen_layout:
        layout.write_bytes(frozen_bytes)
    else:
        write_layout(layout, levels)
    plane_counts = center_plane_vtk(plane, levels)
    inputs.write_text(
        input_text(
            output / "package", layout, 5, level_count=5, x_sponge_cells=X_SPONGE_CELLS
        )
    )
    report = {
        "status": "static_layout_only",
        "base_layout": str(base),
        "base_layout_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
        "layout_sha256": hashlib.sha256(layout.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "center_plane_sha256": hashlib.sha256(plane.read_bytes()).hexdigest(),
        "sphere_center": CENTER,
        "sphere_radius": RADIUS,
        "l4_cell_width": FINE_WIDTH,
        "x_sponge_cells": X_SPONGE_CELLS,
        "l4_diameter_cells": 2 * RADIUS / FINE_WIDTH,
        **support_report,
        "l4_block_edge": block_edge,
        "l4_max_box_edge": max_box_edge,
        "cut_fluid_grow2_verified": cut_fluid_cells is not None,
        "l4_radial_extents": radial_extents(l4_cells),
        "l4_sampled_ray_thickness": thickness,
        "original_level_cells": original_counts,
        "level_cells": counts,
        "level_boxes": [len(boxes) for boxes in levels],
        "added_parent_cells": added,
        "l3_center_cell_covered": tuple(
            math.floor(CENTER[axis] / (2 * FINE_WIDTH)) for axis in range(3)
        )
        in occupied(levels[3]),
        "center_plane_cells": plane_counts,
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(counts)
        ),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
