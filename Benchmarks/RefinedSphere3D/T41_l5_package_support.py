"""Audit actual L5 sphere support in a completed six-level V13/V14 package."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from T38_l4_surface_shell import (
    effective_lower_level_cuts,
    exact_box_paths,
    exact_surfel_paths,
    occupied,
    parent_guard,
    read_layout,
    support_cells,
)


FINEST_LEVEL = 5
LEVEL_COUNT = FINEST_LEVEL + 1
BUFFER_CELLS = 2
COVERAGE_MODES = ("all_support_buffer", "solver_contract")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key in result:
            raise ValueError(f"Duplicate input setting: {key}")
        result[key] = value
    return result


def vector(values: dict[str, str], key: str, cast: type) -> tuple:
    result = tuple(cast(value) for value in values[key].split())
    if len(result) != 3:
        raise ValueError(f"Expected three components for {key}")
    return result


def volume(box: tuple[int, ...]) -> int:
    return math.prod(box[axis + 3] - box[axis] for axis in range(3))


def level_counts(levels: list[list[tuple[int, ...]]]) -> list[int]:
    return [sum(map(volume, boxes)) for boxes in levels]


def overlaps(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    return all(
        left[axis] < right[axis + 3] and right[axis] < left[axis + 3]
        for axis in range(3)
    )


def check_layout(
    levels: list[list[tuple[int, ...]]], base_cells: tuple[int, int, int], edge: int
) -> None:
    if len(levels) != LEVEL_COUNT or any(not boxes for boxes in levels):
        raise ValueError("L5 audit requires all six nonempty levels")
    for level, boxes in enumerate(levels):
        bounds = tuple(count << level for count in base_cells)
        active: list[tuple[int, ...]] = []
        for box in sorted(boxes):
            if any(
                box[axis] < 0
                or box[axis] >= box[axis + 3]
                or box[axis + 3] > bounds[axis]
                for axis in range(3)
            ):
                raise ValueError(f"L{level} box is empty or outside the domain")
            if level and any(coordinate % 2 for coordinate in box):
                raise ValueError(f"L{level} box is not parent aligned")
            if level == FINEST_LEVEL and any(coordinate % edge for coordinate in box):
                raise ValueError("L5 box is not aligned to its audit block edge")
            active = [other for other in active if other[3] > box[0]]
            if any(overlaps(box, other) for other in active):
                raise ValueError(f"L{level} boxes overlap")
            active.append(box)
    if level_counts(levels)[0] != math.prod(base_cells):
        raise ValueError("L0 boxes do not fill the coarse domain")
    for level in range(1, LEVEL_COUNT):
        missing = parent_guard(levels[level]) - occupied(levels[level - 1])
        if missing:
            raise ValueError(f"L{level} lacks two parent cells around its boxes")


def covered_blocks(
    boxes: list[tuple[int, ...]], edge: int
) -> set[tuple[int, int, int]]:
    return {
        (i, j, k)
        for x0, y0, z0, x1, y1, z1 in boxes
        for k in range(z0 // edge, z1 // edge)
        for j in range(y0 // edge, y1 // edge)
        for i in range(x0 // edge, x1 // edge)
    }


def required_blocks(
    valid_cells: set[tuple[int, int, int]],
    guard_centers: set[tuple[int, int, int]],
    edge: int,
) -> set[tuple[int, int, int]]:
    required = set()
    for center in valid_cells | guard_centers:
        lower = tuple((value - BUFFER_CELLS) // edge for value in center)
        upper = tuple((value + BUFFER_CELLS) // edge for value in center)
        required.update(
            (i, j, k)
            for k in range(lower[2], upper[2] + 1)
            for j in range(lower[1], upper[1] + 1)
            for i in range(lower[0], upper[0] + 1)
        )
    return required


def surfel_contract_centers(paths: list[Path]) -> set[tuple[int, int, int]]:
    """Read only cells for which CasePackage requires a finest grow(cell, 2)."""
    centers = set()
    for path in paths:
        with path.open() as stream:
            header = stream.readline().split()
            if header[0] != "LBM3D_SURFELS_V2" or int(header[1]) != int(
                path.name.removeprefix("Box_")
            ):
                raise ValueError(f"Invalid Surfel record in {path}")
            fluid_count, direction_count = map(int, header[-2:])
            for _ in range(fluid_count):
                stream.readline()
            for _ in range(direction_count):
                direction = stream.readline().split()
                centers.add(tuple(map(int, direction[1:4])))
                for _ in range(int(direction[-1])):
                    centers.add(tuple(map(int, stream.readline().split()[:3])))
    return centers


def contract_required_blocks(
    valid_cells: set[tuple[int, int, int]],
    surfel_centers: set[tuple[int, int, int]],
    edge: int,
) -> set[tuple[int, int, int]]:
    """Cover recorded valid cells and the two-cell CasePackage Surfel guard."""
    return {
        tuple(value // edge for value in cell) for cell in valid_cells
    } | required_blocks(set(), surfel_centers, edge)


def sampled_ray_thickness(
    blocks: set[tuple[int, int, int]],
    edge: int,
    center: tuple[float, float, float],
    radius: float,
    prob_lo: tuple[float, float, float],
    fine_width: float,
    ray_count: int = 2048,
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
        angle = index * golden_angle
        rays.append((radial * math.cos(angle), radial * math.sin(angle), z))

    def covered(distance: float, direction: tuple[float, float, float]) -> bool:
        block = tuple(
            math.floor(
                (center[axis] + distance * direction[axis] - prob_lo[axis]) / fine_width
            )
            // edge
            for axis in range(3)
        )
        return block in blocks

    minima = [math.inf, math.inf]
    missing = 0
    step = fine_width / 4.0
    for direction in rays:
        if not covered(radius, direction):
            missing += 1
            minima = [0.0, 0.0]
            continue
        for side, sign in enumerate((-1.0, 1.0)):
            for sample in range(1, 97):
                if not covered(radius + sign * sample * step, direction):
                    minima[side] = min(minima[side], (sample - 1) / 4.0)
                    break
            else:
                minima[side] = min(minima[side], 24.0)
    return {
        "ray_count": len(rays),
        "missing_surface_rays": missing,
        "sampled_min_inner_cells": minima[0],
        "sampled_min_outer_cells": minima[1],
    }


def audit(
    package: Path,
    layout: Path,
    edge: int,
    coverage_mode: str = "all_support_buffer",
) -> dict:
    if coverage_mode not in COVERAGE_MODES:
        raise ValueError(f"Unknown support coverage mode: {coverage_mode}")
    package = package.resolve(strict=True)
    layout = layout.resolve(strict=True)
    inputs = package.parent / "inputs"
    manifest_path = package.parent / "manifest.json"
    values = settings(inputs)
    manifest = json.loads(manifest_path.read_text())
    version = (package / "Complete").read_text().strip()
    if (
        version not in ("LBM3D_CASE_V13", "LBM3D_CASE_V14")
        or values.get("case.kind") != "sphere_static"
        or values.get("refinement.n_levels") != str(LEVEL_COUNT)
        or values.get("package.reflected_transport") != "1"
        or values.get("sphere.inlet_outlet") != "1"
        or vector(values, "geometry.is_periodic", int) != (0, 1, 1)
        or Path(values["package.path"]).resolve() != package
        or Path(values["refinement.layout_file"]).resolve() != layout
    ):
        raise ValueError("L5 support audit requires a completed six-level V13/V14 sphere")
    if (
        manifest["status"] not in ("static_candidate_only", "prepared_not_run")
        or manifest["support_buffer_cells"] != BUFFER_CELLS
        or manifest["layout_sha256"] != sha256_file(layout)
        or manifest["input_sha256"] != sha256_file(inputs)
        or manifest["l5_block_edge"] != edge
        or manifest["sphere_subdivisions"] != int(values["sphere.subdivisions"])
        or manifest.get("coverage_mode", "all_support_buffer") != coverage_mode
    ):
        raise ValueError("L5 package inputs or layout differ from their manifest")

    base_cells = vector(values, "amr.n_cell", int)
    prob_lo = vector(values, "geometry.prob_lo", float)
    prob_hi = vector(values, "geometry.prob_hi", float)
    center = tuple(float(values[f"sphere.center_{axis}"]) for axis in "xyz")
    radius = float(values["sphere.radius"])
    coarse_widths = tuple(
        (high - low) / count for low, high, count in zip(prob_lo, prob_hi, base_cells)
    )
    if (
        any(count <= 0 for count in base_cells)
        or any(not math.isfinite(value) for value in (*prob_lo, *prob_hi, *center))
        or not math.isfinite(radius)
        or radius <= 0.0
        or any(width <= 0.0 for width in coarse_widths)
        or max(coarse_widths) - min(coarse_widths) > 1.0e-12 * max(coarse_widths)
    ):
        raise ValueError("Invalid L5 sphere geometry")
    fine_width = coarse_widths[0] / (1 << FINEST_LEVEL)
    if fine_width != manifest["finest_cell_width"]:
        raise ValueError("Manifest L5 cell width differs from geometry")

    header_path = package / "Header"
    header = header_path.read_text().splitlines()
    expected_velocity = tuple(
        float(values.get(f"sphere.u{axis}", "0")) for axis in "xyz"
    )
    expected_outlet_density = float(values.get("sphere.outlet_density", "1"))
    shared_sponge_width = values.get("sphere.sponge_width_cells", "0")
    inlet_sponge_width = int(
        values.get("sphere.inlet_sponge_width_cells", shared_sponge_width)
    )
    outlet_sponge_width = int(
        values.get("sphere.outlet_sponge_width_cells", shared_sponge_width)
    )
    expected_header_widths = (
        (inlet_sponge_width, outlet_sponge_width)
        if version == "LBM3D_CASE_V14"
        else (inlet_sponge_width,)
    )
    if (
        len(header) < 10
        or header[:2] != [version, "dimensionless"]
        or tuple(map(int, header[2].split())) != (2, 3, 0, 0, 0, 0)
        or tuple(map(float, header[3].split())) != (0.0, 0.0, 0.0)
        or tuple(map(float, header[4].split()))
        != (1.0, *expected_velocity, expected_outlet_density)
        or tuple(map(int, header[5].split())) != expected_header_widths
        or (version == "LBM3D_CASE_V13" and inlet_sponge_width != outlet_sponge_width)
        or tuple(map(float, header[6].split()))
        != tuple(value for pair in zip(prob_lo, prob_hi) for value in pair)
        or header[-2:] != [str(FINEST_LEVEL), "1"]
    ):
        raise ValueError("Completed Header disagrees with the six-level sphere input")

    levels = read_layout(layout, expected_levels=LEVEL_COUNT)
    counts = level_counts(levels)
    if (
        counts != manifest["level_cells"]
        or [len(boxes) for boxes in levels] != manifest["level_boxes"]
    ):
        raise ValueError("Completed package layout differs from its manifest counts")
    check_layout(levels, base_cells, edge)
    finest_surfel_paths = []
    for level, boxes in enumerate(levels):
        paths = exact_surfel_paths(package, level, len(boxes))
        if level == FINEST_LEVEL:
            finest_surfel_paths = paths
    exact_box_paths(
        package / "ReflectedTransport" / f"Level_{FINEST_LEVEL}",
        len(levels[-1]),
        "L5 transport",
    )
    lower_cuts = effective_lower_level_cuts(package, levels, coarse_widths[0])
    valid, guard_centers, cut_cells, records = support_cells(
        package, finest_level=FINEST_LEVEL, fine_width=fine_width
    )
    if not cut_cells or any(
        records[name] <= 0 for name in ("sources", "targets", "gradients")
    ):
        raise ValueError("L5 has no complete positive cut and transport records")
    blocks = covered_blocks(levels[-1], edge)
    contract_centers = surfel_contract_centers(finest_surfel_paths)
    if not contract_centers <= guard_centers:
        raise ValueError("Surfel contract centers differ from support records")
    contract_blocks = contract_required_blocks(valid, contract_centers, edge)
    conservative_blocks = required_blocks(valid, guard_centers, edge)
    required = (
        conservative_blocks
        if coverage_mode == "all_support_buffer"
        else contract_blocks
    )
    missing_blocks = required - blocks
    if missing_blocks:
        if coverage_mode == "all_support_buffer":
            raise ValueError(
                "L5 misses actual IBM/AA support or its two-cell buffer: "
                f"{len(missing_blocks)} blocks"
            )
        raise ValueError(
            f"L5 misses solver-contract IBM/AA support: {len(missing_blocks)} blocks"
        )
    thickness = sampled_ray_thickness(blocks, edge, center, radius, prob_lo, fine_width)
    if (
        thickness["missing_surface_rays"]
        or thickness["sampled_min_inner_cells"] < BUFFER_CELLS
        or thickness["sampled_min_outer_cells"] < BUFFER_CELLS
    ):
        raise ValueError("L5 shell lacks two inner or outer cells on sampled rays")
    return {
        "status": (
            "l5_support_verified"
            if coverage_mode == "all_support_buffer"
            else "l5_solver_contract_verified"
        ),
        "coverage_mode": coverage_mode,
        "verification_scope": (
            "All recorded valid cut, source, direct-target, reflected-target, "
            "even-AA-slot and gradient cells; two finest cells around each "
            "Surfel cell and support source; lower effective cuts and parent "
            "guards. "
            if coverage_mode == "solver_contract"
            else "All actual cut, source, direct-target, reflected-target, even-AA-slot, "
            "gradient and Surfel support cells with two extra L5 cells around "
            "every support cell; lower effective cuts and parent guards. "
        )
        + ("This does not validate transport row closure, Surfel values or flow."),
        "package": str(package),
        "package_version": version,
        "layout": str(layout),
        "package_header_sha256": sha256_file(header_path),
        "manifest_sha256": sha256_file(manifest_path),
        "layout_sha256": sha256_file(layout),
        "input_sha256": sha256_file(inputs),
        "level_cells": counts,
        "level_boxes": [len(boxes) for boxes in levels],
        "effective_lower_level_cut_cells": lower_cuts,
        "support_records": records,
        "surfel_contract_centers": len(contract_centers),
        "solver_contract_required_blocks": len(contract_blocks),
        "all_support_buffer_required_blocks": len(conservative_blocks),
        "extra_conservative_blocks": len(conservative_blocks - contract_blocks),
        "l5_cells": counts[-1],
        "l5_boxes": len(levels[-1]),
        "l5_cell_width": fine_width,
        "l5_sampled_ray_thickness": thickness,
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(counts)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-edge", type=int, choices=(2, 4), required=True)
    parser.add_argument(
        "--coverage-mode", choices=COVERAGE_MODES, default="all_support_buffer"
    )
    args = parser.parse_args()
    report = audit(args.package, args.layout, args.block_edge, args.coverage_mode)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
