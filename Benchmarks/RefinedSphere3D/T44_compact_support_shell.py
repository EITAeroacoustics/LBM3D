"""Derive a compact sphere shell from a completed V13 support package.

The new layout and VTK are static candidates. A new package and numerical
checks are required before the layout can be used for a physical run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from T38_l4_surface_shell import (
    exact_box_paths,
    exact_surfel_paths,
    fill_parent_guard,
    merge_blocks,
    occupied,
    read_layout,
    sampled_ray_thickness,
    support_cells,
    validate as validate_l4,
    write_layout as write_layout_l4,
)
from T38_l4_surface_shell import center_plane_vtk as center_plane_l4
from T41_l5_package_support import (
    COVERAGE_MODES,
    check_layout as check_l5_layout,
    contract_required_blocks,
    covered_blocks,
    required_blocks,
    surfel_contract_centers,
)
from T42_l5_surface_shell import (
    center_plane_vtk as center_plane_l5,
    interior_fraction,
    ray_thickness,
    validate as validate_l5,
    write_layout as write_layout_l5,
)
from generate_wake_layouts import Box


BLOCK_EDGE = 4
BUFFER_CELLS = 2
EXPECTED_CENTER = (96.0, 96.0, 96.0)
EXPECTED_RADIUS = 6.0
EXPECTED_DOMAIN = (0.0, 384.0, 0.0, 192.0, 0.0, 192.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_settings(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key in result:
            raise ValueError(f"Duplicate input setting: {key}")
        result[key] = value
    return result


def rewritten_inputs(
    source: str, package: Path, layout: Path, max_grid_size: int | None = None
) -> str:
    replacements = {
        "package.path": str(package),
        "refinement.layout_file": str(layout),
    }
    if max_grid_size is not None:
        replacements["amr.max_grid_size"] = str(max_grid_size)
    counts = dict.fromkeys(replacements, 0)
    lines = []
    for line in source.splitlines():
        key = line.split("=", 1)[0].strip()
        if key in replacements:
            counts[key] += 1
            line = f"{key} = {replacements[key]}"
        lines.append(line)
    if any(count != 1 for count in counts.values()):
        raise ValueError("Source input must name one package and one layout")
    return "\n".join(lines) + "\n"


def support_blocks(
    valid_cells: set[tuple[int, int, int]],
    guard_centers: set[tuple[int, int, int]],
    edge: int = BLOCK_EDGE,
    buffer_cells: int = BUFFER_CELLS,
) -> set[tuple[int, int, int]]:
    """Cover every actual support cell plus its Chebyshev buffer."""
    blocks = set()
    for cell in valid_cells | guard_centers:
        low = tuple((coordinate - buffer_cells) // edge for coordinate in cell)
        high = tuple((coordinate + buffer_cells) // edge for coordinate in cell)
        blocks.update(
            (i, j, k)
            for k in range(low[2], high[2] + 1)
            for j in range(low[1], high[1] + 1)
            for i in range(low[0], high[0] + 1)
        )
    if not blocks:
        raise ValueError("Completed package has no sphere support cells")
    return blocks


def level_counts(levels: list[list[Box]]) -> list[int]:
    return [
        sum(math.prod(box[d + 3] - box[d] for d in range(3)) for box in boxes)
        for boxes in levels
    ]


def retile_level(boxes: list[Box], max_box_edge: int) -> list[Box]:
    """Merge neighboring boxes without changing the level's covered cells."""
    coordinates = (value for box in boxes for value in box)
    if any(value % 2 for value in coordinates):
        raise ValueError("Parent level boxes must be aligned to two cells")
    edge = 4 if all(value % 4 == 0 for box in boxes for value in box) else 2
    blocks = {
        (i, j, k)
        for x0, y0, z0, x1, y1, z1 in boxes
        for k in range(z0 // edge, z1 // edge)
        for j in range(y0 // edge, y1 // edge)
        for i in range(x0 // edge, x1 // edge)
    }
    return merge_blocks(blocks, edge, max_box_edge // edge)


def check_reviewed_physics(values: dict[str, str], header: list[str]) -> None:
    velocity = tuple(float(values.get(f"sphere.u{axis}", "0")) for axis in "xyz")
    if (
        tuple(map(int, values["geometry.is_periodic"].split())) != (0, 1, 1)
        or values.get("sphere.inlet_outlet") != "1"
        or velocity != (0.1, 0.0, 0.0)
        or float(values.get("sphere.outlet_density", "1")) != 1.0
        or int(values["sponge.x_min.thickness_cells"]) != 12
        or int(values["sponge.x_max.thickness_cells"]) != 12
        or float(values["sphere.wake_perturbation_amplitude"]) != 0.01
    ):
        raise ValueError("Support source is not the reviewed D96 Re=250 sphere case")
    if (
        len(header) < 10
        or tuple(map(int, header[2].split())) != (2, 3, 0, 0, 0, 0)
        or tuple(map(float, header[3].split())) != (0.0, 0.0, 0.0)
        or tuple(map(float, header[4].split())) != (1.0, *velocity, 1.0)
        or tuple(map(int, header[5].split())) != (0, 0)
        or tuple(map(int, header[6].split())) != (1, 2)
        or tuple(map(float, header[9].split())) != EXPECTED_DOMAIN
    ):
        raise ValueError("Completed Header differs from reviewed sphere boundaries")


def record_fingerprints(
    package: Path, paths_by_type: dict[str, list[Path]]
) -> dict[str, dict[str, int | str]]:
    fingerprints = {}
    for label, paths in paths_by_type.items():
        digest = hashlib.sha256()
        for path in sorted(
            paths, key=lambda item: item.relative_to(package).as_posix()
        ):
            relative = path.relative_to(package).as_posix()
            digest.update(relative.encode())
            digest.update(b"\0")
            digest.update(sha256_file(path).encode("ascii"))
            digest.update(b"\n")
        fingerprints[label] = {"file_count": len(paths), "sha256": digest.hexdigest()}
    return fingerprints


def source_case(
    package: Path,
) -> tuple[Path, Path, int, float, list[list[Box]], dict[str, list[Path]]]:
    package = package.resolve(strict=True)
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V17":
        raise ValueError("Support source must be a completed V13 package")
    header = (package / "Header").read_text().splitlines()
    if header[:2] != ["LBM3D_CASE_V17", "dimensionless"]:
        raise ValueError("Completed package Header is not V13")
    inputs = package.parent / "inputs"
    values = input_settings(inputs)
    layout = Path(values["refinement.layout_file"]).resolve(strict=True)
    finest = int(values["refinement.n_levels"]) - 1
    if (
        finest not in (4, 5)
        or Path(values["package.path"]).resolve() != package
        or values.get("case.kind") != "sphere_static"
        or tuple(map(float, values["geometry.prob_lo"].split())) != (0.0, 0.0, 0.0)
        or tuple(map(float, values["geometry.prob_hi"].split()))
        != (384.0, 192.0, 192.0)
        or tuple(map(int, values["amr.n_cell"].split())) != (192, 96, 96)
        or tuple(float(values[f"sphere.center_{axis}"]) for axis in "xyz")
        != EXPECTED_CENTER
        or float(values["sphere.radius"]) != EXPECTED_RADIUS
        or values["sphere.subdivisions"] != "5"
    ):
        raise ValueError("Support source is not the reviewed D96 sphere geometry")
    check_reviewed_physics(values, header)
    if header[-2:] != [str(finest), "1"]:
        raise ValueError("Completed Header does not match the finest V13 level")
    levels = read_layout(layout, finest + 1)
    record_paths = {}
    for level, boxes in enumerate(levels):
        record_paths[f"L{level}_surfels"] = exact_surfel_paths(
            package, level, len(boxes)
        )
    record_paths[f"L{finest}_transport"] = exact_box_paths(
        package / "ReflectedTransport" / f"Level_{finest}",
        len(levels[-1]),
        f"L{finest} transport",
    )
    return inputs, layout, finest, 2.0 / (1 << finest), levels, record_paths


def generate(
    package: Path,
    output: Path,
    max_box_edge: int = 32,
    coverage_mode: str = "all_support_buffer",
    retile_parents: bool = False,
) -> dict:
    if max_box_edge not in (32, 64):
        raise ValueError("max_box_edge must be 32 or 64")
    if coverage_mode not in COVERAGE_MODES:
        raise ValueError(f"Unknown support coverage mode: {coverage_mode}")
    package = package.resolve(strict=True)
    inputs, source_layout, finest, fine_width, source_levels, record_paths = (
        source_case(package)
    )
    valid, guard_centers, cut_cells, records = support_cells(
        package, finest_level=finest, fine_width=fine_width
    )
    if not cut_cells or not records["sources"] or not records["targets"]:
        raise ValueError("Completed package lacks actual cut and transport support")
    record_snapshot = record_fingerprints(package, record_paths)
    contract_centers = surfel_contract_centers(record_paths[f"L{finest}_surfels"])
    if not contract_centers <= guard_centers:
        raise ValueError("Surfel contract centers differ from transport support")
    contract_blocks = contract_required_blocks(valid, contract_centers, BLOCK_EDGE)
    conservative_blocks = support_blocks(valid, guard_centers)
    blocks = (
        conservative_blocks
        if coverage_mode == "all_support_buffer"
        else contract_blocks
    )
    levels = [boxes.copy() for boxes in source_levels[:-1]]
    levels.append(merge_blocks(blocks, BLOCK_EDGE, max_box_edge // BLOCK_EDGE))
    added_parent_cells = {}
    for child_level in range(finest, 0, -1):
        added_parent_cells[f"L{child_level - 1}"] = fill_parent_guard(
            levels, child_level
        )
    parent_box_counts_before = [len(boxes) for boxes in levels[:-1]]
    if retile_parents:
        levels[:-1] = [retile_level(boxes, max_box_edge) for boxes in levels[:-1]]
    # Check the selected requirement after merging; the solver-contract mode
    # grows only Surfel cells and their support sources, as CasePackage does.
    required = (
        required_blocks(valid, guard_centers, BLOCK_EDGE)
        if coverage_mode == "all_support_buffer"
        else contract_required_blocks(valid, contract_centers, BLOCK_EDGE)
    )
    missing_support = required - covered_blocks(levels[-1], BLOCK_EDGE)
    if missing_support:
        raise ValueError(
            f"Compact shell misses {len(missing_support)} required support blocks"
        )
    if finest == 5:
        check_l5_layout(levels, (192, 96, 96), BLOCK_EDGE)
        validate_l5(levels, cut_cells, blocks, BLOCK_EDGE)
        thickness = ray_thickness(blocks, BLOCK_EDGE)
        interior = interior_fraction(blocks, BLOCK_EDGE)
    else:
        validate_l4(levels, blocks, BLOCK_EDGE, cut_cells)
        thickness = sampled_ray_thickness(occupied(levels[-1]))
        interior = None

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    layout = output / "refinement_layout.txt"
    destination_inputs = output / "inputs"
    plane = output / "surface_shell_center_y.vtk"
    if finest == 5:
        write_layout_l5(layout, levels)
        plane_counts = center_plane_l5(plane, levels)
    else:
        write_layout_l4(layout, levels)
        plane_counts = center_plane_l4(plane, levels)
    destination_inputs.write_text(
        rewritten_inputs(inputs.read_text(), output / "package", layout, max_box_edge)
    )
    counts = level_counts(levels)
    source_counts = level_counts(source_levels)
    manifest = {
        "status": "static_candidate_only",
        "support_source": str(package),
        "source_header_sha256": sha256_file(package / "Header"),
        "source_input_sha256": sha256_file(inputs),
        "source_layout_sha256": sha256_file(source_layout),
        "source_record_fingerprint_format": (
            "SHA256 of sorted UTF-8 relative path + NUL + content SHA256 hex + newline"
        ),
        "source_record_fingerprints": record_snapshot,
        "source_level_cells": source_counts,
        "support_records": records,
        "coverage_mode": coverage_mode,
        "support_buffer_cells": BUFFER_CELLS,
        "support_buffer_meaning": (
            "two fine cells beyond every actual IBM/AA support cell"
            if coverage_mode == "all_support_buffer"
            else "two fine cells around Surfel cells and support sources only"
        ),
        "surfel_contract_centers": len(contract_centers),
        "solver_contract_required_blocks": len(contract_blocks),
        "all_support_buffer_required_blocks": len(conservative_blocks),
        "extra_conservative_blocks": len(conservative_blocks - contract_blocks),
        "finest_level": finest,
        "finest_cell_width": fine_width,
        "sphere_subdivisions": 5,
        "finest_block_edge": BLOCK_EDGE,
        "finest_max_box_edge": max_box_edge,
        "level_cells": counts,
        "level_boxes": [len(boxes) for boxes in levels],
        "added_parent_cells": added_parent_cells,
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(counts)
        ),
        "finest_sampled_ray_thickness": thickness,
        "finest_interior": interior,
        "center_plane_effective_cells": plane_counts,
        "layout_sha256": sha256_file(layout),
        "input_sha256": sha256_file(destination_inputs),
        "center_plane_sha256": sha256_file(plane),
        "validation_needed": [
            "new_package_Complete",
            "completed_package_support_audit",
            "0_1_2_10_step_1_2_4_rank_bitwise",
            "Re250_long_window_and_sensitivities",
        ],
    }
    if finest == 5:
        manifest["l5_block_edge"] = BLOCK_EDGE
        manifest["l5_max_box_edge"] = max_box_edge
        manifest["l5_sampled_ray_thickness"] = thickness
        manifest["l5_interior"] = interior
    if retile_parents:
        manifest["parent_box_counts_before"] = parent_box_counts_before
        manifest["parent_max_box_edge"] = max_box_edge
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-box-edge", type=int, choices=(32, 64), default=32)
    parser.add_argument("--retile-parents", action="store_true")
    parser.add_argument(
        "--coverage-mode", choices=COVERAGE_MODES, default="all_support_buffer"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            generate(
                args.source_package,
                args.output,
                args.max_box_edge,
                args.coverage_mode,
                args.retile_parents,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
