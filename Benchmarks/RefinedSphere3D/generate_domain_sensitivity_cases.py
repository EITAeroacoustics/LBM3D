"""Prepare isolated V13 sphere cases for domain sensitivity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from T33_sparse_sphere import input_text, layout_counts
from generate_wake_layouts import Box, check_layout, read_layout, write_layout


HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "sphere_shell_wake_l1_l2_layout.txt"
BASE_DOMAIN = (384, 192, 192)
BASE_CELLS = (192, 96, 96)
BASE_CENTER = (96, 96, 96)
COARSE_WIDTH = 2
GRID_EDGE = 32


def base_boxes(cells: tuple[int, int, int]) -> list[Box]:
    return [
        (x, y, z, x + GRID_EDGE, y + GRID_EDGE, z + GRID_EDGE)
        for z in range(0, cells[2], GRID_EDGE)
        for y in range(0, cells[1], GRID_EDGE)
        for x in range(0, cells[0], GRID_EDGE)
    ]


def replace_setting(source: str, name: str, value: str) -> str:
    prefix = f"{name} = "
    lines = source.splitlines()
    matches = [index for index, line in enumerate(lines) if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} setting")
    lines[matches[0]] = prefix + value
    return "\n".join(lines) + "\n"


def transformed_layout(
    reference: list[list[Box]],
    cells: tuple[int, int, int],
    shifts: tuple[int, int, int],
) -> list[list[Box]]:
    levels = [base_boxes(cells)]
    for level, boxes in enumerate(reference[1:], start=1):
        offset = tuple(value * (1 << level) for value in shifts)
        levels.append(
            [tuple(box[axis] + offset[axis % 3] for axis in range(6)) for box in boxes]
        )
    check_layout(levels, levels)
    return levels


def write_case(
    output: Path,
    reference: list[list[Box]],
    prob_lo: tuple[int, int, int],
    prob_hi: tuple[int, int, int],
    center: tuple[int, int, int],
    shifts: tuple[int, int, int],
    source_hash: str,
) -> dict:
    cells = tuple(
        (upper - lower) // COARSE_WIDTH for lower, upper in zip(prob_lo, prob_hi)
    )
    if any(count % GRID_EDGE for count in cells):
        raise ValueError("Domain cell counts must be multiples of the base grid edge")
    output.mkdir()
    layout_path = output / "refinement_layout.txt"
    package_path = output / "package"
    levels = transformed_layout(reference, cells, shifts)
    write_layout(layout_path, levels)
    level_cells = layout_counts(layout_path)
    source = input_text(package_path, layout_path, 5)
    from sphere_test_common import write_sphere_stl

    write_sphere_stl(output / "sphere.stl", tuple(map(float, center)), 6.0, 5)
    for name, value in (
        ("geometry.prob_lo", " ".join(map(str, prob_lo))),
        ("geometry.prob_hi", " ".join(map(str, prob_hi))),
        ("amr.n_cell", " ".join(map(str, cells))),
        ("sphere.center_x", str(center[0])),
        ("sphere.center_y", str(center[1])),
        ("sphere.center_z", str(center[2])),
    ):
        source = replace_setting(source, name, value)
    source += "sponge.x_min.thickness_cells = 12\nsponge.x_max.thickness_cells = 12\n"
    input_path = output / "inputs"
    input_path.write_text(source)
    report = {
        "status": "prepared_not_run",
        "source_layout_sha256": source_hash,
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "prob_lo": prob_lo,
        "prob_hi": prob_hi,
        "base_cells": cells,
        "sphere_center": center,
        "sphere_diameter": 12,
        "sphere_subdivisions": 5,
        "speed": 0.1,
        "wake_perturbation_amplitude": 0.01,
        "x_min_sponge_thickness_cells": 12,
        "x_max_sponge_thickness_cells": 12,
        "periodic": [0, 1, 1],
        "coarse_width": COARSE_WIDTH,
        "level_cells": level_cells,
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(level_cells)
        ),
        "upstream_diameters": (center[0] - prob_lo[0]) / 12,
        "downstream_diameters": (prob_hi[0] - center[0]) / 12,
        "lateral_period_diameters": (prob_hi[1] - prob_lo[1]) / 12,
    }
    report["package_version"] = "LBM3D_CASE_V17"
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-layout", type=Path, default=DEFAULT_LAYOUT)
    args = parser.parse_args()
    reference_path = args.base_layout.resolve(strict=True)
    reference = read_layout(reference_path)
    if (
        len(reference) != 4
        or any(not boxes for boxes in reference)
        or sorted(reference[0]) != sorted(base_boxes(BASE_CELLS))
    ):
        parser.error("Expected a four-level sphere layout on the base domain")
    check_layout(reference, reference)
    source_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    variants = {
        "upstream_plus_64": ((-64, 0, 0), BASE_DOMAIN, BASE_CENTER, (32, 0, 0)),
        "downstream_plus_64": ((0, 0, 0), (448, 192, 192), BASE_CENTER, (0, 0, 0)),
        "lateral_period_256": (
            (0, 0, 0),
            (384, 256, 256),
            (96, 128, 128),
            (0, 16, 16),
        ),
    }
    reports = {}
    for name, (prob_lo, prob_hi, center, shifts) in variants.items():
        reports[name] = write_case(
            output_root / name,
            reference,
            prob_lo,
            prob_hi,
            center,
            shifts,
            source_hash,
        )
    (output_root / "manifest.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({name: item["level_cells"] for name, item in reports.items()}))


if __name__ == "__main__":
    main()
