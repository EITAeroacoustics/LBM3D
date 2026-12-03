"""Prepare fixed-domain D32/D64 V12 or V13 sphere grids."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from T33_sparse_sphere import input_text, layout_counts
from generate_domain_sensitivity_cases import BASE_CELLS, base_boxes, replace_setting
from generate_wake_layouts import (
    Box,
    check_layout,
    read_layout,
    subtract_all,
    write_layout,
)


HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "sphere_shell_wake_l1_l2_layout.txt"


def aligned_cover(box: Box) -> Box:
    return tuple((box[axis] // 2) * 2 for axis in range(3)) + tuple(
        ((box[axis + 3] + 1) // 2) * 2 for axis in range(3)
    )


def close_parent_margins(levels: list[list[Box]]) -> None:
    for level in range(3, 0, -1):
        parent = levels[level - 1]
        for child in levels[level]:
            needed = tuple(child[axis] // 2 - 2 for axis in range(3)) + tuple(
                child[axis + 3] // 2 + 2 for axis in range(3)
            )
            for missing in subtract_all(needed, parent):
                parent.extend(subtract_all(aligned_cover(missing), parent))


def scaled_layout(
    reference: list[list[Box]],
    cells: tuple[int, int, int],
    scale_numerator: int,
) -> list[list[Box]]:
    def mapped(index: int) -> int:
        return 2 * ((scale_numerator * index + 1) // 3)

    levels = [base_boxes(cells)]
    for boxes in reference[1:]:
        scaled = [tuple(mapped(value) for value in box) for box in boxes]
        levels.append(
            [
                box
                for box in scaled
                if all(box[axis] < box[axis + 3] for axis in range(3))
            ]
        )
    close_parent_margins(levels)
    check_layout(levels, levels)
    return levels


def check_surface_support(levels: list[list[Box]], finest_width: float) -> int:
    covered = {
        (i, j, k)
        for x0, y0, z0, x1, y1, z1 in levels[3]
        for k in range(z0, z1)
        for j in range(y0, y1)
        for i in range(x0, x1)
    }
    first = math.floor((96 - 6 - 2 * finest_width) / finest_width)
    last = math.ceil((96 + 6 + 2 * finest_width) / finest_width)
    count = 0
    for k in range(first, last):
        for j in range(first, last):
            for i in range(first, last):
                radius = math.sqrt(
                    sum(((index + 0.5) * finest_width - 96) ** 2 for index in (i, j, k))
                )
                if abs(radius - 6) > math.sqrt(3) * finest_width / 2:
                    continue
                count += 1
                if any(
                    (i + di, j + dj, k + dk) not in covered
                    for di in (-1, 0, 1)
                    for dj in (-1, 0, 1)
                    for dk in (-1, 0, 1)
                ):
                    raise ValueError("Finest-level sphere cell lacks one-cell support")
    return count


def write_case(
    output: Path,
    reference: list[list[Box]],
    source_hash: str,
    coarse_width: float,
    cells: tuple[int, int, int],
    sponge_cells: int,
    scale_numerator: int,
    reflected_transport: bool = False,
) -> dict:
    output.mkdir()
    layout_path = output / "refinement_layout.txt"
    package_path = output / "package"
    levels = scaled_layout(reference, cells, scale_numerator)
    surface_cells = check_surface_support(levels, coarse_width / 8)
    write_layout(layout_path, levels)
    level_cells = layout_counts(layout_path)
    source = input_text(package_path, layout_path, 5)
    source = replace_setting(source, "amr.n_cell", " ".join(map(str, cells)))
    source = replace_setting(source, "sphere.sponge_width_cells", str(sponge_cells))
    if reflected_transport:
        source += "package.reflected_transport = 1\n"
    input_path = output / "inputs"
    input_path.write_text(source)
    report = {
        "status": "prepared_not_run",
        "source_layout_sha256": source_hash,
        "layout_sha256": hashlib.sha256(layout_path.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "physical_domain": [384, 192, 192],
        "prob_lo": [0, 0, 0],
        "prob_hi": [384, 192, 192],
        "base_cells": cells,
        "sphere_center": [96, 96, 96],
        "sphere_diameter": 12,
        "sphere_subdivisions": 5,
        "speed": 0.1,
        "wake_perturbation_amplitude": 0.01,
        "periodic": [0, 1, 1],
        "coarse_width": coarse_width,
        "finest_width": coarse_width / 8,
        "sphere_diameter_finest_cells": 12 / (coarse_width / 8),
        "sponge_width_cells": sponge_cells,
        "sponge_width_physical": sponge_cells * coarse_width,
        "conservative_sphere_surface_cells_with_one_cell_support": surface_cells,
        "level_cells": level_cells,
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(level_cells)
        ),
        "layout_note": (
            "Each old fine-box boundary maps to the nearest even index; "
            "parent coverage expands only where needed for the two-cell guard. "
            "GPU preprocessing must still verify complete Surfel support."
        ),
    }
    if reflected_transport:
        report["package_version"] = "LBM3D_CASE_V13"
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--reflected-transport", action="store_true")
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
        "D32": (3.0, (128, 64, 64), 8, 1),
        "D64": (1.5, (256, 128, 128), 16, 2),
    }
    reports = {}
    for name, (coarse_width, cells, sponge_cells, numerator) in variants.items():
        reports[name] = write_case(
            output_root / name,
            reference,
            source_hash,
            coarse_width,
            cells,
            sponge_cells,
            numerator,
            args.reflected_transport,
        )
    (output_root / "manifest.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps({name: item["level_cells"] for name, item in reports.items()}))


if __name__ == "__main__":
    main()
