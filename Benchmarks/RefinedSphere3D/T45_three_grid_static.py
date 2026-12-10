"""Build a static three-grid sphere suite with identical physical patches.

The source B shell must already have a completed package and a passing T41
solver-contract audit. The three AMReX L0 Headers come from short uniform-case
preprocessing with the same AMReX build; no sphere package is generated here.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from T38_l4_surface_shell import (
    FROZEN_LAYOUT,
    FROZEN_LAYOUT_SHA256,
    merge_blocks,
    read_layout,
)
from T41_l5_package_support import check_layout, level_counts
from T42_l5_surface_shell import write_layout
from generate_domain_sensitivity_cases import replace_setting
from generate_l5_sensitivity_cases import load_baseline
from generate_wake_layouts import Box


DOMAIN = (384, 192, 192)
CENTER = (96, 96, 96)
RADIUS = 6
COMMON_EDGE = 8  # D/h=192 indices; maps to 4, 6, and 8 indices.
SPECS = {
    "D96": (Fraction(1, 2), Fraction(4), (96, 48, 48), 4),
    "D144": (Fraction(3, 4), Fraction(8, 3), (144, 72, 72), 2),
    "D192": (Fraction(1), Fraction(2), (192, 96, 96), 4),
}
BOX = re.compile(
    r"^\(\((-?\d+),(-?\d+),(-?\d+)\) "
    r"\((-?\d+),(-?\d+),(-?\d+)\) \(0,0,0\)\)$"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_boxes_from_header(path: Path, cells: tuple[int, int, int]) -> list[Box]:
    """Use the exact L0 boxes written by AMReX, including its uneven tails."""
    lines = path.read_text().splitlines()
    if (
        len(lines) < 10
        or lines[:2] != ["LBM3D_CASE_V7", "dimensionless"]
        or tuple(map(float, lines[5].split())) != (0, 384, 0, 192, 0, 192)
        or tuple(map(int, lines[6].split())) != (2, 32, 2, 32, 2, 32)
    ):
        raise ValueError(f"Expected a dimensionless uniform L0 probe: {path}")
    count = re.fullmatch(r"\((\d+) 0", lines[7])
    if (
        count is None
        or len(lines) < 9 + int(count[1])
        or lines[8 + int(count[1])] != ")"
    ):
        raise ValueError(f"Invalid AMReX BoxArray header: {path}")
    boxes = []
    for line in lines[8 : 8 + int(count[1])]:
        match = BOX.fullmatch(line)
        if match is None:
            raise ValueError(f"Invalid AMReX L0 box in {path}")
        values = tuple(map(int, match.groups()))
        boxes.append((*values[:3], *(value + 1 for value in values[3:])))
    if any(
        box[d] < 0
        or box[d + 3] > cells[d]
        or box[d] >= box[d + 3]
        or box[d + 3] - box[d] > 32
        for box in boxes
        for d in range(3)
    ):
        raise ValueError(f"AMReX L0 boxes disagree with {cells}")
    return boxes


def blocks_for_boxes(boxes: list[Box], edge: int) -> set[tuple[int, int, int]]:
    blocks = set()
    for box in boxes:
        spans = [
            range(box[d] // edge, (box[d + 3] + edge - 1) // edge) for d in range(3)
        ]
        blocks.update((i, j, k) for k in spans[2] for j in spans[1] for i in spans[0])
    return blocks


def common_refined_boxes(source: list[list[Box]]) -> list[list[Box]]:
    """Keep one physical patch per level and satisfy the coarsest parent guard."""
    if len(source) != 6:
        raise ValueError("Expected a six-level B source layout")
    frozen = read_layout(FROZEN_LAYOUT, expected_levels=5)
    blocks = [blocks_for_boxes(source[level], COMMON_EDGE) for level in range(1, 5)]
    # The completed L4 thin shell has h=0.125, matching the D96 L5 spacing.
    blocks.append(
        blocks_for_boxes(
            [tuple(2 * value for value in box) for box in frozen[4]], COMMON_EDGE
        )
    )
    for child_level in range(5, 0, -1):
        child = merge_blocks(blocks[child_level - 1], COMMON_EDGE, 8)
        required = set()
        for box in child:
            # Two D96 parent cells correspond to four D192 parent indices.
            spans = [
                range(
                    (box[d] // 2 - 4) // COMMON_EDGE,
                    (box[d + 3] // 2 + 4 + COMMON_EDGE - 1) // COMMON_EDGE,
                )
                for d in range(3)
            ]
            required.update(
                (i, j, k) for k in spans[2] for j in spans[1] for i in spans[0]
            )
        if child_level > 1:
            blocks[child_level - 2].update(required)
        elif any(
            block[d] < 0 or (block[d] + 1) * COMMON_EDGE > (192, 96, 96)[d]
            for block in required
            for d in range(3)
        ):
            raise ValueError("Common L1 patch lacks room for the D96 parent guard")
    return [[]] + [merge_blocks(level, COMMON_EDGE, 8) for level in blocks]


def scale_refined_boxes(common: list[list[Box]], factor: Fraction) -> list[list[Box]]:
    levels = [[]]
    for boxes in common[1:]:
        scaled = []
        for box in boxes:
            coordinates = [Fraction(value) * factor for value in box]
            if any(value.denominator != 1 for value in coordinates):
                raise ValueError("Common patch boundary does not align on this grid")
            scaled.append(tuple(map(int, coordinates)))
        levels.append(scaled)
    return levels


def physical_box_sets(
    levels: list[list[Box]], root_width: Fraction
) -> list[list[tuple[str, ...]]]:
    return [
        sorted(
            tuple(str(Fraction(value) * root_width / (1 << level)) for value in box)
            for box in levels[level]
        )
        for level in range(1, 6)
    ]


def physical_hashes(physical: list[list[tuple[str, ...]]]) -> list[str]:
    return [
        hashlib.sha256(json.dumps(level, separators=(",", ":")).encode()).hexdigest()
        for level in physical
    ]


def sponge_cells(root_width: Fraction) -> int:
    """Keep the B case's 24-unit physical open-boundary buffer width."""
    count = Fraction(24) / root_width
    if count.denominator != 1:
        raise ValueError("Physical sponge width does not align with this grid")
    return int(count)


def source_case(source: Path, audit_path: Path) -> tuple[list[list[Box]], str, dict]:
    levels, inputs, manifest = load_baseline(source)
    package = source / "package"
    audit = json.loads(audit_path.read_text())
    if (
        manifest.get("coverage_mode") != "solver_contract"
        or (package / "Complete").read_text().strip() != "LBM3D_CASE_V17"
        or audit.get("status") != "l5_solver_contract_verified"
        or audit.get("coverage_mode") != "solver_contract"
        or Path(audit.get("package", "")).resolve() != package.resolve()
        or audit.get("package_header_sha256") != sha256_file(package / "Header")
        or audit.get("manifest_sha256") != sha256_file(source / "manifest.json")
        or audit.get("layout_sha256") != manifest["layout_sha256"]
        or audit.get("input_sha256") != manifest["input_sha256"]
        or audit.get("level_cells") != manifest["level_cells"]
        or hashlib.sha256(FROZEN_LAYOUT.read_bytes()).hexdigest()
        != FROZEN_LAYOUT_SHA256
    ):
        raise ValueError("Three-grid source needs an audited completed B case")
    return levels, inputs, manifest


def generate(
    source: Path, audit_path: Path, headers: dict[str, Path], output: Path
) -> dict:
    source = source.resolve(strict=True)
    audit_path = audit_path.resolve(strict=True)
    source_levels, source_inputs, source_manifest = source_case(source, audit_path)
    source_b_weighted = sum(
        count * (1 << level) for level, count in enumerate(level_counts(source_levels))
    )
    common = common_refined_boxes(source_levels)
    cases = {}
    reference_physical = None
    for name, (factor, root_width, cells, audit_edge) in SPECS.items():
        levels = scale_refined_boxes(common, factor)
        header = headers[name].resolve(strict=True)
        levels[0] = base_boxes_from_header(header, cells)
        check_layout(levels, cells, audit_edge)
        physical = physical_box_sets(levels, root_width)
        if reference_physical is None:
            reference_physical = physical
        elif physical != reference_physical:
            raise ValueError(f"{name} does not share every physical refined box")
        counts = level_counts(levels)
        weighted = sum(count * (1 << level) for level, count in enumerate(counts))
        cases[name] = (
            levels,
            header,
            cells,
            root_width,
            audit_edge,
            counts,
            weighted,
            physical,
        )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for name, (
        levels,
        header,
        cells,
        root_width,
        audit_edge,
        counts,
        weighted,
        physical,
    ) in cases.items():
        directory = output / name
        directory.mkdir()
        layout = directory / "refinement_layout.txt"
        inputs = directory / "inputs"
        write_layout(layout, levels)
        changed = {
            "amr.n_cell": " ".join(map(str, cells)),
            "sponge.x_min.thickness_cells": str(sponge_cells(root_width)),
            "sponge.x_max.thickness_cells": str(sponge_cells(root_width)),
            "refinement.layout_file": str(layout),
            "package.path": str(directory / "package"),
        }
        text = source_inputs
        for key, value in changed.items():
            if key.startswith("sponge.") and f"{key} =" not in text:
                text += f"{key} = {value}\n"
            else:
                text = replace_setting(text, key, value)
        inputs.write_text(text)
        steps = int(Fraction(18000) / root_width)
        report = {
            "status": "prepared_not_run",
            "variant": f"grid_convergence_{name}",
            "source_b_layout_sha256": source_manifest["layout_sha256"],
            "source_b_audit_sha256": sha256_file(audit_path),
            "frozen_l4_layout_sha256": FROZEN_LAYOUT_SHA256,
            "amrex_l0_header_sha256": sha256_file(header),
            "coverage_mode": "solver_contract",
            "l5_block_edge": audit_edge,
            "support_buffer_cells": 2,
            "l5_max_box_edge": max(
                box[d + 3] - box[d] for box in levels[5] for d in range(3)
            ),
            "layout_sha256": sha256_file(layout),
            "input_sha256": sha256_file(inputs),
            "package_version_requested": "LBM3D_CASE_V17",
            "prob_lo": (0, 0, 0),
            "prob_hi": DOMAIN,
            "base_cells": cells,
            "cells_per_diameter": int(Fraction(12 * 32) / root_width),
            "amr_max_grid_size": 32,
            "amr_blocking_factor": 2,
            "sphere_center": CENTER,
            "sphere_radius": RADIUS,
            "sphere_diameter": 2 * RADIUS,
            "reynolds": 250.0,
            "sphere_subdivisions": 5,
            "speed": 0.1,
            "wake_perturbation_amplitude": 0.01,
            "x_min_sponge_thickness_cells": sponge_cells(root_width),
            "x_max_sponge_thickness_cells": sponge_cells(root_width),
            "physical_sponge_width": 24,
            "periodic": (0, 1, 1),
            "coarse_width": float(root_width),
            "finest_cell_width": float(root_width / 32),
            "runtime_viscosity_required": 0.0048,
            "level_count": 6,
            "level_cells": counts,
            "level_boxes": [len(boxes) for boxes in levels],
            "physical_refined_box_sha256_by_level": physical_hashes(physical),
            "physical_refined_box_count_by_level": [len(boxes) for boxes in physical],
            "physical_patch_exactly_shared": True,
            "weighted_cell_updates_per_coarse_step": weighted,
            "weighted_updates_per_step_over_source_b": weighted / source_b_weighted,
            "coarse_steps_to_tstar150": steps,
            "weighted_updates_to_tstar150": weighted * steps,
            "weighted_updates_to_tstar150_over_source_b": (
                weighted * steps / (source_b_weighted * 9000)
            ),
            "pending_checks": [
                "completed_distributed_preprocess",
                "T41_actual_cut_and_transport_support",
                "T34_0_1_2_10_steps_1_2_4_rank_bitwise",
                "Re250_tstar_100_to_150_physical_window",
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        reports[name] = report
    summary = {
        "status": "static_candidate_only",
        "source_b_case": str(source),
        "source_b_audit": str(audit_path),
        "source_b_layout_sha256": source_manifest["layout_sha256"],
        "source_b_weighted_cell_updates_per_coarse_step": source_b_weighted,
        "physical_refined_box_sha256_by_level": physical_hashes(reference_physical),
        "physical_patch_exactly_shared": True,
        "cases": {
            name: {
                "base_cells": report["base_cells"],
                "l5_block_edge": report["l5_block_edge"],
                "weighted_cell_updates_per_coarse_step": report[
                    "weighted_cell_updates_per_coarse_step"
                ],
                "weighted_updates_per_step_over_source_b": report[
                    "weighted_updates_per_step_over_source_b"
                ],
                "weighted_updates_to_tstar150": report["weighted_updates_to_tstar150"],
                "weighted_updates_to_tstar150_over_source_b": report[
                    "weighted_updates_to_tstar150_over_source_b"
                ],
            }
            for name, report in reports.items()
        },
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_b_case", type=Path)
    parser.add_argument("source_b_t41_audit", type=Path)
    parser.add_argument("l0_header_d96", type=Path)
    parser.add_argument("l0_header_d144", type=Path)
    parser.add_argument("l0_header_d192", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = generate(
        args.source_b_case,
        args.source_b_t41_audit,
        {
            "D96": args.l0_header_d96,
            "D144": args.l0_header_d144,
            "D192": args.l0_header_d192,
        },
        args.output,
    )
    print(json.dumps(result["cases"], indent=2))


if __name__ == "__main__":
    main()
