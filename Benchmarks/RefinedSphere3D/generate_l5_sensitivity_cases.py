"""Prepare one-factor Re=250 variants of a reviewed static L5 layout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from T38_l4_surface_shell import read_layout
from T41_l5_package_support import (
    COVERAGE_MODES,
    check_layout,
    covered_blocks,
    level_counts,
    sampled_ray_thickness,
)
from T42_l5_surface_shell import write_layout
from generate_domain_sensitivity_cases import base_boxes, replace_setting
from generate_wake_layouts import L3_FRONT, L3_WAKE, subtract_all, tiles


BASE_CELLS = (192, 96, 96)
BASE_PROB_LO = (0, 0, 0)
BASE_PROB_HI = (384, 192, 192)
SPHERE_CENTER = (96.0, 96.0, 96.0)
SPHERE_RADIUS = 6.0
COARSE_WIDTH = 2.0
FINE_WIDTH = COARSE_WIDTH / 32.0
BLOCK_EDGE = 4
VARIANTS = (
    "l3_upstream",
    "l3_downstream",
    "upstream_plus_64",
    "downstream_plus_64",
    "lateral_period_256",
    "outlet_sponge_6",
    "sphere_subdivisions_6",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_settings(source: str) -> dict[str, str]:
    settings = {}
    for line in source.splitlines():
        if "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if key in settings:
            raise ValueError(f"Duplicate input setting: {key}")
        settings[key] = value
    return settings


def load_baseline(directory: Path) -> tuple[list[list[tuple[int, ...]]], str, dict]:
    directory = directory.resolve(strict=True)
    layout = directory / "refinement_layout.txt"
    inputs = directory / "inputs"
    manifest = json.loads((directory / "manifest.json").read_text())
    source = inputs.read_text()
    settings = input_settings(source)
    expected = {
        "geometry.prob_lo": "0 0 0",
        "geometry.prob_hi": "384 192 192",
        "geometry.is_periodic": "0 1 1",
        "amr.n_cell": "192 96 96",
        "amr.blocking_factor": "2",
        "amr.max_grid_size": "32",
        "refinement.n_levels": "6",
        "case.kind": "sphere_static",
        "sphere.radius": "6",
        "sphere.subdivisions": "5",
        "sphere.center_x": "96",
        "sphere.center_y": "96",
        "sphere.center_z": "96",
        "sphere.ux": "0.1",
        "sphere.inlet_outlet": "1",
        "sponge.x_min.thickness_cells": "12",
        "sponge.x_max.thickness_cells": "12",
        "sphere.wake_perturbation_amplitude": "0.01",
    }
    support_source = manifest.get("support_source")
    coverage_mode = manifest.get("coverage_mode", "all_support_buffer")
    max_box_edge = manifest.get("l5_max_box_edge", 32)
    if (
        any(settings.get(key) != value for key, value in expected.items())
        or Path(settings["refinement.layout_file"]).resolve() != layout
        or Path(settings["package.path"]).resolve() != directory / "package"
        or manifest["status"] != "static_candidate_only"
        or coverage_mode not in COVERAGE_MODES
        or max_box_edge not in (32, 64)
        or not (
            support_source == "subdivision_5_triangle_voxel_SAT_plus_5_cell_Chebyshev"
            or isinstance(support_source, str)
            and Path(support_source).is_absolute()
            and "source_record_fingerprints" in manifest
        )
        or manifest["l5_block_edge"] != BLOCK_EDGE
        or manifest["support_buffer_cells"] != 2
        or manifest["finest_cell_width"] != FINE_WIDTH
        or manifest["sphere_subdivisions"] != 5
        or manifest["layout_sha256"] != sha256_file(layout)
        or manifest["input_sha256"] != sha256_file(inputs)
    ):
        raise ValueError("Baseline differs from the reviewed L5 B4 candidate")
    levels = read_layout(layout, expected_levels=6)
    if (
        level_counts(levels) != manifest["level_cells"]
        or [len(boxes) for boxes in levels] != manifest["level_boxes"]
        or sorted(levels[0]) != sorted(base_boxes(BASE_CELLS))
        or any(
            box[axis + 3] - box[axis] > max_box_edge
            for box in levels[5]
            for axis in range(3)
        )
    ):
        raise ValueError("Baseline L5 layout differs from its manifest or base grid")
    check_layout(levels, BASE_CELLS, BLOCK_EDGE)
    return levels, source, manifest


def extend_l3(
    base: list[list[tuple[int, ...]]], tube: tuple[int, ...]
) -> list[list[tuple[int, ...]]]:
    levels = [boxes.copy() for boxes in base]
    for tile in tiles(tube):
        levels[3].extend(subtract_all(tile, base[3]))
    if level_counts(levels)[3] == level_counts(base)[3]:
        raise ValueError("Selected L3 interface does not move")
    return levels


def translate_levels(
    base: list[list[tuple[int, ...]]],
    cells: tuple[int, int, int],
    coarse_shift: tuple[int, int, int],
) -> list[list[tuple[int, ...]]]:
    levels = [base_boxes(cells)]
    for level, boxes in enumerate(base[1:], start=1):
        offset = tuple(value * (1 << level) for value in coarse_shift)
        levels.append(
            [tuple(box[axis] + offset[axis % 3] for axis in range(6)) for box in boxes]
        )
    return levels


def physical_boxes(
    boxes: list[tuple[int, ...]], prob_lo: tuple[int, int, int], level: int
) -> list[tuple[float, ...]]:
    width = COARSE_WIDTH / (1 << level)
    return [
        tuple(
            prob_lo[axis % 3] + coordinate * width
            for axis, coordinate in enumerate(box)
        )
        for box in boxes
    ]


def variant(
    name: str, base: list[list[tuple[int, ...]]]
) -> tuple[list[list[tuple[int, ...]]], dict[str, str], dict, tuple[int, int, int]]:
    changes: dict[str, str] = {}
    prob_lo = BASE_PROB_LO
    if name == "l3_upstream":
        levels = extend_l3(base, L3_FRONT)
        factor = {
            "kind": "local_l3_upstream_interface",
            "added_tube_l3": L3_FRONT,
            "interface_x_from": 88.0,
            "interface_x_to": 84.0,
        }
    elif name == "l3_downstream":
        levels = extend_l3(base, L3_WAKE)
        factor = {
            "kind": "local_l3_downstream_interface",
            "added_tube_l3": L3_WAKE,
            "interface_x_from": 104.0,
            "interface_x_to": 112.0,
        }
    elif name == "upstream_plus_64":
        prob_lo = (-64, 0, 0)
        levels = translate_levels(base, (224, 96, 96), (32, 0, 0))
        changes = {"geometry.prob_lo": "-64 0 0", "amr.n_cell": "224 96 96"}
        factor = {"kind": "inlet_distance", "from_d": 8.0, "to_d": 160 / 12}
    elif name == "downstream_plus_64":
        levels = translate_levels(base, (224, 96, 96), (0, 0, 0))
        changes = {"geometry.prob_hi": "448 192 192", "amr.n_cell": "224 96 96"}
        factor = {"kind": "outlet_distance", "from_d": 24.0, "to_d": 352 / 12}
    elif name == "lateral_period_256":
        prob_lo = (0, -32, -32)
        levels = translate_levels(base, (192, 128, 128), (0, 16, 16))
        changes = {
            "geometry.prob_lo": "0 -32 -32",
            "geometry.prob_hi": "384 224 224",
            "amr.n_cell": "192 128 128",
        }
        factor = {"kind": "transverse_period", "from_d": 16.0, "to_d": 256 / 12}
    elif name == "outlet_sponge_6":
        levels = [boxes.copy() for boxes in base]
        changes = {"sponge.x_max.thickness_cells": "6"}
        factor = {
            "kind": "outlet_sponge_thickness",
            "from_coarse_cells": 12,
            "to_coarse_cells": 6,
        }
    elif name == "sphere_subdivisions_6":
        levels = [boxes.copy() for boxes in base]
        changes = {"sphere.subdivisions": "6"}
        factor = {
            "kind": "sphere_tessellation",
            "from_subdivisions": 5,
            "to_subdivisions": 6,
        }
    else:
        raise ValueError(f"Unknown L5 sensitivity variant: {name}")
    return levels, changes, factor, prob_lo


def check_variant(
    name: str,
    base: list[list[tuple[int, ...]]],
    levels: list[list[tuple[int, ...]]],
    changes: dict[str, str],
    prob_lo: tuple[int, int, int],
) -> dict:
    cells = tuple(map(int, changes.get("amr.n_cell", "192 96 96").split()))
    check_layout(levels, cells, BLOCK_EDGE)
    for level in range(1, 6):
        if level == 3 and name.startswith("l3_"):
            continue
        if physical_boxes(levels[level], prob_lo, level) != physical_boxes(
            base[level], BASE_PROB_LO, level
        ):
            raise ValueError(f"{name}: L{level} physical boxes changed")
    if name.startswith("l3_") and any(
        levels[level] != base[level] for level in (0, 1, 2, 4, 5)
    ):
        raise ValueError(f"{name}: an unrelated level changed")
    blocks = covered_blocks(levels[5], BLOCK_EDGE)
    thickness = sampled_ray_thickness(
        blocks, BLOCK_EDGE, SPHERE_CENTER, SPHERE_RADIUS, prob_lo, FINE_WIDTH
    )
    if (
        thickness["missing_surface_rays"]
        or thickness["sampled_min_inner_cells"] < 2.0
        or thickness["sampled_min_outer_cells"] < 2.0
    ):
        raise ValueError(f"{name}: the physical L5 sphere shell lost support")
    return thickness


def write_case(
    root: Path,
    name: str,
    base: list[list[tuple[int, ...]]],
    baseline_source: str,
    baseline_manifest: dict,
) -> dict:
    levels, changes, factor, prob_lo = variant(name, base)
    thickness = check_variant(name, base, levels, changes, prob_lo)
    directory = root / name
    directory.mkdir()
    layout = directory / "refinement_layout.txt"
    inputs = directory / "inputs"
    write_layout(layout, levels)
    source = baseline_source
    from sphere_test_common import write_sphere_stl

    subdivisions = int(changes.get("sphere.subdivisions", "5"))
    stl_file = directory / "sphere.stl"
    write_sphere_stl(stl_file, SPHERE_CENTER, SPHERE_RADIUS, subdivisions)
    baseline_settings = input_settings(baseline_source)
    for key, value in {
        **changes,
        "refinement.layout_file": str(layout),
        "package.path": str(directory / "package"),
    }.items():
        source = replace_setting(source, key, value)
    if "surface.stl_file" in baseline_settings:
        source = replace_setting(source, "surface.stl_file", str(stl_file))
    else:
        source += f"surface.stl_file = {stl_file}\n"
    actual_settings = input_settings(source)
    if {
        key: value
        for key, value in actual_settings.items()
        if key not in ("refinement.layout_file", "package.path", "surface.stl_file")
    } != {
        **{
            key: value
            for key, value in baseline_settings.items()
            if key not in ("refinement.layout_file", "package.path", "surface.stl_file")
        },
        **changes,
    }:
        raise ValueError(f"{name}: an unrelated input setting changed")
    inputs.write_text(source)
    counts = level_counts(levels)
    report = {
        "status": "prepared_not_run",
        "variant": name,
        "changed_factor": factor,
        "input_changes_excluding_paths": changes,
        "baseline_layout_sha256": baseline_manifest["layout_sha256"],
        "baseline_input_sha256": baseline_manifest["input_sha256"],
        "coverage_mode": baseline_manifest.get("coverage_mode", "all_support_buffer"),
        "l5_max_box_edge": baseline_manifest.get("l5_max_box_edge", 32),
        "layout_sha256": sha256_file(layout),
        "input_sha256": sha256_file(inputs),
        "package_version_requested": "LBM3D_CASE_V17",
        "prob_lo": prob_lo,
        "prob_hi": tuple(
            map(int, changes.get("geometry.prob_hi", "384 192 192").split())
        ),
        "base_cells": tuple(map(int, changes.get("amr.n_cell", "192 96 96").split())),
        "level_count": 6,
        "sphere_center": SPHERE_CENTER,
        "sphere_radius": SPHERE_RADIUS,
        "sphere_diameter": 2.0 * SPHERE_RADIUS,
        "reynolds": 250.0,
        "speed": 0.1,
        "wake_perturbation_amplitude": 0.01,
        "sphere_subdivisions": int(actual_settings["sphere.subdivisions"]),
        "x_min_sponge_thickness_cells": 12,
        "x_max_sponge_thickness_cells": int(
            actual_settings["sponge.x_max.thickness_cells"]
        ),
        "periodic": (0, 1, 1),
        "coarse_width": COARSE_WIDTH,
        "runtime_viscosity_required": 0.0048,
        "l5_block_edge": BLOCK_EDGE,
        "support_buffer_cells": 2,
        "finest_cell_width": FINE_WIDTH,
        "level_cells": counts,
        "level_boxes": [len(boxes) for boxes in levels],
        "weighted_cell_updates_per_coarse_step": sum(
            count * (1 << level) for level, count in enumerate(counts)
        ),
        "l5_sampled_ray_thickness": thickness,
        "initial_sampling": (
            "The physical wake-perturbation formula and the original physical "
            "fine-grid centers are unchanged. L3 interface variants add new "
            "L3 centers in the tube; domain variants add L0 centers outside "
            "the original domain. After preprocessing, compare all four "
            "InitialMacros components at common physical centers and check "
            "new centers against the same analytic formula."
        ),
        "static_checks": [
            "six_nonoverlapping_levels_inside_domain",
            "two_parent_cell_guard_on_each_level",
            "physical_l5_shell_unchanged",
            "sphere_inner_outer_sampled_thickness_at_least_two_l5_cells",
            "single_input_factor_excluding_package_paths",
        ],
        "pending_checks": [
            "completed_distributed_preprocess",
            "T41_actual_surfel_and_transport_support",
            "1_2_4_rank_package_and_aa_bitwise_contracts",
            "Re250_tstar_100_to_150_physical_window",
        ],
    }
    if name == "sphere_subdivisions_6":
        report["pending_checks"].insert(
            0, "six_subdivision_geometry_may_require_a_common_wider_l5_shell"
        )
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate(baseline: Path, output: Path) -> dict[str, dict]:
    base, source, manifest = load_baseline(baseline)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = {
        name: write_case(output, name, base, source, manifest) for name in VARIANTS
    }
    (output / "manifest.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reports = generate(args.baseline, args.output)
    print(json.dumps({name: report["level_cells"] for name, report in reports.items()}))


if __name__ == "__main__":
    main()
