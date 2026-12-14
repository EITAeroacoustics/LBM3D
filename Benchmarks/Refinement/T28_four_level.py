"""Validate four-level 2:1 refinement across MPI ranks and against full fine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from T27_fixed_refinement import (
    RANK_WRAPPER,
    parse_macros,
    run_plain,
    run_stream,
    sha256_file,
    source_snapshot_sha256,
    version_output,
)


REGIONS = {
    "center": ((4, 11), (12, 19), (28, 35)),
    "near_parent": ((2, 9), (6, 13), (14, 21)),
    "thin": ((6, 9), (14, 17), (30, 30)),
}
FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=4 cells=4096,4096,4096,4096 "
    r"bytes=(\d+)$",
    re.M,
)
MACRO = re.compile(
    r"^HIERARCHY_MACRO_STREAM levels=4 "
    r"cells=4096,4096,4096,4096$",
    re.M,
)
CHECK = re.compile(
    r"^HIERARCHY_LEVEL_CHECK ranks=(\d+) levels=4 step=(\d+) "
    r"time=([\d.eE+-]+) mass_initial=([\d.eE+-]+) "
    r"mass_final=([\d.eE+-]+) momentum_initial=([\d.eE+,-]+) "
    r"momentum_final=([\d.eE+,-]+) kinetic_final=([\d.eE+-]+) "
    r"max_mass_drift=([\d.eE+-]+) "
    r"max_momentum_drift=([\d.eE+-]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([\d.eE+-]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
PRODUCTION_METRICS = re.compile(
    r"^LBM_COMPOSITE_METRICS step=(\d+) (?:levels=4 )?mass=([\d.eE+-]+) "
    r"momentum=([\d.eE+,-]+) kinetic=([\d.eE+-]+)$",
    re.M,
)
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) allocated spread across MPI: "
    r"\[(\d+) \.\.\. (\d+)\]"
)
TIMING = re.compile(
    r"^HIERARCHY_TIMING warmup=10 measured=50 seconds=([\d.eE+-]+) "
    r"seconds_per_coarse_step=([\d.eE+-]+)$",
    re.M,
)
FULL_FINE_TIMING = re.compile(
    r"^FULL_FINE_TIMING factor=8 warmup_coarse=10 measured_coarse=50 "
    r"seconds=([\d.eE+-]+) "
    r"seconds_per_coarse_equivalent=([\d.eE+-]+)$",
    re.M,
)
FULL_FINE = re.compile(
    r"^REFINEMENT_MACRO_STREAM coarse_cells=(\d+) fine_cells=0$", re.M
)
THIN_FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=4 cells=4096,512,512,8 bytes=(\d+)$",
    re.M,
)


def hierarchy_input_text(
    kind: str,
    package: Path,
    *,
    layout: str = "center",
    moving: bool = False,
    coarse_cells: int = 16,
    blocking_factor: int = 8,
) -> str:
    if coarse_cells % 16:
        raise ValueError("Four-level coarse width must be a multiple of 16")
    region_scale = coarse_cells // 16
    regions = tuple(
        (lower * region_scale, (upper + 1) * region_scale - 1)
        for lower, upper in REGIONS[layout]
    )
    refinement = "refinement.n_levels = 4\n"
    for level, (lower, upper) in enumerate(regions, start=1):
        refinement += f"refinement.level{level}.parent_boxes = {lower} {lower} {lower} {upper} {upper} {upper}\n"
    velocity = "case.ux = 0.0125\ncase.uy = -0.025\ncase.uz = 0.05\n" if moving else ""
    return (
        f"case.kind = {kind}\n"
        f"package.path = {package}\n"
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 64 64 64\n"
        "geometry.is_periodic = 1 1 1\n"
        f"amr.n_cell = {coarse_cells} {coarse_cells} {coarse_cells}\n"
        "amr.max_level = 0\n"
        f"amr.blocking_factor = {blocking_factor}\n"
        f"amr.max_grid_size = {coarse_cells // 2}\n"
        f"{refinement}"
        "case.rho = 1.125\n"
        f"{velocity}"
        "tgv.U0 = 0.02\n"
        "physics.nu = 0.06\n"
        "max_step = 0\n"
        "amrex.the_arena_init_size = 0\n"
    )


def single_level_input_text(
    kind: str, cells: int, package: Path, *, max_grid_size: int = 32
) -> str:
    return (
        f"case.kind = {kind}\n"
        f"package.path = {package}\n"
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 64 64 64\n"
        "geometry.is_periodic = 1 1 1\n"
        f"amr.n_cell = {cells} {cells} {cells}\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        f"amr.max_grid_size = {max_grid_size}\n"
        "refinement.n_levels = 1\n"
        "case.rho = 1.125\n"
        "tgv.U0 = 0.02\n"
        "physics.nu = 0.06\n"
        "max_step = 0\n"
        "amrex.the_arena_init_size = 0\n"
    )


def gpu_map(ranks: int) -> str:
    return "0,2" if ranks == 2 else ",".join(str(index) for index in range(ranks))


def macro_stream_bytes(cells: int, box_size: int) -> int:
    box_count = (cells // box_size) ** 3
    return 4 + 24 * box_count + cells**3 * 4 * 8


def hierarchy_macro_bytes() -> int:
    return 4 * (4 + 24 * 8 + 4096 * 4 * 8)


def compare_hierarchy(
    levels: list[list],
    baseline: list,
    reference: list,
    regions: tuple,
    interface_level: int | None = None,
) -> dict[str, dict[str, float]]:
    zones = {
        name: {
            "count": 0,
            "refined_rho2": 0.0,
            "baseline_rho2": 0.0,
            "refined_u2": 0.0,
            "baseline_u2": 0.0,
            "reference_u2": 0.0,
            "refined_kinetic": 0.0,
            "baseline_kinetic": 0.0,
            "reference_kinetic": 0.0,
        }
        for name in ("global", "interface", "child_interior")
    }
    if interface_level is not None:
        lower, upper = regions[interface_level - 1]
        parent_factor = 8 >> (interface_level - 1)
        fine_lo = lower * parent_factor
        fine_hi = (upper + 1) * parent_factor - 1
    for z in range(128):
        for y in range(128):
            for x in range(128):
                point = (x, y, z)
                active_level = 0
                for level, (lower, upper) in enumerate(regions, start=1):
                    factor = 8 >> (level - 1)
                    if all(lower * factor <= v < (upper + 1) * factor for v in point):
                        active_level = level
                    else:
                        break
                factor = 8 >> active_level
                width = 16 << active_level
                actual_index = (z // factor * width + y // factor) * width + x // factor
                baseline_index = (z // 8 * 16 + y // 8) * 16 + x // 8
                reference_index = (z * 128 + y) * 128 + x
                selected = ["global"]
                if interface_level is not None:
                    inside = all(fine_lo <= v <= fine_hi for v in point)
                    if inside:
                        depth = min(min(v - fine_lo, fine_hi - v) for v in point)
                        selected.append("interface" if depth < 4 else "child_interior")
                    else:
                        distance = max(max(fine_lo - v, v - fine_hi, 0) for v in point)
                        if distance <= 4:
                            selected.append("interface")
                for name in selected:
                    values = zones[name]
                    values["count"] += 1
                    actual_rho = levels[active_level][0][actual_index]
                    baseline_rho = baseline[0][baseline_index]
                    reference_rho = reference[0][reference_index]
                    values["refined_rho2"] += (actual_rho - reference_rho) ** 2
                    values["baseline_rho2"] += (baseline_rho - reference_rho) ** 2
                    actual_speed2 = 0.0
                    baseline_speed2 = 0.0
                    reference_speed2 = 0.0
                    for d in range(1, 4):
                        actual_velocity = levels[active_level][d][actual_index]
                        baseline_velocity = baseline[d][baseline_index]
                        reference_velocity = reference[d][reference_index]
                        values["refined_u2"] += (
                            actual_velocity - reference_velocity
                        ) ** 2
                        values["baseline_u2"] += (
                            baseline_velocity - reference_velocity
                        ) ** 2
                        actual_speed2 += actual_velocity**2
                        baseline_speed2 += baseline_velocity**2
                        reference_speed2 += reference_velocity**2
                    values["reference_u2"] += reference_speed2
                    values["refined_kinetic"] += 0.5 * actual_rho * actual_speed2
                    values["baseline_kinetic"] += 0.5 * baseline_rho * baseline_speed2
                    values["reference_kinetic"] += (
                        0.5 * reference_rho * reference_speed2
                    )
    result: dict[str, dict[str, float]] = {}
    for name, values in zones.items():
        if values["count"] == 0:
            continue
        rho = (values["refined_rho2"] / values["count"]) ** 0.5
        rho_base = (values["baseline_rho2"] / values["count"]) ** 0.5
        velocity = (values["refined_u2"] / values["count"]) ** 0.5
        velocity_base = (values["baseline_u2"] / values["count"]) ** 0.5
        result[name] = {
            "cells": values["count"],
            "density_rms": rho,
            "baseline_density_rms": rho_base,
            "density_ratio_to_coarse": rho / rho_base,
            "velocity_rms": velocity,
            "baseline_velocity_rms": velocity_base,
            "velocity_ratio_to_coarse": velocity / velocity_base,
            "velocity_relative_to_reference_signal": (
                values["refined_u2"] / values["reference_u2"]
            )
            ** 0.5,
            "kinetic_relative_error": (
                values["refined_kinetic"] - values["reference_kinetic"]
            )
            / values["reference_kinetic"],
            "baseline_kinetic_relative_error": (
                values["baseline_kinetic"] - values["reference_kinetic"]
            )
            / values["reference_kinetic"],
        }
    return result


def compare_interface_density(
    levels: list[list],
    baseline: list,
    reference: list,
    regions: tuple,
    interface_level: int,
) -> dict[str, float]:
    lower, upper = regions[interface_level - 1]
    parent_factor = 8 >> (interface_level - 1)
    fine_lo = lower * parent_factor
    fine_hi = (upper + 1) * parent_factor - 1
    count = 0
    refined_squared = 0.0
    baseline_squared = 0.0
    for z in range(max(0, fine_lo - 4), min(128, fine_hi + 5)):
        for y in range(max(0, fine_lo - 4), min(128, fine_hi + 5)):
            for x in range(max(0, fine_lo - 4), min(128, fine_hi + 5)):
                point = (x, y, z)
                inside = all(fine_lo <= value <= fine_hi for value in point)
                if inside:
                    depth = min(
                        min(value - fine_lo, fine_hi - value) for value in point
                    )
                    if depth >= 4:
                        continue
                else:
                    distance = max(
                        max(fine_lo - value, value - fine_hi, 0) for value in point
                    )
                    if distance > 4:
                        continue
                active_level = 0
                for level, (region_lo, region_hi) in enumerate(regions, start=1):
                    factor = 8 >> (level - 1)
                    if all(
                        region_lo * factor <= value < (region_hi + 1) * factor
                        for value in point
                    ):
                        active_level = level
                    else:
                        break
                factor = 8 >> active_level
                width = 16 << active_level
                actual_index = (z // factor * width + y // factor) * width + x // factor
                baseline_index = (z // 8 * 16 + y // 8) * 16 + x // 8
                reference_index = (z * 128 + y) * 128 + x
                reference_rho = reference[0][reference_index]
                refined_squared += (
                    levels[active_level][0][actual_index] - reference_rho
                ) ** 2
                baseline_squared += (baseline[0][baseline_index] - reference_rho) ** 2
                count += 1
    refined_rms = (refined_squared / count) ** 0.5
    baseline_rms = (baseline_squared / count) ** 0.5
    return {
        "cells": count,
        "density_rms": refined_rms,
        "baseline_density_rms": baseline_rms,
        "density_ratio_to_coarse": refined_rms / baseline_rms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("hierarchy_contract", type=Path)
    parser.add_argument("package_contract", type=Path)
    parser.add_argument("full_fine_contract", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument("--thin-only", action="store_true")
    parser.add_argument("--population-bytes", type=int, choices=(4, 8), default=4)
    parser.add_argument("--git-commit", default=os.environ.get("LBM_SOURCE_COMMIT"))
    parser.add_argument(
        "--dirty-diff-sha256", default=os.environ.get("LBM_SOURCE_DIFF_SHA256")
    )
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    hierarchy_contract = args.hierarchy_contract.resolve(strict=True)
    package_contract = args.package_contract.resolve(strict=True)
    full_fine_contract = args.full_fine_contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "status": "running",
        "structural_status": "running",
        "physical_status": "not_run",
        "cases": {},
        "package": {},
        "production": {},
        "thin_patch": {},
        "reference": {},
        "timing": {},
        "physical_criteria": {
            "four_level_tgv_global_velocity_rms_max": 0.002,
            "four_level_tgv_global_velocity_ratio_to_coarse_max": 1.2,
            "four_level_tgv_kinetic_abs_relative_error_max": 0.10,
            "local_perturbation_child_interior_velocity_ratio_to_coarse_max": 0.9,
            "local_perturbation_interface_velocity_ratio_to_coarse_max": 0.9,
            "local_perturbation_interface_density_ratio_to_coarse_max": 0.9,
        },
        "evidence": {
            "git_commit": args.git_commit or "unavailable in source snapshot",
            "dirty_diff_sha256": args.dirty_diff_sha256
            or "unavailable in source snapshot",
            "source_snapshot_sha256": source_snapshot_sha256(
                Path(__file__).resolve().parents[2]
            ),
            "binary_sha256": {
                "preprocess": sha256_file(preprocess),
                "hierarchy_contract": sha256_file(hierarchy_contract),
                "package_contract": sha256_file(package_contract),
                "full_fine_contract": sha256_file(full_fine_contract),
                "solver": sha256_file(solver),
            },
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_inventory": version_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
            ),
            "gpu_mapping": {"rank1": "0", "rank2": "0,2", "rank4": "0,1,2,3"},
            "meshes": "L0 16^3; L1/L2/L3 each 16^3 valid cells; 2:1; full fine 128^3",
            "timing_window": "10 warmup + 50 measured coarse steps",
            "peak_memory_definition": "AMReX The Arena max allocated MB per rank",
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
    }
    report_path = args.run_root / "result.json"
    physical_failures: list[str] = []

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    def preprocess_case(inputs: Path) -> None:
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
        log_path = args.run_root / f"preprocess-{inputs.stem}.log"
        with log_path.open("w") as output:
            subprocess.run(
                [str(preprocess), str(inputs)],
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=True,
            )

    def contract_command(
        inputs: Path, steps: int, ranks: int, extra: list[str] | None = None
    ) -> list[str]:
        return [
            args.mpirun,
            "-np",
            str(ranks),
            "python3",
            str(RANK_WRAPPER),
            str(hierarchy_contract),
            str(inputs),
            f"test.steps={steps}",
            *(extra or []),
        ]

    def single_command(
        inputs: Path,
        steps: int,
        extra: list[str] | None = None,
        ranks: int = 1,
    ) -> list[str]:
        return [
            args.mpirun,
            "-np",
            str(ranks),
            "python3",
            str(RANK_WRAPPER),
            str(full_fine_contract),
            str(inputs),
            f"test.steps={steps}",
            *(extra or []),
        ]

    def stream_hierarchy_macros(
        inputs: Path, steps: int, label: str, extra: list[str] | None = None
    ) -> list[list]:
        command = contract_command(
            inputs, steps, 1, [*(extra or []), "test.stream_macro=1"]
        )
        log_path = args.run_root / f"{label}-hierarchy-macros.log"
        code, log, raw = run_stream(
            command,
            "0",
            hierarchy_macro_bytes(),
            log_path,
            args.timeout,
            "LBM_REFINEMENT_MACRO_FIFO",
        )
        if code != 0 or not MACRO.search(log) or "HIERARCHY_LEVEL_PASS" not in log:
            raise RuntimeError(f"Hierarchy macro stream failed: {label}")
        return parse_macros(raw, (16, 32, 64, 128))

    def stream_single_macros(
        inputs: Path,
        cells: int,
        steps: int,
        label: str,
        extra: list[str] | None = None,
    ) -> list:
        command = single_command(inputs, steps, extra)
        log_path = args.run_root / f"{label}-single-macros.log"
        code, log, raw = run_stream(
            command,
            "0",
            macro_stream_bytes(cells, min(32, cells)),
            log_path,
            args.timeout,
            "LBM_REFINEMENT_MACRO_FIFO",
        )
        if (
            code != 0
            or FULL_FINE.findall(log) != [str(cells**3)]
            or "FULL_FINE_REFERENCE_PASS" not in log
        ):
            raise RuntimeError(f"Single-level macro stream failed: {label}")
        (macros,) = parse_macros(raw, (cells,))
        return macros

    try:
        with tempfile.TemporaryDirectory(prefix="lbm3d-four-level-") as temporary:
            temporary_path = Path(temporary)
            if args.thin_only:
                inputs = temporary_path / "thin.inputs"
                inputs.write_text(
                    hierarchy_input_text(
                        "uniform",
                        temporary_path / "thin-package",
                        layout="thin",
                        moving=True,
                        blocking_factor=1,
                    )
                )
                preprocess_case(inputs)
                field_bytes = (4096 + 512 + 512 + 8) * 19 * args.population_bytes
                report["evidence"]["meshes"] = (
                    "L0 16^3, L1/L2 8^3, L3 2^3 valid cells; "
                    "parent regions [6,9], [14,17], [30,30]"
                )
                report["physical_criteria"] = {
                    "composite_mass_and_momentum_relative_drift_max": 1e-8,
                    "active_population_positive_each_production_step": True,
                }
                report["thin_patch"]["cases"] = {}
                for steps in (0, 1, 2, 10):
                    reference: bytes | None = None
                    for ranks in (1, 2, 4):
                        label = f"step{steps}:rank{ranks}"
                        log_path = args.run_root / f"thin-{label.replace(':', '-')}.log"
                        code, log, raw = run_stream(
                            contract_command(
                                inputs, steps, ranks, ["test.stream_field=1"]
                            ),
                            gpu_map(ranks),
                            field_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        marker = THIN_FIELD.search(log)
                        checks = CHECK.findall(log)
                        if reference is None:
                            reference = raw
                        passed = (
                            code == 0
                            and marker is not None
                            and int(marker.group(1)) == field_bytes
                            and len(checks) == 1
                            and int(checks[0][0]) == ranks
                            and int(checks[0][1]) == steps
                            and float(checks[0][8]) < 1e-8
                            and float(checks[0][9]) < 1e-8
                            and raw == reference
                            and "HIERARCHY_LEVEL_PASS" in log
                        )
                        report["thin_patch"]["cases"][label] = {
                            "passed": passed,
                            "field_sha256": hashlib.sha256(raw).hexdigest(),
                            "bytes": len(raw),
                            "max_mass_drift": float(checks[0][8]) if checks else None,
                            "max_momentum_drift": float(checks[0][9])
                            if checks
                            else None,
                            "log": str(log_path),
                        }
                        save()
                        print(
                            f"thin {label}: {'passed' if passed else 'failed'}",
                            flush=True,
                        )
                        if not passed:
                            raise RuntimeError(f"Thin patch check failed: {label}")
                log_path = args.run_root / "thin-production-step10.log"
                production_command = [
                    args.mpirun,
                    "-np",
                    "1",
                    "python3",
                    str(RANK_WRAPPER),
                    str(solver),
                    str(inputs),
                    "max_step=10",
                    "lbm3d.metrics_interval=1",
                ]
                code, log = run_plain(production_command, "0", log_path, args.timeout)
                done = DONE.findall(log)
                report["thin_patch"]["production_positive"] = (
                    code == 0
                    and len(done) == 1
                    and done[0][3] == "10,20,40,80"
                    and "LBM_COMPOSITE_METRICS step=10 levels=4" in log
                )
                if not report["thin_patch"]["production_positive"]:
                    raise RuntimeError("Thin patch production positivity failed")
                report["physical_status"] = "not_run"
                report["structural_status"] = "passed"
                report["status"] = "passed"
                save()
                return
            packages: dict[str, Path] = {}
            for name, kind, layout, moving in (
                ("uniform", "uniform", "center", True),
                ("near_parent", "uniform", "near_parent", True),
                ("stationary", "uniform", "center", False),
                ("tgv", "tgv", "center", False),
            ):
                inputs = temporary_path / f"{name}.inputs"
                inputs.write_text(
                    hierarchy_input_text(
                        kind,
                        temporary_path / f"{name}-package",
                        layout=layout,
                        moving=moving,
                    )
                )
                preprocess_case(inputs)
                packages[name] = inputs
            version_match = re.search(
                r"AMReX \(([^)]+)\) initialized",
                (args.run_root / "preprocess-uniform.log").read_text(),
            )
            report["evidence"]["amrex_version"] = (
                version_match.group(1) if version_match else "unavailable"
            )
            save()

            partial_base_log = args.run_root / "partial-base-rejection.log"
            partial_base_code, partial_base_text = run_plain(
                contract_command(
                    packages["uniform"], 0, 1, ["test.reject_partial_base=1"]
                ),
                gpu_map(1),
                partial_base_log,
                args.timeout,
            )
            partial_base_passed = (
                partial_base_code != 0
                and (
                    "FixedHierarchyDriver requires level 0 grid boxes covering "
                    "the complete geometry domain"
                )
                in partial_base_text
            )
            report["package"]["partial_base_rejection"] = {
                "passed": partial_base_passed,
                "log": str(partial_base_log),
            }
            save()
            if not partial_base_passed:
                raise RuntimeError("Fixed hierarchy accepted a partial base domain")

            for label, option, expected in (
                (
                    "reject_refined_force",
                    "reject_refined_force=1",
                    "FixedHierarchyDriver requires zero uniform body force",
                ),
                (
                    "reject_child_guard",
                    "reject_child_guard=1",
                    "Fine coverage requires two valid parent cells",
                ),
                (
                    "reject_geometry_index",
                    "reject_geometry=index",
                    "Fixed 2:1 refinement requires the fine index domain",
                ),
                (
                    "reject_geometry_bounds",
                    "reject_geometry=bounds",
                    "Fixed 2:1 refinement requires the fine index domain",
                ),
            ):
                log_path = args.run_root / f"{label}.log"
                code, log = run_plain(
                    contract_command(packages["uniform"], 0, 1, [f"test.{option}"]),
                    gpu_map(1),
                    log_path,
                    args.timeout,
                )
                passed = code != 0 and expected in log and "LBM_STORAGE" not in log
                report["package"][label] = {
                    "passed": passed,
                    "log": str(log_path),
                }
                save()
                if not passed:
                    raise RuntimeError(f"Fixed hierarchy did not reject {label}")

            for name in ("uniform", "near_parent"):
                for ranks in (1, 2, 4):
                    key = f"{name}:rank{ranks}"
                    command = [
                        args.mpirun,
                        "-np",
                        str(ranks),
                        "python3",
                        str(RANK_WRAPPER),
                        str(package_contract),
                        str(packages[name]),
                    ]
                    log_path = args.run_root / f"package-{name}-rank{ranks}.log"
                    code, log = run_plain(
                        command, gpu_map(ranks), log_path, args.timeout
                    )
                    passed = (
                        code == 0
                        and f"REFINEMENT_PACKAGE_PASS ranks={ranks} levels=4" in log
                        and all(f"level{level}_cells=4096" in log for level in range(4))
                    )
                    report["package"][key] = {"passed": passed, "log": str(log_path)}
                    save()
                    print(
                        f"package {key}: {'passed' if passed else 'failed'}", flush=True
                    )
                    if not passed:
                        raise RuntimeError(f"Four-level package read failed: {key}")

            expected_field_bytes = 4 * 4096 * 19 * args.population_bytes
            contract_rank1: dict[tuple[str, int], tuple] = {}
            for name in ("uniform", "near_parent", "tgv"):
                steps_to_check = (0, 1, 2, 10, 100) if name == "tgv" else (0, 1, 2, 10)
                for steps in steps_to_check:
                    reference: bytes | None = None
                    for ranks in (1, 2, 4):
                        key = f"{name}:step{steps}:rank{ranks}"
                        command = contract_command(
                            packages[name], steps, ranks, ["test.stream_field=1"]
                        )
                        log_path = args.run_root / f"{key.replace(':', '-')}.log"
                        code, log, field = run_stream(
                            command,
                            gpu_map(ranks),
                            expected_field_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        marker = FIELD.findall(log)
                        metrics = CHECK.findall(log)
                        if reference is None:
                            reference = field
                            if metrics:
                                contract_rank1[name, steps] = metrics[0]
                        passed = (
                            code == 0
                            and marker == [str(expected_field_bytes)]
                            and len(metrics) == 1
                            and int(metrics[0][0]) == ranks
                            and int(metrics[0][1]) == steps
                            and field == reference
                            and "HIERARCHY_LEVEL_PASS" in log
                            and "finalized" in log
                        )
                        report["cases"][key] = {
                            "passed": passed,
                            "field_sha256": hashlib.sha256(field).hexdigest(),
                            "mass_drift": float(metrics[0][8]) if metrics else None,
                            "momentum_drift": float(metrics[0][9]) if metrics else None,
                            "log": str(log_path),
                        }
                        save()
                        print(f"{key}: {'passed' if passed else 'failed'}", flush=True)
                        if not passed:
                            raise RuntimeError(f"Four-level field check failed: {key}")

            for name in ("uniform", "near_parent", "tgv"):
                steps_to_check = (0, 1, 2, 10, 100) if name == "tgv" else (0, 1, 2, 10)
                for steps in steps_to_check:
                    command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(solver),
                        str(packages[name]),
                        f"max_step={steps}",
                        "lbm3d.metrics_interval=1",
                    ]
                    key = f"{name}:step{steps}"
                    log_path = args.run_root / f"production-{key.replace(':', '-')}.log"
                    code, log = run_plain(command, "0", log_path, args.timeout)
                    done = DONE.findall(log)
                    moments = PRODUCTION_METRICS.findall(log)
                    expected = contract_rank1[name, steps]
                    production_momentum = (
                        tuple(float(value) for value in moments[-1][2].split(","))
                        if moments
                        else ()
                    )
                    contract_momentum = tuple(
                        float(value) for value in expected[6].split(",")
                    )
                    same_moments = (
                        moments
                        and abs(float(moments[-1][1]) - float(expected[4]))
                        <= 1e-11 * max(1.0, abs(float(expected[4])))
                        and abs(float(moments[-1][3]) - float(expected[7]))
                        <= 1e-11 * max(1.0, abs(float(expected[7])))
                        and len(production_momentum) == 3
                        and all(
                            abs(actual - target) <= 1e-11 * max(1.0, abs(target))
                            for actual, target in zip(
                                production_momentum, contract_momentum
                            )
                        )
                    )
                    passed = (
                        code == 0
                        and len(done) == 1
                        and int(done[0][0]) == steps
                        and done[0][3]
                        == ",".join(str(steps * (1 << level)) for level in range(4))
                        and moments
                        and int(moments[-1][0]) == steps
                        and same_moments
                    )
                    report["production"][key] = {
                        "passed": bool(passed),
                        "level_steps": done[0][3] if done else None,
                        "moments_match_contract": bool(same_moments),
                        "log": str(log_path),
                    }
                    save()
                    print(
                        f"production {key}: {'passed' if passed else 'failed'}",
                        flush=True,
                    )
                    if not passed:
                        raise RuntimeError(f"Production V23 failed: {key}")

            report["structural_status"] = "passed"
            save()
            if args.structural_only:
                report["status"] = "passed"
                save()
                return

            reference_inputs: dict[str, Path] = {}
            baseline_inputs: dict[str, Path] = {}
            for kind in ("uniform", "tgv"):
                fine_inputs = temporary_path / f"{kind}-full-fine.inputs"
                fine_inputs.write_text(
                    single_level_input_text(
                        kind, 128, temporary_path / f"{kind}-full-fine-case"
                    )
                )
                preprocess_case(fine_inputs)
                reference_inputs[kind] = fine_inputs
                coarse_inputs = temporary_path / f"{kind}-coarse-baseline.inputs"
                coarse_inputs.write_text(
                    single_level_input_text(
                        kind, 16, temporary_path / f"{kind}-coarse-case"
                    )
                )
                preprocess_case(coarse_inputs)
                baseline_inputs[kind] = coarse_inputs

            tgv_levels = stream_hierarchy_macros(packages["tgv"], 10, "tgv")
            tgv_reference = stream_single_macros(
                reference_inputs["tgv"], 128, 80, "tgv-reference"
            )
            tgv_baseline = stream_single_macros(
                baseline_inputs["tgv"], 16, 10, "tgv-baseline"
            )
            tgv_comparison = compare_hierarchy(
                tgv_levels, tgv_baseline, tgv_reference, REGIONS["center"]
            )
            report["reference"]["tgv"] = tgv_comparison
            tgv_series = {
                "10": {
                    "global": tgv_comparison["global"],
                    "interface_density": {
                        str(level): compare_interface_density(
                            tgv_levels,
                            tgv_baseline,
                            tgv_reference,
                            REGIONS["center"],
                            level,
                        )
                        for level in (1, 2, 3)
                    },
                }
            }
            for coarse_steps in (0, 1, 2):
                levels = stream_hierarchy_macros(
                    packages["tgv"], coarse_steps, f"tgv-step{coarse_steps}"
                )
                full = stream_single_macros(
                    reference_inputs["tgv"],
                    128,
                    8 * coarse_steps,
                    f"tgv-step{coarse_steps}-reference",
                )
                baseline = stream_single_macros(
                    baseline_inputs["tgv"],
                    16,
                    coarse_steps,
                    f"tgv-step{coarse_steps}-baseline",
                )
                tgv_series[str(coarse_steps)] = {
                    "global": compare_hierarchy(
                        levels, baseline, full, REGIONS["center"]
                    )["global"],
                    "interface_density": {
                        str(level): compare_interface_density(
                            levels, baseline, full, REGIONS["center"], level
                        )
                        for level in (1, 2, 3)
                    },
                }
            for entry in tgv_series.values():
                if not all(math.isfinite(v) for v in entry["global"].values()):
                    raise RuntimeError("Nonfinite four-level TGV comparison")
            initial_error = tgv_series["0"]["global"]["density_rms"]
            report["reference"]["tgv_density_diagnostic"] = {
                "density_rms": tgv_comparison["global"]["density_rms"],
                "density_ratio_to_coarse": tgv_comparison["global"][
                    "density_ratio_to_coarse"
                ],
                "density_growth_from_initial": (
                    tgv_comparison["global"]["density_rms"] / initial_error
                    if initial_error > 0
                    else None
                ),
                "gating": False,
            }
            report["reference"]["tgv_time_series"] = tgv_series
            save()
            print(
                "TGV four-level reference: "
                f"density_ratio={tgv_comparison['global']['density_ratio_to_coarse']:.6g} "
                f"velocity_ratio={tgv_comparison['global']['velocity_ratio_to_coarse']:.6g}",
                flush=True,
            )
            if (
                tgv_comparison["global"]["velocity_ratio_to_coarse"] >= 1.2
                or tgv_comparison["global"]["velocity_rms"] > 0.002
                or abs(tgv_comparison["global"]["kinetic_relative_error"]) > 0.10
            ):
                physical_failures.append(
                    "Four-level TGV exceeds a global velocity or kinetic energy limit"
                )

            for interface_level in (1, 2, 3):
                lower, upper = REGIONS["center"][interface_level - 1]
                parent_width = 16 << (interface_level - 1)
                for location in ("face", "edge", "corner"):
                    extra = [
                        f"test.interface_level={interface_level}",
                        f"test.perturbation={location}",
                    ]
                    label = f"interface{interface_level}-{location}"
                    reference: bytes | None = None
                    for ranks in (1, 2, 4):
                        key = f"{label}:rank{ranks}"
                        command = contract_command(
                            packages["stationary"],
                            10,
                            ranks,
                            [*extra, "test.stream_field=1"],
                        )
                        log_path = args.run_root / f"{key.replace(':', '-')}.log"
                        code, log, field = run_stream(
                            command,
                            gpu_map(ranks),
                            expected_field_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        metrics = CHECK.findall(log)
                        if reference is None:
                            reference = field
                        passed = (
                            code == 0
                            and FIELD.findall(log) == [str(expected_field_bytes)]
                            and len(metrics) == 1
                            and field == reference
                            and "HIERARCHY_LEVEL_PASS" in log
                        )
                        report["cases"][key] = {
                            "passed": passed,
                            "field_sha256": hashlib.sha256(field).hexdigest(),
                            "mass_drift": float(metrics[0][8]) if metrics else None,
                            "momentum_drift": float(metrics[0][9]) if metrics else None,
                            "log": str(log_path),
                        }
                        save()
                        print(f"{key}: {'passed' if passed else 'failed'}", flush=True)
                        if not passed:
                            raise RuntimeError(f"Interface perturbation failed: {key}")
                    hierarchy_macros = stream_hierarchy_macros(
                        packages["stationary"], 10, label, extra
                    )
                    reference_extra = [
                        f"test.perturbation={location}",
                        f"test.reference_coarse_width={parent_width}",
                        f"test.reference_region_lo={lower}",
                        f"test.reference_region_hi={upper}",
                    ]
                    full_macros = stream_single_macros(
                        reference_inputs["uniform"],
                        128,
                        80,
                        f"{label}-reference",
                        reference_extra,
                    )
                    baseline_macros = stream_single_macros(
                        baseline_inputs["uniform"],
                        16,
                        10,
                        f"{label}-baseline",
                        reference_extra,
                    )
                    comparison = compare_hierarchy(
                        hierarchy_macros,
                        baseline_macros,
                        full_macros,
                        REGIONS["center"],
                        interface_level,
                    )
                    report["reference"][label] = comparison
                    save()
                    print(
                        f"{label} reference: child_interior_velocity_ratio="
                        f"{comparison['child_interior']['velocity_ratio_to_coarse']:.6g}",
                        flush=True,
                    )
                    if (
                        comparison["child_interior"]["velocity_ratio_to_coarse"] >= 0.9
                        or comparison["interface"]["velocity_ratio_to_coarse"] >= 0.9
                        or comparison["interface"]["density_ratio_to_coarse"] >= 0.9
                    ):
                        physical_failures.append(
                            f"{label} child interior or interface error does not "
                            "improve over the coarse baseline"
                        )

            for ranks in (1, 2, 4):
                command = contract_command(
                    packages["tgv"], 60, ranks, ["test.measure_timing=1"]
                )
                key = f"rank{ranks}"
                log_path = args.run_root / f"timing-{key}.log"
                code, log = run_plain(command, gpu_map(ranks), log_path, args.timeout)
                timing = TIMING.search(log)
                arena = ARENA.search(log)
                passed = code == 0 and timing is not None and arena is not None
                report["timing"][key] = {
                    "passed": passed,
                    "seconds_per_coarse_step": (
                        float(timing.group(2)) if timing else None
                    ),
                    "arena_allocated_max_mb": int(arena.group(2)) if arena else None,
                    "log": str(log_path),
                }
                save()
                print(f"timing {key}: {'passed' if passed else 'failed'}", flush=True)
                if not passed:
                    raise RuntimeError(f"Hierarchy timing failed: {key}")
                full_command = single_command(
                    reference_inputs["tgv"],
                    480,
                    ["test.measure_timing=1", "test.timing_refinement_factor=8"],
                    ranks=ranks,
                )
                full_log_path = args.run_root / f"full-fine-timing-{key}.log"
                full_code, full_log = run_plain(
                    full_command, gpu_map(ranks), full_log_path, args.timeout
                )
                full_timing = FULL_FINE_TIMING.search(full_log)
                full_arena = ARENA.search(full_log)
                full_passed = (
                    full_code == 0
                    and full_timing is not None
                    and full_arena is not None
                )
                report["timing"][f"full_fine:{key}"] = {
                    "passed": full_passed,
                    "seconds_per_coarse_equivalent": (
                        float(full_timing.group(2)) if full_timing else None
                    ),
                    "arena_allocated_max_mb": (
                        int(full_arena.group(2)) if full_arena else None
                    ),
                    "log": str(full_log_path),
                }
                if full_passed:
                    report["timing"][key]["ratio_to_full_fine_time"] = float(
                        timing.group(2)
                    ) / float(full_timing.group(2))
                    report["timing"][key]["ratio_to_full_fine_arena"] = int(
                        arena.group(2)
                    ) / int(full_arena.group(2))
                save()
                print(
                    f"full-fine timing {key}: {'passed' if full_passed else 'failed'}",
                    flush=True,
                )
                if not full_passed:
                    raise RuntimeError(f"Four-level full-fine timing failed: {key}")

        report["physical_failures"] = physical_failures
        report["physical_status"] = "failed" if physical_failures else "passed"
        if physical_failures:
            raise RuntimeError("; ".join(physical_failures))
        report["status"] = "passed"
        save()
    except (
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        report["status"] = "failed"
        if report["structural_status"] == "running":
            report["structural_status"] = "failed"
        if physical_failures:
            report["physical_status"] = "failed"
        report["error"] = str(error)
        save()
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
