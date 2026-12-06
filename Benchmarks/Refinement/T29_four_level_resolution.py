"""Compare four-level interface density errors at fixed physical times."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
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
from T28_four_level import (
    ARENA,
    CHECK,
    FULL_FINE_TIMING,
    REGIONS,
    TIMING,
    gpu_map,
    hierarchy_input_text,
    macro_stream_bytes,
    single_level_input_text,
)


COARSE_CELLS = 32
FULL_FINE_CELLS = 256
REGIONS_32 = tuple(
    (lower * 2, (upper + 1) * 2 - 1) for lower, upper in REGIONS["center"]
)
OLD_TO_NEW_STEPS = {0: 0, 1: 2, 2: 4, 10: 20}
HIERARCHY_MARKER = re.compile(
    r"^HIERARCHY_MACRO_STREAM levels=4 "
    r"cells=32768,32768,32768,32768$",
    re.M,
)
SINGLE_MARKER = re.compile(
    r"^REFINEMENT_MACRO_STREAM coarse_cells=(\d+) fine_cells=0$", re.M
)


def compare_density(
    levels: list[list], baseline: list, reference: list
) -> dict[str, dict[str, float]]:
    """Compare composite and coarse density on the same 256-cubed cells."""
    width = FULL_FINE_CELLS
    finest_per_coarse = 8
    interface_band = 8  # Two dimensionless length units at finest dx=0.25.
    level_at_axis = [0] * width
    finest_regions = []
    for level, (lower, upper) in enumerate(REGIONS_32, start=1):
        factor = finest_per_coarse >> (level - 1)
        finest_regions.append((lower * factor, (upper + 1) * factor - 1))
    for coordinate in range(width):
        for level, (lower, upper) in enumerate(finest_regions, start=1):
            if lower <= coordinate <= upper:
                level_at_axis[coordinate] = level
            else:
                break

    counts = [0, 0, 0, 0]
    refined_squared = [0.0, 0.0, 0.0, 0.0]
    coarse_squared = [0.0, 0.0, 0.0, 0.0]
    level_density = [macros[0] for macros in levels]
    coarse_density = baseline[0]
    reference_density = reference[0]
    for z in range(width):
        z_level = level_at_axis[z]
        z_coarse = (z // finest_per_coarse) * COARSE_CELLS * COARSE_CELLS
        z_reference = z * width * width
        for y in range(width):
            zy_level = min(z_level, level_at_axis[y])
            zy_coarse = z_coarse + (y // finest_per_coarse) * COARSE_CELLS
            zy_reference = z_reference + y * width
            for x in range(width):
                active_level = min(zy_level, level_at_axis[x])
                factor = finest_per_coarse >> active_level
                level_width = COARSE_CELLS << active_level
                level_index = (
                    z // factor * level_width + y // factor
                ) * level_width + x // factor
                reference_rho = reference_density[zy_reference + x]
                refined_error = level_density[active_level][level_index] - reference_rho
                coarse_error = (
                    coarse_density[zy_coarse + x // finest_per_coarse] - reference_rho
                )
                refined_error2 = refined_error * refined_error
                coarse_error2 = coarse_error * coarse_error
                counts[0] += 1
                refined_squared[0] += refined_error2
                coarse_squared[0] += coarse_error2
                for interface, (lower, upper) in enumerate(finest_regions, start=1):
                    if not (
                        lower - interface_band <= x <= upper + interface_band
                        and lower - interface_band <= y <= upper + interface_band
                        and lower - interface_band <= z <= upper + interface_band
                    ):
                        continue
                    inside = (
                        lower <= x <= upper
                        and lower <= y <= upper
                        and lower <= z <= upper
                    )
                    if (
                        inside
                        and min(
                            x - lower,
                            upper - x,
                            y - lower,
                            upper - y,
                            z - lower,
                            upper - z,
                        )
                        >= interface_band
                    ):
                        continue
                    counts[interface] += 1
                    refined_squared[interface] += refined_error2
                    coarse_squared[interface] += coarse_error2

    result = {}
    for index, label in enumerate(("global", "interface1", "interface2", "interface3")):
        refined_rms = math.sqrt(refined_squared[index] / counts[index])
        coarse_rms = math.sqrt(coarse_squared[index] / counts[index])
        result[label] = {
            "cells": counts[index],
            "density_rms": refined_rms,
            "coarse_density_rms": coarse_rms,
            "density_ratio_to_coarse": refined_rms / coarse_rms,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("hierarchy_contract", type=Path)
    parser.add_argument("full_fine_contract", type=Path)
    parser.add_argument("coarse16_report", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--git-commit")
    parser.add_argument("--dirty-diff-sha256")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    hierarchy_contract = args.hierarchy_contract.resolve(strict=True)
    full_fine_contract = args.full_fine_contract.resolve(strict=True)
    coarse16_report = args.coarse16_report.resolve(strict=True)
    previous = json.loads(coarse16_report.read_text())
    previous_series = previous["reference"]["tgv_time_series"]
    old_binaries = previous["evidence"]["binary_sha256"]
    for label, binary in (
        ("preprocess", preprocess),
        ("hierarchy_contract", hierarchy_contract),
        ("full_fine_contract", full_fine_contract),
    ):
        if old_binaries[label] != sha256_file(binary):
            raise ValueError(f"T29 and T28 use different {label} binaries")
    args.run_root.mkdir(parents=True, exist_ok=False)
    result_path = args.run_root / "result.json"
    result: dict = {
        "status": "running",
        "purpose": (
            "Same physical time 10+50 coarse-step pure advance timing"
            if args.timing_only
            else "Spatial-resolution diagnostic; not a standalone acceptance gate"
        ),
        "physical_domain": "[0,64]^3",
        "nu": 0.06,
        "old_coarse_cells": 16,
        "new_coarse_cells": COARSE_CELLS,
        "old_full_fine_cells": 128,
        "new_full_fine_cells": FULL_FINE_CELLS,
        "physical_times": [0, 4, 8, 40],
        "interface_band_physical_width": 2.0,
        "run_time_definition": "Wall time including initialization and FIFO transfer",
        "pure_timing_window": "10+50 coarse steps; full fine 80+400 finest steps",
        "peak_memory_definition": "AMReX The Arena max allocated MB on one rank",
        "time_series": {},
        "timing": {},
        "runs": {},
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
                "full_fine_contract": sha256_file(full_fine_contract),
            },
            "coarse16_report": str(coarse16_report),
            "coarse16_source_snapshot_sha256": previous["evidence"][
                "source_snapshot_sha256"
            ],
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_inventory": version_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
            ),
            "gpu_mapping": {"rank1": "0"},
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
    }

    def save() -> None:
        result_path.write_text(json.dumps(result, indent=2) + "\n")

    def preprocess_case(inputs: Path) -> None:
        log_path = args.run_root / f"preprocess-{inputs.stem}.log"
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
        with log_path.open("w") as output:
            subprocess.run(
                [str(preprocess), str(inputs)],
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=args.timeout,
                check=True,
            )

    def stream(
        binary: Path, inputs: Path, steps: int, expected_bytes: int, label: str
    ) -> bytes:
        log_path = args.run_root / f"{label}.log"
        command = [
            args.mpirun,
            "-np",
            "1",
            "python3",
            str(RANK_WRAPPER),
            str(binary),
            str(inputs),
            f"test.steps={steps}",
            "test.stream_macro=1",
        ]
        start = time.perf_counter()
        code, log, raw = run_stream(
            command,
            "0",
            expected_bytes,
            log_path,
            args.timeout,
            "LBM_REFINEMENT_MACRO_FIFO",
        )
        arena = ARENA.search(log)
        result["runs"][label] = {
            "elapsed_seconds": time.perf_counter() - start,
            "arena_allocated_max_mb": int(arena.group(2)) if arena else None,
            "log": str(log_path),
        }
        if binary == hierarchy_contract:
            checks = CHECK.findall(log)
            if len(checks) != 1 or int(checks[0][1]) != steps:
                raise RuntimeError(f"Missing hierarchy conservation check: {label}")
            result["runs"][label].update(
                max_mass_drift=float(checks[0][8]),
                max_momentum_drift=float(checks[0][9]),
            )
        save()
        if arena is None:
            raise RuntimeError(f"Missing Arena peak allocation: {label}")
        marker = (
            HIERARCHY_MARKER.search(log)
            if binary == hierarchy_contract
            else SINGLE_MARKER.search(log)
        )
        passed = (
            code == 0
            and marker
            and (
                "HIERARCHY_LEVEL_PASS" in log
                if binary == hierarchy_contract
                else "FULL_FINE_REFERENCE_PASS" in log
            )
        )
        if not passed:
            raise RuntimeError(f"Macro stream failed: {label}; see {log_path}")
        return raw

    try:
        with tempfile.TemporaryDirectory(
            prefix="lbm3d-refinement-resolution-"
        ) as temporary:
            temporary_path = Path(temporary)
            hierarchy_inputs = temporary_path / "hierarchy32.inputs"
            coarse_inputs = temporary_path / "coarse32.inputs"
            full_inputs = temporary_path / "fullfine256.inputs"
            hierarchy_inputs.write_text(
                hierarchy_input_text(
                    "tgv",
                    temporary_path / "hierarchy32-package",
                    coarse_cells=COARSE_CELLS,
                )
            )
            coarse_inputs.write_text(
                single_level_input_text(
                    "tgv", COARSE_CELLS, temporary_path / "coarse32-package"
                )
            )
            full_inputs.write_text(
                single_level_input_text(
                    "tgv", FULL_FINE_CELLS, temporary_path / "fullfine256-package"
                )
            )
            for inputs in (hierarchy_inputs, coarse_inputs, full_inputs):
                preprocess_case(inputs)
                print(f"preprocessed {inputs.stem}", flush=True)

            if args.timing_only:
                for ranks in (1, 2, 4):
                    mapping = gpu_map(ranks)
                    timing_commands = (
                        (
                            "hierarchy",
                            hierarchy_contract,
                            hierarchy_inputs,
                            60,
                            ["test.measure_timing=1"],
                            TIMING,
                        ),
                        (
                            "full_fine",
                            full_fine_contract,
                            full_inputs,
                            480,
                            [
                                "test.measure_timing=1",
                                "test.timing_refinement_factor=8",
                            ],
                            FULL_FINE_TIMING,
                        ),
                    )
                    for label, binary, inputs, steps, extra, pattern in timing_commands:
                        command = [
                            args.mpirun,
                            "-np",
                            str(ranks),
                            "python3",
                            str(RANK_WRAPPER),
                            str(binary),
                            str(inputs),
                            f"test.steps={steps}",
                            *extra,
                        ]
                        log_path = args.run_root / f"timing-{label}-rank{ranks}.log"
                        code, log = run_plain(command, mapping, log_path, args.timeout)
                        match = pattern.search(log)
                        arena = ARENA.search(log)
                        if code != 0 or match is None or arena is None:
                            raise RuntimeError(f"Timing failed: {label} rank{ranks}")
                        result["timing"][f"{label}:rank{ranks}"] = {
                            "seconds_per_coarse_equivalent": float(match.group(2)),
                            "arena_allocated_max_mb": int(arena.group(2)),
                            "log": str(log_path),
                        }
                        save()
                        print(
                            f"timing {label} rank{ranks}: "
                            f"{float(match.group(2)):.9g} s/coarse",
                            flush=True,
                        )
                    hierarchy = result["timing"][f"hierarchy:rank{ranks}"]
                    full_fine = result["timing"][f"full_fine:rank{ranks}"]
                    hierarchy["ratio_to_full_fine_time"] = (
                        hierarchy["seconds_per_coarse_equivalent"]
                        / full_fine["seconds_per_coarse_equivalent"]
                    )
                    hierarchy["ratio_to_full_fine_arena"] = (
                        hierarchy["arena_allocated_max_mb"]
                        / full_fine["arena_allocated_max_mb"]
                    )
                    save()
                result["status"] = "diagnostic_complete"
                save()
                return

            hierarchy_bytes = 4 * (4 + 24 * 8 + COARSE_CELLS**3 * 4 * 8)
            for old_steps, new_steps in OLD_TO_NEW_STEPS.items():
                hierarchy_raw = stream(
                    hierarchy_contract,
                    hierarchy_inputs,
                    new_steps,
                    hierarchy_bytes,
                    f"hierarchy32-step{new_steps}",
                )
                levels = parse_macros(hierarchy_raw, (32, 64, 128, 256))
                del hierarchy_raw
                coarse_raw = stream(
                    full_fine_contract,
                    coarse_inputs,
                    new_steps,
                    macro_stream_bytes(COARSE_CELLS, COARSE_CELLS),
                    f"coarse32-step{new_steps}",
                )
                (coarse,) = parse_macros(coarse_raw, (COARSE_CELLS,))
                del coarse_raw
                full_steps = 8 * new_steps
                full_raw = stream(
                    full_fine_contract,
                    full_inputs,
                    full_steps,
                    macro_stream_bytes(FULL_FINE_CELLS, 32),
                    f"fullfine256-step{full_steps}",
                )
                (full,) = parse_macros(full_raw, (FULL_FINE_CELLS,))
                del full_raw
                new_metrics = compare_density(levels, coarse, full)
                del levels, coarse, full
                old_metrics = previous_series[str(old_steps)]
                ratios = {}
                for label, new in new_metrics.items():
                    old = (
                        old_metrics["global"]
                        if label == "global"
                        else old_metrics["interface_density"][label[-1]]
                    )
                    ratios[label] = {
                        "refined_error_ratio_new_to_old": new["density_rms"]
                        / old["density_rms"],
                        "coarse_error_ratio_new_to_old": new["coarse_density_rms"]
                        / old["baseline_density_rms"],
                    }
                result["time_series"][str(4 * old_steps)] = {
                    "old_coarse_steps": old_steps,
                    "new_coarse_steps": new_steps,
                    "new_full_fine_steps": full_steps,
                    "new_metrics": new_metrics,
                    "resolution_ratios": ratios,
                }
                save()
                print(
                    f"t={4 * old_steps}: density={new_metrics['global']['density_rms']:.9g}, "
                    f"coarse={new_metrics['global']['coarse_density_rms']:.9g}, "
                    f"new/old={ratios['global']['refined_error_ratio_new_to_old']:.6g}",
                    flush=True,
                )
        result["status"] = "diagnostic_complete"
        save()
    except (
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as error:
        result["status"] = "failed"
        result["error"] = str(error)
        save()
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
