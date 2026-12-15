"""Find the largest verified cubic TGV grid in a bounded one-GPU sweep.

Each grid uses the existing 10-step pilot and a fresh >=100-step run. A
failed grid brackets the preceding passing grid only for the requested step
size, binary, GPU, and available memory. No full fields are written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
from pathlib import Path

import T02_capacity_gate as capacity


def gpu_snapshot(index: int) -> dict:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,uuid",
            "--format=csv,noheader,nounits",
            "-i",
            str(index),
        ],
        text=True,
    )
    name, total, used, uuid = (part.strip() for part in output.strip().split(",", 3))
    return {
        "index": index,
        "name": name,
        "memory_total_mib": int(total),
        "memory_used_mib": int(used),
        "uuid": uuid,
    }


def save(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="lbm3d_solver_contract")
    parser.add_argument("--preprocess", type=Path, required=True, help="lbm3d_preprocess_contract")
    parser.add_argument(
        "case_dir", type=Path, help="directory containing make_inputs.py"
    )
    parser.add_argument(
        "run_root", type=Path, help="new directory for logs and capacity_search.json"
    )
    parser.add_argument("--min-n", type=int, default=536)
    parser.add_argument("--max-n", type=int, required=True)
    parser.add_argument("--step-n", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--f-bytes", type=int, choices=(4, 8), default=4)
    parser.add_argument("--max-grid-size", type=int, default=64)
    parser.add_argument(
        "--arena-init-size",
        type=int,
        default=0,
        help="AMReX initial GPU arena size in bytes; use 0 for capacity search",
    )
    parser.add_argument(
        "--max-gpu-used-mib",
        type=int,
        default=1024,
        help="stop if another process occupies more GPU memory",
    )
    parser.add_argument("--mass-rel-tol", type=float, default=1.0e-8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if (
        args.min_n < 8
        or args.min_n % 8
        or args.max_n < args.min_n
        or args.max_n % 8
        or args.step_n < 8
        or args.step_n % 8
        or (args.max_n - args.min_n) % args.step_n
        or args.steps < 100
        or args.gpu_index < 0
        or args.max_gpu_used_mib < 0
        or args.max_grid_size < 8
        or args.max_grid_size % 8
        or (args.arena_init_size is not None and args.arena_init_size < 0)
        or not math.isfinite(args.mass_rel_tol)
        or args.mass_rel_tol <= 0
    ):
        parser.error(
            "use multiples of 8, max-n >= min-n, steps >= 100, "
            "and a positive mass tolerance"
        )

    grids = list(range(args.min_n, args.max_n + 1, args.step_n))
    plan = {
        "grids": grids,
        "cells": [n**3 for n in grids],
        "pilot_steps": 10,
        "sustained_steps": args.steps,
        "gpu_index": args.gpu_index,
        "distribution_bytes": args.f_bytes,
        "max_grid_size": args.max_grid_size,
        "arena_init_size": args.arena_init_size,
        "max_gpu_used_mib": args.max_gpu_used_mib,
        "mass_relative_tolerance": args.mass_rel_tol,
    }
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return

    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    case_dir = args.case_dir.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error("binary must be an executable file")
    if not (case_dir / "make_inputs.py").is_file():
        parser.error("case_dir must contain make_inputs.py")
    run_root = args.run_root.resolve()
    if run_root.exists():
        parser.error(f"run_root already exists: {run_root}")
    run_root.mkdir(parents=True)
    report_path = run_root / "capacity_search.json"
    binary_hash = capacity.sha256(binary)
    report = {
        "schema_version": 1,
        "plan": plan,
        "binary": str(binary),
        "binary_sha256": binary_hash,
        "preprocess_sha256": capacity.sha256(preprocess),
        "input_generator_sha256": capacity.sha256(case_dir / "make_inputs.py"),
        "host": platform.node(),
        "gpu": gpu_snapshot(args.gpu_index),
        "largest_verified_n": None,
        "largest_verified_cells": None,
        "first_unverified_n": None,
        "runs": [],
        "status": "running",
    }
    save(report_path, report)

    for n in grids:
        run_dir = run_root / f"n{n}"
        run_dir.mkdir()
        candidate = {"n": n, "cells": n**3, "stages": [], "status": "running"}
        report["runs"].append(candidate)
        for stage, steps in (("pilot", 10), ("sustained", args.steps)):
            gpu = gpu_snapshot(args.gpu_index)
            if (
                gpu["uuid"] != report["gpu"]["uuid"]
                or gpu["memory_used_mib"] > args.max_gpu_used_mib
            ):
                candidate["status"] = "not_run"
                candidate["reason"] = "GPU identity changed or GPU is occupied"
                candidate["gpu_before"] = gpu
                report["status"] = "interrupted"
                save(report_path, report)
                print(f"stopped: {candidate['reason']}; report={report_path}")
                raise SystemExit(2)
            print(f"n={n} {stage}: {steps} steps", flush=True)
            try:
                result = capacity.run_stage(
                    binary,
                    preprocess,
                    case_dir,
                    run_dir,
                    stage,
                    n,
                    steps,
                    args.gpu_index,
                    binary_hash,
                    args.mass_rel_tol,
                    args.f_bytes,
                    args.max_grid_size,
                    args.arena_init_size,
                )
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                candidate["status"] = "incomplete"
                candidate["reason"] = str(error)
                break
            candidate["stages"].append(result)
            save(report_path, report)
            print(
                f"  {result['status']}; peak={result['gpu_peak_mib']} MiB", flush=True
            )
            if result["status"] != "passed":
                candidate["status"] = result["status"]
                break
        else:
            candidate["status"] = "passed"
            report["largest_verified_n"] = n
            report["largest_verified_cells"] = n**3
        if candidate["status"] != "passed":
            report["first_unverified_n"] = n
            report["status"] = (
                "bracketed"
                if report["largest_verified_n"] is not None
                else "no_passing_grid"
            )
            save(report_path, report)
            break
        save(report_path, report)
    else:
        report["status"] = "range_exhausted"
        save(report_path, report)

    print(
        f"largest verified: {report['largest_verified_n']}^3; "
        f"status={report['status']}; report={report_path}",
        flush=True,
    )
    if report["largest_verified_n"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
