"""Compare 10+50 T16 reports using measured step times and actual mappings."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .T16_square_duct_scaling import performance_eligible
else:
    from T16_square_duct_scaling import performance_eligible


def step_times(mode, ranks):
    runs = [run for run in mode["runs"] if run["gpus"] == ranks]
    if sorted(run["repeat"] for run in runs) != [1, 2, 3]:
        raise ValueError(f"expected three repeats for {ranks} GPUs")
    times = [run["sec_per_step"] for run in runs]
    if any(not math.isfinite(value) or value <= 0 for value in times):
        raise ValueError("invalid step time")
    return times


def compare(before, after, *, compare_mpi=False, inspect_only=False):
    for report in (before, after):
        if (
            report["status"] != "passed"
            or report["warmup_steps"] != 10
            or report["timed_steps"] != 50
            or report["repeats"] != 3
        ):
            raise ValueError("expected passed T16 reports with three 10+50 windows")
        if not inspect_only and (
            report.get("performance_eligible") is not True
            or not performance_eligible(report)
        ):
            raise ValueError(
                "T16 performance comparison requires confirmed exclusive resources "
                "and isolation evidence. Use --inspect-only for diagnostic replay."
            )
        # Older release reports predate both fields. Only allow those in
        # diagnostic replay, and never accept an incomplete or active model.
        if not inspect_only or "turbulence_model" in report or "wall_model" in report:
            if (report.get("turbulence_model"), report.get("wall_model")) != (
                "laminar",
                "resolved",
            ):
                raise ValueError("T16 requires laminar flow and resolved walls")
        if report.get("smagorinsky_cs") is not None:
            raise ValueError("T16 requires laminar flow and resolved walls")
    if compare_mpi:
        if not before.get("solver_sha256") or before["solver_sha256"] != after.get(
            "solver_sha256"
        ):
            raise ValueError("MPI comparison requires identical solver_sha256")
        if before["mpi_options"] == after["mpi_options"]:
            raise ValueError("MPI comparison requires different mpi_options")
    elif before["mpi_options"] != after["mpi_options"]:
        raise ValueError("different mpi_options")
    for key in ("gpu_maps", "preprocess_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"different {key}")
    if not before["modes"] or before["modes"].keys() != after["modes"].keys():
        raise ValueError("different or missing scaling modes")
    result = []
    for name, old in before["modes"].items():
        new = after["modes"][name]
        for key in (
            "grid_size",
            "strong_y_factor",
            "max_grid_size",
            "max_grid_size_xz",
            "input_sha256",
            "y_slab_owners",
        ):
            if old[key] != new[key]:
                raise ValueError(f"{name} has different {key}")
        for ranks in (1, 2, 4):
            a, b = step_times(old, ranks), step_times(new, ranks)
            base, current = median(a), median(b)
            row = {
                "grid": old["grid_size"],
                "mode": name,
                "gpus": ranks,
                "before_ms": base * 1000,
                "after_ms": current * 1000,
                "saved_percent": 100 * (1 - current / base),
                "ranges_overlap": max(min(a), min(b)) <= min(max(a), max(b)),
            }
            if ranks > 1:
                factor = ranks if name == "strong" else 1
                row["before_efficiency"] = median(step_times(old, 1)) / (factor * base)
                row["after_efficiency"] = median(step_times(new, 1)) / (
                    factor * current
                )
            if inspect_only:
                row["performance_eligible"] = False
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--compare-mpi",
        action="store_true",
        help="vary MPI launch options with identical solver and preprocessor binaries",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="replay timings without certifying performance, including archived reports",
    )
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in (args.before, args.after)]
    rows = compare(*reports, compare_mpi=args.compare_mpi, inspect_only=args.inspect_only)
    if args.compare_mpi:
        print(
            json.dumps(
                {
                    "solver_sha256": reports[0]["solver_sha256"],
                    "before_mpi_options": reports[0]["mpi_options"],
                    "after_mpi_options": reports[1]["mpi_options"],
                    "rows": rows,
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
