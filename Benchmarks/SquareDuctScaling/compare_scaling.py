"""Compare 10+50 T16 reports using measured step times and actual mappings."""

import argparse
import json
import math
import re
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


def check_device_placement(mode, name):
    # Equal tables alone cannot show that every rank used a distinct GPU.
    placement = mode.get("device_placement")
    for ranks in (1, 2, 4):
        devices = placement.get(str(ranks)) if isinstance(placement, dict) else None
        if not isinstance(devices, list) or len(devices) != ranks:
            raise ValueError(f"{name} requires device_placement for {ranks} GPUs")
        seen = set()
        for rank, device in enumerate(devices):
            host = device.get("host") if isinstance(device, dict) else None
            uuid = device.get("uuid") if isinstance(device, dict) else None
            if (
                not isinstance(host, str)
                or not host.strip()
                or not isinstance(uuid, str)
                or not re.fullmatch(r"[0-9a-f]{32}", uuid)
                or uuid in seen
            ):
                raise ValueError(
                    f"{name} invalid device_placement for {ranks} GPUs at rank {rank}: "
                    "expected host and unique GPU UUID"
                )
            seen.add(uuid)


def compare(
    before, after, *, compare_mpi=False, compare_model=False, inspect_only=False
):
    if compare_model and not inspect_only:
        raise ValueError("--compare-model requires --inspect-only for legacy reports")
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
    # Only archived reports predate the explicit model pair. Never infer a
    # missing half of the pair or compare modern runs as legacy model trials.
    for report in (before, after):
        if not inspect_only or any(
            key in report for key in ("turbulence_model", "wall_model", "mpirun")
        ):
            if compare_model:
                raise ValueError("--compare-model is only for legacy T16 reports")
            if report.get("turbulence_model") != "laminar":
                raise ValueError("T16 requires turbulence_model=laminar")
            if report.get("wall_model") != "resolved":
                raise ValueError("T16 requires wall_model=resolved")
        if not inspect_only:
            launcher = report.get("mpirun")
            if not isinstance(launcher, str) or not launcher.strip():
                raise ValueError("T16 requires mpirun")
            if not isinstance(report.get("rank_options"), dict):
                raise ValueError("T16 requires rank_options")
    models = [report.get("smagorinsky_cs") for report in (before, after)]
    if compare_model:
        if compare_mpi or models[0] == models[1]:
            raise ValueError("vary only the turbulence model")
        if not before.get("solver_sha256") or before["solver_sha256"] != after.get(
            "solver_sha256"
        ):
            raise ValueError("model comparison requires identical solver_sha256")
    elif models[0] != models[1]:
        raise ValueError("different turbulence models")
    elif models[0] is not None:
        raise ValueError("T16 requires turbulence_model=laminar")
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
    for key in ("mpirun", "rank_options"):
        if before.get(key) != after.get(key):
            raise ValueError(f"different {key}")
    if not before["modes"] or before["modes"].keys() != after["modes"].keys():
        raise ValueError("different or missing scaling modes")
    result = []
    for name, old in before["modes"].items():
        new = after["modes"][name]
        for mode in (old, new):
            if not inspect_only or "device_placement" in mode:
                check_device_placement(mode, name)
        if old.get("device_placement") != new.get("device_placement"):
            raise ValueError(f"{name} has different device_placement")
        if compare_model:
            if not old.get("common_run_sha256") or old["common_run_sha256"] != new.get(
                "common_run_sha256"
            ):
                raise ValueError("different common run inputs")
            for rank in ("1", "2", "4"):
                if (
                    old["input_sha256"][rank]["preprocess.inputs"]
                    != new["input_sha256"][rank]["preprocess.inputs"]
                ):
                    raise ValueError("different preprocessor inputs")
        elif old["input_sha256"] != new["input_sha256"]:
            raise ValueError("different input_sha256")
        for key in (
            "grid_size",
            "strong_y_factor",
            "max_grid_size",
            "max_grid_size_xz",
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
            if compare_model:
                row["before_cs"], row["after_cs"] = models
            if ranks > 1:
                factor = ranks if name == "strong" else 1
                for label, mode, measured in (
                    ("before", old, base),
                    ("after", new, current),
                ):
                    ideal = median(step_times(mode, 1)) / factor
                    row[f"{label}_efficiency"] = ideal / measured
                    row[f"{label}_excess_ms"] = (measured - ideal) * 1000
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
        "--compare-model",
        action="store_true",
        help="inspect legacy model trials with --inspect-only",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="replay timings without certifying performance, including archived reports",
    )
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in (args.before, args.after)]
    rows = compare(
        *reports,
        compare_mpi=args.compare_mpi,
        compare_model=args.compare_model,
        inspect_only=args.inspect_only,
    )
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
