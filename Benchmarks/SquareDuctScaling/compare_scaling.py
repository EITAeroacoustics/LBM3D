"""Compare 10+20 T16 reports using measured step times and actual mappings."""

import argparse
import json
import re
import shlex
from pathlib import Path
from statistics import median

if __package__:
    from . import T16_square_duct_scaling as t16
else:
    import T16_square_duct_scaling as t16


def duct_length(mode, name, ranks):
    return mode["grid_size"] * (mode["strong_y_factor"] if name == "strong" else ranks)


def check_windows(mode, name, steps=20):
    runs = mode["runs"]
    expected = [
        (ranks, repeat)
        for repeat, order in enumerate(t16.RUN_ORDER, 1)
        for ranks in order
    ]
    if [(r["gpus"], r["repeat"]) for r in runs] != expected:
        raise ValueError(f"{name} requires three interleaved repeats")
    if any(
        not t16.valid_step_time(r.get("elapsed_max_s"), r.get("sec_per_step"), steps)
        for r in runs
    ):
        raise ValueError(f"{name} invalid step time or elapsed time")
    if mode.get("summary") != t16.timing_summary(runs, name):
        raise ValueError(f"{name} summary disagrees with measured windows")
    grid = mode["grid_size"]
    if mode["cells_per_gpu_at_four_ranks"] * 4 != grid**2 * duct_length(mode, name, 4):
        raise ValueError(f"{name} inconsistent four-rank cell count")
    for ranks in t16.RANKS:
        if sorted(mode["y_slab_owners"][str(ranks)]) != list(range(ranks)):
            raise ValueError(f"{name} invalid y_slab_owners for {ranks} GPUs")
        # Each rank owns a complete slab. Count each x/z corner just once.
        length = duct_length(mode, name, ranks)
        walls = mode["reflecting_work"][str(ranks)]["per_rank"]
        if len(walls) != ranks or any(
            row["cells"] * ranks != (4 * grid - 4) * length for row in walls
        ):
            raise ValueError(f"{name} inconsistent reflecting cells for {ranks} GPUs")


def step_times(mode, ranks):
    return [run["sec_per_step"] for run in mode["runs"] if run["gpus"] == ranks]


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


def check_workstation(report):
    """Require the release profile even if both runs used the same wrong launcher."""
    profile = json.loads((t16.HERE / "workstation.json").read_text())
    if report.get("bind_local_core", False) != profile.get("bind_local_core", False):
        raise ValueError("workstation CPU binding mismatch")
    for key in ("mpirun", "mpi_options", "rank_options", "gpu_maps"):
        if report.get(key) != profile[key]:
            raise ValueError(f"workstation.json mismatch: {key}")

    modes = report["modes"]
    if set(modes) != {"strong", "weak"} or (
        modes["strong"]["grid_size"] != modes["weak"]["grid_size"]
    ):
        raise ValueError("workstation comparison needs both modes at the same grid")

    # The four-rank run identifies each local GPU. Smaller launches must reuse
    # those physical devices, including across the two scaling modes.
    maps = profile["gpu_maps"]
    devices = modes["strong"]["device_placement"]["4"]
    by_gpu = dict(zip(maps["4"].split(","), devices, strict=True))
    if len({device["host"] for device in devices}) != 1:
        raise ValueError("workstation comparison requires one host")
    for name, mode in modes.items():
        for ranks, gpu_map in maps.items():
            expected_devices = [by_gpu[gpu] for gpu in gpu_map.split(",")]
            if mode["device_placement"][ranks] != expected_devices:
                raise ValueError(f"{name} workstation GPU mismatch for {ranks} ranks")


def compare(before, after, *, compare_mpi=False, inspect_only=False):
    for report in (before, after):
        if (
            report["status"] != "passed"
            or report["warmup_steps"] != 10
            or report["timed_steps"] != 20
            or report["repeats"] != 3
        ):
            raise ValueError("expected passed T16 reports with three 10+20 windows")
        if not inspect_only and (
            report.get("performance_eligible") is not True
            or not t16.performance_eligible(report)
        ):
            raise ValueError(
                "T16 performance comparison requires confirmed exclusive resources "
                "and isolation evidence. Use --inspect-only for diagnostic replay."
            )
        if (
            report.get("turbulence_model") != "laminar"
            or report.get("smagorinsky_cs") is not None
        ):
            raise ValueError("T16 requires turbulence_model=laminar")
        if report.get("wall_model") != "resolved":
            raise ValueError("T16 requires wall_model=resolved")
        launcher = report.get("mpirun")
        if not isinstance(launcher, str) or not launcher.strip():
            raise ValueError("T16 requires mpirun")
        if not isinstance(report.get("rank_options"), dict):
            raise ValueError("T16 requires rank_options")
    if compare_mpi:
        if not before.get("solver_sha256") or before["solver_sha256"] != after.get(
            "solver_sha256"
        ):
            raise ValueError("MPI comparison requires identical solver_sha256")
        # Launch.prefix passes the split arguments to mpirun.
        if shlex.split(before["mpi_options"]) == shlex.split(after["mpi_options"]):
            raise ValueError("MPI comparison requires different mpi_options")
    elif before["mpi_options"] != after["mpi_options"]:
        raise ValueError("different mpi_options")
    if before.get("bind_local_core", False) != after.get("bind_local_core", False):
        raise ValueError("different CPU binding")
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
        if name not in ("strong", "weak"):
            raise ValueError("unknown scaling mode")
        new = after["modes"][name]
        for mode in (old, new):
            check_windows(mode, name)
            check_device_placement(mode, name)
        if old.get("device_placement") != new.get("device_placement"):
            raise ValueError(f"{name} has different device_placement")
        if old["input_sha256"] != new["input_sha256"]:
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
            # Pair corresponding repeats, not sorted samples. Execution order
            # across reports still needs independent monitoring evidence.
            changes = [100 * (y / x - 1) for x, y in zip(a, b, strict=True)]
            paired = median(changes)
            row = {
                "before_range_ms": [1000 * min(a), 1000 * max(a)],
                "after_range_ms": [1000 * min(b), 1000 * max(b)],
                "paired_change_percent": paired,
                "slower_pairs": sum(change > 0 for change in changes),
                "recheck": current > base or paired > 0,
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


def verify_command(record, launch, ranks, source, log):
    cmd = record["command"]
    prefix = launch.prefix(ranks)
    gpu_map = (
        launch.gpu_maps[str(ranks)]
        if source.name == "run.inputs" and launch.gpu_maps
        else None
    )
    if gpu_map:
        wrapper = cmd[len(prefix) + 1]
        if Path(wrapper).name != t16.RANK_WRAPPER.name:
            raise ValueError(f"unexpected rank wrapper: {log}")
        prefix.extend(("python3", wrapper, "--require-unbound"))
        if launch.bind_local_core:
            prefix.append("--bind-local-core")
    executable = cmd[-3]
    if (
        record["exit_code"] != 0
        or record["log"] != log.name
        or record["gpu_map"] != gpu_map
        or cmd != [*prefix, executable, "--config", str(source)]
    ):
        raise ValueError(f"command or exit status mismatch: {log}")
    return executable


def verify_files(report, root):
    """Read only the relocated run tree. Never execute recorded commands."""
    launch = t16.Launch(
        report["mpirun"],
        report["mpi_options"],
        report["rank_options"],
        report["gpu_maps"],
        report.get("bind_local_core", False),
    )
    binaries = {}
    first_mode = next(iter(report["modes"].values()))
    original = Path(first_mode["runs"][0]["log"]).parents[2]
    for name, mode in report["modes"].items():
        directory = root / name
        records = [
            json.loads(line)
            for line in (directory / "commands.jsonl").read_text().splitlines()
        ]
        jobs = [(ranks, None) for ranks in t16.RANKS]
        jobs.extend((run["gpus"], run) for run in mode["runs"])
        if len(records) != len(jobs):
            raise ValueError(f"{directory}: incomplete or extra commands")
        work = {}
        mappings = {}
        for record, (ranks, run) in zip(records, jobs):
            key = str(ranks)
            stage = "solve" if run else "preprocess"
            folder = Path(name) / f"inputs-{ranks}gpu"
            source = original / folder / ("run.inputs" if run else "preprocess.inputs")
            relative = Path(name) / (
                f"{ranks}gpu-r{run['repeat']}/run.log"
                if run
                else f"preprocess-{ranks}ranks.log"
            )
            log = root / relative
            if not run:
                for filename in ("preprocess.inputs", "run.inputs"):
                    path = root / folder / filename
                    if t16.sha256(path) != mode["input_sha256"][key][filename]:
                        raise ValueError(f"input_sha256 mismatch: {path}")
            elif (
                Path(run["log"]) != original / relative
                or t16.sha256(log) != run["log_sha256"]
            ):
                raise ValueError(f"log path or log_sha256 mismatch: {log}")

            executable = verify_command(record, launch, ranks, source, log)
            cwd = record["work"]
            if (
                binaries.setdefault(stage, executable) != executable
                or work.setdefault(ranks, cwd) != cwd
            ):
                raise ValueError(f"changed executable or working directory: {log}")
            text = log.read_text(errors="replace")
            if f' stage={stage} ranks={ranks} input={source} cwd="{cwd}"' not in text:
                raise ValueError(f"unexpected stage, rank count or input: {log}")
            grid = mode["grid_size"]
            length = duct_length(mode, name, ranks)
            if not run:
                block = mode["max_grid_size_xz"]
                expected = {
                    "case.type = square_duct",
                    f"grid.cell_counts = {grid} {length} {grid}",
                    f"grid.max_block_size_cells = {block} {mode['max_grid_size']} {block}",
                    "CASE PACKAGE written=package",
                }
                if not expected.issubset(text.splitlines()):
                    raise ValueError(
                        f"incomplete preprocessing or grid mismatch: {log}"
                    )
                continue
            # The package Header need not survive relocation. Check the logged
            # domain, complete box ownership and repeatability without assuming
            # that adjacent box IDs occupy the same slab.
            boxes = re.findall(
                rf"\bLBM_RUN .*? ranks={ranks} boxes=(\d+) cells={grid},{length},{grid}\b",
                text,
            )
            if len(boxes) != 1 or not 0 < int(boxes[0]) <= len(text):
                raise ValueError(f"invalid solver domain: {log}")
            owners = t16.solver_mapping(
                text, ranks, int(boxes[0]), slab_cells=grid**2 * length // ranks
            )
            if mappings.setdefault(ranks, owners) != owners:
                raise ValueError(f"solver mapping changed between repeats: {log}")
            if (
                t16.pure_step_timing(
                    log, text, expected_mapping=mode.get("mapping", "automatic")
                )
                != (run["elapsed_max_s"], run["sec_per_step"])
                or t16.device_placement(text, ranks, launch.bind_local_core)
                != mode["device_placement"][key]
                or t16.reflecting_work(text, ranks) != mode["reflecting_work"][key]
                or t16.check_slab_halo(text, mode["grid_size"], ranks)
                != run["rank0_halo_values"]
            ):
                raise ValueError(f"timing, device or workload mismatch: {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="cross-check commands, inputs and raw logs beside each report, even after relocation",
    )
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument(
        "--workstation",
        action="store_true",
        help="require workstation.json for both runs and verify candidate logs",
    )
    launch.add_argument(
        "--compare-mpi",
        action="store_true",
        help="vary MPI launch options with identical solver and preprocessor binaries",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="inspect complete T16 reports without certifying performance",
    )
    args = parser.parse_args()
    if args.workstation and args.inspect_only:
        parser.error("--workstation requires qualified performance reports")
    paths = (args.before, args.after)
    try:
        reports = [json.loads(path.read_text()) for path in paths]
        rows = compare(
            *reports,
            compare_mpi=args.compare_mpi,
            inspect_only=args.inspect_only,
        )
        if args.workstation:
            for report in reports:
                check_workstation(report)
        # A published baseline may contain only the audited result.json.
        if args.verify_files:
            verify_files(reports[0], args.before.parent)
        if args.verify_files or args.workstation:
            verify_files(reports[1], args.after.parent)
    except (LookupError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"T16 comparison failed: {error}\n")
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
