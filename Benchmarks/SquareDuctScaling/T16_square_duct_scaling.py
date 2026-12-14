"""Measure square-duct scaling with distributed, y-slab case packages."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
GPU_MAPS = {1: "0", 2: "0,2", 4: "0,1,2,3"}
RUN_ORDER = ((1, 2, 4), (4, 2, 1), (1, 2, 4))
TIMING = re.compile(
    r"LBM_SINGLE_LEVEL_TIMING steps=50 elapsed_max_s=([0-9.eE+-]+) "
    r"sec_per_step=([0-9.eE+-]+)"
)
BOX = re.compile(
    r"^\(\((-?\d+),(-?\d+),(-?\d+)\) "
    r"\((-?\d+),(-?\d+),(-?\d+)\) \(0,0,0\)\)$"
)
# MPI stdout may place another rank's mapping after text on the same line.
CASE_MAPPING = re.compile(
    r"CASE_MAPPING rank=(\d+) .*? boxes=(\d+) cells=\d+ "
    r"box_ids=([0-9,]*) hardware=",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_inputs(
    folder: Path, grid: int, y_cells: int, max_grid_size: int, max_grid_size_xz: int
) -> None:
    scale = 16 / grid
    folder.mkdir(parents=True)
    (folder / "preprocess.inputs").write_text(
        f"""case.type = square_duct
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = 16 {16 * y_cells / grid:g} 16
grid.cell_counts = {grid} {y_cells} {grid}
grid.max_block_size_cells = {max_grid_size_xz} {max_grid_size} {max_grid_size_xz}
grid.blocking_factors = 8 8 8
force.density_y = {0.00006 * scale * scale:.17g}
boundary.x = no_slip_wall
boundary.y = periodic
boundary.z = no_slip_wall
"""
    )
    (folder / "run.inputs").write_text(
        f"""package.directory = package
fluid.kinematic_viscosity = {0.06 * scale:.17g}
run.benchmark = t16
run.max_steps = 60
"""
    )


def launch_prefix(
    ranks: int, mpirun: str, mpi_options: str, gpu_wrapper: bool = False
) -> list[str]:
    if ranks == 1:
        return []
    placement = "ppr:1:numa" if ranks == 2 else "ppr:2:numa"
    command = [
        mpirun,
        *shlex.split(mpi_options),
        "--map-by",
        placement,
        "--bind-to",
        "numa",
        "-np",
        str(ranks),
    ]
    if gpu_wrapper:
        command.extend(("python3", str(RANK_WRAPPER)))
    return command


def grid_boxes(header: Path) -> list[re.Match[str]]:
    lines = header.read_text().splitlines()
    boxes = [match for line in lines if (match := BOX.fullmatch(line))]
    if not boxes:
        raise ValueError(f"case package has no grid boxes: {header}")
    return boxes


def solver_mapping(content: str, ranks: int, box_count: int) -> list[int]:
    owners = [-1] * box_count
    seen_ranks = set()
    for match in CASE_MAPPING.finditer(content):
        rank = int(match[1])
        count = int(match[2])
        box_ids = [int(value) for value in match[3].split(",") if value]
        if rank >= ranks or rank in seen_ranks or count != len(box_ids):
            raise ValueError("invalid solver rank-to-box report")
        seen_ranks.add(rank)
        for box_id in box_ids:
            if box_id >= box_count or owners[box_id] >= 0:
                raise ValueError("solver assigned a box more than once")
            owners[box_id] = rank
    if len(seen_ranks) != ranks or -1 in owners:
        raise ValueError("incomplete solver rank-to-box report")
    return owners


def check_y_slabs(
    boxes: list[re.Match[str]], owners: list[int], ranks: int, y_cells: int
) -> list[int]:
    slab_cells = y_cells // ranks
    slab_owners: dict[int, int] = {}
    for box, owner in zip(boxes, owners):
        y_lo, y_hi = int(box[2]), int(box[5])
        slab = y_lo // slab_cells
        if y_hi // slab_cells != slab or slab >= ranks:
            raise ValueError("grid box crosses a y slab")
        previous = slab_owners.setdefault(slab, owner)
        if previous != owner:
            raise ValueError("a y slab is split across ranks")
    if set(slab_owners) != set(range(ranks)) or set(slab_owners.values()) != set(
        range(ranks)
    ):
        raise ValueError("ranks do not own one complete y slab each")
    return [slab_owners[slab] for slab in range(ranks)]


def run_command(command: list[str], log: Path, env: dict[str, str], work: Path) -> str:
    with log.open("w") as output:
        result = subprocess.run(
            command, cwd=work, env=env, stdout=output, stderr=subprocess.STDOUT
        )
    content = log.read_text(errors="replace")
    with (
        log.parent / "../commands.jsonl"
        if log.name == "run.log"
        else log.parent / "commands.jsonl"
    ).open("a") as record:
        print(
            json.dumps(
                dict(
                    command=command,
                    exit_code=result.returncode,
                    gpu_map=env.get("LBM_GPU_MAP"),
                    log=log.name,
                    work=str(work),
                )
            ),
            file=record,
        )
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {log}")
    return content


def pure_step_timing(log: Path, content: str) -> tuple[float, float]:
    match = TIMING.search(content)
    start = content.find("LBM_TIMING_START step=10\n")
    if (
        match is None
        or content.count("LBM_SINGLE_LEVEL_TIMING ") != 1
        or start < 0
        or content.count("LBM_TIMING_START step=10\n") != 1
        or start >= match.start()
        or content[start + len("LBM_TIMING_START step=10\n") : match.start()].strip()
        or "CASE PACKAGE mapping=automatic" not in content
        or "CASE PACKAGE completed step=60" not in content
        or re.search(r"^AMReX \([^)]+\) finalized$", content, re.M) is None
    ):
        raise RuntimeError(f"incomplete pure-step timing or remapped case: {log}")
    if any(path != log for path in log.parent.iterdir()):
        raise RuntimeError(f"unexpected solver output in {log.parent}")
    elapsed, seconds = map(float, match.groups())
    if not (
        math.isfinite(seconds)
        and seconds > 0
        and math.isfinite(elapsed)
        and math.isclose(elapsed, 50 * seconds, rel_tol=1.0e-8)
    ):
        raise RuntimeError(f"invalid step time: {log}")
    return elapsed, seconds


def grid_options(args: argparse.Namespace, mode: str) -> tuple[int, int]:
    strong_y_factor = args.strong_y_factor
    if strong_y_factor is None:
        strong_y_factor = 2 if args.grid == 512 else 4
    max_grid_size_xz = args.max_grid_size_xz
    if max_grid_size_xz is None:
        max_grid_size_xz = (
            args.grid if args.grid == 512 and mode == "strong" else args.max_grid_size
        )
    return strong_y_factor, max_grid_size_xz


def run_mode(args: argparse.Namespace, mode: str, packages_root: Path) -> dict:
    grid = args.grid
    strong_y_factor, max_grid_size_xz = grid_options(args, mode)
    strong_y_cells = strong_y_factor * grid
    mode_dir = args.run_root / mode
    mode_dir.mkdir()
    packages = {}
    inputs = {}
    slab_owners = {}
    for ranks in GPU_MAPS:
        y_cells = strong_y_cells if mode == "strong" else ranks * grid
        input_path = mode_dir / f"inputs-{ranks}gpu"
        make_inputs(input_path, grid, y_cells, args.max_grid_size, max_grid_size_xz)
        work = packages_root / f"{mode}-{ranks}gpu"
        work.mkdir()
        package = work / "package"
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
        env["OMP_NUM_THREADS"] = "1"
        command = [
            *launch_prefix(ranks, args.mpirun, args.mpi_options),
            str(args.preprocess),
            "--config",
            str(input_path / "preprocess.inputs"),
        ]
        log = mode_dir / f"preprocess-{ranks}ranks.log"
        content = run_command(command, log, env, work)
        if "CASE PACKAGE written=package" not in content:
            raise RuntimeError(f"incomplete distributed preprocessing: {log}")
        packages[ranks] = package
        inputs[str(ranks)] = {
            name: sha256(input_path / name)
            for name in ("preprocess.inputs", "run.inputs")
        }

    runs = []
    for repeat, order in enumerate(RUN_ORDER[: args.repeats], start=1):
        for ranks in order:
            run_dir = mode_dir / f"{ranks}gpu-r{repeat}"
            run_dir.mkdir()
            package = packages[ranks]
            env = os.environ.copy()
            env.pop("LBM_FIELD_FIFO", None)
            env["LBM_GPU_MAP"] = GPU_MAPS[ranks]
            if ranks == 1:
                env["CUDA_VISIBLE_DEVICES"] = "0"
            command = [
                *launch_prefix(ranks, args.mpirun, args.mpi_options, True),
                str(args.solver),
                "--config",
                str(mode_dir / f"inputs-{ranks}gpu" / "run.inputs"),
            ]
            log = run_dir / "run.log"
            work = package.parent
            before = set(work.iterdir())
            content = run_command(command, log, env, work)
            if set(work.iterdir()) != before:
                raise RuntimeError(f"unexpected timing output: {work}")
            elapsed, seconds = pure_step_timing(log, content)
            boxes = grid_boxes(package / "Header")
            owners = solver_mapping(content, ranks, len(boxes))
            y_cells = strong_y_cells if mode == "strong" else ranks * grid
            actual_slabs = check_y_slabs(boxes, owners, ranks, y_cells)
            if str(ranks) in slab_owners and slab_owners[str(ranks)] != actual_slabs:
                raise RuntimeError(f"solver y-slab mapping changed: {log}")
            slab_owners[str(ranks)] = actual_slabs
            if ranks > 1 and not re.search(r"rank0_send_values=[1-9]\d*/", content):
                raise RuntimeError(f"inter-rank halo was not exercised: {log}")
            runs.append(
                {
                    "gpus": ranks,
                    "repeat": repeat,
                    "sec_per_step": seconds,
                    "elapsed_max_s": elapsed,
                    "log": str(log),
                    "log_sha256": sha256(log),
                }
            )
            print(
                f"{mode}: {ranks} GPUs, repeat {repeat}: {seconds:.6g} s/step",
                flush=True,
            )

    single = statistics.median(row["sec_per_step"] for row in runs if row["gpus"] == 1)
    summary = {}
    for ranks in (1, 2, 4):
        times = [row["sec_per_step"] for row in runs if row["gpus"] == ranks]
        median = statistics.median(times)
        summary[str(ranks)] = {
            "median_sec_per_step": median,
            "efficiency": single / (ranks * median)
            if mode == "strong"
            else single / median,
        }
    return {
        "grid_size": grid,
        "strong_y_factor": strong_y_factor if mode == "strong" else None,
        "cells_per_gpu_at_four_ranks": (
            grid * strong_y_cells * grid // 4 if mode == "strong" else grid**3
        ),
        "max_grid_size": args.max_grid_size,
        "max_grid_size_xz": max_grid_size_xz,
        "input_sha256": inputs,
        "y_slab_owners": slab_owners,
        "runs": runs,
        "summary": summary,
    }


def performance_eligible(report: dict) -> bool:
    """A clean launch alone cannot establish exclusive resources."""
    evidence = report.get("isolation_evidence")
    return (
        report.get("status") == "passed"
        and report.get("repeats") == 3
        and report.get("resource_isolation") == "exclusive"
        and isinstance(evidence, str)
        and bool(evidence.strip())
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("--mode", choices=("strong", "weak", "both"), default="both")
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--strong-y-factor", type=int)
    parser.add_argument("--max-grid-size", type=int, default=64)
    parser.add_argument("--max-grid-size-xz", type=int)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    parser.add_argument(
        "--resource-isolation",
        choices=("unconfirmed", "shared", "exclusive"),
        default="unconfirmed",
        help="operator declaration covering all nodes and all measurement windows",
    )
    parser.add_argument(
        "--isolation-evidence",
        default="",
        help="record of exclusive allocation or monitoring for the whole run",
    )
    args = parser.parse_args()
    if args.resource_isolation == "exclusive" and not args.isolation_evidence.strip():
        parser.error("exclusive resources require --isolation-evidence")
    if args.max_grid_size <= 0 or args.max_grid_size % 8:
        parser.error("--max-grid-size must be a positive multiple of 8")
    if args.max_grid_size_xz is not None and (
        args.max_grid_size_xz <= 0 or args.max_grid_size_xz % 8
    ):
        parser.error("--max-grid-size-xz must be a positive multiple of 8")
    if args.grid <= 0 or args.grid % args.max_grid_size:
        parser.error("--grid must be a positive multiple of --max-grid-size")
    if args.max_grid_size_xz is not None and args.grid % args.max_grid_size_xz:
        parser.error("--grid must be a multiple of --max-grid-size-xz")
    if args.strong_y_factor is not None and args.strong_y_factor <= 0:
        parser.error("--strong-y-factor must be positive")
    args.solver = args.solver.resolve(strict=True)
    args.preprocess = args.preprocess.resolve(strict=True)
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "performance_eligible": False,
        "turbulence_model": "laminar",
        "wall_model": "resolved",
        "resource_isolation": args.resource_isolation,
        "isolation_evidence": args.isolation_evidence.strip(),
        "solver_sha256": sha256(args.solver),
        "preprocess_sha256": sha256(args.preprocess),
        "warmup_steps": 10,
        "timed_steps": 50,
        "repeats": args.repeats,
        "mpi_options": args.mpi_options,
        "gpu_maps": GPU_MAPS,
        "modes": {},
    }
    report_path = args.run_root / "result.json"
    modes = ("strong", "weak") if args.mode == "both" else (args.mode,)
    try:
        with tempfile.TemporaryDirectory(dir=args.run_root, prefix="packages-") as temp:
            for mode in modes:
                report["modes"][mode] = run_mode(args, mode, Path(temp))
                report_path.write_text(json.dumps(report, indent=2) + "\n")
        report["status"] = "passed"
        report["performance_eligible"] = performance_eligible(report)
    except (RuntimeError, ValueError) as error:
        report["status"] = "failed"
        report["reason"] = str(error)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{report['status']} performance_eligible={report['performance_eligible']}: {report_path}"
    )
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
