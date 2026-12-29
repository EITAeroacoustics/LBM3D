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
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from mpi_log import check_mpi_exit  # noqa: E402
from rank_gpu import checked_affinity  # noqa: E402

RANKS = (1, 2, 4)
RUN_ORDER = ((1, 2, 4), (4, 2, 1), (1, 2, 4))
TIMING = re.compile(
    r"^LBM_SINGLE_LEVEL_TIMING steps=20 elapsed_max_s=([0-9.eE+-]+) "
    r"sec_per_step=([0-9.eE+-]+)$",
    re.M,
)
BOX = re.compile(
    r"^\(\((-?\d+),(-?\d+),(-?\d+)\) "
    r"\((-?\d+),(-?\d+),(-?\d+)\) \(0,0,0\)\)$"
)
# MPI stdout may place another rank's mapping after text on the same line.
CASE_MAPPING = re.compile(
    r"CASE_MAPPING rank=(\d+) boxes=(\d+) cells=(\d+) "
    r"box_ids=([0-9,]*)(?=\s|$)",
)
HALO = re.compile(
    r"LBM_HALO_EXCHANGE active=1 pattern=aa rank0_local_values=(\d+)/\d+ "
    r"rank0_send_values=(\d+)/\d+ rank0_recv_values=(\d+)/\d+"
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
boundary.x_min.type = no_slip_wall
boundary.x_max.type = no_slip_wall
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = no_slip_wall
boundary.z_max.type = no_slip_wall
"""
    )
    (folder / "run.inputs").write_text(
        f"""package.directory = package
fluid.kinematic_viscosity = {0.06 * scale:.17g}
run.benchmark = t16
run.max_steps = 30
"""
    )


@dataclass
class Launch:
    """Use the MPI launcher's placement unless a local profile is requested."""

    mpirun: str = "mpirun"
    mpi_options: str = ""
    rank_options: dict[str, str] = field(default_factory=dict)
    gpu_maps: dict[str, str] = field(default_factory=dict)
    bind_local_core: bool = False

    def prefix(self, ranks: int) -> list[str]:
        return [
            self.mpirun,
            *shlex.split(self.mpi_options),
            *shlex.split(self.rank_options.get(str(ranks), "")),
            "-n",
            str(ranks),
        ]

    def command(self, ranks: int, *, solver: bool) -> tuple[list[str], dict[str, str]]:
        env = os.environ.copy()
        env.pop("LBM_FIELD_FIFO", None)
        env.pop("LBM_GPU_MAP", None)
        command = self.prefix(ranks)
        if not solver:
            env["OMP_NUM_THREADS"] = "1"
        elif self.gpu_maps:
            devices = self.gpu_maps.get(str(ranks), "").split(",")
            if len(devices) != ranks or "" in devices or len(set(devices)) != ranks:
                raise ValueError(f"expected {ranks} distinct devices in gpu_maps")
            if "CUDA_VISIBLE_DEVICES" in env:
                raise ValueError("remove gpu_maps to respect CUDA_VISIBLE_DEVICES")
            env["LBM_GPU_MAP"] = ",".join(devices)
            command.extend(("python3", str(RANK_WRAPPER), "--require-unbound"))
            if self.bind_local_core:
                command.append("--bind-local-core")
        elif self.bind_local_core:
            raise ValueError("bind_local_core requires explicit gpu_maps")
        return command, env


def device_placement(content: str, ranks: int, bind_local_core=False) -> list[dict]:
    """Check physical device identities even when every local ordinal is zero."""
    devices = re.findall(
        r"LBM_PROFILE_DEVICE rank=(\d+) device_id=\d+ visible_devices=\S* "
        r"hardware=([^|\s]+)\|[^\n]+? uuid=([0-9a-f]{32})\b",
        content,
    )
    if sorted(int(rank) for rank, _, _ in devices) != list(range(ranks)):
        raise ValueError(
            "expected one GPU identity per rank from the verification build"
        )
    if len({uuid for _, _, uuid in devices}) != ranks:
        raise ValueError("multiple ranks selected the same GPU, check launcher binding")
    placement = [
        {"host": host, "uuid": uuid}
        for _, host, uuid in sorted(devices, key=lambda item: int(item[0]))
    ]
    if bind_local_core:
        for rank, _, pci, cpu, siblings in checked_affinity(content, ranks):
            placement[int(rank)].update(pci=pci, cpu=int(cpu), siblings=siblings)
    return placement


def reflecting_work(content: str, ranks: int) -> dict:
    """Summarize a single level's disjoint reflecting patches, including idle ranks."""
    rows = re.findall(
        r"LBM_REFLECTING_PLAN rank=(\d+) cells=(\d+) groups=(\d+) group_size=(\d+)",
        content,
    )
    if sorted(int(row[0]) for row in rows) != list(range(ranks)):
        raise ValueError("expected one reflecting plan per rank")
    per_rank = []
    for rank, cells, groups, size in sorted(tuple(map(int, row)) for row in rows):
        slots = groups * size
        if not size or not groups <= cells <= slots:
            raise ValueError(f"invalid reflecting plan for rank {rank}")
        per_rank.append(
            {
                "cells": cells,
                "groups": groups,
                "group_size": size,
                "active_fraction": cells / slots if slots else None,
            }
        )
    result = {"per_rank": per_rank}
    for key in ("cells", "groups"):
        counts = [row[key] for row in per_rank]
        mean = statistics.mean(counts)
        result[f"{key}_max_over_mean"] = max(counts) / mean if mean else None
    return result


def check_duct_work(
    work: dict, boxes: list[re.Match[str]], owners: list[int], grid: int
) -> None:
    """Count wall cells from actual box ownership, including non-slab layouts."""
    expected = [0] * len(work["per_rank"])
    for box, rank in zip(boxes, owners):
        x0, y0, z0, x1, y1, z1 = map(int, box.groups())
        nx, nz = x1 - x0 + 1, z1 - z0 + 1
        inner_x = nx - (x0 == 0) - (x1 == grid - 1)
        inner_z = nz - (z0 == 0) - (z1 == grid - 1)
        # The area difference counts x/z corners once, like removeOverlap.
        expected[rank] += (nx * nz - inner_x * inner_z) * (y1 - y0 + 1)
    counts = [row["cells"] for row in work["per_rank"]]
    if counts != expected:
        raise ValueError(f"reflecting cells per rank {counts}, expected {expected}")


def grid_boxes(header: Path) -> list[re.Match[str]]:
    lines = header.read_text().splitlines()
    boxes = [match for line in lines if (match := BOX.fullmatch(line))]
    if not boxes:
        raise ValueError(f"case package has no grid boxes: {header}")
    return boxes


def solver_mapping(
    content: str, ranks: int, box_count: int, *, slab_cells: int | None = None
) -> list[int]:
    owners = [-1] * box_count
    seen_ranks = set()
    for match in CASE_MAPPING.finditer(content):
        rank = int(match[1])
        count = int(match[2])
        if slab_cells is not None and int(match[3]) != slab_cells:
            raise ValueError(f"unexpected cell count for rank {rank}")
        box_ids = [int(value) for value in match[4].split(",") if value]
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


def check_slab_halo(content: str, grid: int, ranks: int) -> dict[str, int]:
    """Check rank zero's per-step payload for the verified periodic y slabs."""
    rows = HALO.findall(content)
    if len(rows) != 1:
        raise ValueError("expected one AA Halo report for the single-level duct")
    local, send, recv = map(int, rows[0])
    # Each end has one axial population and four diagonals. A diagonal
    # leaving the x/z wall bounces locally instead of crossing the slab.
    per_end = grid**2 + 4 * grid * (grid - 1)
    expected = 0 if ranks == 1 else 2 * per_end
    if send != expected or recv != expected:
        raise ValueError(
            f"rank 0 Halo sent {send} and received {recv} values, "
            f"expected {expected} each for {ranks} y slabs"
        )
    return {"local": local, "send": send, "recv": recv}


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
    check_mpi_exit(content)
    return content


def check_preprocessing(log: Path, content: str) -> None:
    check_mpi_exit(content)
    records = re.findall(
        r"^(?:CASE PACKAGE written=.*|AMReX \([^)]+\) finalized)$", content, re.M
    )
    if (
        len(records) != 2
        or records[0] != "CASE PACKAGE written=package"
        or not records[1].startswith("AMReX ")
    ):
        raise ValueError(f"incomplete distributed preprocessing: {log}")


def valid_step_time(elapsed: float, seconds: float, steps: int = 20) -> bool:
    return (
        type(seconds) in (int, float)
        and type(elapsed) in (int, float)
        and math.isfinite(seconds)
        and seconds > 0
        and math.isfinite(elapsed)
        and math.isclose(elapsed, steps * seconds, rel_tol=1.0e-8)
    )


def pure_step_timing(
    log: Path, content: str, *, expected_mapping: str = "weighted_sfc"
) -> tuple[float, float]:
    # Check the effective configuration, including defaults printed by --config.
    check_mpi_exit(content)
    if (
        re.findall(r"^turbulence\.model = (.*)$", content, re.M) != ["laminar"]
        or re.findall(r"^wall\.model = (.*)$", content, re.M) != ["resolved"]
        or "TURBULENCE model=" in content
    ):
        raise RuntimeError(f"T16 requires laminar flow without wall functions: {log}")
    match = TIMING.search(content)
    if expected_mapping not in ("weighted_sfc", "automatic"):
        raise ValueError("unknown T16 default mapping")
    mapping = re.search(rf"^CASE PACKAGE mapping={expected_mapping}$", content, re.M)
    start = re.search(r"^LBM_TIMING_START step=10$", content, re.M)
    done = re.search(r"^CASE PACKAGE completed step=30(?=\s|$)", content, re.M)
    final = list(re.finditer(r"^AMReX \([^)]+\) finalized$", content, re.M))
    if (
        not all((mapping, start, match, done))
        or len(final) != 1
        or content.count("CASE PACKAGE mapping=") != 1
        or content.count("LBM_TIMING_START ") != 1
        or content.count("LBM_SINGLE_LEVEL_TIMING ") != 1
        or content.count("CASE PACKAGE completed step=") != 1
        or re.findall(r"^run\.max_steps = (.*)$", content, re.M) not in ([], ["30"])
        or not mapping.start() < start.start() < match.start()
        or not match.start() < done.start() < final[0].start()
        or content[start.end() : match.start()].strip()
    ):
        raise RuntimeError(f"incomplete pure-step timing or remapped case: {log}")
    if any(path != log for path in log.parent.iterdir()):
        raise RuntimeError(f"unexpected solver output in {log.parent}")
    elapsed, seconds = map(float, match.groups())
    if not valid_step_time(elapsed, seconds):
        raise RuntimeError(f"invalid step time: {log}")
    return elapsed, seconds


def grid_options(args: argparse.Namespace, mode: str) -> tuple[int, int, int]:
    config = json.loads(args.grid_config.read_text())
    preset = {**config["defaults"], **config["grids"].get(str(args.grid), {})}
    factor = args.strong_y_factor
    if factor is None:
        factor = preset["strong_y_factor"]
    block = args.max_grid_size
    if block is None:
        block = preset["max_grid_size"]
    cross = args.max_grid_size_xz
    if cross is None:
        cross = preset.get(f"{mode}_max_grid_size_xz", block)
    if not isinstance(factor, int) or factor <= 0:
        raise ValueError("strong_y_factor must be a positive integer")
    for size in (block, cross):
        if not isinstance(size, int) or size <= 0 or size % 8:
            raise ValueError("block sizes must be positive multiples of 8")
        if args.grid <= 0 or args.grid % size:
            raise ValueError("--grid must be a positive multiple of each block size")
    if mode == "strong" and (args.grid * factor) % (block * max(RANKS)):
        raise ValueError("strong y slabs must contain a whole number of blocks")
    return factor, block, cross


def timing_summary(runs: list[dict], mode: str) -> dict:
    single = statistics.median(row["sec_per_step"] for row in runs if row["gpus"] == 1)
    summary = {}
    for ranks in RANKS:
        times = [row["sec_per_step"] for row in runs if row["gpus"] == ranks]
        median = statistics.median(times)
        summary[str(ranks)] = {
            "median_sec_per_step": median,
            "efficiency": single / (ranks * median)
            if mode == "strong"
            else single / median,
        }
    return summary


def run_mode(
    args: argparse.Namespace, mode: str, packages_root: Path, launch: Launch
) -> dict:
    grid = args.grid
    strong_y_factor, max_grid_size, max_grid_size_xz = grid_options(args, mode)
    strong_y_cells = strong_y_factor * grid
    mode_dir = args.run_root / mode
    mode_dir.mkdir()
    packages = {}
    inputs = {}
    slab_owners = {}
    placements = {}
    workloads = {}
    for ranks in RANKS:
        y_cells = strong_y_cells if mode == "strong" else ranks * grid
        input_path = mode_dir / f"inputs-{ranks}gpu"
        make_inputs(input_path, grid, y_cells, max_grid_size, max_grid_size_xz)
        work = packages_root / f"{mode}-{ranks}gpu"
        work.mkdir()
        package = work / "package"
        prefix, env = launch.command(ranks, solver=False)
        command = [
            *prefix,
            str(args.preprocess),
            "--config",
            str(input_path / "preprocess.inputs"),
        ]
        log = mode_dir / f"preprocess-{ranks}ranks.log"
        content = run_command(command, log, env, work)
        check_preprocessing(log, content)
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
            prefix, env = launch.command(ranks, solver=True)
            command = [
                *prefix,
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
            y_cells = strong_y_cells if mode == "strong" else ranks * grid
            owners = solver_mapping(
                content, ranks, len(boxes), slab_cells=grid**2 * y_cells // ranks
            )
            slabs = check_y_slabs(boxes, owners, ranks, y_cells)
            devices = device_placement(content, ranks, launch.bind_local_core)
            workload = reflecting_work(content, ranks)
            check_duct_work(workload, boxes, owners, grid)
            for label, table, measured in (
                ("y-slab mapping", slab_owners, slabs),
                ("GPU placement", placements, devices),
                ("reflecting workload", workloads, workload),
            ):
                if table.setdefault(str(ranks), measured) != measured:
                    raise RuntimeError(f"{label} changed between repeats: {log}")
            runs.append(
                {
                    "gpus": ranks,
                    "repeat": repeat,
                    "rank0_halo_values": check_slab_halo(content, grid, ranks),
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

    return {
        "mapping": "weighted_sfc",
        "grid_size": grid,
        "strong_y_factor": strong_y_factor if mode == "strong" else None,
        "cells_per_gpu_at_four_ranks": (
            grid * strong_y_cells * grid // 4 if mode == "strong" else grid**3
        ),
        "max_grid_size": max_grid_size,
        "max_grid_size_xz": max_grid_size_xz,
        "input_sha256": inputs,
        "y_slab_owners": slab_owners,
        "device_placement": placements,
        "reflecting_work": workloads,
        "runs": runs,
        "summary": timing_summary(runs, mode),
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
    parser.add_argument("--grid-config", type=Path, default=HERE / "grids.json")
    parser.add_argument("--max-grid-size", type=int)
    parser.add_argument("--max-grid-size-xz", type=int)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument(
        "--launch-config",
        type=Path,
        help="MPI options and placement JSON (workstation.json selects UCX)",
    )
    parser.add_argument("--mpirun")
    parser.add_argument("--mpi-options")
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
    try:
        options = (
            json.loads(args.launch_config.read_text()) if args.launch_config else {}
        )
        for key in ("mpirun", "mpi_options"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        launch = Launch(**options)
        for ranks in RANKS:
            launch.command(ranks, solver=True)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.solver = args.solver.resolve(strict=True)
    args.preprocess = args.preprocess.resolve(strict=True)
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "performance_eligible": False,
        "resource_isolation": args.resource_isolation,
        "isolation_evidence": args.isolation_evidence.strip(),
        "turbulence_model": "laminar",
        "wall_model": "resolved",
        "solver_sha256": sha256(args.solver),
        "preprocess_sha256": sha256(args.preprocess),
        "warmup_steps": 10,
        "timed_steps": 20,
        "repeats": args.repeats,
        **asdict(launch),
        "modes": {},
    }
    report_path = args.run_root / "result.json"
    modes = ("strong", "weak") if args.mode == "both" else (args.mode,)
    try:
        for mode in modes:
            # Reuse packages across repeats, then release them before the next mode.
            with tempfile.TemporaryDirectory(
                dir=args.run_root, prefix="packages-"
            ) as temp:
                report["modes"][mode] = run_mode(args, mode, Path(temp), launch)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        report["status"] = "passed"
        report["performance_eligible"] = performance_eligible(report)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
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
