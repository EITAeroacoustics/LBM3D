"""Run one reproducible single-level sphere case on the CUDA/MPI workstation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from T25_sphere_diagnostics import summarize

HERE = Path(__file__).resolve().parent
GPU_MAP = {1: ("0", None), 2: ("0,2", "ppr:1:numa"), 4: ("0,1,2,3", "ppr:2:numa")}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cells", type=int, nargs=3, required=True, metavar=("NX", "NY", "NZ")
    )
    parser.add_argument("--diameter", type=float, required=True)
    parser.add_argument(
        "--center", type=float, nargs=3, required=True, metavar=("CX", "CY", "CZ")
    )
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--reynolds", type=float, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--start-tstar", type=float, required=True)
    parser.add_argument("--ranks", type=int, choices=GPU_MAP, default=4)
    parser.add_argument("--sponge-width-cells", type=int, required=True)
    parser.add_argument("--subdivisions", type=int, default=3)
    parser.add_argument("--max-grid-size", type=int, default=32)
    parser.add_argument("--metrics-interval", type=int, default=100)
    parser.add_argument("--load-interval", type=int, default=40)
    args = parser.parse_args()

    if args.speed <= 0 or args.reynolds <= 0 or args.diameter <= 0:
        parser.error("Speed, Reynolds number and diameter must be positive")
    if args.steps <= 0 or args.sponge_width_cells <= 0:
        parser.error("Steps and sponge width must be positive")
    if args.metrics_interval <= 0 or args.load_interval <= 0:
        parser.error("Diagnostic intervals must be positive")
    if args.steps % args.metrics_interval or args.steps % args.load_interval:
        parser.error("Final step must be divisible by both diagnostic intervals")
    if args.start_tstar >= args.steps * args.speed / args.diameter:
        parser.error("The load window must start before the final time")

    args.output.mkdir(parents=True, exist_ok=False)
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    package = args.output / "package"
    input_file = args.output / "inputs"
    plane = args.output / "center_y.csv"
    nx, ny, nz = args.cells
    center_x, center_y, center_z = args.center
    input_file.write_text(
        "geometry.prob_lo = 0 0 0\n"
        f"geometry.prob_hi = {nx} {ny} {nz}\n"
        "geometry.is_periodic = 0 1 1\n"
        f"amr.n_cell = {nx} {ny} {nz}\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        f"amr.max_grid_size = {args.max_grid_size}\n"
        "case.kind = sphere_static\n"
        f"sphere.radius = {args.diameter / 2:.17g}\n"
        f"sphere.subdivisions = {args.subdivisions}\n"
        f"sphere.center_x = {center_x:.17g}\n"
        f"sphere.center_y = {center_y:.17g}\n"
        f"sphere.center_z = {center_z:.17g}\n"
        f"sphere.ux = {args.speed:.17g}\n"
        "sphere.inlet_outlet = 1\n"
        f"sphere.sponge_width_cells = {args.sponge_width_cells}\n"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )

    gpu_map, placement = GPU_MAP[args.ranks]
    env = os.environ.copy()
    if args.ranks == 1:
        env["CUDA_VISIBLE_DEVICES"] = gpu_map
    else:
        env["LBM_GPU_MAP"] = gpu_map

    def command(binary: Path) -> list[str]:
        if args.ranks == 1:
            return [str(binary)]
        return [
            "mpirun",
            "--map-by",
            placement,
            "--bind-to",
            "numa",
            "-np",
            str(args.ranks),
            "python3",
            str(HERE.parent / "TGV3D" / "rank_gpu.py"),
            str(binary),
        ]

    with (args.output / "preprocess.log").open("w") as log:
        subprocess.run(
            command(preprocess) + [str(input_file)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V8":
        raise ValueError("Sphere case did not write a V8 package")

    viscosity = args.speed * args.diameter / args.reynolds
    solver_command = command(solver) + [
        f"package.path={package}",
        f"physics.nu={viscosity:.17g}",
        f"max_step={args.steps}",
        "stop_time=1.e30",
        "wall_time_limit_s=0",
        f"lbm3d.progress_interval={max(args.metrics_interval, args.steps // 6)}",
        f"lbm3d.metrics_interval={args.metrics_interval}",
        f"ibm.load_interval={args.load_interval}",
        f"lbm3d.sample_plane_path={plane}",
        "lbm3d.sample_plane_axis=1",
        f"lbm3d.sample_plane_index={round(center_y - 0.5)}",
        "amrex.the_arena_init_size=0",
    ]
    solver_log = args.output / "solver.log"
    with solver_log.open("w") as log:
        subprocess.run(
            solver_command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    arena = re.search(
        r"\[The\s+Arena\] max space \(MB\) used\s+spread across MPI: "
        r"\[(\d+) \.\.\. (\d+)\]",
        solver_log.read_text(),
    )
    if arena is None:
        raise ValueError("Solver log is missing peak GPU Arena usage")
    report = {
        "case": "static_sphere",
        "rank_count": args.ranks,
        "cells": args.cells,
        "diameter_cells": args.diameter,
        "center": args.center,
        "reynolds": args.reynolds,
        "speed": args.speed,
        "viscosity": viscosity,
        "sponge_width_cells": args.sponge_width_cells,
        "preprocess_sha256": digest(preprocess),
        "solver_sha256": digest(solver),
        "input_sha256": digest(input_file),
        "package_header_sha256": digest(package / "Header"),
        "preprocess_command": command(preprocess) + [str(input_file)],
        "solver_command": solver_command,
        "gpu_mapping": gpu_map,
        "gpu_arena_used_mb_range": [int(arena[1]), int(arena[2])],
        "diagnostics": summarize(
            solver_log,
            args.diameter,
            args.speed,
            args.start_tstar,
            1.0,
            center_x,
            center_z,
            plane,
        ),
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(package)
    print(json.dumps(report["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
