"""Run one reproducible single-level sphere case on the CUDA/MPI workstation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

from T25_sphere_diagnostics import LOAD, summarize

HERE = Path(__file__).resolve().parent
GPU_MAP = {1: ("0", None), 2: ("0,2", "ppr:1:numa"), 4: ("0,1,2,3", "ppr:2:numa")}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sphere_geometry_metrics(package: Path, diameter: float) -> dict:
    minimum = 1.0
    surface_area = 0.0
    solid_volume = 0.0
    seen_surfels = set()
    for box_file in (package / "Surfels").glob("Box_*"):
        with box_file.open() as stream:
            header = next(stream).split()
            for _ in range(int(header[2])):
                volume = float(next(stream).split()[3])
                solid_volume += 1.0 - volume
                if volume > 0.0:
                    minimum = min(minimum, volume)
            for _ in range(int(header[3])):
                direction = next(stream).split()
                surfel = tuple(int(value) for value in direction[:4])
                if surfel not in seen_surfels:
                    seen_surfels.add(surfel)
                    surface_area += float(direction[-2])
                for _ in range(int(direction[-1])):
                    next(stream)
    radius = 0.5 * diameter
    return {
        "minimum_positive_fluid_fraction": minimum,
        "surface_area_over_analytic_sphere": surface_area / (4.0 * math.pi * radius**2),
        "solid_volume_over_analytic_sphere": solid_volume
        / ((4.0 / 3.0) * math.pi * radius**3),
    }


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
    parser.add_argument("--preprocess-ranks", type=int)
    parser.add_argument("--sponge-width-cells", type=int, required=True)
    parser.add_argument("--subdivisions", type=int, default=3)
    parser.add_argument("--wake-perturbation-amplitude", type=float, default=0.0)
    parser.add_argument("--max-grid-size", type=int, default=32)
    parser.add_argument("--metrics-interval", type=int, default=100)
    parser.add_argument("--load-interval", type=int, default=40)
    parser.add_argument("--measure-step-time", action="store_true")
    args = parser.parse_args()

    if args.speed <= 0 or args.reynolds <= 0 or args.diameter <= 0:
        parser.error("Speed, Reynolds number and diameter must be positive")
    if args.wake_perturbation_amplitude < 0:
        parser.error("Wake perturbation amplitude must be nonnegative")
    if args.steps <= 0 or args.sponge_width_cells <= 0:
        parser.error("Steps and sponge width must be positive")
    if args.preprocess_ranks is not None and args.preprocess_ranks <= 0:
        parser.error("Preprocess ranks must be positive")
    if args.metrics_interval <= 0 or args.load_interval <= 0:
        parser.error("Diagnostic intervals must be positive")
    if args.steps % args.metrics_interval or args.steps % args.load_interval:
        parser.error("Final step must be divisible by both diagnostic intervals")
    if args.start_tstar >= args.steps * args.speed / args.diameter:
        parser.error("The load window must start before the final time")

    args.output.mkdir(parents=True, exist_ok=False)
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    preprocess_sha256 = digest(preprocess)
    solver_sha256 = digest(solver)
    package = args.output / "package"
    input_file = args.output / "inputs"
    plane = args.output / "center_y.csv"
    nx, ny, nz = args.cells
    center_x, center_y, center_z = args.center
    perturbation_input = (
        f"sphere.wake_perturbation_amplitude = "
        f"{args.wake_perturbation_amplitude:.17g}\n"
        if args.wake_perturbation_amplitude > 0.0
        else ""
    )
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
        f"{perturbation_input}"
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

    preprocess_env = os.environ.copy()
    preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    preprocess_env.pop("LBM_GPU_MAP", None)
    preprocess_env.setdefault("OMP_NUM_THREADS", "1")
    preprocess_ranks = args.preprocess_ranks or args.ranks
    preprocess_command = ["mpirun", "-np", str(preprocess_ranks), str(preprocess)]
    with (args.output / "preprocess.log").open("w") as log:
        subprocess.run(
            preprocess_command + [str(input_file)],
            env=preprocess_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V8":
        raise ValueError("Sphere case did not write a V8 package")
    geometry_metrics = sphere_geometry_metrics(package, args.diameter)

    viscosity = args.speed * args.diameter / args.reynolds
    solver_command = command(solver) + [
        f"package.path={package}",
        f"physics.nu={viscosity:.17g}",
        f"max_step={args.steps}",
        "stop_time=1.e30",
        "lbm3d.wall_time_limit_s=0",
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
    solver_output = solver_log.read_text()
    arena = re.search(
        r"\[The\s+Arena\] max space \(MB\) used\s+spread across MPI: "
        r"\[(\d+) \.\.\. (\d+)\]",
        solver_output,
    )
    if arena is None:
        raise ValueError("Solver log is missing peak GPU Arena usage")
    load_series = args.output / "loads.csv"
    load_scale = 2.0 / (args.speed**2 * math.pi * (args.diameter / 2.0) ** 2)
    with load_series.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tstar", "drag", "lift_y", "lift_z"))
        for step, drag, lift_y, lift_z in LOAD.findall(solver_output):
            writer.writerow(
                (
                    int(step) * args.speed / args.diameter,
                    float(drag) * load_scale,
                    float(lift_y) * load_scale,
                    float(lift_z) * load_scale,
                )
            )
    step_timing = None
    if args.measure_step_time:
        timing_command = command(solver) + [
            f"package.path={package}",
            f"physics.nu={viscosity:.17g}",
            "max_step=60",
            "lbm3d.wall_time_limit_s=0",
            "lbm3d.progress_interval=1000",
            "lbm3d.metrics_interval=0",
            "ibm.load_interval=0",
            "lbm3d.timing=1",
            "amrex.the_arena_init_size=0",
        ]
        with (args.output / "timing.log").open("w") as log:
            subprocess.run(
                timing_command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        timing = re.search(
            r"LBM_BASELINE_TIMING steps=50 elapsed_max_s=([^ ]+) "
            r"sec_per_step=([^\n]+)",
            (args.output / "timing.log").read_text(),
        )
        if timing is None:
            raise ValueError("Timing run is missing the 10+50 step result")
        step_timing = {
            "warmup_steps": 10,
            "measured_steps": 50,
            "elapsed_max_seconds": float(timing[1]),
            "seconds_per_step": float(timing[2]),
        }
    report = {
        "case": "static_sphere",
        "rank_count": args.ranks,
        "preprocess_rank_count": preprocess_ranks,
        "cells": args.cells,
        "diameter_cells": args.diameter,
        "subdivisions": args.subdivisions,
        "center": args.center,
        "reynolds": args.reynolds,
        "speed": args.speed,
        "wake_perturbation_amplitude": args.wake_perturbation_amplitude,
        "viscosity": viscosity,
        "sponge_width_cells": args.sponge_width_cells,
        "preprocess_sha256": preprocess_sha256,
        "solver_sha256": solver_sha256,
        "input_sha256": digest(input_file),
        "package_header_sha256": digest(package / "Header"),
        "load_series_sha256": digest(load_series),
        **geometry_metrics,
        "preprocess_command": preprocess_command + [str(input_file)],
        "solver_command": solver_command,
        "gpu_mapping": gpu_map,
        "gpu_arena_used_mb_range": [int(arena[1]), int(arena[2])],
        "pure_step_timing": step_timing,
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
