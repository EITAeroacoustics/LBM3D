"""Record a V13-V16 sphere Re=100/250/300 trial from a case package."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

from sphere_test_common import (
    ARENA,
    DONE,
    FLUID_MASS,
    FLUID_MASS_SAMPLE,
    IBM_LOAD as LOAD,
    METRICS,
    RANK_WRAPPER,
    RUN,
    format_real,
    parse_vector,
    sha256_file,
)
from T33_sparse_sphere import layout_counts
from effective_plane_vtk import convert_composite_plane


DEFAULT_REYNOLDS = 250
SUPPORTED_REYNOLDS = (100, 250, 300)
INITIAL_DENSITY = 1.0
TIMING = re.compile(
    r"^LBM_REFINED_TIMING steps=50 elapsed_max_s=([^ ]+) "
    r"sec_per_step=([^\n]+)$",
    re.M,
)
RUN_PACKAGE = re.compile(r"^LBM_RUN_REFINED package=(.+?) version=", re.M)


def input_value(text: str, name: str) -> str:
    values = re.findall(rf"^{re.escape(name)}\s*=\s*(.*?)\s*$", text, re.M)
    if len(values) != 1:
        raise ValueError(f"Expected one {name} in the sparse-sphere input")
    return values[0]


def input_path(text: str, name: str, inputs: Path) -> Path:
    path = Path(input_value(text, name))
    if not path.is_absolute():
        path = inputs.parent / path
    return path.resolve(strict=True)


def input_vector(text: str, name: str, cast: type) -> tuple:
    values = tuple(cast(value) for value in input_value(text, name).split())
    if len(values) != 3:
        raise ValueError(f"Expected three {name} components")
    return values


def case_settings(inputs: Path) -> dict:
    text = inputs.read_text()
    package = input_path(text, "package.path", inputs)
    layout = input_path(text, "refinement.layout_file", inputs)
    version = (package / "Complete").read_text().strip()
    header = (package / "Header").read_text().splitlines()
    if len(header) < 7:
        raise ValueError("Sphere package Header is incomplete")
    open_sides = version in ("LBM3D_CASE_V15", "LBM3D_CASE_V16", "LBM3D_CASE_V17")
    sponge_regions = 0
    if version == "LBM3D_CASE_V16":
        sponge_header = header[6].split()
        if len(sponge_header) != 3 or sponge_header[0] != "1":
            raise ValueError("V16 refined sponge metadata is incomplete")
        sponge_regions = int(sponge_header[2])
        if sponge_regions < 1 or sponge_regions != int(
            input_value(text, "sponge.region_count")
        ):
            raise ValueError("V16 sponge region count differs from input")
    elif version == "LBM3D_CASE_V17":
        sponge_header = header[6].split()
        if len(sponge_header) != 2 or sponge_header[0] != "1":
            raise ValueError("V17 refined sponge metadata is incomplete")
        sponge_regions = int(sponge_header[1])
        if sponge_regions < 1:
            raise ValueError("V17 sponge requires active face layers")
    bounds_index = 7 + sponge_regions if sponge_regions else 6
    if (
        input_value(text, "case.kind") != "sphere_static"
        or input_value(text, "sphere.inlet_outlet") != "1"
        or input_vector(text, "geometry.is_periodic", int)
        != ((0, 0, 0) if open_sides else (0, 1, 1))
        or (open_sides and input_value(text, "sphere.side_far_field") != "1")
        or input_value(text, "refinement.n_levels") not in ("4", "5", "6")
        or version
        not in (
            "LBM3D_CASE_V13",
            "LBM3D_CASE_V14",
            "LBM3D_CASE_V15",
            "LBM3D_CASE_V16",
            "LBM3D_CASE_V17",
        )
        or header[:2] != [version, "dimensionless"]
    ):
        raise ValueError(
            "T35 requires a complete four- to six-level sparse open-boundary sphere"
        )
    radius = float(input_value(text, "sphere.radius"))
    speed = float(input_value(text, "sphere.ux"))
    center = tuple(float(input_value(text, f"sphere.center_{axis}")) for axis in "xyz")
    perturbation = float(input_value(text, "sphere.wake_perturbation_amplitude"))
    subdivisions = int(input_value(text, "sphere.subdivisions"))
    cells = input_vector(text, "amr.n_cell", int)
    prob_lo = input_vector(text, "geometry.prob_lo", float)
    prob_hi = input_vector(text, "geometry.prob_hi", float)
    widths = tuple((hi - lo) / count for hi, lo, count in zip(prob_hi, prob_lo, cells))
    boundary = tuple(map(int, header[2].split()))
    force = tuple(map(float, header[3].split()))
    inlet = tuple(map(float, header[4].split()))
    bounds = tuple(map(float, header[bounds_index].split()))
    if (
        boundary != ((2, 3, 4, 4, 4, 4) if open_sides else (2, 3, 0, 0, 0, 0))
        or force != (0.0, 0.0, 0.0)
        or inlet != (1.0, speed, 0.0, 0.0, 1.0)
        or bounds != tuple(value for pair in zip(prob_lo, prob_hi) for value in pair)
    ):
        raise ValueError("Sphere inputs differ from the completed package Header")
    if (
        any(not math.isfinite(value) for value in (*center, *prob_lo, *prob_hi))
        or not math.isfinite(radius)
        or not math.isfinite(speed)
        or not math.isfinite(perturbation)
        or radius <= 0.0
        or speed <= 0.0
        or perturbation < 0.0
        or subdivisions < 0
        or any(count <= 0 for count in cells)
        or any(width <= 0.0 for width in widths)
        or max(widths) - min(widths) > 1.0e-12 * max(widths)
    ):
        raise ValueError("Invalid sphere geometry, flow or coarse lattice spacing")
    return {
        "version": version,
        "package": package,
        "layout": layout,
        "level_cells": layout_counts(layout),
        "diameter": 2.0 * radius,
        "speed": speed,
        "center": center,
        "subdivisions": subdivisions,
        "perturbation": perturbation,
        "domain_cells": cells,
        "coarse_dt": widths[0],
    }


def parse_run(
    log: str,
    settings: dict,
    steps: int,
    ranks: int,
    metrics_interval: int,
    load_interval: int,
    window_start: float,
    window_end: float,
    reynolds: int = DEFAULT_REYNOLDS,
) -> tuple[dict, list[dict]]:
    run = RUN.search(log)
    run_package = RUN_PACKAGE.search(log)
    done = DONE.search(log)
    final_mass = list(FLUID_MASS.finditer(log))
    final_mass = final_mass[-1] if final_mass else None
    if run is None or run_package is None or done is None or final_mass is None:
        raise ValueError("Solver log lacks the complete sparse-sphere state")
    completed = int(done.group(1))
    actual_time = float(done.group(2))
    level_steps = [int(value) for value in done.group(4).split(",")]
    level_cells = [int(value) for value in run.group(5).split(",")]
    viscosity = settings["speed"] * settings["diameter"] / reynolds
    if (
        completed != steps
        or run.group(1) != settings["version"]
        or Path(run_package.group(1)).resolve() != settings["package"]
        or run.group(2) != "dimensionless"
        or int(run.group(3)) != ranks
        or int(run.group(4)) != len(settings["level_cells"])
        or level_cells != settings["level_cells"]
        or int(done.group(3)) != level_steps[-1]
        or level_steps
        != [steps * (1 << level) for level in range(len(settings["level_cells"]))]
        or not math.isfinite(actual_time)
        or abs(actual_time - steps * settings["coarse_dt"]) > 1.0e-12 * actual_time
        or abs(float(run.group(6)) - viscosity) > 1.0e-12
        or int(final_mass.group(1)) != steps
    ):
        raise ValueError(
            f"Solver completion or package differs from the requested Re={reynolds} case"
        )

    coarse_dt = actual_time / completed
    tstar_scale = coarse_dt * settings["speed"] / settings["diameter"]
    metrics = []
    for step, level, mass, momentum, kinetic in METRICS.findall(log):
        values = (float(mass), *parse_vector(momentum), float(kinetic))
        if int(level) != len(settings["level_cells"]) or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError("Invalid composite lattice metrics")
        metrics.append(
            {
                "step": int(step),
                "tstar": int(step) * tstar_scale,
                "lattice_mass": values[0],
                "lattice_momentum": list(values[1:4]),
                "lattice_kinetic": values[4],
            }
        )
    if not metrics or metrics[-1]["step"] != steps:
        raise ValueError("Final composite lattice metrics are missing")

    fluid_samples = []
    for step, volume, mass in FLUID_MASS_SAMPLE.findall(log):
        fluid_samples.append(
            {
                "step": int(step),
                "tstar": int(step) * tstar_scale,
                "fluid_volume": float(volume),
                "fluid_mass": float(mass),
            }
        )
    expected_mass_steps = [
        row["step"]
        for row in metrics
        if row["step"] == 1 or row["step"] % metrics_interval == 0
    ]
    if [row["step"] for row in fluid_samples] != expected_mass_steps:
        raise ValueError("Fluid-mass samples differ from metric sampling steps")
    volume = float(final_mass.group(2))
    mass = float(final_mass.group(3))
    if not all(math.isfinite(value) and value > 0.0 for value in (volume, mass)):
        raise ValueError("Nonphysical final fluid mass or volume")

    dynamic_force = (
        0.5
        * INITIAL_DENSITY
        * settings["speed"] ** 2
        * math.pi
        * settings["diameter"] ** 2
        / 4.0
    )
    loads = []
    for step_text, force_text, torque_text in LOAD.findall(log):
        step = int(step_text)
        force = parse_vector(force_text)
        torque = parse_vector(torque_text)
        if not all(math.isfinite(value) for value in (*force, *torque)):
            raise ValueError("Nonfinite Surfel load")
        loads.append(
            {
                "coarse_step": step,
                "tstar": step * tstar_scale,
                "force": force,
                "torque": torque,
                "cd": force[0] / dynamic_force,
                "cl_y": force[1] / dynamic_force,
                "cl_z": force[2] / dynamic_force,
            }
        )
    if [row["coarse_step"] for row in loads] != list(
        range(load_interval, steps + 1, load_interval)
    ):
        raise ValueError("Surfel load samples are missing or out of order")
    selected = [row for row in loads if window_start <= row["tstar"] <= window_end]
    if len(selected) < 2:
        raise ValueError("The diagnostic window needs at least two load samples")
    half = len(selected) // 2
    first, second = selected[:half], selected[half:]
    mean_cd = statistics.mean(row["cd"] for row in selected)
    mean_cl_y = statistics.mean(row["cl_y"] for row in selected)
    mean_cl_z = statistics.mean(row["cl_z"] for row in selected)
    arena = {
        kind: [int(lower), int(upper)] for kind, lower, upper in ARENA.findall(log)
    }
    if "used" not in arena:
        raise ValueError("Peak GPU Arena usage is missing")
    return (
        {
            "completed_coarse_steps": completed,
            "completed_tstar": completed * tstar_scale,
            "coarse_dt": coarse_dt,
            "level_steps": level_steps,
            "level_cells": level_cells,
            "final_fluid_volume": volume,
            "final_fluid_mass": mass,
            "first_sample_to_final_fluid_mass_relative_change": (
                mass - fluid_samples[0]["fluid_mass"]
            )
            / fluid_samples[0]["fluid_mass"],
            "fluid_mass_samples": fluid_samples,
            "final_composite_lattice_metrics": metrics[-1],
            "gpu_arena_mb_range": arena,
            "window": {
                "start_tstar": window_start,
                "end_tstar": window_end,
                "sample_count": len(selected),
                "cd_mean": mean_cd,
                "cd_std": statistics.pstdev(row["cd"] for row in selected),
                "cd_half_window_difference": statistics.mean(
                    row["cd"] for row in second
                )
                - statistics.mean(row["cd"] for row in first),
                "cl_y_mean": mean_cl_y,
                "cl_z_mean": mean_cl_z,
                "cl_vector_mean_magnitude": math.hypot(mean_cl_y, mean_cl_z),
                "cl_y_std": statistics.pstdev(row["cl_y"] for row in selected),
                "cl_z_std": statistics.pstdev(row["cl_z"] for row in selected),
                "cl_y_half_window_difference": statistics.mean(
                    row["cl_y"] for row in second
                )
                - statistics.mean(row["cl_y"] for row in first),
                "cl_z_half_window_difference": statistics.mean(
                    row["cl_z"] for row in second
                )
                - statistics.mean(row["cl_z"] for row in first),
            },
        },
        loads,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument(
        "--reynolds", type=int, choices=SUPPORTED_REYNOLDS, default=DEFAULT_REYNOLDS
    )
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--gpu-devices")
    parser.add_argument("--load-interval", type=int, default=1)
    parser.add_argument("--metrics-interval", type=int, default=60)
    parser.add_argument("--window-start-tstar", type=float, default=0.0)
    parser.add_argument("--window-end-tstar", type=float)
    parser.add_argument("--export-center-plane", action="store_true")
    parser.add_argument("--sample-points-input", type=Path)
    parser.add_argument("--measure-step-time", action="store_true")
    parser.add_argument("--timeout", type=float, default=21600.0)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.load_interval < 1
        or args.metrics_interval < 1
        or not math.isfinite(args.window_start_tstar)
        or args.window_start_tstar < 0.0
        or args.window_end_tstar is not None
        and (
            not math.isfinite(args.window_end_tstar)
            or args.window_end_tstar <= args.window_start_tstar
        )
        or not math.isfinite(args.timeout)
        or args.timeout <= 0.0
    ):
        parser.error("Invalid steps, intervals, diagnostic window or timeout")
    devices = args.gpu_devices or ",".join(str(i) for i in range(args.ranks))
    device_list = devices.split(",")
    if len(device_list) != args.ranks or len(set(device_list)) != args.ranks:
        parser.error("Give one distinct GPU device per MPI rank")

    solver = args.solver.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    sample_points_input = (
        args.sample_points_input.resolve(strict=True)
        if args.sample_points_input is not None
        else None
    )
    settings = case_settings(inputs)
    final_tstar = (
        args.steps * settings["coarse_dt"] * settings["speed"] / settings["diameter"]
    )
    window_end = args.window_end_tstar or final_tstar
    if args.window_start_tstar >= final_tstar or window_end > final_tstar:
        parser.error("Diagnostic window must lie within the requested run")
    sample_count = sum(
        args.window_start_tstar
        <= step * settings["coarse_dt"] * settings["speed"] / settings["diameter"]
        <= window_end
        for step in range(args.load_interval, args.steps + 1, args.load_interval)
    )
    if sample_count < 2:
        parser.error("Diagnostic window needs at least two load samples")

    args.output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment["LBM_GPU_MAP"] = devices
    viscosity = settings["speed"] * settings["diameter"] / args.reynolds
    report = {
        "status": "running",
        "role": (
            f"Re={args.reynolds} physical diagnostic trial; "
            "no automatic physical acceptance"
        ),
        "case": {
            "package_version": settings["version"],
            "reynolds": args.reynolds,
            "speed": settings["speed"],
            "diameter": settings["diameter"],
            "center": settings["center"],
            "sphere_subdivisions": settings["subdivisions"],
            "wake_perturbation_amplitude": settings["perturbation"],
            "viscosity": viscosity,
            "domain_cells": settings["domain_cells"],
            "level_cells": settings["level_cells"],
        },
        "runtime": {
            "ranks": args.ranks,
            "gpu_devices": devices,
            "requested_coarse_steps": args.steps,
            "metrics_interval": args.metrics_interval,
            "load_interval": args.load_interval,
        },
        "evidence": {
            "solver_sha256": sha256_file(solver),
            "input_sha256": sha256_file(inputs),
            "package_header_sha256": sha256_file(settings["package"] / "Header"),
            "layout_sha256": sha256_file(settings["layout"]),
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
    }
    if sample_points_input is not None:
        report["evidence"]["sample_points_input_path"] = str(sample_points_input)
        report["evidence"]["sample_points_input_sha256"] = sha256_file(
            sample_points_input
        )
    result_path = args.output / "result.json"

    def save() -> None:
        result_path.write_text(json.dumps(report, indent=2) + "\n")

    def command(*options: str) -> list[str]:
        return [
            args.mpirun,
            "-np",
            str(args.ranks),
            "python3",
            str(RANK_WRAPPER),
            str(solver),
            str(inputs),
            *options,
        ]

    try:
        solver_options = [
            f"package.path={settings['package']}",
            f"physics.nu={format_real(viscosity)}",
            f"max_step={args.steps}",
            "lbm3d.wall_time_limit_s=0",
            f"lbm3d.progress_interval={max(1, args.steps // 10)}",
            f"lbm3d.metrics_interval={args.metrics_interval}",
            f"ibm.load_interval={args.load_interval}",
            "amrex.the_arena_init_size=0",
        ]
        if args.export_center_plane:
            solver_options.extend(
                (
                    f"lbm3d.sample_plane_path={args.output / 'center_y.vtk'}",
                    "lbm3d.sample_plane_axis=1",
                    f"lbm3d.sample_plane_position={format_real(settings['center'][1])}",
                    f"lbm3d.sample_plane2_path={args.output / 'center_z.vtk'}",
                    "lbm3d.sample_plane2_axis=2",
                    f"lbm3d.sample_plane2_position={format_real(settings['center'][2])}",
                )
            )
        if sample_points_input is not None:
            solver_options.extend(
                (
                    f"lbm3d.sample_points_input={sample_points_input}",
                    f"lbm3d.sample_points_output={args.output / 'sample_points_output.csv'}",
                )
            )
        report["evidence"]["solver_command"] = command(*solver_options)
        save()
        start = time.perf_counter()
        with (args.output / "solver.log").open("w") as output:
            completed = subprocess.run(
                command(*solver_options),
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
        report["runtime"]["solver_wall_seconds"] = time.perf_counter() - start
        if completed.returncode:
            raise RuntimeError("Sparse-sphere solve failed; see solver.log")
        log = (args.output / "solver.log").read_text(errors="replace")
        summary, loads = parse_run(
            log,
            settings,
            args.steps,
            args.ranks,
            args.metrics_interval,
            args.load_interval,
            args.window_start_tstar,
            window_end,
            args.reynolds,
        )
        report["summary"] = summary
        report["evidence"]["solver_log_sha256"] = sha256_file(
            args.output / "solver.log"
        )
        with (args.output / "loads.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "coarse_step",
                    "tstar",
                    "force_x",
                    "force_y",
                    "force_z",
                    "torque_x",
                    "torque_y",
                    "torque_z",
                    "cd",
                    "cl_y",
                    "cl_z",
                )
            )
            for row in loads:
                writer.writerow(
                    (
                        row["coarse_step"],
                        row["tstar"],
                        *row["force"],
                        *row["torque"],
                        row["cd"],
                        row["cl_y"],
                        row["cl_z"],
                    )
                )
        report["evidence"]["loads_csv_sha256"] = sha256_file(args.output / "loads.csv")
        if args.export_center_plane:
            plane = args.output / "center_y.vtk"
            actual = args.output / "center_y_actual_grid.vtk"
            report["center_plane"] = convert_composite_plane(plane, actual)
            report["evidence"]["center_plane_sha256"] = sha256_file(actual)
            plane_xy = args.output / "center_z.vtk"
            actual_xy = args.output / "center_z_actual_grid.vtk"
            report["center_xy_plane"] = convert_composite_plane(plane_xy, actual_xy)
            report["evidence"]["center_xy_plane_sha256"] = sha256_file(actual_xy)
        if sample_points_input is not None:
            sample_points_output = args.output / "sample_points_output.csv"
            if not sample_points_output.is_file():
                raise ValueError("Solver did not write the requested point samples")
            report["evidence"]["sample_points_output_path"] = str(sample_points_output)
            report["evidence"]["sample_points_output_sha256"] = sha256_file(
                sample_points_output
            )
        if args.measure_step_time:
            timing_options = [
                f"package.path={settings['package']}",
                f"physics.nu={format_real(viscosity)}",
                "max_step=60",
                "lbm3d.wall_time_limit_s=0",
                "lbm3d.progress_interval=1000",
                "lbm3d.metrics_interval=0",
                "ibm.load_interval=1000",
                "lbm3d.timing=1",
                "amrex.the_arena_init_size=0",
            ]
            report["evidence"]["timing_command"] = command(*timing_options)
            with (args.output / "timing.log").open("w") as output:
                completed = subprocess.run(
                    command(*timing_options),
                    env=environment,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            if completed.returncode:
                raise RuntimeError("Pure-step timing failed; see timing.log")
            timing = TIMING.search((args.output / "timing.log").read_text())
            if timing is None:
                raise ValueError("Timing log lacks the 10+50 step marker")
            report["pure_step_timing"] = {
                "warmup_coarse_steps": 10,
                "measured_coarse_steps": 50,
                "collects_body_loads": False,
                "elapsed_max_seconds": float(timing.group(1)),
                "seconds_per_coarse_step": float(timing.group(2)),
            }
        report["status"] = "trial_complete"
        save()
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "completed_tstar": summary["completed_tstar"],
                    "window": summary["window"],
                },
                indent=2,
            )
        )
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
