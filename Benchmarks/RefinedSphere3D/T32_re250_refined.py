"""Run a configurable Re=250 refined-sphere pilot without full-field output."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from effective_plane_vtk import convert_composite_plane

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import RANK_WRAPPER, sha256_file, version_output  # noqa: E402


DEFAULT_REGIONS = (
    (60, 60, 60, 167, 131, 131),
    (132, 132, 132, 311, 251, 251),
)
INITIAL_DENSITY = 1.0
METRICS = re.compile(
    r"^LBM_COMPOSITE_METRICS step=(\d+) levels=(\d+) mass=([^ ]+) "
    r"momentum=([^ ]+) kinetic=([^\n]+)$",
    re.M,
)
LOAD = re.compile(r"^LBM_IBM_LOAD step=(\d+) force=([^ ]+) torque=([^\n]+)$", re.M)
FLUID_MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^\n]+)$",
    re.M,
)
FLUID_MASS_SAMPLE = re.compile(
    r"^LBM_IBM_FLUID_MASS step=(\d+) fluid_volume=([^ ]+) "
    r"fluid_mass=([^\n]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([^ ]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
RUN = re.compile(
    r"^LBM_RUN_REFINED package=.+ version=(\S+) units=(\S+) "
    r"ranks=(\d+) levels=(\d+) level_cells=([\d,]+) ratio=2 nu=([^\n]+)$",
    re.M,
)
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) (used|allocated)\s+"
    r"spread across MPI: \[(\d+) \.\.\. (\d+)\]"
)


def format_real(value: float) -> str:
    return f"{value:.17g}"


def parse_vector(text: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in text.split(","))
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Invalid three-component vector: {text}")
    return values


def surfel_geometry_metrics(
    package: Path, finest_level: int, finest_dx: float, sphere_diameter: float
) -> dict:
    cell_volume = finest_dx**3
    solid_volume = 0.0
    surface_area = 0.0
    solid_cells = 0
    cut_cells = 0
    thin_cut_cells = 0
    minimum_fluid_fraction = 1.0
    seen_surfels = set()
    files = sorted((package / f"Level{finest_level}" / "Surfels").glob("Box_*"))
    if not files:
        raise ValueError("Finest-level Surfel box files are missing")
    for box_file in files:
        with box_file.open() as stream:
            header = next(stream).split()
            fluid_count = int(header[2])
            direction_count = int(header[3])
            for _ in range(fluid_count):
                volume = float(next(stream).split()[3])
                fraction = volume / cell_volume
                solid_volume += cell_volume - volume
                if volume == 0.0:
                    solid_cells += 1
                else:
                    cut_cells += 1
                    minimum_fluid_fraction = min(minimum_fluid_fraction, fraction)
                    thin_cut_cells += fraction < 0.1
            for _ in range(direction_count):
                direction = next(stream).split()
                surfel = tuple(int(value) for value in direction[:4])
                if surfel not in seen_surfels:
                    seen_surfels.add(surfel)
                    surface_area += float(direction[-2])
                for _ in range(int(direction[-1])):
                    next(stream)
    radius = sphere_diameter / 2.0
    return {
        "solid_cells": solid_cells,
        "cut_cells": cut_cells,
        "cut_cells_below_0_1_fluid_fraction": thin_cut_cells,
        "minimum_positive_fluid_fraction": minimum_fluid_fraction,
        "solid_volume": solid_volume,
        "solid_volume_over_analytic": solid_volume
        / ((4.0 / 3.0) * math.pi * radius**3),
        "surface_area_over_analytic": surface_area / (4.0 * math.pi * radius**2),
    }


def write_centerline_probes(
    path: Path,
    sphere_center: tuple[float, float, float],
    sphere_diameter: float,
    finest_dx: float,
    finest_patch_hi_x: float,
) -> int:
    rear = sphere_center[0] + 0.5 * sphere_diameter
    first_x = rear + 0.5 * finest_dx
    last_x = min(rear + 4.0 * sphere_diameter, finest_patch_hi_x - 0.5 * finest_dx)
    x_count = 1 + int((last_x - first_x) / finest_dx)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z"))
        for step in range(x_count):
            x = first_x + step * finest_dx
            for y_offset in (-0.5, 0.5):
                for z_offset in (-0.5, 0.5):
                    writer.writerow(
                        (
                            format_real(x),
                            format_real(sphere_center[1] + y_offset * finest_dx),
                            format_real(sphere_center[2] + z_offset * finest_dx),
                        )
                    )
    return 4 * x_count


def hierarchy_plan(
    base_cells: tuple[int, int, int],
    coarse_dx: float,
    regions: tuple[tuple[int, int, int, int, int, int], ...],
    sphere_center: tuple[float, float, float],
    sphere_diameter: float,
    sponge_width_cells: int,
) -> list[dict]:
    if sponge_width_cells > 0 and (
        regions[0][0] < sponge_width_cells + 1
        or regions[0][3] > base_cells[0] - sponge_width_cells - 2
    ):
        raise ValueError("First patch must stay outside the x sponge")
    parent_lo = (0, 0, 0)
    parent_hi = tuple(cells - 1 for cells in base_cells)
    levels = [
        {
            "level": 0,
            "cell_width": coarse_dx,
            "valid_cells": math.prod(base_cells),
            "physical_lo": [0.0, 0.0, 0.0],
            "physical_hi": [cells * coarse_dx for cells in base_cells],
        }
    ]
    for level, region in enumerate(regions, start=1):
        lo = region[:3]
        hi = region[3:]
        if any(
            lower > upper or lower < parent_lower + 2 or upper > parent_upper - 2
            for lower, upper, parent_lower, parent_upper in zip(
                lo, hi, parent_lo, parent_hi
            )
        ):
            raise ValueError(
                f"Level {level} patch must stay two parent cells inside its parent"
            )
        parent_dx = coarse_dx / (1 << (level - 1))
        fine_lo = tuple(2 * value for value in lo)
        fine_hi = tuple(2 * value + 1 for value in hi)
        levels.append(
            {
                "level": level,
                "parent_index_lo": list(lo),
                "parent_index_hi": list(hi),
                "fine_index_lo": list(fine_lo),
                "fine_index_hi": list(fine_hi),
                "cell_width": parent_dx / 2.0,
                "valid_cells": math.prod(
                    2 * (upper - lower + 1) for lower, upper in zip(lo, hi)
                ),
                "physical_lo": [value * parent_dx for value in lo],
                "physical_hi": [(value + 1) * parent_dx for value in hi],
            }
        )
        parent_lo, parent_hi = fine_lo, fine_hi

    finest = levels[-1]
    fine_dx = finest["cell_width"]
    radius = sphere_diameter / 2.0
    if any(
        center - radius <= lower + 2 * fine_dx or center + radius >= upper - 2 * fine_dx
        for center, lower, upper in zip(
            sphere_center, finest["physical_lo"], finest["physical_hi"]
        )
    ):
        raise ValueError("Sphere needs two finest cells of patch clearance")
    x_lo = sponge_width_cells * coarse_dx
    x_hi = base_cells[0] * coarse_dx - x_lo
    if (
        sphere_center[0] - radius <= x_lo + coarse_dx
        or sphere_center[0] + radius >= x_hi - coarse_dx
    ):
        raise ValueError("Sphere must stay outside the level-0 x sponge")
    return levels


def input_text(args: argparse.Namespace, package: Path, regions: tuple) -> str:
    lengths = [cells * args.coarse_dx for cells in args.base_cells]
    lines = [
        "geometry.prob_lo = 0 0 0",
        "geometry.prob_hi = " + " ".join(format_real(value) for value in lengths),
        "geometry.is_periodic = 0 1 1",
        "amr.n_cell = " + " ".join(str(value) for value in args.base_cells),
        "amr.max_level = 0",
        f"amr.blocking_factor = {args.blocking_factor}",
        f"amr.max_grid_size = {args.max_grid_size}",
        f"refinement.n_levels = {args.levels}",
    ]
    for level, region in enumerate(regions, start=1):
        lines.append(
            f"refinement.level{level}.coarse_lo = "
            + " ".join(str(value) for value in region[:3])
        )
        lines.append(
            f"refinement.level{level}.coarse_hi = "
            + " ".join(str(value) for value in region[3:])
        )
    lines.extend(
        [
            "case.kind = sphere_static",
            f"sphere.radius = {format_real(args.sphere_diameter / 2.0)}",
            f"sphere.subdivisions = {args.subdivisions}",
            f"sphere.center_x = {format_real(args.sphere_center[0])}",
            f"sphere.center_y = {format_real(args.sphere_center[1])}",
            f"sphere.center_z = {format_real(args.sphere_center[2])}",
            f"sphere.ux = {format_real(args.speed)}",
            "sphere.inlet_outlet = 1",
            f"sphere.sponge_width_cells = {args.sponge_width_cells}",
            f"sphere.wake_perturbation_amplitude = {format_real(args.wake_perturbation)}",
            f"package.path = {package}",
            "amrex.the_arena_init_size = 0",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_solver_log(
    log: str, args: argparse.Namespace, levels: list[dict]
) -> tuple[dict, list[dict]]:
    done = DONE.search(log)
    run = RUN.search(log)
    fluid = FLUID_MASS.search(log)
    if done is None or run is None or fluid is None:
        raise ValueError("Refined solver did not print its final package state")
    completed_steps = int(done.group(1))
    if completed_steps <= 0:
        raise ValueError("Refined solver completed no coarse steps")
    time_physical = float(done.group(2))
    coarse_dt = time_physical / completed_steps
    runtime_nu = float(run.group(6))
    level_steps = [int(value) for value in done.group(4).split(",")]
    expected_steps = [completed_steps * (1 << level) for level in range(args.levels)]
    if (
        completed_steps != args.steps
        or int(done.group(3)) != 2 * completed_steps
        or len(level_steps) != args.levels
        or level_steps != expected_steps
        or run.group(1) != "LBM3D_CASE_V11"
        or run.group(2) != "dimensionless"
        or int(run.group(3)) != args.ranks
        or int(run.group(4)) != args.levels
        or not math.isfinite(time_physical)
        or not math.isfinite(runtime_nu)
        or abs(runtime_nu - args.speed * args.sphere_diameter / args.reynolds) > 1.0e-12
        or abs(coarse_dt - args.coarse_dx) > 1.0e-12 * max(1.0, args.coarse_dx)
    ):
        raise ValueError("Refined solver completion differs from the requested case")

    metrics = []
    for (
        step_text,
        level_text,
        mass_text,
        momentum_text,
        kinetic_text,
    ) in METRICS.findall(log):
        step = int(step_text)
        mass = float(mass_text)
        momentum = parse_vector(momentum_text)
        kinetic = float(kinetic_text)
        if (
            int(level_text) != args.levels
            or not all(math.isfinite(value) for value in (mass, kinetic, *momentum))
            or mass <= 0.0
            or kinetic < 0.0
        ):
            raise ValueError("Composite metric is nonphysical or has wrong level count")
        metrics.append(
            {
                "step": step,
                "tstar": step * coarse_dt * args.speed / args.sphere_diameter,
                "lattice_mass": mass,
                "lattice_momentum": momentum,
                "lattice_kinetic": kinetic,
            }
        )
    if not metrics or metrics[-1]["step"] != args.steps:
        raise ValueError("Final composite metric is missing")

    fluid_mass_samples = []
    for step_text, volume_text, mass_text in FLUID_MASS_SAMPLE.findall(log):
        step = int(step_text)
        volume = float(volume_text)
        mass = float(mass_text)
        if not all(math.isfinite(value) and value > 0.0 for value in (volume, mass)):
            raise ValueError("Online composite fluid mass is invalid")
        fluid_mass_samples.append(
            {
                "step": step,
                "tstar": step * coarse_dt * args.speed / args.sphere_diameter,
                "fluid_volume": volume,
                "fluid_mass": mass,
            }
        )
    expected_mass_steps = [
        row["step"]
        for row in metrics
        if row["step"] == 1 or row["step"] % args.metrics_interval == 0
    ]
    if [row["step"] for row in fluid_mass_samples] != expected_mass_steps:
        raise ValueError("Online fluid mass must match the metrics sampling steps")

    area = math.pi * args.sphere_diameter**2 / 4.0
    dynamic_force = 0.5 * INITIAL_DENSITY * args.speed**2 * area
    loads = []
    for step_text, force_text, torque_text in LOAD.findall(log):
        step = int(step_text)
        force = parse_vector(force_text)
        torque = parse_vector(torque_text)
        loads.append(
            {
                "step": step,
                "tstar": step * coarse_dt * args.speed / args.sphere_diameter,
                "force": force,
                "torque": torque,
                "cd": force[0] / dynamic_force,
                "cl_y": force[1] / dynamic_force,
                "cl_z": force[2] / dynamic_force,
                "cm": tuple(
                    value / (dynamic_force * args.sphere_diameter) for value in torque
                ),
            }
        )
    if not loads or any(
        second["step"] <= first["step"] for first, second in zip(loads, loads[1:])
    ):
        raise ValueError("Body-load series is missing or out of order")
    if loads[-1]["step"] != args.steps and args.steps % args.load_interval == 0:
        raise ValueError("Final requested body load is missing")

    final_fluid_volume = float(fluid.group(2))
    final_fluid_mass = float(fluid.group(3))
    if int(fluid.group(1)) != args.steps or not all(
        math.isfinite(value) and value > 0.0
        for value in (final_fluid_volume, final_fluid_mass)
    ):
        raise ValueError("Final composite fluid mass is invalid")
    if any(row["fluid_volume"] != final_fluid_volume for row in fluid_mass_samples):
        raise ValueError("Online and final composite fluid volumes differ")
    if fluid_mass_samples[-1]["step"] == args.steps and not math.isclose(
        fluid_mass_samples[-1]["fluid_mass"], final_fluid_mass, rel_tol=1.0e-14
    ):
        raise ValueError("Online and final composite fluid masses differ")
    base_volume = math.prod(levels[0]["physical_hi"])
    solid_volume = base_volume - final_fluid_volume
    if not 0.0 < solid_volume < args.sphere_diameter**3:
        raise ValueError("Final Surfel solid volume is outside the sphere envelope")
    window_end = args.window_end_tstar
    if window_end is None:
        window_end = args.steps * coarse_dt * args.speed / args.sphere_diameter
    selected = [
        row for row in loads if args.window_start_tstar <= row["tstar"] <= window_end
    ]
    if len(selected) < 2:
        raise ValueError("The selected t* window needs at least two load samples")

    arena = {}
    for kind, lower, upper in ARENA.findall(log):
        arena[f"{kind}_mb_range"] = [int(lower), int(upper)]
    if not arena:
        raise ValueError("AMReX Arena peak GPU memory is missing")
    summary = {
        "completed_steps": completed_steps,
        "time_physical": time_physical,
        "coarse_dt": coarse_dt,
        "final_tstar": completed_steps * coarse_dt * args.speed / args.sphere_diameter,
        "level_steps": level_steps,
        "level_cells": [int(value) for value in run.group(5).split(",")],
        "final_composite_lattice_metrics": metrics[-1],
        "final_fluid_volume": final_fluid_volume,
        "final_fluid_mass": final_fluid_mass,
        "surfel_solid_volume": solid_volume,
        "window": {
            "start_tstar": args.window_start_tstar,
            "end_tstar": window_end,
            "sample_count": len(selected),
            "cd_mean": statistics.mean(row["cd"] for row in selected),
            "cd_std": statistics.pstdev(row["cd"] for row in selected),
            "cl_y_mean": statistics.mean(row["cl_y"] for row in selected),
            "cl_z_mean": statistics.mean(row["cl_z"] for row in selected),
            "cl_y_std": statistics.pstdev(row["cl_y"] for row in selected),
            "cl_z_std": statistics.pstdev(row["cl_z"] for row in selected),
        },
        "arena": arena,
        "lattice_metrics_samples": metrics,
        "fluid_mass_samples": fluid_mass_samples,
    }
    if summary["level_cells"] != [level["valid_cells"] for level in levels]:
        raise ValueError("Solver level cell counts differ from the hierarchy plan")
    return summary, loads


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-cells", type=int, nargs=3, default=(384, 192, 192))
    parser.add_argument("--coarse-dx", type=float, default=1.0)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--region", type=int, nargs=6, action="append")
    parser.add_argument("--sphere-diameter", type=float, default=12.0)
    parser.add_argument(
        "--sphere-center", type=float, nargs=3, default=(96.0, 96.0, 96.0)
    )
    parser.add_argument("--speed", type=float, default=0.1)
    parser.add_argument("--reynolds", type=float, default=250.0)
    parser.add_argument("--subdivisions", type=int, default=3)
    parser.add_argument("--wake-perturbation", type=float, default=0.01)
    parser.add_argument("--sponge-width-cells", type=int, default=24)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--gpu-devices")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--window-start-tstar", type=float, default=0.0)
    parser.add_argument("--window-end-tstar", type=float)
    parser.add_argument("--metrics-interval", type=int, default=10)
    parser.add_argument("--load-interval", type=int, default=2)
    parser.add_argument("--blocking-factor", type=int, default=8)
    parser.add_argument("--max-grid-size", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--export-center-plane", action="store_true")
    args = parser.parse_args()

    if args.levels < 2 or args.levels > 17:
        parser.error("--levels must be 2..17")
    regions = tuple(tuple(region) for region in (args.region or DEFAULT_REGIONS))
    if len(regions) != args.levels - 1:
        parser.error("Supply one --region LOX LOY LOZ HIX HIY HIZ per child level")
    if (
        any(cells <= 0 for cells in args.base_cells)
        or not all(
            math.isfinite(value) and value > 0.0
            for value in (
                args.coarse_dx,
                args.sphere_diameter,
                args.speed,
                args.reynolds,
            )
        )
        or not all(math.isfinite(value) for value in args.sphere_center)
        or not math.isfinite(args.wake_perturbation)
        or args.wake_perturbation < 0.0
        or args.subdivisions < 0
        or args.subdivisions > 7
        or args.sponge_width_cells < 0
        or args.ranks < 1
        or args.steps < 1
        or args.metrics_interval < 1
        or args.load_interval < 1
        or args.blocking_factor < 1
        or args.max_grid_size < 1
        or args.timeout <= 0.0
        or args.window_start_tstar < 0.0
        or args.window_end_tstar is not None
        and args.window_end_tstar <= args.window_start_tstar
    ):
        parser.error("Invalid physical, grid, runtime or statistics-window parameter")
    if args.speed * math.sqrt(3.0) >= 0.3:
        parser.error("The D3Q19 inlet Mach number must be below 0.3")
    gpu_devices = args.gpu_devices or ",".join(
        str(index) for index in range(args.ranks)
    )
    if len(gpu_devices.split(",")) != args.ranks:
        parser.error("--gpu-devices must list one device per rank")
    try:
        levels = hierarchy_plan(
            tuple(args.base_cells),
            args.coarse_dx,
            regions,
            tuple(args.sphere_center),
            args.sphere_diameter,
            args.sponge_width_cells,
        )
    except ValueError as error:
        parser.error(str(error))
    estimated_final_tstar = (
        args.steps * args.coarse_dx * args.speed / args.sphere_diameter
    )
    if args.window_start_tstar >= estimated_final_tstar:
        parser.error("The load window begins after the pilot end")
    if (
        args.window_end_tstar is not None
        and args.window_end_tstar > estimated_final_tstar
    ):
        parser.error("The load window ends after the pilot end")
    window_end = args.window_end_tstar or estimated_final_tstar
    expected_window_samples = sum(
        args.window_start_tstar
        <= step * args.coarse_dx * args.speed / args.sphere_diameter
        <= window_end
        for step in range(args.load_interval, args.steps + 1, args.load_interval)
    )
    if expected_window_samples < 2:
        parser.error("The load window needs at least two sampled coarse steps")

    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    input_path = args.output / "inputs"
    preprocess_log = args.output / "preprocess.log"
    solver_log = args.output / "solver.log"
    center_plane = args.output / "center_y.vtk"
    actual_grid = args.output / "center_y_actual_grid.vtk"
    probe_input = args.output / "centerline_points.csv"
    probe_output = args.output / "centerline_values.csv"
    load_csv = args.output / "loads.csv"
    result_path = args.output / "result.json"
    package = args.output / "package"
    nu = args.speed * args.sphere_diameter / args.reynolds
    environment = os.environ.copy()
    environment["LBM_GPU_MAP"] = gpu_devices
    preprocess_environment = os.environ.copy()
    preprocess_environment.pop("LBM_GPU_MAP", None)
    preprocess_environment.pop("CUDA_VISIBLE_DEVICES", None)
    report = {
        "status": "running",
        "role": "diagnostic trial; physical acceptance needs convergence checks",
        "case": f"Re={args.reynolds:g} static sphere on fixed local refinement",
        "base_cells": args.base_cells,
        "coarse_dx": args.coarse_dx,
        "levels": levels,
        "sphere": {
            "diameter_physical": args.sphere_diameter,
            "diameter_finest_cells": args.sphere_diameter / levels[-1]["cell_width"],
            "center_physical": args.sphere_center,
            "subdivisions": args.subdivisions,
            "wake_perturbation_amplitude": args.wake_perturbation,
        },
        "flow": {
            "initial_density": INITIAL_DENSITY,
            "speed": args.speed,
            "reynolds": args.reynolds,
            "viscosity": nu,
            "sponge_width_coarse_cells": args.sponge_width_cells,
        },
        "runtime": {
            "ranks": args.ranks,
            "gpu_devices": gpu_devices,
            "requested_coarse_steps": args.steps,
            "metrics_interval": args.metrics_interval,
            "load_interval": args.load_interval,
        },
        "evidence": {
            "preprocess_sha256": sha256_file(preprocess),
            "solver_sha256": sha256_file(solver),
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_memory_before": version_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader",
                ]
            ),
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
    }

    def save() -> None:
        result_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        input_path.write_text(input_text(args, package, regions))
        report["evidence"]["input_sha256"] = sha256_file(input_path)
        save()

        def command(binary: Path, *options: str, gpu: bool) -> list[str]:
            arguments = [
                args.mpirun,
                "-np",
                str(args.ranks),
            ]
            if gpu:
                arguments.extend(("python3", str(RANK_WRAPPER)))
            arguments.extend((str(binary), str(input_path), *options))
            return arguments

        start = time.perf_counter()
        preprocess_command = command(preprocess, gpu=False)
        with preprocess_log.open("w") as output:
            completed = subprocess.run(
                preprocess_command,
                env=preprocess_environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
        report["runtime"]["preprocess_seconds"] = time.perf_counter() - start
        if completed.returncode != 0:
            raise RuntimeError(f"Preprocess failed: {preprocess_log}")
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V11":
            raise ValueError("Preprocess did not complete a V11 refined Surfel package")
        report["evidence"]["package_header_sha256"] = sha256_file(package / "Header")
        report["geometry"] = surfel_geometry_metrics(
            package, args.levels - 1, levels[-1]["cell_width"], args.sphere_diameter
        )
        report["evidence"]["preprocess_command"] = preprocess_command
        save()

        solver_options = [
            f"physics.nu={format_real(nu)}",
            f"max_step={args.steps}",
            "lbm3d.wall_time_limit_s=0",
            f"lbm3d.progress_interval={max(1, args.steps // 4)}",
            f"lbm3d.metrics_interval={args.metrics_interval}",
            f"ibm.load_interval={args.load_interval}",
            "amrex.the_arena_init_size=0",
        ]
        if args.export_center_plane:
            probe_count = write_centerline_probes(
                probe_input,
                tuple(args.sphere_center),
                args.sphere_diameter,
                levels[-1]["cell_width"],
                levels[-1]["physical_hi"][0],
            )
            report["evidence"]["centerline_input_sha256"] = sha256_file(probe_input)
            report["runtime"]["centerline_probe_count"] = probe_count
            solver_options.extend(
                [
                    f"lbm3d.sample_plane_path={center_plane}",
                    "lbm3d.sample_plane_axis=1",
                    f"lbm3d.sample_plane_position={format_real(args.sphere_center[1])}",
                    f"lbm3d.sample_points_input={probe_input}",
                    f"lbm3d.sample_points_output={probe_output}",
                ]
            )
        solver_command = command(solver, *solver_options, gpu=True)
        start = time.perf_counter()
        with solver_log.open("w") as output:
            completed = subprocess.run(
                solver_command,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                check=False,
            )
        report["runtime"]["solver_seconds"] = time.perf_counter() - start
        if completed.returncode != 0:
            raise RuntimeError(f"Solver failed: {solver_log}")
        summary, loads = parse_solver_log(
            solver_log.read_text(errors="replace"), args, levels
        )
        if args.export_center_plane:
            mesh = convert_composite_plane(center_plane, actual_grid)
            report["evidence"]["center_plane_path"] = str(center_plane)
            report["evidence"]["center_plane_sha256"] = sha256_file(center_plane)
            report["runtime"]["center_plane_bytes"] = center_plane.stat().st_size
            report["evidence"]["actual_grid_path"] = str(actual_grid)
            report["evidence"]["actual_grid_sha256"] = sha256_file(actual_grid)
            report["runtime"]["actual_grid_bytes"] = mesh["bytes"]
            report["runtime"]["actual_grid_cells"] = mesh["cells"]
            report["runtime"]["actual_grid_cells_per_level"] = mesh["cells_per_level"]
            with probe_output.open(newline="") as stream:
                if sum(1 for _ in csv.DictReader(stream)) != probe_count:
                    raise ValueError("Composite centerline probe count is incomplete")
            report["evidence"]["centerline_output_sha256"] = sha256_file(probe_output)
        with load_csv.open("w", newline="") as stream:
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
                    "cm_x",
                    "cm_y",
                    "cm_z",
                )
            )
            for row in loads:
                writer.writerow(
                    (
                        row["step"],
                        row["tstar"],
                        *row["force"],
                        *row["torque"],
                        row["cd"],
                        row["cl_y"],
                        row["cl_z"],
                        *row["cm"],
                    )
                )
        report["summary"] = summary
        report["evidence"]["load_csv_sha256"] = sha256_file(load_csv)
        report["evidence"]["solver_command"] = solver_command
        report["evidence"]["gpu_memory_after"] = version_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader",
            ]
        )
        report["status"] = "trial_complete"
        save()
        shutil.rmtree(package)
        print(
            json.dumps(
                {"status": report["status"], "window": summary["window"]}, indent=2
            )
        )
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
