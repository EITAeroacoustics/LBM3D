"""Check V11 Surfels, V10 zero-Surfel regression and final composite samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import (  # noqa: E402
    RANK_WRAPPER,
    run_plain,
    run_stream,
    sha256_file,
    version_output,
)


COARSE_CELLS = 32
LEVEL_CELLS = COARSE_CELLS**3
LEVEL_COUNT = 4
POPULATION_BYTES = 4
STEPS = (0, 1, 2, 10)
RANKS = (1, 2, 4)
PROBE_COORDINATES = (
    (17.0, 16.0, 16.0),
    (19.0, 16.0, 16.0),
    (23.0, 16.0, 16.0),
    (28.0, 16.0, 16.0),
    (16.0, 17.0, 16.0),
    (15.0, 16.0, 16.0),
)
PROBE_LEVELS = (3, 2, 1, 0, 3, 3)
PLANE_POINTS = (COARSE_CELLS * 8) ** 2
PLANE_LEVEL_COUNTS = {0: 49152, 1: 12288, 2: 3072, 3: 1024}
FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=4 "
    r"cells=32768,32768,32768,32768 bytes=(\d+)$",
    re.M,
)
CHECK = re.compile(
    r"^REFINED_SURFEL_CHECK ranks=(\d+) surfels=(\d+) "
    r"level_steps=([\d,]+) time=([\d.eE+-]+) "
    r"coarse_dt=([\d.eE+-]+) fluid_volume=([\d.eE+-]+) "
    r"fluid_mass=([\d.eE+-]+)$",
    re.M,
)
LOAD = re.compile(
    r"^REFINED_SURFEL_LOAD step=(\d+) force=([\d.eE+,-]+) "
    r"torque=([\d.eE+,-]+)$",
    re.M,
)
PRODUCTION_LOAD = re.compile(
    r"^LBM_IBM_LOAD step=(\d+) force=([\d.eE+,-]+) "
    r"torque=([\d.eE+,-]+)$",
    re.M,
)
PRODUCTION_MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([\d.eE+-]+) "
    r"fluid_mass=([\d.eE+-]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([\d.eE+-]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
PACKAGE = re.compile(
    r"^REFINEMENT_PACKAGE_PASS ranks=(\d+) levels=4 "
    r"level0_cells=32768 level1_cells=32768 level2_cells=32768 "
    r"level3_cells=32768 surfel_level=3 "
    r"surfel_directions=(\d+) surfel_fluid_cells=(\d+)$",
    re.M,
)


def input_text(package: Path, with_surfels: bool) -> str:
    refinement = (
        "refinement.n_levels = 4\n"
        "refinement.level1.coarse_lo = 8 8 8\n"
        "refinement.level1.coarse_hi = 23 23 23\n"
        "refinement.level2.coarse_lo = 24 24 24\n"
        "refinement.level2.coarse_hi = 39 39 39\n"
        "refinement.level3.coarse_lo = 56 56 56\n"
        "refinement.level3.coarse_hi = 71 71 71\n"
    )
    if with_surfels:
        case = (
            "case.kind = sphere_static\n"
            "sphere.radius = 0.75\n"
            "sphere.subdivisions = 2\n"
            "sphere.ux = 0.02\n"
            "sphere.inlet_outlet = 1\n"
            "sphere.sponge_width_cells = 2\n"
        )
        periodicity = "0 1 1"
    else:
        case = (
            "case.kind = uniform\n"
            "case.rho = 1.125\n"
            "case.ux = 0.0125\n"
            "case.uy = -0.025\n"
            "case.uz = 0.05\n"
        )
        periodicity = "1 1 1"
    return (
        f"package.path = {package}\n"
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        f"geometry.is_periodic = {periodicity}\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 16\n"
        f"{refinement}"
        f"{case}"
        "physics.nu = 0.1\n"
        "max_step = 0\n"
        "amrex.the_arena_init_size = 0\n"
    )


def gpu_map(ranks: int) -> str:
    return ",".join(str(rank) for rank in range(ranks))


def command(
    mpirun: str,
    binary: Path,
    inputs: Path,
    ranks: int,
    steps: int,
    *extra: str,
    contract_run: bool,
) -> list[str]:
    return [
        mpirun,
        "-np",
        str(ranks),
        "python3",
        str(RANK_WRAPPER),
        str(binary),
        str(inputs),
        *extra,
        "physics.nu=0.1",
        "amrex.the_arena_init_size=0",
        f"test.steps={steps}" if contract_run else f"max_step={steps}",
    ]


def parse_loads(
    log: str, pattern: re.Pattern[str], steps: int
) -> list[tuple[float, ...]]:
    matches = pattern.findall(log)
    if [int(step) for step, _, _ in matches] != list(range(1, steps + 1)):
        raise ValueError(f"Expected one load for each coarse step 1..{steps}")
    loads = []
    for _, force_text, torque_text in matches:
        values = tuple(
            float(value) for value in (*force_text.split(","), *torque_text.split(","))
        )
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("Surfel load has a non-finite or missing component")
        loads.append(values)
    return loads


def same_loads(
    actual: list[tuple[float, ...]], reference: list[tuple[float, ...]]
) -> bool:
    return len(actual) == len(reference) and all(
        abs(value - expected) <= 1.0e-10
        for row, baseline in zip(actual, reference)
        for value, expected in zip(row, baseline)
    )


def check_probes(path: Path, with_surfels: bool) -> bytes:
    content = path.read_bytes()
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(PROBE_COORDINATES):
        raise ValueError(f"Wrong number of final sample points: {path}")
    for position, (row, requested, level) in enumerate(
        zip(rows, PROBE_COORDINATES, PROBE_LEVELS)
    ):
        if int(row["point"]) != position or int(row["level"]) != level:
            raise ValueError(f"Final sample point selected the wrong level: {path}")
        dx = 1.0 / (1 << level)
        for axis, coordinate in zip("xyz", requested):
            if (
                float(row[axis]) != coordinate
                or abs(float(row[f"cell_{axis}"]) - coordinate) > 0.5 * dx + 1e-12
            ):
                raise ValueError(f"Final sample point has the wrong coordinate: {path}")
        macro = tuple(float(row[name]) for name in ("rho", "ux", "uy", "uz"))
        if macro[0] <= 0.0 or not all(math.isfinite(value) for value in macro):
            raise ValueError(f"Final sample point is invalid: {path}")
        if not with_surfels and any(
            abs(value - expected) > 1e-7
            for value, expected in zip(macro, (1.125, 0.0125, -0.025, 0.05))
        ):
            raise ValueError(f"Uniform final sample point changed: {path}")
    return content


def check_composite_plane(path: Path) -> tuple[float, ...]:
    lines = path.read_text().splitlines()
    vector_header = 10 + PLANE_POINTS
    level_header = vector_header + 1 + PLANE_POINTS
    level_first = level_header + 2
    if (
        len(lines) != level_first + PLANE_POINTS
        or lines[:5]
        != [
            "# vtk DataFile Version 3.0",
            "LBM3D composite macroscopic plane",
            "ASCII",
            "DATASET STRUCTURED_POINTS",
            "DIMENSIONS 256 1 256",
        ]
        or lines[7] != f"POINT_DATA {PLANE_POINTS}"
        or lines[8:10] != ["SCALARS rho double 1", "LOOKUP_TABLE default"]
        or lines[vector_header] != "VECTORS velocity double"
        or lines[level_header : level_header + 2]
        != ["SCALARS refinement_level int 1", "LOOKUP_TABLE default"]
    ):
        raise ValueError(f"Malformed composite VTK plane: {path}")
    origin = tuple(float(value) for value in lines[5].split()[1:])
    spacing = tuple(float(value) for value in lines[6].split()[1:])
    if origin != (0.0625, 16.0625, 0.0625) or spacing != (0.125,) * 3:
        raise ValueError(f"Composite VTK plane has the wrong physical position: {path}")
    level_values = tuple(int(value) for value in lines[level_first:])
    if Counter(level_values) != PLANE_LEVEL_COUNTS:
        raise ValueError(f"Composite VTK plane has the wrong level coverage: {path}")
    macros = tuple(
        float(value)
        for line in (*lines[10:vector_header], *lines[vector_header + 1 : level_header])
        for value in line.split()
    )
    if len(macros) != 4 * PLANE_POINTS or not all(
        math.isfinite(value) for value in macros
    ):
        raise ValueError(f"Composite VTK plane has invalid macro fields: {path}")
    return macros


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("package_contract", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    contract = args.contract.resolve(strict=True)
    package_contract = args.package_contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    field_bytes = LEVEL_COUNT * LEVEL_CELLS * 19 * POPULATION_BYTES
    report: dict = {
        "status": "running",
        "scope": "V11 finest-patch Surfel; V10 periodic zero-Surfel regression",
        "mesh": {
            "coarse_cells": [32, 32, 32],
            "valid_cells_per_level": LEVEL_CELLS,
            "levels": LEVEL_COUNT,
            "ratio": 2,
            "finest_cell_width": 0.125,
            "sphere_radius_physical": 0.75,
            "sphere_diameter_finest_cells": 12,
        },
        "criteria": {
            "rank_bytes": "all 19 AA stored components equal on each level",
            "steps": "0, 1, 2, 10 coarse steps; level factors 1, 2, 4, 8",
            "mass": "finite composite fluid mass; rank parity; bounded open-flow drift",
            "loads": "one integrated finest-substep load per coarse step; rank parity",
            "zero_surfel": "V10 package and four-level rank parity",
            "final_samples": "physical point CSV and composite x-z VTK match 1/2/4 ranks",
        },
        "evidence": {
            "preprocess_sha256": sha256_file(preprocess),
            "contract_sha256": sha256_file(contract),
            "package_contract_sha256": sha256_file(package_contract),
            "solver_sha256": sha256_file(solver),
            "script_sha256": sha256_file(Path(__file__)),
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_inventory": version_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
            ),
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
        "cases": {},
    }
    report_path = args.run_root / "result.json"

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with tempfile.TemporaryDirectory(prefix="lbm3d-refined-sphere-") as temporary:
            temporary_path = Path(temporary)
            for case_name, with_surfels in (
                ("v11_sphere", True),
                ("v10_uniform", False),
            ):
                inputs = temporary_path / f"{case_name}.inputs"
                package = temporary_path / f"{case_name}.package"
                inputs.write_text(input_text(package, with_surfels))
                preprocess_log = args.run_root / f"{case_name}-preprocess.log"
                environment = os.environ.copy()
                environment.pop("CUDA_VISIBLE_DEVICES", None)
                environment.pop("LBM_GPU_MAP", None)
                with preprocess_log.open("w") as output:
                    completed = subprocess.run(
                        [str(preprocess), str(inputs)],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env=environment,
                        timeout=args.timeout,
                        check=False,
                    )
                if completed.returncode:
                    raise RuntimeError(f"Preprocess failed: {preprocess_log}")
                expected_version = (
                    "LBM3D_CASE_V11" if with_surfels else "LBM3D_CASE_V10"
                )
                version = package.joinpath("Header").read_text().splitlines()[0]
                if (
                    version != expected_version
                    or not package.joinpath("Complete").is_file()
                ):
                    raise ValueError(
                        f"Wrong or incomplete {case_name} package: {version}"
                    )

                case_report: dict = {
                    "package_version": version,
                    "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
                    "preprocess_log": str(preprocess_log),
                    "runs": [],
                }
                probe_input = temporary_path / f"{case_name}-probes.csv"
                probe_input.write_text(
                    "x,y,z\n"
                    + "".join(f"{x:g},{y:g},{z:g}\n" for x, y, z in PROBE_COORDINATES)
                )
                case_report["probe_input_sha256"] = sha256_file(probe_input)
                report["cases"][case_name] = case_report
                if with_surfels:
                    reference_counts: tuple[int, int] | None = None
                    for ranks in RANKS:
                        log_path = (
                            args.run_root / f"{case_name}-package-rank{ranks}.log"
                        )
                        exit_code, log = run_plain(
                            [
                                args.mpirun,
                                "-np",
                                str(ranks),
                                "python3",
                                str(RANK_WRAPPER),
                                str(package_contract),
                                str(inputs),
                            ],
                            gpu_map(ranks),
                            log_path,
                            args.timeout,
                        )
                        match = PACKAGE.search(log)
                        if (
                            exit_code != 0
                            or match is None
                            or int(match.group(1)) != ranks
                        ):
                            raise RuntimeError(f"V11 package remap failed: {log_path}")
                        counts = (int(match.group(2)), int(match.group(3)))
                        if reference_counts is None:
                            reference_counts = counts
                        elif counts != reference_counts:
                            raise ValueError(
                                f"V11 Surfel records changed on remap: {log_path}"
                            )
                        case_report.setdefault("package_remap", []).append(
                            {
                                "ranks": ranks,
                                "surfel_directions": counts[0],
                                "surfel_fluid_cells": counts[1],
                                "log": str(log_path),
                            }
                        )
                mass_at_zero: float | None = None
                step_zero_field: bytes | None = None
                final_reference_loads: list[tuple[float, ...]] | None = None
                final_reference_mass: float | None = None
                for steps in STEPS:
                    reference_levels: list[bytes] | None = None
                    reference_mass: float | None = None
                    reference_volume: float | None = None
                    reference_loads: list[tuple[float, ...]] | None = None
                    for ranks in RANKS:
                        label = f"{case_name}-step{steps}-rank{ranks}"
                        log_path = args.run_root / f"{label}.log"
                        exit_code, log, field = run_stream(
                            command(
                                args.mpirun,
                                contract,
                                inputs,
                                ranks,
                                steps,
                                contract_run=True,
                            ),
                            gpu_map(ranks),
                            field_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        marker = FIELD.search(log)
                        check = CHECK.search(log)
                        if (
                            exit_code != 0
                            or marker is None
                            or int(marker.group(1)) != field_bytes
                            or check is None
                            or "REFINED_SURFEL_PASS" not in log
                        ):
                            raise RuntimeError(f"Refined contract failed: {log_path}")
                        actual_ranks = int(check.group(1))
                        actual_surfels = int(check.group(2))
                        level_steps = tuple(
                            int(value) for value in check.group(3).split(",")
                        )
                        time = float(check.group(4))
                        coarse_dt = float(check.group(5))
                        fluid_volume = float(check.group(6))
                        fluid_mass = float(check.group(7))
                        if (
                            actual_ranks != ranks
                            or actual_surfels != int(with_surfels)
                            or level_steps
                            != tuple(steps * (1 << level) for level in range(4))
                            or abs(time - steps * coarse_dt) > 1.0e-12
                            or not 0.0 < fluid_mass < 2.0 * fluid_volume
                        ):
                            raise ValueError(f"Invalid refined state: {log_path}")
                        missing_volume = 32.0**3 - fluid_volume
                        if with_surfels and not 0.0 < missing_volume < 8.0:
                            raise ValueError(
                                f"Surfel volume missing or excessive: {log_path}"
                            )
                        if not with_surfels and abs(missing_volume) > 1.0e-10:
                            raise ValueError(f"Zero-Surfel volume changed: {log_path}")
                        loads = parse_loads(log, LOAD, steps) if with_surfels else []
                        if not with_surfels and LOAD.search(log):
                            raise ValueError(
                                f"Zero-Surfel run emitted loads: {log_path}"
                            )
                        level_size = LEVEL_CELLS * 19 * POPULATION_BYTES
                        levels = [
                            field[level * level_size : (level + 1) * level_size]
                            for level in range(LEVEL_COUNT)
                        ]
                        if reference_levels is None:
                            reference_levels = levels
                            reference_mass = fluid_mass
                            reference_volume = fluid_volume
                            reference_loads = loads
                        elif (
                            levels != reference_levels
                            or abs(fluid_mass - reference_mass) > 1.0e-10 * fluid_volume
                            or abs(fluid_volume - reference_volume)
                            > 1.0e-12 * fluid_volume
                            or not same_loads(loads, reference_loads)
                        ):
                            raise ValueError(
                                f"Rank-dependent refined state: {log_path}"
                            )
                        if steps == 0 and ranks == 1:
                            mass_at_zero = fluid_mass
                            step_zero_field = field
                        if steps == 10 and ranks == 1:
                            final_reference_loads = loads
                            final_reference_mass = fluid_mass
                        case_report["runs"].append(
                            {
                                "steps": steps,
                                "ranks": ranks,
                                "level_steps": level_steps,
                                "time": time,
                                "coarse_dt": coarse_dt,
                                "fluid_volume": fluid_volume,
                                "fluid_mass": fluid_mass,
                                "level_sha256": [
                                    hashlib.sha256(level).hexdigest()
                                    for level in levels
                                ],
                                "last_load": loads[-1] if loads else None,
                                "log": str(log_path),
                            }
                        )
                        print(
                            f"{case_name}: {steps} coarse steps, {ranks} ranks passed",
                            flush=True,
                        )
                    if (
                        steps == 1
                        and reference_levels is not None
                        and step_zero_field == b"".join(reference_levels)
                    ):
                        raise ValueError(f"AA storage did not advance in {case_name}")
                    if mass_at_zero is not None and reference_mass is not None:
                        drift = abs(reference_mass - mass_at_zero) / mass_at_zero
                        limit = 1.0e-3 if with_surfels else 1.0e-8
                        if drift > limit:
                            raise ValueError(
                                f"Composite fluid mass drift {drift} exceeds {limit}"
                            )

                if with_surfels and (
                    final_reference_loads is None
                    or final_reference_loads[-1][0] <= 0.0
                    or max(abs(value) for value in final_reference_loads[-1][1:])
                    > 1.0e-8
                ):
                    raise ValueError("Symmetric sphere has invalid final body load")

                production_ranks = RANKS if with_surfels else (1,)
                reference_probe: bytes | None = None
                reference_plane: tuple[float, ...] | None = None
                for ranks in production_ranks:
                    log_path = args.run_root / f"{case_name}-production-rank{ranks}.log"
                    probe_output = (
                        args.run_root / f"{case_name}-production-rank{ranks}-probes.csv"
                    )
                    plane_output = (
                        args.run_root / f"{case_name}-production-rank{ranks}-center.vtk"
                    )
                    plane_options = (
                        f"lbm3d.sample_plane_path={plane_output}",
                        "lbm3d.sample_plane_axis=1",
                        "lbm3d.sample_plane_position=16",
                    )
                    exit_code, log = run_plain(
                        command(
                            args.mpirun,
                            solver,
                            inputs,
                            ranks,
                            10,
                            "ibm.load_interval=1"
                            if with_surfels
                            else "lbm3d.metrics_interval=10",
                            f"lbm3d.sample_points_input={probe_input}",
                            f"lbm3d.sample_points_output={probe_output}",
                            *plane_options,
                            contract_run=False,
                        ),
                        gpu_map(ranks),
                        log_path,
                        args.timeout,
                    )
                    done = DONE.search(log)
                    if (
                        exit_code != 0
                        or done is None
                        or tuple(int(value) for value in done.group(4).split(","))
                        != (10, 20, 40, 80)
                    ):
                        raise RuntimeError(f"Production refined run failed: {log_path}")
                    if with_surfels:
                        production_loads = parse_loads(log, PRODUCTION_LOAD, 10)
                        if not same_loads(production_loads, final_reference_loads):
                            raise ValueError(
                                f"Production and contract loads differ: {log_path}"
                            )
                        production_mass = PRODUCTION_MASS.search(log)
                        if (
                            production_mass is None
                            or int(production_mass.group(1)) != 10
                            or abs(
                                float(production_mass.group(3)) - final_reference_mass
                            )
                            > 1.0e-10 * float(production_mass.group(2))
                        ):
                            raise ValueError(
                                f"Production and contract mass differ: {log_path}"
                            )
                    probe_bytes = check_probes(probe_output, with_surfels)
                    if reference_probe is None:
                        reference_probe = probe_bytes
                    elif probe_bytes != reference_probe:
                        raise ValueError(f"Rank-dependent final probes: {probe_output}")
                    plane_values = check_composite_plane(plane_output)
                    if reference_plane is None:
                        reference_plane = plane_values
                    elif plane_values != reference_plane:
                        raise ValueError(
                            f"Rank-dependent composite plane: {plane_output}"
                        )
                    case_report.setdefault("production", []).append(
                        {
                            "ranks": ranks,
                            "log": str(log_path),
                            "completed_steps": 10,
                            "probe_csv": str(probe_output),
                            "probe_sha256": sha256_file(probe_output),
                            "plane_vtk": str(plane_output),
                            "plane_sha256": sha256_file(plane_output),
                        }
                    )
                case_report["mass_at_zero"] = mass_at_zero
                case_report["mass_at_ten"] = final_reference_mass
                save()
        report["status"] = "passed"
        save()
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
