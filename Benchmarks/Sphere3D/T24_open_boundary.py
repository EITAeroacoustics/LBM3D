"""Check x inlet/outlet AA closure with a uniform flow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "TGV3D"))
from T11_mpi_bitwise import run  # noqa: E402


BOX = re.compile(
    r"^\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)$",
    re.M,
)
SPEED = (0.02, 0.01, -0.015)
CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0)
CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1)
CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1)
OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
WEIGHTS = (12, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)


def physical_field(package: Path, storage: bytearray, step: int) -> dict:
    boxes = [
        tuple(int(value) for value in match)
        for match in BOX.findall((package / "Header").read_text())
    ]
    field = {}
    offset = 0
    for lx, ly, lz, hx, hy, hz in boxes:
        nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
        count = nx * ny * nz
        for slot in range(19):
            values = struct.unpack_from(f"<{count}f", storage, offset)
            offset += 4 * count
            q = OPPOSITE[slot] if step % 2 else slot
            for local, deviation in enumerate(values):
                cell = (
                    lx + local % nx,
                    ly + (local // nx) % ny,
                    lz + local // (nx * ny),
                )
                field[(*cell, q)] = deviation + WEIGHTS[q] / 36.0
    if offset != len(storage) or len(field) != 24**3 * 19:
        raise ValueError("Incomplete 24-cubed AA storage")
    return field


def check_uniform(package: Path, storage: bytearray, step: int) -> float:
    field = physical_field(package, storage, step)
    speed2 = sum(component**2 for component in SPEED)
    error = 0.0
    for (*_, q), value in field.items():
        projection = CX[q] * SPEED[0] + CY[q] * SPEED[1] + CZ[q] * SPEED[2]
        expected = (
            WEIGHTS[q]
            / 36.0
            * (
                1.0
                + 3.0 * projection
                + 4.5 * projection**2
                + 4.5 * projection**3
                - 1.5 * speed2
                - 4.5 * speed2 * projection
            )
        )
        error = max(error, abs(value - expected))
    if error > 1e-6:
        raise ValueError(f"Uniform open-boundary flow changed: {error}")
    return error


def check_odd_plane(path: Path, side: int) -> float:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 24**2:
        raise ValueError(f"Incomplete odd-step boundary plane: {path}")
    error = 0.0
    for row in rows:
        if int(row["i"]) != side:
            raise ValueError(f"Wrong boundary plane: {path}")
        if side == 0:
            error = max(
                error,
                *(
                    abs(float(row[name]) - target)
                    for name, target in zip(("ux", "uy", "uz"), SPEED)
                ),
            )
        else:
            error = max(error, abs(float(row["rho"]) - 1.0))
    if not math.isfinite(error) or error > 1e-6:
        raise ValueError(f"Odd-step boundary moments changed: {error}")
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "preprocess_sha256": hashlib.sha256(args.preprocess.read_bytes()).hexdigest(),
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "runs": [],
    }
    for side_far_field in (False, True):
        kind = "uniform_open_sides" if side_far_field else "uniform_periodic_sides"
        directory = args.run_root / kind
        directory.mkdir()
        package = directory / "package"
        inputs = directory / "inputs"
        side_options = (
            "case.boundary_y = far_field\ncase.boundary_z = far_field\n"
            if side_far_field
            else ""
        )
        case_options = (
            "case.rho = 1\n"
            f"case.ux = {SPEED[0]}\n"
            f"case.uy = {SPEED[1]}\n"
            f"case.uz = {SPEED[2]}\n"
            "case.boundary_x = inlet_outlet\n"
            f"{side_options}"
            "sponge.x_min.thickness_cells = 2\n"
            "sponge.x_max.thickness_cells = 2\n"
        )
        inputs.write_text(
            "geometry.prob_lo = 0 0 0\n"
            "geometry.prob_hi = 24 24 24\n"
            f"geometry.is_periodic = {'0 0 0' if side_far_field else '0 1 1'}\n"
            "amr.n_cell = 24 24 24\n"
            "amr.max_level = 0\n"
            "amr.blocking_factor = 8\n"
            "amr.max_grid_size = 8\n"
            "case.kind = uniform\n"
            f"{case_options}"
            f"package.path = {package}\n"
            "amrex.the_arena_init_size = 0\n"
        )
        report[f"{kind}_input_sha256"] = hashlib.sha256(inputs.read_bytes()).hexdigest()
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
        with (directory / "preprocess.log").open("w") as log:
            subprocess.run(
                [str(args.preprocess.resolve(strict=True)), str(inputs)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        expected_version = "LBM3D_CASE_V17"
        if (package / "Complete").read_text().strip() != expected_version:
            raise ValueError(f"Open-boundary package did not use {expected_version}")
        steps_to_check = (0, 1, 2, 10)
        for steps in steps_to_check:
            baseline = None
            for ranks in (1, 2, 3, 4):
                extra_options = ()
                if ranks == 1 and steps == 1:
                    plane = directory / "odd_inlet.csv"
                    extra_options = (
                        f"lbm3d.sample_plane_path={plane}",
                        "lbm3d.sample_plane_axis=0",
                        "lbm3d.sample_plane_index=0",
                    )
                result, captured = run(
                    args.solver.resolve(strict=True),
                    directory,
                    steps,
                    ranks,
                    baseline,
                    package,
                    nu=0.1,
                    cells_per_axis=24,
                    extra_options=extra_options,
                )
                if ranks == 1:
                    baseline = captured
                    if steps == 1:
                        result["odd_inlet_error"] = check_odd_plane(plane, 0)
                        outlet_run = directory / "odd_outlet"
                        outlet_run.mkdir(exist_ok=True)
                        outlet_plane = outlet_run / "plane.csv"
                        outlet_result, _ = run(
                            args.solver.resolve(strict=True),
                            outlet_run,
                            1,
                            1,
                            baseline,
                            package,
                            nu=0.1,
                            cells_per_axis=24,
                            extra_options=(
                                f"lbm3d.sample_plane_path={outlet_plane}",
                                "lbm3d.sample_plane_axis=0",
                                "lbm3d.sample_plane_index=23",
                            ),
                        )
                        result["odd_outlet_error"] = check_odd_plane(outlet_plane, 23)
                        report["runs"].append({"kind": kind, **outlet_result})
                    result["max_uniform_error"] = check_uniform(
                        package, captured, steps
                    )
                report["runs"].append({"kind": kind, **result})
                print(f"{kind}: {ranks} ranks, {steps} steps passed", flush=True)
        if side_far_field:
            result, captured = run(
                args.solver.resolve(strict=True),
                directory,
                200,
                1,
                None,
                package,
                nu=0.0048,
                cells_per_axis=24,
            )
            result["max_uniform_error"] = check_uniform(package, captured, 200)
            report["runs"].append({"kind": kind, **result})
            print(f"{kind}: low-viscosity 200-step run passed", flush=True)

    long_run = args.run_root / "mixed_corner_long"
    long_run.mkdir()
    long_package = long_run / "package"
    long_inputs = long_run / "inputs"
    long_inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 96 24 24\n"
        "geometry.is_periodic = 0 0 0\n"
        "amr.n_cell = 96 24 24\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = uniform\n"
        "case.rho = 1\n"
        "case.ux = 0.1\n"
        "case.uy = 0\n"
        "case.uz = 0\n"
        "case.boundary_x = inlet_outlet\n"
        "case.boundary_y = far_field\n"
        "case.boundary_z = far_field\n"
        "sponge.x_min.thickness_cells = 24\n"
        "sponge.x_max.thickness_cells = 24\n"
        f"package.path = {long_package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    with (long_run / "preprocess.log").open("w") as log:
        subprocess.run(
            [str(args.preprocess.resolve(strict=True)), str(long_inputs)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    baseline = None
    long_speed = 0.1
    expected_min_f = min(
        WEIGHTS[q]
        / 36.0
        * (
            1.0
            + 3.0 * CX[q] * long_speed
            + 4.5 * (CX[q] * long_speed) ** 2
            + 4.5 * (CX[q] * long_speed) ** 3
            - 1.5 * long_speed**2
            - 4.5 * long_speed**2 * CX[q] * long_speed
        )
        for q in range(19)
    )
    for ranks in (1, 4):
        result, captured = run(
            args.solver.resolve(strict=True),
            long_run,
            12000,
            ranks,
            baseline,
            long_package,
            nu=0.0048,
            expected_cells=96 * 24 * 24,
            extra_options=("lbm3d.metrics_interval=12000",),
        )
        if ranks == 1:
            baseline = captured
        log = Path(result["log"]).read_text()
        final_metrics = re.search(
            r"^LBM_METRICS step=12000 .*?mean_rho=([^ ]+) "
            r"mean_kinetic=([^ ]+) nonfinite=(\d+) min_rho=([^ ]+) "
            r"min_f=([^ ]+)$",
            log,
            re.M,
        )
        if final_metrics is None:
            raise ValueError("Missing final high-speed mixed-boundary metrics")
        mean_rho, kinetic, nonfinite, min_rho, min_f = (
            float(value) for value in final_metrics.groups()
        )
        if (
            nonfinite != 0
            or abs(mean_rho - 1.0) > 1e-5
            or abs(kinetic - 0.005) > 1e-6
            or abs(min_rho - 1.0) > 1e-4
            or abs(min_f - expected_min_f) > 1e-4
        ):
            raise ValueError("High-speed mixed-boundary uniform flow drifted")
        report["runs"].append({"kind": "mixed_corner_long", **result})
        print(f"mixed_corner_long: {ranks} ranks, 12000 steps passed", flush=True)

    narrow = args.run_root / "single_x_cell"
    narrow.mkdir()
    narrow_package = narrow / "package"
    narrow_input = narrow / "inputs"
    narrow_input.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 1 8 8\n"
        "geometry.is_periodic = 0 1 1\n"
        "amr.n_cell = 1 8 8\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 1\n"
        "amr.max_grid_size = 8\n"
        "case.kind = uniform\n"
        "case.rho = 1\n"
        "case.ux = 0.05\n"
        "case.uy = 0\n"
        "case.uz = 0\n"
        "case.boundary_x = inlet_outlet\n"
        f"package.path = {narrow_package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    with (narrow / "preprocess.log").open("w") as log:
        subprocess.run(
            [str(args.preprocess.resolve(strict=True)), str(narrow_input)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    rejected = subprocess.run(
        [
            str(args.solver.resolve(strict=True)),
            str(narrow_input),
            "physics.nu=0.1",
            "max_step=0",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=False,
    )
    (narrow / "solver.log").write_text(rejected.stdout)
    expected = "x-open inlet and outlet require distinct boundary cells along x."
    if rejected.returncode == 0 or expected not in rejected.stdout:
        raise ValueError("Single-cell x-open domain was not rejected by the solver")
    report["single_x_cell_rejected"] = True
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
