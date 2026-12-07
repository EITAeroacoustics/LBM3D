"""Check x inlet/outlet AA closure and open-boundary sphere rank invariance."""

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

from T22_surfel_step import CX, CY, CZ, OPPOSITE, WEIGHTS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "TGV3D"))
from T11_mpi_bitwise import run  # noqa: E402


BOX = re.compile(
    r"^\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)$",
    re.M,
)
SPEED = (0.02, 0.01, -0.015)
SOUND_SPEED = 0.5773502691896257645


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
            * (1.0 + 3.0 * projection + 4.5 * projection**2 - 1.5 * speed2)
        )
        error = max(error, abs(value - expected))
    if error > 1e-6:
        raise ValueError(f"Uniform open-boundary flow changed: {error}")
    return error


def check_sphere_boundary(package: Path, storage: bytearray, step: int) -> float:
    if step % 2:
        raise ValueError("Boundary moments require even AA storage")
    field = physical_field(package, storage, step)
    error = 0.0
    for x in (0, 23):
        for y in range(24):
            for z in range(24):
                values = [field[(x, y, z, q)] for q in range(19)]
                rho = sum(values)
                ux = sum(CX[q] * values[q] for q in range(19)) / rho
                uy = sum(CY[q] * values[q] for q in range(19)) / rho
                uz = sum(CZ[q] * values[q] for q in range(19)) / rho
                residual = (
                    max(
                        abs(ux + SOUND_SPEED * (rho - 1.0) - SPEED[0]), abs(uy), abs(uz)
                    )
                    if x == 0
                    else abs(rho - 1.0)
                )
                error = max(error, residual)
    if not math.isfinite(error) or error > 1e-6:
        raise ValueError(f"Sphere open-boundary moments changed: {error}")
    return error


def check_odd_plane(path: Path, kind: str, side: int) -> float:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 24**2:
        raise ValueError(f"Incomplete odd-step boundary plane: {path}")
    velocity = SPEED if kind == "uniform" else (SPEED[0], 0.0, 0.0)
    error = 0.0
    for row in rows:
        if int(row["i"]) != side:
            raise ValueError(f"Wrong boundary plane: {path}")
        if side == 0:
            if kind == "sphere_static":
                error = max(
                    error,
                    abs(
                        float(row["ux"])
                        + SOUND_SPEED * (float(row["rho"]) - 1.0)
                        - SPEED[0]
                    ),
                    abs(float(row["uy"])),
                    abs(float(row["uz"])),
                )
            else:
                error = max(
                    error,
                    *(
                        abs(float(row[name]) - target)
                        for name, target in zip(("ux", "uy", "uz"), velocity)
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
    for kind in ("uniform", "sphere_static"):
        directory = args.run_root / kind
        directory.mkdir()
        package = directory / "package"
        inputs = directory / "inputs"
        if kind == "uniform":
            case_options = (
                "case.rho = 1\n"
                f"case.ux = {SPEED[0]}\n"
                f"case.uy = {SPEED[1]}\n"
                f"case.uz = {SPEED[2]}\n"
                "case.boundary_x = inlet_outlet\n"
                "case.sponge_width_cells = 2\n"
            )
        else:
            case_options = (
                "sphere.radius = 5\n"
                "sphere.subdivisions = 1\n"
                f"sphere.ux = {SPEED[0]}\n"
                "sphere.inlet_outlet = 1\n"
                "sphere.sponge_width_cells = 2\n"
            )
        inputs.write_text(
            "geometry.prob_lo = 0 0 0\n"
            "geometry.prob_hi = 24 24 24\n"
            "geometry.is_periodic = 0 1 1\n"
            "amr.n_cell = 24 24 24\n"
            "amr.max_level = 0\n"
            "amr.blocking_factor = 8\n"
            "amr.max_grid_size = 8\n"
            f"case.kind = {kind}\n"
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
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V8":
            raise ValueError("Open-boundary sponge package did not use V8")
        steps_to_check = (0, 1, 2, 10) if kind == "uniform" else (0, 1, 2, 10, 50)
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
                        result["odd_inlet_error"] = check_odd_plane(plane, kind, 0)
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
                        result["odd_outlet_error"] = check_odd_plane(
                            outlet_plane, kind, 23
                        )
                        report["runs"].append({"kind": kind, **outlet_result})
                    if kind == "uniform":
                        result["max_uniform_error"] = check_uniform(
                            package, captured, steps
                        )
                    elif steps % 2 == 0:
                        result["max_boundary_error"] = check_sphere_boundary(
                            package, captured, steps
                        )
                report["runs"].append({"kind": kind, **result})
                print(f"{kind}: {ranks} ranks, {steps} steps passed", flush=True)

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
        "case.sponge_width_cells = 0\n"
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
