"""Check mixed reflecting and open faces across one to four ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Benchmarks" / "TGV3D"))
from T11_mpi_bitwise import run  # noqa: E402


BOX = re.compile(r"^\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)$", re.M)
CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0)
CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1)
CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1)
OPPOSITE = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
WEIGHTS = (12, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)


def check_uniform(
    package: Path, storage: bytearray, steps: int, speed: tuple[float, float, float]
) -> float:
    boxes = [
        tuple(int(value) for value in match)
        for match in BOX.findall((package / "Header").read_text())
    ]
    speed2 = sum(value * value for value in speed)
    expected = []
    for q in range(19):
        projection = CX[q] * speed[0] + CY[q] * speed[1] + CZ[q] * speed[2]
        expected.append(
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
    offset = 0
    max_error = 0.0
    worst = None
    for lx, ly, lz, hx, hy, hz in boxes:
        cell_count = (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1)
        for slot in range(19):
            values = struct.unpack_from(f"<{cell_count}f", storage, offset)
            offset += 4 * cell_count
            q = OPPOSITE[slot] if steps % 2 else slot
            for value in values:
                error = abs(value + WEIGHTS[q] / 36.0 - expected[q])
                if error > max_error:
                    max_error = error
                    worst = (slot, q, value, expected[q])
    if offset != len(storage) or max_error > 1e-6:
        raise ValueError(
            f"Uniform boundary flow changed at step {steps}: {max_error}, worst={worst}"
        )
    return max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    # Rejection tests change cwd to the scenario before reading its package.
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("LBM_GPU_MAP", None)
    report = {
        "status": "running",
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "runs": [],
    }
    for (
        name,
        periodic,
        boundary_x,
        boundary_y,
        boundary_z,
        version,
        face_codes,
        grid_cells,
        grid_size,
    ) in (
        (
            "periodic_symmetry",
            "1 1 0",
            "periodic",
            "periodic",
            "symmetry",
            "V4",
            ["0", "0", "0", "0", "5", "5"],
            16,
            8,
        ),
        (
            "open_symmetry",
            "0 1 0",
            "inlet_outlet",
            "periodic",
            "symmetry",
            "V7",
            ["2", "3", "0", "0", "5", "5"],
            16,
            8,
        ),
        (
            "far_field_symmetry",
            "1 0 0",
            "periodic",
            "far_field",
            "symmetry",
            "V9",
            ["0", "0", "4", "4", "5", "5"],
            16,
            8,
        ),
        (
            "open_far_field_symmetry",
            "0 0 0",
            "inlet_outlet",
            "far_field",
            "symmetry",
            "V9",
            ["2", "3", "4", "4", "5", "5"],
            16,
            8,
        ),
        (
            "far_field_thin_blocks",
            "1 0 0",
            "periodic",
            "far_field",
            "symmetry",
            "V9",
            ["0", "0", "4", "4", "5", "5"],
            4,
            1,
        ),
        (
            "far_field_two_cell_axis",
            "1 0 0",
            "periodic",
            "far_field",
            "symmetry",
            "V9",
            ["0", "0", "4", "4", "5", "5"],
            2,
            1,
        ),
        (
            "open_far_field_two_cell_y",
            "0 0 1",
            "inlet_outlet",
            "far_field",
            "periodic",
            "V9",
            ["2", "3", "4", "4", "0", "0"],
            (8, 2, 8),
            2,
        ),
        (
            "far_field_wall",
            "1 0 0",
            "periodic",
            "far_field",
            "no_slip_wall",
            "V9",
            ["0", "0", "4", "4", "1", "1"],
            16,
            8,
        ),
        (
            "far_field_wall_uniform",
            "1 0 0",
            "periodic",
            "far_field",
            "no_slip_wall",
            "V9",
            ["0", "0", "4", "4", "1", "1"],
            16,
            8,
        ),
    ):
        scenario = args.run_root / name
        scenario.mkdir()
        package = scenario / "package"
        inputs = scenario / "inputs"
        cells = (grid_cells,) * 3 if isinstance(grid_cells, int) else grid_cells
        stationary = name == "far_field_wall_uniform"
        speed = (0.0, 0.0, 0.0) if stationary else (0.02, 0.01, 0.0)
        inputs.write_text(
            "geometry.prob_lo = 0 0 0\n"
            f"geometry.prob_hi = {cells[0]} {cells[1]} {cells[2]}\n"
            f"geometry.is_periodic = {periodic}\n"
            f"amr.n_cell = {cells[0]} {cells[1]} {cells[2]}\n"
            "amr.max_level = 0\n"
            f"amr.blocking_factor = {grid_size}\n"
            f"amr.max_grid_size = {grid_size}\n"
            "case.kind = uniform\n"
            "case.rho = 1\n"
            f"case.ux = {speed[0]}\n"
            f"case.uy = {speed[1]}\n"
            "case.uz = 0\n"
            f"case.boundary_x = {boundary_x}\n"
            f"case.boundary_y = {boundary_y}\n"
            f"case.boundary_z = {boundary_z}\n"
            "case.outlet_rho = 1\n"
            f"package.path = {package}\n"
            "amrex.the_arena_init_size = 0\n"
        )
        with (scenario / "preprocess.log").open("w") as output:
            subprocess.run(
                [str(args.preprocess.resolve(strict=True)), str(inputs)],
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
            )
        header = (package / "Header").read_text().splitlines()
        if (
            package / "Complete"
        ).read_text().strip() != f"LBM3D_CASE_{version}" or header[
            2
        ].split() != face_codes:
            raise ValueError(f"{name} boundary was not stored in the case package")
        report[name] = {
            "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
            "package_header_sha256": hashlib.sha256(
                (package / "Header").read_bytes()
            ).hexdigest(),
        }
        for steps in (0, 1, 2, 10):
            baseline = None
            for ranks in (1, 2, 4):
                result, captured = run(
                    args.solver.resolve(strict=True),
                    scenario,
                    steps,
                    ranks,
                    baseline,
                    package,
                    nu=0.1,
                    expected_cells=cells[0] * cells[1] * cells[2],
                )
                if ranks == 1:
                    baseline = captured
                    if (
                        boundary_z == "symmetry"
                        or stationary
                        or name == "open_far_field_two_cell_y"
                    ):
                        result["uniform_max_error"] = check_uniform(
                            package, captured, steps, speed
                        )
                result["scenario"] = name
                report["runs"].append(result)
                print(f"{name}: {steps} steps, {ranks} ranks passed", flush=True)
        if name == "open_symmetry":
            invalid = scenario / "invalid_pair"
            invalid.mkdir()
            shutil.copy2(package / "Complete", invalid / "Complete")
            lines = (package / "Header").read_text().splitlines()
            lines[2] = "2 3 0 0 5 0"
            (invalid / "Header").write_text("\n".join(lines[:5]) + "\n")
            rejected = subprocess.run(
                [
                    str(args.solver.resolve(strict=True)),
                    "physics.nu=0.1",
                    "max_step=0",
                    f"package.path={invalid}",
                    "amrex.the_arena_init_size=0",
                ],
                cwd=scenario,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if rejected.returncode == 0 or "unsupported boundary face pairing" not in (
                rejected.stdout + rejected.stderr
            ):
                raise ValueError("Solver accepted an unpaired symmetry boundary")
            report["invalid_pair_rejected"] = True
            lines[2] = "6 3 0 0 5 5"
            (invalid / "Header").write_text("\n".join(lines) + "\n")
            rejected = subprocess.run(
                [
                    str(args.solver.resolve(strict=True)),
                    "physics.nu=0.1",
                    "max_step=0",
                    f"package.path={invalid}",
                    "amrex.the_arena_init_size=0",
                ],
                cwd=scenario,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if rejected.returncode == 0 or "unsupported boundary type" not in (
                rejected.stdout + rejected.stderr
            ):
                raise ValueError("Solver accepted an unknown boundary code")
            report["invalid_boundary_code_rejected"] = True
            lines[2] = " ".join(face_codes)
            lines[3] = "0.01 0 0"
            (invalid / "Header").write_text("\n".join(lines[:5]) + "\n")
            rejected = subprocess.run(
                [
                    str(args.solver.resolve(strict=True)),
                    "physics.nu=0.1",
                    "max_step=0",
                    f"package.path={invalid}",
                    "amrex.the_arena_init_size=0",
                ],
                cwd=scenario,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if rejected.returncode == 0 or "open boundaries require zero force" not in (
                rejected.stdout + rejected.stderr
            ):
                raise ValueError("Solver accepted open boundaries with body force")
            report["open_boundary_force_rejected"] = True
        if name == "far_field_two_cell_axis":
            single_cell_inputs = scenario / "single_cell_far_field_inputs"
            single_cell_package = scenario / "single_cell_far_field_package"
            single_cell_inputs.write_text(
                inputs.read_text()
                .replace("geometry.prob_hi = 2 2 2", "geometry.prob_hi = 2 1 2")
                .replace("amr.n_cell = 2 2 2", "amr.n_cell = 2 1 2")
                .replace(
                    f"package.path = {package}", f"package.path = {single_cell_package}"
                )
            )
            rejected = subprocess.run(
                [str(args.preprocess.resolve(strict=True)), str(single_cell_inputs)],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            if rejected.returncode == 0 or "at least two distinct" not in (
                rejected.stdout + rejected.stderr
            ):
                raise ValueError("One-cell far-field axis was not rejected")
            report["single_cell_far_field_rejected"] = True
        if name == "open_far_field_two_cell_y":
            thin_x_inputs = scenario / "thin_x_open_inputs"
            thin_x_package = scenario / "thin_x_open_package"
            thin_x_inputs.write_text(
                inputs.read_text()
                .replace("amr.blocking_factor = 2", "amr.blocking_factor = 1")
                .replace("amr.max_grid_size = 2", "amr.max_grid_size = 1")
                .replace(
                    f"package.path = {package}", f"package.path = {thin_x_package}"
                )
            )
            rejected = subprocess.run(
                [str(args.preprocess.resolve(strict=True)), str(thin_x_inputs)],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=False,
            )
            if rejected.returncode == 0 or "at least two cells along x" not in (
                rejected.stdout + rejected.stderr
            ):
                raise ValueError("One-cell x inlet/outlet boxes were not rejected")
            report["single_cell_x_open_box_rejected"] = True
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
