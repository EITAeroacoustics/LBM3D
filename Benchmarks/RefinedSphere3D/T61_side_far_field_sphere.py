"""Check y/z far-field or symmetry AA rank invariance in refined sphere packages."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sphere_test_common import write_sphere_stl


HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "side_far_field_small_layout.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    parser.add_argument("--sparse-sponge", action="store_true")
    parser.add_argument("--side-symmetry", action="store_true")
    parser.add_argument(
        "--mixed-sponge",
        action="store_true",
        help="y mirrors, z far fields and six two-cell L0 sponges",
    )
    parser.add_argument("--solver", type=Path)
    parser.add_argument(
        "--mpi-exit-trace",
        type=Path,
        metavar="LIB",
        help="Pass the optional PMPI diagnostic library to T34",
    )
    args = parser.parse_args()
    if sum((args.side_symmetry, args.sparse_sponge, args.mixed_sponge)) > 1:
        parser.error("choose only one side boundary fixture")
    preprocess = args.preprocess.resolve(strict=True)
    contract = args.contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True) if args.solver else None
    # The reader runs inside the output directory. Package paths must also
    # resolve there when the caller supplied a relative output path.
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    layout = args.output / "layout.txt"
    shutil.copyfile(LAYOUT, layout)
    package = args.output / "package"
    inputs = args.output / "inputs"
    stl_file = args.output / "sphere.stl"
    write_sphere_stl(stl_file, (16.0, 16.0, 16.0), 0.75, 2)
    sponge_input = (
        "sponge.x_min.thickness_cells = 4\n"
        "sponge.x_min.maximum_strength = 0.15\n"
        "sponge.y_min.thickness_cells = 4\n"
        "sponge.y_min.maximum_strength = 0.20\n"
        if args.sparse_sponge
        else ""
    )
    side_input = (
        "sphere.boundary_y = symmetry\nsphere.boundary_z = symmetry\n"
        if args.side_symmetry
        else "sphere.boundary_y = far_field\nsphere.boundary_z = far_field\n"
    )
    if args.mixed_sponge:
        side_input = "sphere.boundary_y = symmetry\nsphere.boundary_z = far_field\n"
        sponge_input = "".join(
            f"sponge.{axis}_{side}.thickness_cells = 2\n"
            for axis in "xyz"
            for side in ("min", "max")
        )
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        "geometry.is_periodic = 0 0 0\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 2\n"
        "amr.max_grid_size = 32\n"
        "refinement.n_levels = 4\n"
        f"refinement.layout_file = {layout}\n"
        "case.kind = sphere_static\n"
        f"surface.stl_file = {stl_file}\n"
        "sphere.radius = 0.75\n"
        "sphere.subdivisions = 2\n"
        "sphere.center_x = 16\n"
        "sphere.center_y = 16\n"
        "sphere.center_z = 16\n"
        "sphere.ux = 0.02\n"
        "sphere.inlet_outlet = 1\n"
        f"{side_input}"
        f"{sponge_input}"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("LBM_GPU_MAP", None)
    env["OMP_NUM_THREADS"] = "1"
    with (args.output / "preprocess.log").open("w") as log:
        subprocess.run(
            [str(preprocess), str(inputs)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    version = "LBM3D_CASE_V23"
    if (package / "Complete").read_text().strip() != version:
        raise ValueError(f"Open-side sphere package must use {version}")
    header = (package / "Header").read_text().splitlines()
    side_code = "5" if args.side_symmetry else "4"
    y_code = "5" if args.mixed_sponge else side_code
    if header[2].split() != ["2", "3", y_code, y_code, side_code, side_code]:
        raise ValueError("Sphere boundary record differs from requested faces")
    if not (args.side_symmetry or args.sparse_sponge or args.mixed_sponge):
        invalid_inputs = args.output / "invalid_far_field_inputs"
        invalid_inputs.write_text(
            inputs.read_text()
            .replace("geometry.is_periodic = 0 0 0", "geometry.is_periodic = 1 0 0")
            .replace("sphere.inlet_outlet = 1", "sphere.inlet_outlet = 0")
            .replace(
                f"package.path = {package}",
                f"sphere.outlet_density = -1\npackage.path = {args.output / 'invalid_far_field_package'}",
            )
        )
        rejected = subprocess.run(
            [str(preprocess), str(invalid_inputs)],
            env=env,
            capture_output=True,
            text=True,
        )
        if (
            rejected.returncode == 0
            or "Open boundaries require finite |velocity| < 0.3 and positive density"
            not in (rejected.stdout + rejected.stderr)
        ):
            raise ValueError("Periodic-x refined far-field accepted invalid density")
        print("Periodic-x refined far-field rejected invalid density", flush=True)
    if args.sparse_sponge:
        overlapping = args.output / "overlapping_sponge_inputs"
        overlapping.write_text(
            inputs.read_text()
            .replace(
                "sponge.x_min.thickness_cells = 4",
                "sponge.x_min.thickness_cells = 16",
            )
            .replace(
                f"package.path = {package}",
                f"package.path = {args.output / 'overlapping_package'}",
            )
        )
        rejected = subprocess.run(
            [str(preprocess), str(overlapping)],
            env=env,
            capture_output=True,
            text=True,
        )
        if (
            rejected.returncode == 0
            or "sparse sponge must stay one cell outside"
            not in (rejected.stdout + rejected.stderr)
        ):
            raise ValueError(
                "A sponge overlapping the first refined patch was accepted"
            )
    if solver:
        with (args.output / "solver_valid.log").open("w") as log:
            subprocess.run(
                [
                    str(solver),
                    "physics.nu=0.02",
                    "max_step=0",
                    f"package.path={package}",
                    "amrex.the_arena_init_size=0",
                ],
                cwd=args.output,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        invalid = args.output / "reader_overlap_package"
        invalid.mkdir()
        (invalid / "Complete").write_bytes((package / "Complete").read_bytes())
        header = (package / "Header").read_text()
        if args.sparse_sponge or args.mixed_sponge:
            end = 1 if args.mixed_sponge else 3
            before = f"((0,0,0) ({end},31,31) (0,0,0)) 0 0"
            after = "((0,0,0) (15,31,31) (0,0,0)) 0 0"
            expected = "V23 sponge must stay one level-0 cell outside"
        else:
            before = "((8,8,8) (23,23,23) (0,0,0))"
            after = "((1,8,8) (23,23,23) (0,0,0))"
            expected = "stay two cells inside its parent patch"
        if header.count(before) != 1:
            raise ValueError("Unexpected refinement fixture in case Header")
        (invalid / "Header").write_text(header.replace(before, after, 1))
        rejected = subprocess.run(
            [
                str(solver),
                "physics.nu=0.02",
                "max_step=0",
                f"package.path={invalid}",
                "amrex.the_arena_init_size=0",
            ],
            cwd=invalid,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if rejected.returncode == 0 or expected not in (
            rejected.stdout + rejected.stderr
        ):
            raise ValueError("Case reader did not reject invalid first patch")
        print("Case reader rejected invalid first patch", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "T34_sparse_sphere_bits.py"),
            str(contract),
            str(inputs),
            str(args.output / "bitwise"),
            "--small-sphere",
            "--reviewed-layout",
            str(layout),
            "--no-loads",
            "--gpu-devices",
            args.gpu_devices,
            *(
                ["--mpi-exit-trace", str(args.mpi_exit_trace)]
                if args.mpi_exit_trace
                else []
            ),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
