"""Check y/z open-side AA rank invariance with small V15 or V17 sphere packages."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
LAYOUT = HERE / "side_far_field_small_layout.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    parser.add_argument("--sparse-sponge", action="store_true")
    parser.add_argument("--solver", type=Path)
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    contract = args.contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True) if args.solver else None
    args.output.mkdir(parents=True, exist_ok=False)
    layout = args.output / "layout.txt"
    shutil.copyfile(LAYOUT, layout)
    package = args.output / "package"
    inputs = args.output / "inputs"
    sponge_input = (
        "sponge.x_min.thickness_cells = 4\n"
        "sponge.x_min.maximum_strength = 0.15\n"
        "sponge.y_min.thickness_cells = 4\n"
        "sponge.y_min.maximum_strength = 0.20\n"
        if args.sparse_sponge
        else ""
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
        "sphere.radius = 0.75\n"
        "sphere.subdivisions = 2\n"
        "sphere.center_x = 16\n"
        "sphere.center_y = 16\n"
        "sphere.center_z = 16\n"
        "sphere.ux = 0.02\n"
        "sphere.inlet_outlet = 1\n"
        "sphere.side_far_field = 1\n"
        f"sphere.sponge_width_cells = {0 if args.sparse_sponge else 2}\n"
        f"{sponge_input}"
        "package.reflected_transport = 1\n"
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
    version = "LBM3D_CASE_V17" if args.sparse_sponge else "LBM3D_CASE_V15"
    if (package / "Complete").read_text().strip() != version:
        raise ValueError(f"Open-side sphere package must use {version}")
    header = (package / "Header").read_text().splitlines()
    if header[2].split() != ["2", "3", "4", "4", "4", "4"]:
        raise ValueError("Sphere boundary record differs from requested faces")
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
        if args.sparse_sponge:
            before = "((0,0,0) (3,31,31) (0,0,0)) 0 0"
            after = "((0,0,0) (15,31,31) (0,0,0)) 0 0"
            expected = "V17 sponge must stay one level-0 cell outside"
        else:
            before, after = "\n2 2\n", "\n16 2\n"
            expected = "First refined patch must stay outside both level-0"
        if header.count(before) != 1:
            raise ValueError("Unexpected sponge fixture in case Header")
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
            raise ValueError("Case reader did not reject sponge-patch overlap")
        print("Case reader rejected sponge-patch overlap", flush=True)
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
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
