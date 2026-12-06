"""Verify V13 static geometry is identical with 1, 2 and 4 MPI ranks."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from itertools import product
from pathlib import Path


def write_layout(path: Path) -> None:
    regions = ((0, 16), (16, 32), (48, 64), (112, 128))
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", "4 32"]
    for level, (lower, upper) in enumerate(regions):
        for x, y, z in product((lower, upper), repeat=3):
            lines.append(f"{level} {x} {y} {z} {x + 16} {y + 16} {z + 16}")
    path.write_text("\n".join(lines) + "\n")


def write_inputs(path: Path, layout: Path, package: Path) -> None:
    path.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        "geometry.is_periodic = 0 1 1\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 16\n"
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
        "sphere.sponge_width_cells = 2\n"
        "package.reflected_transport = 1\n"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )


def static_records(package: Path) -> dict[Path, bytes]:
    if not (package / "Complete").is_file():
        raise RuntimeError(f"Incomplete case package: {package}")
    records = {
        file.relative_to(package): file.read_bytes()
        for file in package.rglob("*")
        if file.is_file()
        and ("Surfels" in file.parts or "ReflectedTransport" in file.parts)
    }
    if not any("ReflectedTransport" in path.parts for path in records):
        raise RuntimeError("V13 package contains no reflected transport")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="lbm3d-fluid-routing-") as temp:
        root = Path(temp)
        layout = root / "layout.txt"
        write_layout(layout)
        reference = None
        for ranks in (1, 2, 4):
            package = root / f"package-{ranks}"
            inputs = root / f"inputs-{ranks}"
            write_inputs(inputs, layout, package)
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "--bind-to",
                "none",
                str(preprocess),
                str(inputs),
            ]
            env = os.environ.copy()
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env.pop("LBM_GPU_MAP", None)
            result = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Preprocessing failed with {ranks} ranks:\n"
                    f"{result.stdout}\n{result.stderr}"
                )
            records = static_records(package)
            if reference is None:
                reference = records
            elif records != reference:
                differences = sorted(
                    path
                    for path in records.keys() | reference.keys()
                    if records.get(path) != reference.get(path)
                )
                raise RuntimeError(
                    f"Static records differ with {ranks} ranks: {differences[:5]}"
                )
            times = re.findall(
                r"PREPROCESS reflected transport rank-max seconds: fluid=([^ ]+)",
                result.stdout,
            )
            print(
                f"ranks={ranks} static_files={len(records)} "
                f"fluid_seconds={times[-1] if times else 'unreported'}"
            )


if __name__ == "__main__":
    main()
