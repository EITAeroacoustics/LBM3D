"""Verify V24 static geometry is identical with 1, 2 and 4 MPI ranks."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from block_archive import checked_records
from sphere_test_common import write_sphere_stl


def write_layout(path: Path) -> None:
    regions = ((0, 16), (16, 32), (48, 64), (112, 128))
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", "4 32"]
    for level, (lower, upper) in enumerate(regions):
        for x, y, z in product((lower, upper), repeat=3):
            lines.append(f"{level} {x} {y} {z} {x + 16} {y + 16} {z + 16}")
    path.write_text("\n".join(lines) + "\n")


def write_single_base_box_layout(path: Path) -> None:
    path.write_text(
        "LBM3D_REFINEMENT_LAYOUT_V1\n"
        "4 4\n"
        "0 0 0 0 32 32 32\n"
        "1 16 16 16 48 48 48\n"
        "2 48 48 48 80 80 80\n"
        "3 112 112 112 144 144 144\n"
    )


def write_inputs(
    path: Path,
    layout: Path,
    package: Path,
    stl_file: Path,
    *,
    radius: float = 0.75,
    center: tuple[float, float, float] = (16, 16, 16),
    max_grid_size: int = 16,
    blocking_factor: int = 8,
    uniform: bool = False,
) -> None:
    case_lines = [
        f"case.kind = {'uniform' if uniform else 'sphere_static'}",
        f"surface.stl_file = {stl_file}",
    ]
    if uniform:
        case_lines.extend(["case.boundary_x = inlet_outlet", "case.ux = 0.02"])
    else:
        case_lines.extend(
            [
                f"sphere.radius = {radius}",
                "sphere.subdivisions = 2",
                f"sphere.center_x = {center[0]}",
                f"sphere.center_y = {center[1]}",
                f"sphere.center_z = {center[2]}",
                "sphere.ux = 0.02",
                "sphere.inlet_outlet = 1",
            ]
        )
    path.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        "geometry.is_periodic = 0 1 1\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        f"amr.blocking_factor = {blocking_factor}\n"
        f"amr.max_grid_size = {max_grid_size}\n"
        "refinement.n_levels = 4\n"
        f"refinement.layout_file = {layout}\n"
        + "\n".join(case_lines)
        + "\n"
        + f"package.path = {package}\n"
        + "amrex.the_arena_init_size = 0\n"
    )


def static_records(package: Path) -> dict[Path, bytes]:
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V24":
        raise RuntimeError(f"Incomplete case package: {package}")
    records = dict(checked_records(package))
    if not any("EB2" in path.parts for path in records):
        raise RuntimeError("V24 package contains no reflected transport")
    return records


def run_preprocess(preprocess: Path, inputs: Path, ranks: int, mpirun: str) -> str:
    result = subprocess.run(
        [mpirun, "-np", str(ranks), "--bind-to", "none", str(preprocess), str(inputs)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Preprocessing {inputs.name} failed with {ranks} ranks:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--uniform-only", action="store_true")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="lbm3d-fluid-routing-") as temp:
        root = Path(temp)
        stl_file = root / "sphere.stl"
        write_sphere_stl(stl_file, (16, 16, 16), 0.75, 2)
        for label, layout_writer, max_grid_size, blocking_factor, rank_counts in (
            ("multi-box", write_layout, 16, 8, (1, 2, 4)),
            ("single-base-box", write_single_base_box_layout, 32, 2, (1, 4)),
        ):
            layout = root / f"{label}-layout.txt"
            layout_writer(layout)
            reference = None
            runs = [(ranks, args.uniform_only) for ranks in rank_counts]
            if not args.uniform_only:
                runs.append((1, True))
            for ranks, uniform in runs:
                package = root / "package"
                inputs = root / "inputs"
                write_inputs(
                    inputs,
                    layout,
                    package,
                    stl_file,
                    max_grid_size=max_grid_size,
                    blocking_factor=blocking_factor,
                    uniform=uniform,
                )
                output = run_preprocess(preprocess, inputs, ranks, args.mpirun)
                records = static_records(package)
                shutil.rmtree(package)
                if reference is None:
                    reference = records
                elif records != reference:
                    differences = sorted(
                        path
                        for path in records.keys() | reference.keys()
                        if records.get(path) != reference.get(path)
                    )
                    raise RuntimeError(
                        f"{label} static records differ with {ranks} ranks: "
                        f"{differences[:5]}"
                    )
                if uniform and not args.uniform_only:
                    print(f"layout={label} uniform-stl static_files={len(records)}")
                    continue
                geometry = re.search(r"surfel_geometry=([^ ]+)", output)
                rows = re.findall(r"EB2 rank=(\d+) target_rows=(\d+)", output)
                if not geometry or sorted(int(rank) for rank, _ in rows) != list(
                    range(ranks)
                ):
                    raise RuntimeError(f"Missing EB2 audit or timing for {label}")
                counts = [int(count) for _, count in rows]
                if not sum(counts) or (
                    label == "single-base-box" and counts.count(0) != ranks - 1
                ):
                    raise RuntimeError(f"Invalid EB2 target row ownership for {label}")
                print(
                    f"layout={label} ranks={ranks} static_files={len(records)} "
                    f"geometry_seconds={geometry[1]} target_rows={sum(counts)} max_rows={max(counts)}"
                )


if __name__ == "__main__":
    main()
