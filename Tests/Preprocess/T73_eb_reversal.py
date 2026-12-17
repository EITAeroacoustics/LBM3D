"""Check hydrostatic pressure and two symmetry identities for a fixed concave body in a periodic box."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from make_l_shape_stl import triangles
from wall_guard_package import sample_rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
sys.path.insert(0, str(ROOT / "Tests" / "IBM"))
from sphere_test_common import IBM_LOAD, RANK_WRAPPER  # noqa: E402
from T58_fluid_routing import write_layout  # noqa: E402
from T67_surfel_centroid_density import read_surface  # noqa: E402
from block_archive import blocks  # noqa: E402


def check_support(package: Path) -> dict:
    # The finest transport grid has 32 * 2**3 cells in each direction.
    def mirror(cell, subdivisions):
        x, y, z = cell
        return x, y, 256 * subdivisions - 1 - z

    def exchange(cell, _):
        x, y, z = cell
        return y, x, z

    rows = {}
    for block in blocks(package / "EB2"):
        for n, facet, distance, shift, support in sample_rows(block.read_bytes()):
            if facet in rows:
                raise AssertionError(f"Duplicate sampling facet {facet}")
            rows[facet] = n, distance, shift, support
    if not rows:
        raise AssertionError("Missing EB2 sampling plan")
    error = 0.0
    for facet, (n, distance, shift, support) in rows.items():
        for transform in (mirror, exchange):
            other = rows[transform(facet, n)]
            if other[:3] != (n, distance, shift):
                raise AssertionError(f"Asymmetric sampling location at {facet}")
            for cell, weight in support.items():
                delta = abs(weight - other[3].get(transform(cell, 1), 0.0))
                if not delta <= 1.0e-12:
                    raise AssertionError((transform.__name__, facet, cell, delta))
                error = max(error, delta)
    return {"sample_facets": len(rows), "max_abs_weight_difference": error}


def run(args: argparse.Namespace, root: Path) -> dict:
    write_layout(root / "layout")
    faces = triangles()
    # Binary-exact corners. x <-> y leaves the L unchanged. The extrusion
    # is symmetric about z=16, midway between two lattice centres.
    with (root / "corner.stl").open("wb") as stream:
        stream.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            coordinates = [
                value
                for x, y, z in face
                for value in (
                    15.515625 + x / 2,
                    15.515625 + y / 2,
                    16 + (2 * z - 1) * 0.265625,
                )
            ]
            stream.write(struct.pack("<12fH", 0, 0, 0, *coordinates, 0))

    def launch(*command: str) -> str:
        proc = subprocess.run(
            ["mpirun", "--bind-to", "none", "-np", "2", *command],
            cwd=root,
            env=dict(os.environ, OMP_NUM_THREADS="2", LBM_GPU_MAP="0,1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=360,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout)
        return proc.stdout

    def simulate(sign: int) -> tuple[list[list[float]], int, dict]:
        directory = root / str(sign)
        directory.mkdir()
        inputs = directory / "inputs"
        inputs.write_text(f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = 32 32 32
geometry.is_periodic = 1 1 1
amr.n_cell = 32 32 32
amr.max_level = 0
amr.max_grid_size = 16
amr.blocking_factor = 8
refinement.n_levels = 4
refinement.layout_file = layout
case.kind = uniform
case.rho = {1.0 if sign else 1.125}
case.uz = {sign * 0.02}
surface.stl_file = corner.stl
package.path = {directory / "package"}
amrex.the_arena_init_size = 0
""")
        options = (
            ["surface.eb_wall_guard=1"] if args.wall_guard or args.wall_feedback else []
        )
        model = []
        if args.wall_feedback:
            options.append("surface.eb_wall_sampling=1")
            model = [
                "wall.model=eb_spalding",
                "turbulence.model=smagorinsky",
                "turbulence.cs=0.16",
            ]
        launch(str(args.preprocess.resolve()), str(inputs), *options)
        surface = directory / "surface.xdmf"
        log = launch(
            sys.executable,
            str(RANK_WRAPPER),
            str(args.solver.resolve()),
            str(inputs),
            "physics.nu=0.02",
            *model,
            "ibm.load_interval=1",
            "max_step=20",
            f"lbm3d.surfel_density_path={surface.with_suffix('')}",
        )
        rows = IBM_LOAD.findall(log)
        if [int(row[0]) for row in rows] != list(range(1, 21)):
            raise AssertionError(log)
        loads = [list(map(float, (f + "," + t).split(","))) for _, f, t in rows]
        if not all(math.isfinite(v) for row in loads for v in row):
            raise AssertionError("Nonfinite force or torque")
        facets, polygons = read_surface(surface)
        return loads, polygons, dict(facets)

    # Uniform rest at non-unit density gives p=rho/3 exactly in the
    # continuum. This also exercises the nonzero stored deviations.
    static, count, density = simulate(0)
    support = check_support(root / "0/package") if args.wall_feedback else {}
    shutil.rmtree(root / "0")
    pressure_error = max(abs(rho / 3 - 0.375) for rho in density.values())
    static_load = max(abs(v) for row in static for v in row)
    if pressure_error > 1e-8 or static_load > 1e-10:
        raise AssertionError((pressure_error, static_load))
    if args.only == "static":
        return {
            **support,
            "only": "static",
            "steps": len(static),
            "polygons": count,
            "max_abs_static_pressure_error": pressure_error,
            "max_abs_static_load": static_load,
        }
    forward, polygons, plus_density = simulate(1)
    shutil.rmtree(root / "1")
    reverse, mirrored, minus_density = simulate(-1)
    if (
        count != polygons
        or mirrored != polygons
        or plus_density.keys() != density.keys()
        or minus_density.keys() != density.keys()
    ):
        raise AssertionError("Surface topology depends on velocity")
    pressure_reversal = max(
        abs(rho - minus_density[tuple(sorted((x, y, 32 - z) for x, y, z in face))]) / 3
        for face, rho in plus_density.items()
    )
    if pressure_reversal > 1e-8:
        raise AssertionError(
            f"Mirrored surface pressure differs by {pressure_reversal}"
        )
    if mirrored != polygons or forward[0][2] <= 0 or reverse[0][2] >= 0:
        raise AssertionError("Geometry or first impulse disagrees with reversal")
    # Force is a polar vector. Torque is an axial vector and picks up det(R).
    residual_z = max(
        abs(a - sign * b)
        for plus, minus in zip(forward, reverse)
        for a, b, sign in zip(plus, minus, (1, 1, -1, -1, -1, 1))
    )
    residual_xy = max(
        max(abs(fx - fy), abs(tx + ty), abs(tz))
        for fx, fy, _, tx, ty, tz in forward + reverse
    )
    if max(residual_xy, residual_z) > 1.0e-9:
        raise AssertionError((residual_xy, residual_z))
    return {
        **support,
        "steps": len(forward),
        "polygons": polygons,
        "max_abs_static_pressure_error": pressure_error,
        "max_abs_static_load": static_load,
        "max_abs_mirrored_pressure_difference": pressure_reversal,
        "max_abs_xy": residual_xy,
        "max_abs_z": residual_z,
        "first_force_z": forward[0][2],
        "final_force_z": forward[-1][2],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--wall-guard", action="store_true")
    parser.add_argument("--wall-feedback", action="store_true")
    parser.add_argument(
        "--only", choices=("static",), help="hydrostatics and support only"
    )
    with tempfile.TemporaryDirectory(prefix="eb-reversal-") as directory:
        print(json.dumps(run(parser.parse_args(), Path(directory))))


if __name__ == "__main__":
    main()
