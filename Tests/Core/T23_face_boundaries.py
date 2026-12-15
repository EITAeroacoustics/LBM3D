"""Check V23 face data, mixed edges and AA consistency across GPU counts."""

import argparse
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from T19_mixed_boundary_package import BOX, CX, CY, CZ, WEIGHTS, check_uniform, run

FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
FAR = "far_field"
WALL = "no_slip_wall"
SLIP = "slip_wall"
INLET = "velocity_inlet"
OUTLET = "density_outlet"
PERIODIC = "periodic"
REST = (0.0, 0.0, 0.0)


def configuration(types, initial, velocity, densities):
    lines = [
        "case.type = uniform",
        "package.directory = package",
        "domain.lower_corner = 0 0 0",
        "domain.upper_corner = 16 16 16",
        "grid.cell_counts = 16 16 16",
        "grid.max_block_size_cells = 8",
        "initial.density = 1.0",
        "initial.velocity = " + " ".join(map(str, initial)),
    ]
    for face, kind, density in zip(FACES, types, densities, strict=True):
        key = f"boundary.{face}"
        lines.append(f"{key}.type = {kind}")
        if kind in (OUTLET, FAR):
            lines.append(f"{key}.density = {density}")
        if kind in (INLET, FAR):
            lines.append(f"{key}.velocity = " + " ".join(map(str, velocity)))
    return "\n".join(lines) + "\n"


def check_far_incoming(package, storage, densities):
    # Even AA step. Each axial incoming population must use its own face,
    # and the x-/y- shared diagonal must have exactly one averaged value.
    offset = 0
    checked = 0
    for match in BOX.findall((package / "Header").read_text()):
        lx, ly, lz, hx, hy, hz = map(int, match)
        nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
        count = nx * ny * nz
        for local in range(count):
            cell = (lx + local % nx, ly + (local // nx) % ny, lz + local // (nx * ny))
            for q, density in enumerate(
                (*densities, (densities[0] + densities[2]) / 2), 1
            ):
                if q == 7:
                    if cell[:2] != (0, 0):
                        continue
                elif cell[(q - 1) // 2] != (0 if q % 2 else 15):
                    continue
                value = struct.unpack_from(
                    "<f", storage, offset + 4 * (q * count + local)
                )[0]
                assert abs(value - (density - 1) * WEIGHTS[q] / 36) < 1.0e-8, (
                    cell,
                    q,
                    value,
                )
                checked += 1
        offset += 4 * 19 * count
    assert checked == 6 * 16**2 + 16


def check_inlet(package, storage, prescribed):
    # At even steps the x-min interior point must follow the prescribed
    # speed, even though the initial flow was at rest.
    offset = 0
    for match in BOX.findall((package / "Header").read_text()):
        lx, ly, lz, hx, hy, hz = map(int, match)
        nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
        count = nx * ny * nz
        if lx == 0 and ly <= 8 <= hy and lz <= 8 <= hz:
            index = nx * ((8 - ly) + ny * (8 - lz))
            populations = [
                struct.unpack_from("<f", storage, offset + 4 * (q * count + index))[0]
                + weight / 36
                for q, weight in enumerate(WEIGHTS)
            ]
            for axis, expected in zip((CX, CY, CZ), prescribed, strict=True):
                speed = sum(
                    value * direction
                    for value, direction in zip(populations, axis, strict=True)
                ) / sum(populations)
                assert abs(speed - expected) < 1.0e-6, (speed, expected)
            return
        offset += 4 * 19 * count
    raise AssertionError("Missing inlet point")


def check_inlet_directions(writer):
    """Equivalent shared and independent states must agree on direction."""
    with tempfile.TemporaryDirectory(prefix="lbm3d-inward-") as folder:
        work = Path(folder)

        def check(text, valid):
            (work / "pre.inputs").write_text(text)
            result = subprocess.run(
                [str(writer), "--check-config", "pre.inputs"],
                cwd=work,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
            )
            assert (result.returncode == 0) == valid, result.stdout
            assert ("CONFIG_OK" if valid else "inward") in result.stdout, result.stdout
            assert not (work / "package").exists()

        for face in range(6):
            types = [PERIODIC] * 6
            types[face], types[face ^ 1] = INLET, OUTLET
            for normal in (0.02, -0.02, 0.0, None):
                velocity = [0.004, -0.003, 0.005]
                velocity[face // 2] = normal
                if normal is None:
                    velocity = list(REST)
                valid = normal is None or (normal < 0 if face % 2 else normal > 0)
                independent = configuration(types, velocity, velocity, [1] * 6)
                check(independent, valid)
                if face == 0:
                    shared = independent.replace(
                        "boundary.x_max.density", "boundary.reference_density"
                    )
                    check(shared, valid)
                    check(
                        "".join(
                            line
                            for line in shared.splitlines(True)
                            if not line.startswith("boundary.x_min.velocity")
                        ),
                        valid,
                    )
    print("FACE_PASS six signed inlet directions, inherited values and rest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument(
        "--only", action="append", choices=("input", "inlet", "far-field", "reflection")
    )
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.pop("DISPLAY", None)
    if not args.only or "input" in args.only:
        check_inlet_directions(args.preprocess.resolve())
    flow = (0.02, 0.0, 0.0)
    reverse = (0.0, -0.01, 0.0)
    vertical = (0.0, 0.0, 0.01)
    oblique = (0.02, -0.007, 0.004)
    channel = (INLET, OUTLET, PERIODIC, PERIODIC, PERIODIC, PERIODIC)
    for name, types, initial, velocity in (
        ("oblique", channel, REST, oblique),
        ("oblique_uniform", channel, oblique, oblique),
        ("six_far", (FAR,) * 6, flow, flow),
        ("independent", (FAR,) * 6, REST, REST),
        ("slip", (FAR, OUTLET, SLIP, "symmetry", PERIODIC, PERIODIC), flow, flow),
        ("reverse_y", (SLIP, FAR, OUTLET, INLET, SLIP, SLIP), reverse, reverse),
        ("z_inlet", (FAR, FAR, PERIODIC, PERIODIC, INLET, FAR), vertical, vertical),
        ("duct", (INLET, OUTLET, WALL, WALL, WALL, WALL), REST, flow),
        ("mixed", (INLET, OUTLET, "symmetry", "symmetry", WALL, SLIP), REST, flow),
    ):
        targets = set()
        if INLET in types or OUTLET in types:
            targets.add("inlet")
        if FAR in types:
            targets.add("far-field")
        if set(types).intersection((WALL, SLIP, "symmetry")):
            targets.add("reflection")
        if args.only and targets.isdisjoint(args.only):
            continue
        densities = (
            [1 + 0.001 * (i + 1) for i in range(6)]
            if name == "independent"
            else [1.0] * 6
        )
        with tempfile.TemporaryDirectory(prefix="lbm3d-face-") as directory:
            work = Path(directory)
            package = work / "package"
            (work / "pre.inputs").write_text(
                configuration(types, initial, velocity, densities)
            )
            subprocess.run(
                [
                    "mpirun",
                    "-np",
                    "2",
                    str(args.preprocess.resolve()),
                    "--config",
                    "pre.inputs",
                ],
                cwd=work,
                check=True,
                timeout=60,
            )
            assert (package / "Complete").read_text().strip() == "LBM3D_CASE_V23"
            for steps in (1, 2, 10):
                baseline = None
                for ranks in (1, 2, 4):
                    _, captured = run(
                        args.solver.resolve(),
                        work,
                        steps,
                        ranks,
                        baseline,
                        package,
                        nu=0.1,
                        cells_per_axis=16,
                    )
                    if ranks == 1:
                        baseline = captured
                        assert all(
                            math.isfinite(value)
                            for (value,) in struct.iter_unpack("<f", captured)
                        )
                        if name == "independent":
                            if steps % 2 == 0:
                                check_far_incoming(package, captured, densities)
                        elif initial == velocity:
                            check_uniform(package, captured, steps, velocity)
                        elif steps % 2 == 0:
                            check_inlet(package, captured, velocity)
            print(f"FACE_PASS {name}", flush=True)
    if args.only:
        print("FACE_SELECTED_PASS", *sorted(set(args.only)))


if __name__ == "__main__":
    main()
