"""Check V25 face data, mixed edges and AA consistency across GPU counts."""

import argparse
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from T19_mixed_boundary_package import BOX, CX, CY, CZ, WEIGHTS, check_uniform, run

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")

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


def equilibrium(velocity):
    directions = list(zip(CX, CY, CZ, strict=True))
    weights = [w / 36 for w in WEIGHTS]
    speed2 = sum(u**2 for u in velocity)
    unit_eq = []
    for c, w in zip(directions, weights, strict=True):
        cu = sum(a * b for a, b in zip(c, velocity, strict=True))
        unit_eq.append(
            w * (1 + 3 * cu + 4.5 * (cu**2 + cu**3) - 1.5 * speed2 * (1 + 3 * cu))
        )

    return unit_eq


def inlet_after_two_steps(velocity, nu):
    """Independent D3Q19 projection for an x-min velocity step from rest."""
    directions = list(zip(CX, CY, CZ, strict=True))
    weights = [w / 36 for w in WEIGHTS]
    unit_eq = equilibrium(velocity)
    # Directly contract the two lattice directions, without constructing
    # the solver's six stress components. At step two only tangential
    # arrivals have collided on the inlet. Outgoing links still come from rest.
    arrived = weights.copy()
    for step in (1, 2):
        rho = sum((1 - cx) * f for cx, f in zip(CX, arrived, strict=True)) / (
            1 - velocity[0]
        )
        eq = [rho * value for value in unit_eq]
        projected = []
        for c, w in zip(directions, weights, strict=True):
            total = 0.0
            for q, d in enumerate(directions):
                if d[0] > 0:
                    continue
                dot = sum(a * b for a, b in zip(c, d, strict=True))
                kernel = dot**2 - sum(b**2 for b in d) / 3
                total += (1 - d[0]) * (arrived[q] - eq[q]) * kernel
            projected.append(4.5 * w * total)
        if step == 1:
            for q, cx in enumerate(CX):
                if cx == 0:
                    arrived[q] = eq[q] + (1 - 1 / (0.5 + 3 * nu)) * projected[q]
    return [a + b for a, b in zip(eq, projected, strict=True)]


def outlet_after_two_steps(velocity, density, face):
    """Two uniform steps with a pressure jump, using analytic plane moments."""
    axis = face // 2
    sign = 1 if face % 2 else -1
    components = (CX, CY, CZ)
    initial = equilibrium(velocity)
    boundary = initial
    for _ in range(2):
        # All source cells were equilibria before this stream. Only the
        # inward group at the adjacent cell comes from the outlet.
        inner = [
            boundary[q] if sign * c < 0 else initial[q]
            for q, c in enumerate(components[axis])
        ]
        rho = sum(inner)
        u = [
            sum(c * f for c, f in zip(row, inner, strict=True)) / rho
            for row in components
        ]
        plane = [q for q, c in enumerate(components[axis]) if c == 0]
        mass = 2 / 3 - u[axis] ** 2
        bulk = -rho * (5 / 9 + 2 * sum(v * v for v in u) / 3)
        for q, f in enumerate(inner):
            normal2 = components[axis][q] ** 2
            bulk += f * (normal2 + 0.5) * (sum(r[q] ** 2 for r in components) - normal2)
        correction = sum(boundary[q] for q in plane) - density * mass
        correction -= (rho - density) / 5 + bulk / 2
        result = u.copy()
        result[axis] += sign * correction / density
        for d, row in enumerate(components):
            if d != axis:
                flux = sum(row[q] * boundary[q] for q in plane)
                result[d] += flux / density - u[d] * (mass + u[3 - d - axis] ** 2 / 2)
        boundary = [density * f for f in equilibrium(result)]
    return boundary


def face_populations(package, storage, face):
    # At even steps all 19 physical populations are local.
    x, y, z = [15 * (face % 2) if d == face // 2 else 8 for d in range(3)]
    offset = 0
    for match in BOX.findall((package / "Header").read_text()):
        lx, ly, lz, hx, hy, hz = map(int, match)
        nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
        count = nx * ny * nz
        if lx <= x <= hx and ly <= y <= hy and lz <= z <= hz:
            index = x - lx + nx * ((y - ly) + ny * (z - lz))
            return [
                struct.unpack_from("<f", storage, offset + 4 * (q * count + index))[0]
                + weight / 36
                for q, weight in enumerate(WEIGHTS)
            ]
        offset += 4 * 19 * count
    raise AssertionError(f"Missing face point {face}")


def check_inlet(package, storage, prescribed, reference=None):
    populations = face_populations(package, storage, 0)
    if reference is not None:
        error = max(abs(a - b) for a, b in zip(populations, reference, strict=True))
        assert error < 1.0e-7, ("regularized inlet", error)
    for axis, expected in zip((CX, CY, CZ), prescribed, strict=True):
        speed = sum(
            value * direction
            for value, direction in zip(populations, axis, strict=True)
        ) / sum(populations)
        assert abs(speed - expected) < 1.0e-6, (speed, expected)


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
    print("FACE_PASS six signed inlet directions and rest")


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
    reverse_channel = (PERIODIC, PERIODIC, OUTLET, INLET, PERIODIC, PERIODIC)
    for name, types, initial, velocity in (
        ("oblique", channel, REST, oblique),
        ("oblique_uniform", channel, oblique, oblique),
        ("pulse_x", channel, oblique, oblique),
        ("pulse_y", reverse_channel, oblique, oblique),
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
        if name.startswith("pulse_"):
            outlet = types.index(OUTLET)
            densities[outlet] = 0.99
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
            assert (package / "Complete").read_text().strip() == "LBM3D_CASE_V25"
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
                        elif name.startswith("pulse_"):
                            if steps == 2:
                                expected = outlet_after_two_steps(
                                    velocity, densities[outlet], outlet
                                )
                                actual = face_populations(package, captured, outlet)
                                error = max(
                                    abs(a - b)
                                    for a, b in zip(actual, expected, strict=True)
                                )
                                assert error < 1.0e-7, ("moment outlet", name, error)
                        elif initial == velocity:
                            check_uniform(package, captured, steps, velocity)
                        elif steps % 2 == 0:
                            reference = (
                                inlet_after_two_steps(velocity, 0.1)
                                if name == "oblique" and steps == 2
                                else None
                            )
                            check_inlet(package, captured, velocity, reference)
            print(f"FACE_PASS {name}", flush=True)
    if args.only:
        print("FACE_SELECTED_PASS", *sorted(set(args.only)))


if __name__ == "__main__":
    main()
