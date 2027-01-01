"""SI03/05/06 finite-time diagnostics for the Rotating.cpp research driver.

Run python3 -B -m Benchmarks.SlidingInterface.flow_metrics DIRECTORY.
All quantities are in lattice units. These half-way wall comparisons are
neither IBM validation nor steady isolated-body force coefficients.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _wall_history(rows, steps, coupled):
    """Sum the two domain contributions once per *sampled* step."""
    times = sorted({1, 2, steps, *range(16, steps + 1, 16)})
    expected = [(t, side) for t in times for side in range(1 + int(coupled))]
    indexed = {(row[0], row[1]): row[2:] for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        raise ValueError("Missing, duplicate or unexpected SI_WALL step/region")
    return (
        np.array([indexed[k] for k in expected]).reshape(len(times), -1, 5).sum(axis=1)
    )


def _run(path, case, radius, coupled, steps=None):
    records = {"SI_CONFIG": [], "SI_WALL": [], "SI_COMPLETE": [], "SI_STATE": []}
    widths = {"SI_CONFIG": 10, "SI_WALL": 7, "SI_COMPLETE": 6, "SI_STATE": 7}
    with (path / "run.log").open() as log:
        for line in log:
            fields = line.split()
            if fields and fields[0] in records:
                data = list(map(float, fields[1:]))
                if len(data) != widths[fields[0]] or not np.isfinite(data).all():
                    raise ValueError(f"{path}: malformed {fields[0]}")
                records[fields[0]].append(data)
    if len(records["SI_COMPLETE"]) != 1 or len(records["SI_STATE"]) != 2:
        raise ValueError(f"{path}: incomplete run")
    number, count, spin, rings, links, _ = records["SI_COMPLETE"][0]
    start, end = records["SI_STATE"]
    expected = [
        case,
        count,
        0 if path.name == "vortex_stat" else 0.001,
        int(coupled),
        int(path.name != "vortex_pair"),
        1,
        0,
        radius,
        0,
        0.04 if path.name.startswith("cross_") else 0,
    ]
    # The periodic cylinder stores two donor tables, one for each side.
    if (
        records["SI_CONFIG"] != [expected]
        or spin != expected[2]
        or number != case
        or count < 16
        or not count.is_integer()
        or (steps is not None and count != steps)
        or start[0] != 0
        or end[0] != count
        or start[1] != end[1]
        or min(start[2], end[2]) <= 0
        or rings != (8 * math.ceil(math.pi * radius / 2) if coupled else 0)
        or (links > 0) != coupled
    ):
        raise ValueError(f"{path}: unexpected SI run identity")
    steps = int(count)
    result = dict(
        steps=steps,
        spin=spin,
        max_initial_speed=start[3],
        mean_density_drift=(end[2] - start[2]) / start[1],
        max_abs_density_minus_one=end[4],
    )
    if case >= 5:
        loads = _wall_history(records["SI_WALL"], steps, coupled)
        times = sorted({1, 2, steps, *range(16, steps + 1, 16)})
        n = min(8, len(times) - 2)
        result["wall_samples"] = times[-n:]
        for j, name in enumerate(
            ("mass_flux", "force_y", "force_z", "torque_inner", "torque_outer")
        ):
            result[name] = float(loads[-n:, j].mean())
        result["torque_inner_std"] = float(loads[-n:, 3].std())

    # Validate the exact order and inertial coordinates of this x slice.
    ny, nz = (192, 160) if case == 3 else (96, 96)
    z, y = np.indices((nz, ny)) + 0.5
    grid = np.column_stack((y.ravel() - ny / 2, z.ravel() - nz / 2))
    d = np.sum(grid**2, axis=1)
    if case == 5:
        grid = grid[(d >= 100) & (d < 1296)]
    if case == 6:  # x = +0.5 at i=nx/2
        grid = grid[d + 0.25 >= 144]
    if coupled:
        angle = spin * steps
        c, s = math.cos(angle), math.sin(angle)
        inner = np.sum(grid**2, axis=1) < radius**2
        grid[inner] = grid[inner] @ [[c, s], [-s, c]]
    values = np.loadtxt(path / "sample.tsv", ndmin=2)
    if (
        values.shape != (len(grid), 6)
        or not np.isfinite(values).all()
        or np.any(values[:, 2] <= 0)
        or not np.allclose(values[:, :2], grid, rtol=0, atol=1e-10)
    ):
        raise ValueError(f"{path}: invalid or misaligned inertial slice")
    return result, values


def vortex(values):
    """Fixed outer disk centered at the nominal advected center (-56+0.06t,8).

    Report partial circulation, positive-vorticity centroid and perturbation
    energy per axial plane. Even the derivative halo stays outside radius 32.
    """
    y, z, rho, ux, uy, uz = values.reshape(160, 192, 6).transpose(2, 0, 1)
    # Crop before differencing: no access to rotated sites or periodic images.
    rows = (slice(67, 109), slice(130, 172))
    y, z, rho, ux, uy, uz = (a[rows] for a in (y, z, rho, ux, uy, uz))
    disk = (y - 55) ** 2 + (z - 8) ** 2 <= 20**2
    curl = (np.gradient(uz, axis=1) - np.gradient(uy, axis=0))[disk]
    positive = np.maximum(curl, 0)
    if not positive.sum() > 0:
        raise ValueError("No positive vorticity in the outer disk")
    energy = 0.5 * rho * (ux**2 + (uy - 0.06) ** 2 + uz**2)
    return dict(
        peak=float(curl.max()),
        circulation=float(curl.sum()),
        centroid_y=float(np.average(y[disk], weights=positive)),
        centroid_z=float(np.average(z[disk], weights=positive)),
        energy=float(energy[disk].sum()),
    )


def annulus(values, inner, outer):
    """Analytic steady Couette velocity and fluid-on-wall torques for Lx=4."""
    y, z, _, _, uy, uz = values.T
    r = np.hypot(y, z)
    b = 0.001 * 10**2 * 36**2 / (36**2 - 10**2)
    exact = b * (1 / r - r / 36**2)
    diff = (y * uz - z * uy) / r - exact
    torque = 4 * math.pi * (1 / 6) * b * 4
    return dict(
        tangential_relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(exact)),
        tangential_linf=float(np.abs(diff).max()),
        seam_linf=float(np.abs(diff[np.abs(r - 22) < 2]).max()),
        radial_rms=float(np.sqrt(np.mean(((y * uy + z * uz) / r) ** 2))),
        steady_torque_magnitude=torque,
        inner_ratio=-inner / torque,
        outer_ratio=outer / torque,
        net_over_steady=(inner + outer) / torque,
    )


def analyze(directory):
    runs = {}
    for suffix in ("ref", "stat", "rot", "pair"):
        name = "vortex_" + suffix
        result, values = _run(directory / name, 3, 32, suffix != "ref", 1850)
        if suffix != "ref" and (result["spin"] == 0) != (suffix == "stat"):
            raise ValueError(f"{name}: unexpected vortex spin")
        metrics = vortex(values)
        if suffix == "ref":
            reference = metrics
        result["outer_disk"] = metrics
        result["delta_from_ref"] = {k: v - reference[k] for k, v in metrics.items()}
        runs[name] = result
    if runs["vortex_rot"]["spin"] != runs["vortex_pair"]["spin"]:
        raise ValueError("Vortex interpolants require equal angular speed")

    result, values = _run(directory / "annulus", 5, 22, True)
    if result["spin"] != 0.001:
        raise ValueError("Unexpected Couette speed")
    result["couette"] = annulus(values, result["torque_inner"], result["torque_outer"])
    runs["annulus"] = result
    for prefix, inflow in (("sphere", 0), ("cross", 0.04)):
        for suffix in ("ref", "rot"):
            name = prefix + "_" + suffix
            result, _ = _run(directory / name, 6, 18, suffix == "rot", 512)
            if (
                result["spin"] != 0.001
                or abs(result["max_initial_speed"] - inflow) > 1e-7
            ):
                raise ValueError(f"{name}: unexpected sphere speed or flow")
            runs[name] = result
        ref = runs[prefix + "_ref"]
        result["delta_from_ref"] = {
            key: result[key] - ref[key]
            for key in ("force_y", "force_z", "torque_inner", "mean_density_drift")
        }
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
