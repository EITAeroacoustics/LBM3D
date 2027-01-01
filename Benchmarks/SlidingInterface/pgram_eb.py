"""Replay V25 spectra and loads, or audit a quiescent Stokes spin-up."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import sphere_pressure
from .pgram import DIAGNOSTIC_TAGS
from .run import _sha256


def _log(path):
    with path.open() as stream:
        lines = [line.split() for line in stream if line.lstrip().startswith("PG_")]

    def require(ok, field):
        if not ok:
            raise ValueError(f"{path}: invalid {field}")

    def rows(name):
        return [row[1:] for row in lines if row[0] == name]

    def table(name, width, steps):
        data = np.asarray(rows(name), dtype=float)
        require(
            data.shape == (len(steps), width)
            and np.isfinite(data).all()
            and np.array_equal(data[:, 0], steps),
            name,
        )
        return data

    require(not any(row[0] in DIAGNOSTIC_TAGS for row in lines), "diagnostic run")
    require(lines and lines[-1][0] == "PG_EB_COMPLETE", "completion")
    return require, rows, table


def _read(path, case, shape):
    n = sphere_pressure.STEPS
    require, rows, table = _log(path)
    rotor = case == "rotor"
    paired = case != "single"
    expected = [] if rotor else [["eb_linear_wall", "0.001"]]
    if paired:
        expected.append(["surfel_incident_volume", str(shape), "1"])
    require(rows("PG_STUDY") == expected, "wall and interface")
    require(
        [list(map(float, row)) for row in rows("PG_EB_INPUT")]
        == [[int(paired), 0.001 if rotor else 0, 0.04, 0.500144, 0.16, n]],
        "run parameters",
    )
    package = rows("PG_EB")
    require(len(package) == 1 and len(package[0]) == 7, "package")
    identity, volume, *counts = package[0]
    require(
        int(identity) > 0
        and abs(float(volume) / (4 * math.pi * 576) - 1) < 0.01
        and all(int(x) > 0 for x in counts),
        "D24",
    )
    require(rows("PG_EB_COMPLETE") == [[str(n)]], "completion")
    ports = table("PG_PORTS", 7, np.arange(n + 1))[:, 1:]
    require(not ports[0].any(), "initial pressure")
    ticks = sorted(
        {0, 1, 2, 3, 4, 32, n, *range(128, n + 1, 128)} | ({33} if n >= 33 else set())
    )
    fluid = 48 * 96**2 - float(volume)
    wall, moment, residual = _ledger(
        require, rows, table, ticks, fluid, 0 if rotor else 0.001
    )
    history = np.column_stack((moment[:, 0], moment[:, 5:7], wall[:, -1]))
    return (
        ports,
        history,
        dict(
            package=package[0],
            sha256=_sha256(path),
            residual=residual,
            axial_angular_impulse=float(wall[-1, -1]),
            inertial_yz=moment[-1, -2:].tolist(),
            # Wall impulse uses the mid-step frame. Fluid loss uses the
            # streamed AA slots at arrival. Compare without a load gate.
            fluid_loss_yz=wall[-1, 3:5].tolist(),
            max_abs_wall_minus_fluid_yz=np.max(
                np.abs(moment[:, 5:7] - wall[:, 3:5]), axis=0
            ).tolist(),
        ),
    )


def _ledger(require, rows, table, ticks, fluid, omega):
    wall = table("PG_EB_WALL", 14, ticks)
    moment = table("PG_EB_MOMENT", 7, ticks)
    balance = table("PG_EB_BALANCE", 10, ticks)
    if not omega:
        require(
            not rows("PG_EB_LINEAR") and not rows("PG_EB_REPLAY"),
            "duplicate wall motion",
        )
    else:
        _, count, net, mag, torque = table("PG_EB_LINEAR", 5, [omega])[0]
        require(
            count > 0
            and abs(net) < 1e-12 * mag
            and torque * omega < 0
            and abs(wall[1, -1] / torque - 1) < 1e-12,
            "wall correction",
        )
        replay = rows("PG_EB_REPLAY")
        require(len(replay) == 1 and len(replay[0]) == 3, "wall replay")
        check, error, mass = map(float, replay[0])
        require(
            abs(check / torque - 1) < 1e-12
            and 0 <= error < 1e-12
            and 0 <= mass < 1e-12,
            "replayed torque and mass",
        )

    # The grid torque and the integrated physical torque are distinct.
    require(
        np.max(np.abs(wall[:, 6:9] - wall[:, 10:13])) < 1e-11 * fluid
        and np.max(np.abs(wall[:, -1] - moment[:, 1] - moment[:, 2])) < 1e-11 * fluid
        and np.max(np.abs(wall[:, 9] - moment[:, 1] + moment[:, 3])) < 1e-11 * fluid
        and np.max(np.abs(moment[:, 4])) < 1e-11 * fluid,
        "impulse ledger",
    )
    residual = float(np.max(np.abs(balance[:, 1:6])))
    require(
        residual < 1e-11
        and np.max(np.abs(balance[:, 6:8])) < 1e-12
        and not balance[:, -1].any(),
        "conservation",
    )
    return wall, moment, residual


def _spin_impulse(radius, nu, omega, step):
    """Step start in an unbounded fluid, rho=1. Integrate the singular start."""
    t = nu * step / radius**2
    h = t + (1 - math.exp(t) * math.erfc(math.sqrt(t))) / 3
    return -8 * math.pi * radius**5 * omega * h


def stokes(path):
    """Compare mean torque and both angular impulse balances at matched times."""
    require, rows, table = _log(path)
    tag = rows("PG_STUDY")
    require(
        len(tag) == 1 and len(tag[0]) == 5 and tag[0][0] == "stokes",
        "single-domain spin-up",
    )
    _, diameter, subdivisions, length, re = tag[0]
    d, sub, nx = map(int, (diameter, subdivisions, length))
    re = float(re)
    require(
        d in (12, 24, 48)
        and sub in (2, 4, 8)
        and nx in (2 * d, 4 * d)
        and abs(re) in (0.05, 0.1),
        "Stokes geometry and speed",
    )
    inputs = rows("PG_EB_INPUT")
    require(len(inputs) == 1, "input")
    paired, spin, speed, tau, cs, steps = map(float, inputs[0])
    width = d * d // 18 * (1 if tau == 1 else 2)
    n = 4 * width
    require(
        paired == spin == speed == cs == 0
        and tau in (0.75, 1)
        and steps == n
        and rows("PG_EB_COMPLETE") == [[str(n)]],
        "Stokes controls",
    )
    radius, nu = d / 2, (tau - 0.5) / 3
    omega = re * nu / radius**2
    package = rows("PG_EB")
    require(
        len(package) == 1 and len(package[0]) == 7 and int(package[0][0]) > 0, "package"
    )
    require(all(int(x) > 0 for x in package[0][2:]), "geometry counts")
    arms = rows("PG_EB_ARMS")
    require(len(arms) == 1 and len(arms[0]) == 3, "wall arms")
    paths, odd, worst = arms[0]
    require(
        0 < int(odd) <= int(paths) and 0 <= float(worst) <= 128 * np.finfo(float).eps,
        "wall arms",
    )
    volume = float(package[0][1])
    require(abs(volume / (4 * math.pi * radius**3 / 3) - 1) < 0.01, "sphere volume")
    fluid = nx * (4 * d) ** 2 - volume
    ticks = sorted(
        {0, 1, 2, 3, 4, 32, *range(width, n + 1, width), *range(128, n + 1, 128)}
        | ({33} if n >= 33 else set())
    )
    wall, moment, residual = _ledger(require, rows, table, ticks, fluid, omega)
    _, grid, shift, wrap = table("PG_STOKES", 4, ticks).T
    hit = wall[:, -1]
    grid_error = grid - wrap + moment[:, 1] - moment[:, 3]
    require(max(abs(grid_error)) < 1e-11 * fluid, "grid angular impulse")
    # Cell-average momentum at the centroid omits within-cell covariance.
    # Retain the gap relative to the physical hit; never subtract it from torque.
    gap = grid - wrap + shift + hit
    windows = []
    for start, end in [(0, n), *((i, i + width) for i in range(0, n, width))]:
        i, j = ticks.index(start), ticks.index(end)
        ref = _spin_impulse(radius, nu, omega, end) - _spin_impulse(
            radius, nu, omega, start
        )
        impulse = hit[j] - hit[i]
        windows.append(
            dict(
                steps=[start, end],
                reference_torque=ref / (end - start),
                torque=impulse / (end - start),
                relative_error=impulse / ref - 1,
                grid_balance=(grid_error[j] - grid_error[i]) / abs(ref),
                centroid_balance=(gap[j] - gap[i]) / abs(ref),
            )
        )
    return dict(
        package=package[0],
        sha256=_sha256(path),
        diameter=d,
        subdivisions=sub,
        length=nx,
        re=re,
        tau=tau,
        residual=residual,
        windows=windows,
    )


def _load_difference(base, candidate):
    """Signed cumulative differences and time-weighted mean load errors."""
    ticks = base[:, 0].astype(int)
    difference = candidate[:, 1:] - base[:, 1:]
    # Keep the short startup samples for peak cumulative errors. For
    # mean loads use uniform 128-step windows and a separate final tail.
    edges = np.flatnonzero(
        (ticks == ticks[0]) | (ticks % 128 == 0) | (ticks == ticks[-1])
    )
    dt = np.diff(ticks[edges])
    result = {}
    for axis, name in enumerate(("streamwise", "transverse", "axial_torque")):
        delta = difference[:, axis]
        peak = int(np.argmax(np.abs(delta)))
        increments = np.diff(delta[edges])
        rates = increments / dt
        worst = int(np.argmax(np.abs(rates)))
        absolute = float(np.abs(increments).sum())
        scale = float(np.abs(np.diff(base[edges, axis + 1])).sum())
        result[name] = dict(
            final_impulse_delta=float(delta[-1]),
            peak_impulse_delta=float(delta[peak]),
            peak_step=int(ticks[peak]),
            mean_load_delta=float(increments.sum() / dt.sum()),
            mean_abs_load_delta=absolute / float(dt.sum()),
            relative_l1=absolute / scale if scale else None,
            worst_mean_load_delta=float(rates[worst]),
            worst_interval=ticks[edges[worst : worst + 2]].tolist(),
        )
    return result


def compare(single, fixed, rotor, shape=2):
    runs = {}
    loads = {}
    traces = []
    for case, path in (("single", single), ("fixed", fixed), ("rotor", rotor)):
        trace, loads[case], runs[case] = _read(path, case, shape)
        if runs[case]["package"] != runs["single"]["package"]:
            raise ValueError(f"{path}: different V25 package")
        traces.append(trace)
    return dict(
        shape=shape,
        runs=runs,
        load_diagnostics={
            f"{case}_minus_{base}": _load_difference(loads[base], loads[case])
            for case, base in (
                ("fixed", "single"),
                ("rotor", "fixed"),
                ("rotor", "single"),
            )
        },
        scope="pressure_spectrum_only",
        response=sphere_pressure.compare(*traces),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("single", "fixed", "rotor"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--shape", choices=(1, 2), type=int, default=2)
    report = compare(**vars(parser.parse_args()))
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if report["response"]["passed"] else 1)
