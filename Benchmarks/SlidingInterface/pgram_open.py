"""Replay paired open-boundary D24 spin runs. Pressure spectra are diagnostic."""

from itertools import combinations

import numpy as np

from . import sphere_pressure
from .pgram_eb import _load_difference, _ledger
from .run import _sha256

ENDS = (6284, 12568, 18850)
PACKET_STEPS = 640
LOAD_STEPS = 640


def _sync_angular(angular, wall):
    # Startup samples on odd fine steps have no simultaneous L0 observation.
    synced = wall[wall[:, 0] % 2 == 0]
    net = angular[synced[:, 0].astype(int) // 2]
    if not np.array_equal(net[:, 0], synced[:, 0]):
        raise ValueError("Mismatched coarse and fine clocks")
    return np.column_stack(
        (net[:, :4], net[:, 4] + synced[:, 5], net[:, 4] + synced[:, -1])
    )


def _read(
    key,
    path,
    control=None,
    *,
    torque_terms=False,
    fixed_transport=None,
    switch_at=None,
    remap=False,
    swept_rings=False,
    short_load=False,
):
    with path.open() as stream:
        lines = [line.split() for line in stream if line.lstrip().startswith("PG_")]

    def require(ok, tag):
        if not ok:
            raise ValueError(f"{path}: invalid {tag}")

    def rows(tag):
        return [line[1:] for line in lines if line[0] == tag]

    def table(tag, width, ticks):
        a = np.asarray(rows(tag), dtype=float)
        require(
            a.shape == (len(ticks), width)
            and np.isfinite(a).all()
            and np.array_equal(a[:, 0], ticks),
            tag,
        )
        return a

    config = rows("PG_OPEN_INPUT")
    require(len(config) == 1 and len(config[0]) == 3, "input")
    letter, sponge, steps = config[0]
    n = int(steps)
    packet = control in ("packet", "direct")
    if short_load:
        # Explicit short-window diagnostics must never qualify as a turn.
        require(
            key in ("A2", "B2", "C2")
            and control in (None, "eb4")
            and fixed_transport is None
            and switch_at is None,
            "short sphere load",
        )
        durations = (LOAD_STEPS,)
    else:
        durations = (PACKET_STEPS,) if packet else (ENDS[0], ENDS[-1])
    require(
        letter == key[0] and sponge == str(int(key[1]) - 1) and n in durations,
        "case, sponge or duration",
    )
    require(
        rows("PG_OPEN_END") == [[str(n)]] and lines[-1][0] == "PG_OPEN_END",
        "completion",
    )
    ticks = sorted(
        {0, 1, 2, 3, 4, 32, 33, *range(128, n + 1, 128), *[e for e in ENDS if e <= n]}
    )
    require(
        [list(map(float, r)) for r in rows("PG_EB_INPUT")]
        == [
            [int(letter != "A"), 0.001 if letter == "C" else 0, 0.04, 0.500144, 0.16, n]
        ],
        "physical input",
    )
    studies = []
    if letter != "C":
        studies.append(["eb_linear_wall", "0.001"])
    if control:
        studies.append(["open_control", control])
    if fixed_transport is not None:
        require(
            key == "B2"
            and control in (None, "packet", "eb4")
            and fixed_transport in ("trace", "fragment"),
            "fixed paired transport",
        )
        studies.append(["fixed_transport", fixed_transport])
    if switch_at is not None:
        require(
            switch_at == ENDS[1]
            and n == ENDS[-1]
            and key == "B2"
            and control in (None, "eb4")
            and fixed_transport in (None, "fragment")
            and not remap,
            "third turn switch",
        )
        studies.append(["switch_at", str(switch_at)])
    if letter != "A":
        studies.append(["surfel_incident_volume", "2", "1"])
    if swept_rings:
        require(
            control in (None, "eb4", "packet") and remap == 2, "matched swept rings"
        )
    if remap:
        from .pgram import VolumeAudit

        require(
            key in ("B2", "C2")
            and control in (None, "eb4", "packet")
            and fixed_transport is None,
            "remap selection",
        )
        study = VolumeAudit(remap, swept_rings=swept_rings)
        for line in lines:
            if study.consume(line) and line[0] == "PG_STUDY":
                studies.append(line[1:])
        study.result()
    else:
        require(not rows("PG_REMAP") and not rows("PG_RINGS"), "unexpected remap")
    require(rows("PG_STUDY") == studies, "wall or sliding scheme")
    if control in ("eb4", "eb4_144", "budget", "packet", "direct", "wake"):
        require(
            rows("PG_SUBDIVISIONS") == [["4" if control.startswith("eb4") else "2"]],
            "EB2 subdivision",
        )
    require(rows("PG_OPEN_LINKS") == [["35904", "173904"]], "D24 bridge")
    ports = table("PG_PORTS", 7, np.arange(n + 1))[:, 1:]
    metrics = table("PG_OPEN_METRIC", 11, np.arange(0, n + 1, 2))
    require(
        (metrics[:, 1] > 0).all()
        and (metrics[:, 5] >= 0).all()
        and np.isin(metrics[:, 6], (0, 1, 2, 3)).all(),
        "mass, Mach or peak region",
    )
    if short_load:
        require(_window(metrics, 0, n)["passed"], "short sphere stability")
    flux = table("PG_OPEN_FLUX", 5, metrics[:, 0])
    angular = table("PG_OPEN_ANGULAR", 5, metrics[:, 0])
    mass_error = (
        np.diff(metrics[:, 1]) - flux[1:, 1] + flux[1:, 2] - flux[1:, 3] - flux[1:, 4]
    ) / metrics[0, 1]
    require(np.allclose(mass_error, metrics[1:, 2], rtol=0, atol=1e-15), "mass ledger")
    require(bool(np.any(flux[:, 4])) == bool(int(sponge)), "sponge source")
    require(
        np.allclose(angular[:, 1], metrics[:, 10] - metrics[0, 10], rtol=0, atol=1e-9)
        and np.allclose(
            angular[:, 4],
            angular[:, 1] - angular[:, 2] - angular[:, 3],
            rtol=0,
            atol=1e-9,
        ),
        "angular ledger",
    )
    if control == "empty" or packet:
        package = rows("PG_EMPTY")
        require(
            len(package) == 1
            and len(package[0]) == 1
            and not rows("PG_EB")
            and not rows("PG_EB_WALL"),
            "empty domain",
        )
        bal = table("PG_EB_BALANCE", 10, ticks)
        require(
            (np.abs(bal[:, 1:6]) < 1e-11).all()
            and (np.abs(bal[:, 6:8]) < 1e-12).all()
            and not bal[:, -1].any(),
            "empty conservation",
        )
        audit = dict(package=package[0], core_residual=float(abs(bal[:, 1:6]).max()))
        if remap:
            audit["remap"] = study.result()
        if packet:
            seed = np.asarray(rows("PG_VORTEX"), float)
            require(
                seed.shape == (1, 2) and np.isfinite(seed).all() and (seed > 0).all(),
                "seed",
            )
            audit["seed"] = seed[0].tolist()
            require(rows("PG_SHEAR") in ([["-1"]], [["0"]], [["1"]]), "shear")
            audit["shear"] = int(rows("PG_SHEAR")[0][0])
            audit["section"] = table("PG_SECTION", 13, np.arange(n + 1))[:, 1:].reshape(
                n + 1, 3, 4
            )
        return (
            metrics,
            ports,
            None,
            audit,
            None,
        )
    package = rows("PG_EB")
    require(
        len(package) == 1 and len(package[0]) == 7 and int(package[0][0]) > 0,
        "D24 package",
    )
    fluid = 46 * 94**2 - float(package[0][1])
    wall, moment, residual = _ledger(
        require, rows, table, ticks, fluid, 0 if letter == "C" else 0.001
    )
    loads = np.column_stack((moment[:, 0], moment[:, 5:7], wall[:, -1]))
    net = _sync_angular(angular, wall)
    audit = dict(
        package=package[0],
        core_residual=residual,
        angular_open=float(angular[-1, 2]),
        angular_sponge=float(angular[-1, 3]),
        max_abs_angular_grid_gap=float(np.abs(net[:, 4]).max()),
        final_angular_grid_gap=float(net[-1, 4]),
        final_angular_hit_gap=float(net[-1, 5]),
    )
    if remap:
        audit["remap"] = study.result()
    if control == "coincident":
        frame = np.asarray(rows("PG_FRAME_WALL"), float)
        require(frame.shape == (1, 6) and np.isfinite(frame).all(), "frame replay")
        audit["frame_replay"] = frame[0].tolist()
    if control == "budget":
        audit["budget"] = table("PG_WALL_BUDGET", 4, ticks)
        if letter == "B":
            audit["wall_shift"] = float(rows("PG_EB_LINEAR")[0][-1])
    if torque_terms:
        # Source-centre term, hit minus source, target displacement, frame
        # change from raw grid to inertial grid. Only compare simultaneous rows.
        parts = np.column_stack((moment[:, 1:4], wall[:, 5] - wall[:, 9]))
        selected = ticks if short_load else (1, *ENDS)
        audit["torque_terms"] = {
            str(t): parts[ticks.index(t)].tolist() for t in selected if t <= n
        }
    return metrics, ports, loads, audit, net


def _window(metrics, start, end):
    # Keep the start row for differences, not for the next turn's extrema.
    first, last = metrics[start // 2], metrics[end // 2]
    data = metrics[start // 2 + int(start > 0) : end // 2 + 1]
    peak = data[data[:, 5].argmax()]
    residual = abs(data[:, 2])
    bad = np.flatnonzero(
        (data[:, 5] >= 0.3) | (residual >= 1e-9) | (data[:, 3] <= 0) | (data[:, 4] <= 0)
    )
    return dict(
        steps=[start, end],
        passed=not bad.size,
        first_failure=data[bad[0]].tolist() if bad.size else None,
        max_ma=float(peak[5]),
        peak_step=int(peak[0]),
        peak_region=int(peak[6]),
        peak_xyz=peak[7:10].tolist(),
        min_rho=float(data[:, 3].min()),
        min_population=float(data[:, 4].min()),
        max_abs_relative_mass_residual=float(residual.max()),
        mass_delta=float(last[1] - first[1]),
        fluid_lz_delta=float(last[10] - first[10]),
    )


def _turn(loads, start, end):
    # Retain the absolute 128-step sampling grid and the non-aligned start.
    data = loads[(loads[:, 0] >= start) & (loads[:, 0] <= end)]
    data[:, 1:] -= data[0, 1:].copy()
    return data


def _turn_report(metrics, ports, loads, net, start, end):
    report = _window(metrics, start, end)
    edges = net[np.isin(net[:, 0], (start, end))]
    delta = edges[1] - edges[0]
    # Sample the six fixed probes once per fine step, excluding the left end.
    pressure = ports[start + 1 : end + 1]
    means = _turn(loads, start, end)[-1, 1:] / (end - start)
    report.update(
        end_angle_rad=end * 0.001,
        mean_streamwise=float(means[0]),
        mean_transverse=float(means[1]),
        mean_axial_torque=float(means[2]),
        pressure_std=pressure.std(axis=0).tolist(),
        pressure_tail_std=pressure[-2048:].std(axis=0).tolist(),
        angular_open=float(delta[2]),
        angular_sponge=float(delta[3]),
        angular_grid_gap=float(delta[4]),
        angular_hit_gap=float(delta[5]),
        relative_mass_residual_sum=float(
            metrics[start // 2 + 1 : end // 2 + 1, 2].sum()
        ),
    )
    return report


def summarize(paths):
    """Read A1...C2 logs. A/B/C mean single/fixed/rotating, 1/2 off/on."""
    if set(paths) != {k + s for k in "ABC" for s in "12"}:
        raise ValueError("Expected A1, A2, B1, B2, C1, C2")
    runs, loads, ports = {}, {}, {}
    for key, path in sorted(paths.items()):
        metrics, ports[key], loads[key], audit, net = _read(key, path)
        n = len(ports[key]) - 1
        runs[key] = dict(
            audit=audit,
            sha256=_sha256(path),
            total=_window(metrics, 0, n),
            turns=[
                _turn_report(metrics, ports[key], loads[key], net, a, b)
                for a, b in zip((0, *ENDS), ENDS)
                if b <= n
            ],
        )
    if any(
        r["audit"]["package"] != runs["A1"]["audit"]["package"] for r in runs.values()
    ):
        raise ValueError("Different V25 packages")
    if any(len(ports[k]) != ENDS[-1] + 1 for k in ("C1", "C2")):
        raise ValueError("Both rotating cases require three full turns")

    spectra, differences = {}, {}
    for s in "12":
        keys = [k + s for k in "ABC"]
        spectra[s] = sphere_pressure.compare(*(ports[k][: ENDS[0] + 1] for k in keys))
        for a, b in combinations(keys, 2):
            differences[f"{b}_minus_{a}"] = _load_difference(
                _turn(loads[a], 0, ENDS[0]), _turn(loads[b], 0, ENDS[0])
            )
    for k in "ABC":
        differences[f"{k}2_minus_{k}1"] = [
            _load_difference(_turn(loads[k + "1"], a, b), _turn(loads[k + "2"], a, b))
            for a, b in (w["steps"] for w in runs[k + "1"]["turns"])
            if b < len(ports[k + "2"])
        ]
    return dict(
        passed=all(r["total"]["passed"] for r in runs.values()),
        runs=runs,
        load_diagnostics=differences,
        first_turn_spectra_only=spectra,
    )


def _bands(signals, start, end):
    """Original Hann windows, anchored to the actual turn end on the last turn."""
    from . import qualification as q

    records = []
    for left in (start + q.WINDOWS[0], end + 1 - q.N):
        for j, sensor in enumerate(q.SENSORS):
            x = [signal[left : left + q.N, j] for signal in signals]
            spec = [q.spectrum(v) for v in x]
            bands = q.band_metrics(spec)
            wave = [q.spectrum(x[b] - x[a]) for a, b in combinations(range(3), 2)]
            for band in bands["bands"]:
                lo, hi = band["bins"]
                band["difference_rms"] = [
                    float(np.linalg.norm(v[lo : hi + 1])) for v in wave
                ]
            records.append(dict(start=left, probe=sensor, **bands))
    return records


def _orders(ports):
    """One-turn Hann amplitudes on the upstream probe. Bin m is near order m."""
    data = ports[1:, 1]
    w = np.hanning(len(data))
    f = np.fft.rfft((data - data.mean()) * w)
    power = 2 * abs(f) ** 2 / (len(data) * np.dot(w, w))
    # Include the adjacent bins to capture the taper's main lobe.
    return {
        str(m): float(np.sqrt(power[m - 1 : m + 2].sum()))
        for m in (120, 144, 160, 240, 280, 324)
    }


def _arm_budget(terms, start, end):
    source, lever, shift, frame = np.subtract(
        terms[str(end)], terms[str(start)] if start else np.zeros(4)
    )
    return dict(
        source=float(source),
        hit_minus_source=float(lever),
        target_shift=float(shift),
        frame=float(frame),
        hit=float(source + lever),
        inertial_grid=float(source - shift + frame),
    )


def investigate(root):
    """Separate production-boundary references from deliberately changed controls."""
    groups = {
        "three": ("A2", "B2", "C2"),
        "coincident": ("B2",),
        "empty": ("B2", "C2"),
        "sectors144": ("B2", "C2"),
    }
    runs, signals, forces = {}, {}, {}
    for group, keys in groups.items():
        for key in keys:
            label = group + "/" + key
            path = root / label / "run.log"
            m, p, loads, audit, net = _read(
                key, path, None if group == "three" else group, torque_terms=True
            )
            n = len(p) - 1
            if n != (ENDS[-1] if group == "three" else ENDS[0]):
                raise ValueError(f"{label}: unexpected duration")
            if runs and audit["package"][0] != runs["three/A2"]["audit"]["package"][0]:
                raise ValueError("Different sphere identities")
            signals[label] = p
            forces[label] = loads
            turns = []
            for a, b in zip((0, *ENDS), ENDS):
                if b > n:
                    break
                if loads is None:
                    t = _window(m, a, b)
                    t["pressure_std"] = p[a + 1 : b + 1].std(axis=0).tolist()
                else:
                    t = _turn_report(m, p, loads, net, a, b)
                    t["torque"] = _arm_budget(audit["torque_terms"], a, b)
                t["upstream_orders"] = _orders(p[a : b + 1])
                turns.append(t)
            runs[label] = dict(sha256=_sha256(path), audit=audit, turns=turns)
    a, b, c = ["three/" + k for k in groups["three"]]
    t = "coincident/B2"
    frame = runs[t]["audit"]["frame_replay"]
    if abs(frame[4] - forces[c][1, -1]) > 1e-11 * abs(forces[c][1, -1]):
        raise ValueError("Co-rotating first-step torque replay failed")
    direct = dict(
        max_abs_pressure=float(abs(signals[t] - signals[a][: ENDS[0] + 1]).max()),
        max_abs_impulse=abs(forces[t][:, 1:] - _turn(forces[a], 0, ENDS[0])[:, 1:])
        .max(axis=0)
        .tolist(),
    )
    if direct["max_abs_pressure"] or any(direct["max_abs_impulse"]):
        raise ValueError(
            f"Coincident AA control differs from the single domain: {direct}"
        )
    diff = {}
    for base, candidate in [
        *combinations((a, b, c), 2),
        (a, t),
        (t, b),
        (b, "sectors144/B2"),
        (c, "sectors144/C2"),
    ]:
        diff[candidate + " - " + base] = [
            _load_difference(_turn(forces[base], i, j), _turn(forces[candidate], i, j))
            for i, j in zip((0, *ENDS), ENDS)
            if j < min(len(signals[base]), len(signals[candidate]))
        ]
    spectra = [
        _bands([signals[k] for k in (a, b, c)], i, j) for i, j in zip((0, *ENDS), ENDS)
    ]
    for key in ("B2", "C2"):
        baseline = signals["three/" + key]
        for group in ("sectors144", "empty"):
            control = signals[group + "/" + key]
            runs[group + "/" + key]["pressure_windows"] = _bands(
                [signals[a], baseline, control], 0, ENDS[0]
            )
    return dict(
        runs=runs,
        direct=direct,
        loads=diff,
        spectra=spectra,
        stable=all(t["passed"] for r in runs.values() for t in r["turns"]),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory with A1/run.log through C2/run.log"
    )
    parser.add_argument(
        "--investigate",
        action="store_true",
        help="Read three, coincident, empty and sectors144 subdirectories",
    )
    args = parser.parse_args()
    if args.investigate:
        result = investigate(args.root)
        ok = result["stable"]
    else:
        result = summarize(
            {k: args.root / k / "run.log" for k in ("A1", "A2", "B1", "B2", "C1", "C2")}
        )
        ok = result["passed"]
    print(json.dumps(result, allow_nan=False, indent=2))
    if not ok:
        raise SystemExit(1)
