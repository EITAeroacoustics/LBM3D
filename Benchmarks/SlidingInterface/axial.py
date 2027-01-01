"""Axial pulse references for Pgram and archived SI runs."""

import cmath
import math

import numpy as np

from . import acoustics as pulse
from . import tail
from .run import (
    SURFACE_MODES,
    polar_options,
    DISK_POINTS,
    _measure,
    disk_links,
    side_plan,
    side_points,
)


STEPS = 240
CASES = tuple(DISK_POINTS)
# Source at x=-46. A,B,C at x=-32,-4,32 are 14,42,78 cells downstream.
EXIT = range(100, 175)


def _options(case, shape=2):
    return dict(
        case=4,
        steps=STEPS,
        spin=0.001,
        coupled=int(case != "ref"),
        cubic=0,
        signal=1,
        direct=0,
        radius=18,
        shape=shape,
        inflow=0,
    )


def _read(path, amplitude, points, *, polar=False, gradient=False):
    disk_links(path, points, 18, polar=polar, gradient=gradient)
    headers = {"SI_WIDE": 0, "SI_PULSE": amplitude}
    rows = []
    complete = False
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            tag = fields[0]
            if tag == "SI_COMPLETE":
                complete = True
            if tag in ("SI_WIDE", "SI_PULSE"):
                if len(fields) != 2 or float(fields[1]) != headers.pop(tag, None):
                    raise ValueError(f"{path}: mismatched {tag}")
            if tag != "SI_AXIAL":
                continue
            if complete or headers or len(fields) != 14 or fields[1] != str(len(rows)):
                raise ValueError(f"{path}: invalid SI_AXIAL at step {len(rows)}")
            row = list(map(float, fields[2:]))
            if min(row[::2]) <= 0 or not all(map(math.isfinite, row)):
                raise ValueError(f"{path}: invalid probe state")
            rows.append(row)
    if not complete or len(rows) != STEPS + 1:
        raise ValueError(f"{path}: missing axial samples or completion")
    return np.array(rows).reshape(STEPS + 1, 2, 6)


def _d1q3(amplitude):
    """Independent tau=1 periodic plane reference, projected onto the x axis."""
    dr = amplitude * np.exp(-0.5 * ((np.arange(192) + 0.5 - 50) / 3) ** 2)
    rho, u = 1 + dr, dr / math.sqrt(3)
    result = []
    for _ in range(STEPS + 1):
        result.append(
            [0.5 * (v[i - 1] + v[i]) for i in (64, 92, 128) for v in (rho, u)]
        )
        plus = np.roll(rho * (1 + 3 * u + 3 * u * u) / 6, 1)
        minus = np.roll(rho * (1 - 3 * u + 3 * u * u) / 6, -1)
        rho = plus + minus + rho * (2 / 3 - u * u)
        u = (plus - minus) / rho
    return np.array(result)


def _signals(positive, negative):
    _, a, reverse, b = tail._odd(positive.tolist(), negative.tolist(), tail.AMPLITUDE)
    diff = (positive[:, 4:] - negative[:, 4:]) / 2
    c = (diff[:, 0] + math.sqrt(3) * diff[:, 1]) / 2
    return a, reverse, b, c.tolist()


def _transmission(values, reference, window):
    info = pulse._window(values, window)
    if (
        not pulse._window(reference, window)["resolved"]
        or max(reference[t] for t in window) < 0.01 * tail.AMPLITUDE
    ):
        raise ValueError("Missing or clipped no-interface transmission")
    phases = {}
    for period in (24, 48):
        weights = [cmath.exp(-1j * math.tau * t / period) for t in window]
        observed, baseline = (
            sum(series[t] * w for t, w in zip(window, weights))
            for series in (values, reference)
        )
        support = 0.01 * sum(abs(reference[t]) for t in window)
        phases[str(period)] = (
            math.degrees(cmath.phase(observed / baseline))
            if info["resolved"] and min(abs(observed), abs(baseline)) >= support
            else None
        )
    return dict(
        window=info,
        phase_degrees=phases,
        transmission_l2=pulse._norm(values, window) / pulse._norm(reference, window),
    )


def _compare(signals, exact):
    incoming, backward, ref_b, ref_c = signals["ref"]
    if not pulse._window(incoming, pulse.INCIDENT)["resolved"]:
        raise ValueError("Clipped incident reference")
    reports = {}
    for name, (a, reverse, b, c) in signals.items():
        echo = [r - v for r, v in zip(reverse, backward)]
        result = dict(
            incident=pulse._window(a, pulse.INCIDENT),
            B=_transmission(b, ref_b, pulse.ARRIVAL),
            C=_transmission(c, ref_c, EXIT),
        )
        for key, window in (
            ("main", pulse.ARRIVAL),
            ("extended", pulse.LONG_RETURN),
            ("all", range(32, STEPS + 1)),
        ):
            result[key] = dict(
                window=pulse._window(echo, window),
                reflection_l2=pulse._norm(echo, window)
                / pulse._norm(incoming, pulse.INCIDENT),
            )
        reports[name] = result
    return dict(
        d1q3_max_abs_error=dict(
            zip(
                ("A_plus", "A_minus", "B_plus", "C_plus"),
                np.max(np.abs(np.array(signals["ref"]) - exact), axis=1).tolist(),
            )
        ),
        cases=reports,
    )


def analyze(directory, methods=DISK_POINTS, shape=2, ring_filter=False):
    if shape not in (1, 2, 3, 4) or (
        shape != 2 and not {"spatial", "normal"} <= methods.keys()
    ):
        raise ValueError("Invalid archived end-cap profile")
    stations = {"axis": {}, "radius9": {}}
    for case in methods:
        pair = []
        for sign, amplitude in tail._pulses(tail.AMPLITUDE).items():
            log = directory / f"{case}_{sign}.log"
            _measure(
                log,
                list(_options(case, shape).values()),
                False,
                surface=SURFACE_MODES.get(case, 0),
                ring_filter=ring_filter and case != "ref",
            )
            side_plan(log, side_points(case), 18)
            pair.append(_read(log, amplitude, methods[case], **polar_options(case)))
        for i, values in enumerate(stations.values()):
            values[case] = _signals(pair[0][:, i], pair[1][:, i])
    exact = np.array(_signals(_d1q3(tail.AMPLITUDE), _d1q3(-tail.AMPLITUDE)))
    return dict(
        scope="Odd response. Local A excess includes edge scattering and late returns. "
        "B and C phase relative to the matching reference at periods 24 and 48.",
        windows=dict(
            incident=[2, 46],
            B=[44, 100],
            C=[100, 174],
            main=[44, 100],
            extended=[32, 130],
            all=[32, 240],
        ),
        probes={key: _compare(values, exact) for key, values in stations.items()},
    )


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
