"""SI04 local, finite-window pulse diagnostics from inertial lattice probes.

Run python3 -B -m Benchmarks.SlidingInterface.acoustics DIRECTORY.
The two probes cannot measure total scattered energy or certify the solver.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
from pathlib import Path


CASES = ("ref", "static", "linear", "rotating")
PROBES = ("SI_PROBE", "SI_PROBE4")
LAST_STEP = 240
# +y pulse at y=36, sigma=3. The radius-32 cylinder begins at y=64.
# A(50,80) sees incidence at 14/cs, return at 42/cs. B(78,80) sees
# transmission at 42/cs. Keep the original windows and measure the return
# separately out to step 130, before the pulse center reaches the far side.
INCIDENT = range(2, 47)
ARRIVAL = range(44, 101)
LONG_RETURN = range(32, 131)
# Later return includes oblique paths and any prompt global correction.
# Stop before a direct far-side echo (~294) or a complete periodic transit.
# Preserve both earlier windows even if the late measurement looks better.
TAIL = range(32, LAST_STEP + 1)
PERIOD = 24  # same finite-window Fourier diagnostic as CF05


def _samples(
    directory: Path,
    case: str,
    signal: bool,
    amplitude=1.0e-4,
    *,
    steps=LAST_STEP,
    wide=False,
):
    path = directory / (case + (".log" if signal else "0.log"))
    spin = 0.0 if case == "static" else 0.001
    coupled = int(case != "ref")
    expected = (
        4,
        steps,
        spin,
        coupled,
        int(case not in ("linear", "unified")),
        int(signal),
        0,
        32,
        0,
        0,
    )
    headers = {
        "SI_PULSE": amplitude,
        "SI_WIDE": int(wide),
        "SI_ARCS": int(case not in ("linear", "unified")),
    }
    required = set(headers)
    rows = {name: [] for name in PROBES}
    configured = complete = False
    with path.open() as stream:
        for line, record in enumerate(stream, 1):
            fields = record.split()
            if not fields or fields[0] not in (
                *PROBES,
                "SI_CONFIG",
                "SI_COMPLETE",
                *headers,
            ):
                continue
            tag = fields[0]
            try:
                values = tuple(map(float, fields[1:]))
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: invalid {tag} data") from exc
            if complete or not all(map(math.isfinite, values)):
                raise ValueError(f"{path}:{line}: unexpected or nonfinite {tag}")
            if tag == "SI_CONFIG":
                if configured or values != expected:
                    raise ValueError(
                        f"{path}:{line}: mismatched SI_CONFIG, expected {expected}"
                    )
                configured = True
            elif not configured:
                raise ValueError(f"{path}:{line}: missing SI_CONFIG")
            elif tag in headers:
                if tag not in required or values != (headers[tag],):
                    raise ValueError(f"{path}:{line}: unexpected {tag}")
                required.remove(tag)
            elif required:
                raise ValueError(f"{path}:{line}: missing {sorted(required)}")
            elif tag == "SI_COMPLETE":
                # The last fields are the ring size, deposit count and peak
                # correction. The no-interface reference has no ring or links.
                if (
                    len(values) != 6
                    or values[:3] != expected[:3]
                    or any(
                        not v.is_integer() or v < coupled or (not coupled and v != 0)
                        for v in values[3:5]
                    )
                    or values[5] < 0
                ):
                    raise ValueError(f"{path}:{line}: inconsistent SI_COMPLETE")
                complete = True
            else:
                step = len(rows[tag])
                if len(values) != 5 or fields[1] != str(step) or min(values[1::2]) <= 0:
                    raise ValueError(f"{path}:{line}: expected valid {tag} step {step}")
                rows[tag].append(values[1:])
    if not complete or any(len(series) != steps + 1 for series in rows.values()):
        raise ValueError(f"{path}: incomplete SI04 run or probe series")
    return rows


def _signals(pulse, quiet):
    noise = {}
    for i, name in ((0, "A"), (2, "B")):
        noise[name] = dict(
            max_abs_rho_minus_one=max(abs(row[i] - 1) for row in quiet),
            max_abs_uy=max(abs(row[i + 1]) for row in quiet),
        )

    # CF05 acoustic characteristics in density units, rho_0=1. Remove
    # each run's own no-pulse history before subtracting the reference.
    def characteristic(i, sign):
        return [
            ((p[i] - q[i]) + sign * math.sqrt(3) * (p[i + 1] - q[i + 1])) / 2
            for p, q in zip(pulse, quiet)
        ]

    return noise, characteristic(0, 1), characteristic(0, -1), characteristic(2, 1)


def _peak(values, window):
    return max(abs(values[t]) for t in window)


def _norm(values, window):
    return math.sqrt(math.fsum(values[t] ** 2 for t in window))


def _centroid(values):
    return math.fsum(t * values[t] ** 2 for t in ARRIVAL) / _norm(values, ARRIVAL) ** 2


def _spectrum(values):
    return sum(values[t] * cmath.exp(-1j * math.tau * t / PERIOD) for t in ARRIVAL)


def _window(values, window):
    peak = _peak(values, window)
    edges = dict(
        first_four=[values[t] for t in window[:4]],
        last_four=[values[t] for t in window[-4:]],
    )
    if peak == 0:
        return dict(peak=0.0, resolved=False, **edges)
    step = max(window, key=lambda t: abs(values[t]))
    first = abs(values[window[0]]) / peak
    last = abs(values[window[-1]]) / peak
    edge = max(first, last)
    # Report clipping risk rather than adjusting windows to favor a candidate.
    return dict(
        peak=peak,
        peak_step=step,
        edge_fraction=edge,
        resolved=edge < 0.1,
        first_fraction=first,
        last_fraction=last,
        **edges,
    )


def _analyze_probe(signals):
    _, incoming, backward, reference = signals["ref"]
    incident_peak = _peak(incoming, INCIDENT)
    transmitted_peak = _peak(reference, ARRIVAL)
    # Reject missing or badly misaligned reference pulses. The input amplitude
    # is 1e-4. 1% is a signal-presence check, not a reflection tolerance.
    for values, window in ((incoming, INCIDENT), (reference, ARRIVAL)):
        if (
            max(values[t] for t in window) < 1e-6
            or not _window(values, window)["resolved"]
        ):
            raise ValueError("Missing or clipped no-interface reference pulse")

    ref_spectrum = _spectrum(reference)
    reports = {}
    for case, (noise, forward, reverse, through) in signals.items():
        echo = [a - b for a, b in zip(reverse, backward)]
        incident = _window(forward, INCIDENT)
        arrival = _window(through, ARRIVAL)
        returned = _window(echo, ARRIVAL)
        if incident["peak"] < 1e-6:
            raise ValueError(f"{case}: missing incident pulse")
        spectrum = _spectrum(through)
        # A phase is meaningless where either spectrum has negligible support.
        support = 0.01 * sum(abs(reference[t]) for t in ARRIVAL)
        resolved = arrival["resolved"] and incident["resolved"]
        reports[case] = dict(
            no_pulse=noise,
            incident=incident,
            transmission=arrival,
            return_excess=returned,
            incident_peak_ratio=incident["peak"] / incident_peak,
            reflection_peak=returned["peak"] / incident_peak,
            reflection_l2=_norm(echo, ARRIVAL) / _norm(incoming, INCIDENT),
            extended_return=dict(
                return_excess=_window(echo, LONG_RETURN),
                reflection_peak=_peak(echo, LONG_RETURN) / incident_peak,
                reflection_l2=_norm(echo, LONG_RETURN) / _norm(incoming, INCIDENT),
            ),
            tail=dict(
                return_excess=_window(echo, TAIL),
                reflection_l2=_norm(echo, TAIL) / _norm(incoming, INCIDENT),
                last_20_over_peak=(
                    _peak(echo, TAIL[-20:]) / _peak(echo, TAIL)
                    if _peak(echo, TAIL)
                    else None
                ),
            ),
            transmission_peak=arrival["peak"] / transmitted_peak,
            transmission_l2=_norm(through, ARRIVAL) / _norm(reference, ARRIVAL),
            centroid_delay_steps=_centroid(through) - _centroid(reference)
            if resolved
            else None,
            phase_degrees=(
                math.degrees(cmath.phase(spectrum / ref_spectrum))
                if resolved and min(abs(spectrum), abs(ref_spectrum)) >= support
                else None
            ),
        )
    return reports


def analyze(directory: Path) -> dict:
    signals = {name: {} for name in PROBES}
    for case in CASES:
        pulse = _samples(directory, case, True)
        quiet = _samples(directory, case, False)
        for name in PROBES:
            signals[name][case] = _signals(pulse[name], quiet[name])

    # Each sampling rule uses its own reference and quiet histories.
    reports = _analyze_probe(signals["SI_PROBE"])
    four = _analyze_probe(signals["SI_PROBE4"])
    for case, result in reports.items():
        a, b = result["phase_degrees"], four[case]["phase_degrees"]
        result["probe4"] = four[case]
        result["probe4_minus_probe_phase_deg"] = (
            None if a is None or b is None else math.remainder(b - a, 360)
        )
    return dict(
        scope="Local SI04 probe diagnostics only, not integrated acoustic power",
        incident_steps=[INCIDENT[0], INCIDENT[-1]],
        arrival_steps=[ARRIVAL[0], ARRIVAL[-1]],
        extended_return_steps=[LONG_RETURN[0], LONG_RETURN[-1]],
        tail_steps=[TAIL[0], TAIL[-1]],
        phase_period_steps=PERIOD,
        cases=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
