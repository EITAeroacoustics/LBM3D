"""Independent SI04 plane-wave reference and rotating probe sensitivity.

python3 -B -m Benchmarks.SlidingInterface.pulse_reference DIRECTORY
"""

import argparse
import cmath
import json
import math
from pathlib import Path

from . import acoustics as pulse


def _plane_wave():
    """Periodic FP64 D1Q3. At tau=1 the three y projections close exactly
    for the no-interface plane wave, with zero transverse velocity.
    """
    perturbation = [
        1e-4 * math.exp(-0.5 * ((j + 0.5 - 36) / 3) ** 2) for j in range(192)
    ]
    rho = [1 + d for d in perturbation]
    u = [d / math.sqrt(3) for d in perturbation]
    for _ in range(pulse.LAST_STEP + 1):
        yield rho, u
        right = [r * (1 + 3 * v + 3 * v * v) / 6 for r, v in zip(rho, u)]
        left = [r * (1 - 3 * v + 3 * v * v) / 6 for r, v in zip(rho, u)]
        rest = [r * (2 / 3 - v * v) for r, v in zip(rho, u)]
        right = right[-1:] + right[:-1]
        left = left[1:] + left[:1]
        rho = [a + b + c for a, b, c in zip(right, left, rest)]
        u = [(a - b) / r for a, b, r in zip(right, left, rho)]


def _weights(x, count):
    # All SI04 probe stencils lie strictly inside the domain.
    start = math.floor(x - 0.5) + 1 - count // 2
    cells = range(start, start + count)
    for j in cells:
        yield j, math.prod((x - 0.5 - k) / (j - k) for k in cells if k != j)


def _sample(field, y, count):
    return sum(field[j] * w for j, w in _weights(y, count))


def _rotor_probe(field, angle, count, projection):
    """Evaluate the incident field on B's moving stencil, then sample it.

    The B probe stays at (78,80). The frozen-frame projected field has no
    interface error. Changing projection order checks this approximation.
    """
    c, s = math.cos(angle), math.sin(angle)
    return sum(
        w * q * _sample(field, 96 + c * (j + 0.5 - 96) - s * (k + 0.5 - 80), projection)
        for j, w in _weights(96 - 18 * c, count)
        for k, q in _weights(80 + 18 * s, count)
    )


def _reference(count):
    a, reverse, b = [], [], []
    moving = {8: [], 10: []}
    for t, (rho, u) in enumerate(_plane_wave()):
        forward = [(r - 1 + math.sqrt(3) * v) / 2 for r, v in zip(rho, u)]
        backward = [(r - 1 - math.sqrt(3) * v) / 2 for r, v in zip(rho, u)]
        a.append(_sample(forward, 50, count))
        reverse.append(_sample(backward, 50, count))
        b.append(_sample(forward, 78, count))
        for order, values in moving.items():
            values.append(_rotor_probe(forward, 0.001 * t, count, order))
    return a, reverse, b, moving


def _transfer(a, b, ref_a, ref_b):
    """B+/A+ at the CF05 frequency, preserving absolute sample times."""
    incident = sum(
        a[t] * cmath.exp(-1j * math.tau * t / pulse.PERIOD) for t in pulse.INCIDENT
    )
    through = pulse._spectrum(b)
    for signal, ref, window, spectrum in (
        (a, ref_a, pulse.INCIDENT, incident),
        (b, ref_b, pulse.ARRIVAL, through),
    ):
        support = 0.01 * sum(abs(ref[t]) for t in window)
        if not pulse._window(signal, window)["resolved"] or abs(spectrum) < support:
            return None
    return through / incident


def _phase(value):
    return math.degrees(cmath.phase(value))


def _compare(signals, count):
    # Reuse SI04 identity, reference pulse and clipping checks.
    diagnostics = pulse._analyze_probe(signals)
    _, ref_a, ref_reverse, ref_b = signals["ref"]
    a, reverse, b, moving = _reference(count)
    baseline = _transfer(a, b, a, b)
    measured = _transfer(ref_a, ref_b, ref_a, ref_b)
    projected = {order: _transfer(a, values, a, b) for order, values in moving.items()}
    if not baseline or not measured or not all(projected.values()):
        raise ValueError("Unresolved SI04 reference spectrum")
    cases = {}
    for name, (_, first, _, second) in signals.items():
        transfer = _transfer(first, second, ref_a, ref_b)
        if transfer is None or diagnostics[name]["phase_degrees"] is None:
            cases[name] = None
            continue
        matched = projected[8] if name in ("linear", "rotating") else baseline
        cases[name] = dict(
            relative_to_ref_deg=_phase(transfer / measured),
            relative_to_matched_d1q3_deg=_phase(transfer / matched),
        )
    return dict(
        max_abs_characteristic_error={
            name: max(abs(x - y) for x, y in zip(observed, expected))
            for name, observed, expected in (
                ("A_plus", ref_a, a),
                ("A_minus", ref_reverse, reverse),
                ("B_plus", ref_b, b),
            )
        },
        d1q3_phase_deg=_phase(baseline),
        reference_phase_error_deg=_phase(measured / baseline),
        sampling_shift_deg=_phase(projected[8] / baseline),
        projection_10_minus_8_deg=_phase(projected[10] / projected[8]),
        cases=cases,
    )


def analyze(directory: Path) -> dict:
    signals = {key: {} for key in pulse.PROBES}
    for name in pulse.CASES:
        on = pulse._samples(directory, name, True)
        off = pulse._samples(directory, name, False)
        for key in pulse.PROBES:
            signals[key][name] = pulse._signals(on[key], off[key])
    return dict(
        scope="Local B+/A+ phase. Matched D1Q3 estimates sampling bias only. "
        "It neither removes scattering nor changes SI04 acceptance.",
        period_steps=pulse.PERIOD,
        probes={key: _compare(signals[key], n) for key, n in zip(pulse.PROBES, (2, 4))},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2, allow_nan=False))
