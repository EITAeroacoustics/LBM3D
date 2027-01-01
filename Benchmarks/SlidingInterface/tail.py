"""Signed pulse comparisons for Pgram and archived SI runs."""

import cmath
import math
from pathlib import Path

from . import acoustics as pulse
from .run import side_plan, side_points


def _cases(paired):
    return ("ref", "linear", "unified") if paired else pulse.CASES


STEPS = 768
AMPLITUDE = 0.001
WINDOWS = {
    "main": pulse.ARRIVAL,
    "extended": pulse.LONG_RETURN,
    "tail": pulse.TAIL,
    "wide": range(32, STEPS + 1),
}


def _pulses(amplitude):
    if not 0 < amplitude <= AMPLITUDE:
        raise ValueError("Use a positive SI04 amplitude up to 0.001")
    return {"positive": amplitude, "negative": -amplitude}


def _odd(positive, negative, amplitude):
    # Only the pulse sign changes. Check it against the upstream incident
    # characteristic as well as SI_PULSE. No quiet run is inferred here.
    for rows, sign in ((positive, 1), (negative, -1)):
        incoming = [
            sign * (rows[t][0] - 1 + math.sqrt(3) * rows[t][1]) / 2
            for t in pulse.INCIDENT
        ]
        if max(incoming, key=abs) < 0.01 * amplitude:
            raise ValueError("Missing or reversed incident SI04 pulse")
    _, a, reverse, b = pulse._signals(positive, negative)
    return None, [v / 2 for v in a], [v / 2 for v in reverse], [v / 2 for v in b]


def _phasor(values, window):
    if not pulse._window(values, window)["resolved"]:
        return None
    value = sum(
        values[t] * cmath.exp(-1j * math.tau * t / pulse.PERIOD) for t in window
    )
    if abs(value) < 0.01 * sum(abs(values[t]) for t in window):
        return None
    return value


def _compare(signals):
    # Apply the unchanged incident and transmission diagnostics to the
    # signed half-difference. Analyze each echo window independently.
    diagnostics = pulse._analyze_probe(signals)
    _, incident, backward, _ = signals["ref"]
    incoming = _phasor(incident, pulse.INCIDENT)
    result = {}
    for case, (_, _, reverse, _) in signals.items():
        original = diagnostics[case]
        echo = [r - b for r, b in zip(reverse, backward)]
        returns = {}
        for name, window in WINDOWS.items():
            state = pulse._window(echo, window)
            reflected = _phasor(echo, window)
            returns[name] = dict(
                **state,
                reflection_peak=state["peak"] / pulse._peak(incident, pulse.INCIDENT),
                reflection_l2=pulse._norm(echo, window)
                / pulse._norm(incident, pulse.INCIDENT),
                phase_degrees=(
                    math.degrees(cmath.phase(reflected / incoming))
                    if reflected and incoming
                    else None
                ),
            )
        peak = returns["wide"]["peak"]
        last = pulse._peak(echo, WINDOWS["wide"][-48:])
        energy = pulse._norm(echo, WINDOWS["wide"]) ** 2
        result[case] = dict(
            returns=returns,
            reflection_l2_through_720=(
                pulse._norm(echo, WINDOWS["wide"][:-48])
                / pulse._norm(incident, pulse.INCIDENT)
            ),
            last_48_energy_fraction=(
                pulse._norm(echo, WINDOWS["wide"][-48:]) ** 2 / energy
                if energy
                else None
            ),
            last_48_peak=last,
            last_48_over_peak=last / peak if peak else None,
            transmission_l2=original["transmission_l2"],
            transmission_phase_degrees=original["phase_degrees"],
            centroid_delay_steps=original["centroid_delay_steps"],
        )
    return result


def analyze(directory: Path, amplitude=AMPLITUDE, paired=False) -> dict:
    signals = {name: {} for name in pulse.PROBES}
    for case in _cases(paired):
        if paired:
            for label in _pulses(amplitude):
                side_plan(directory / label / f"{case}.log", side_points(case), 32, 4)
        plus, minus = [
            pulse._samples(
                directory / label, case, True, signed, steps=STEPS, wide=True
            )
            for label, signed in _pulses(amplitude).items()
        ]
        for probe in pulse.PROBES:
            signals[probe][case] = _odd(plus[probe], minus[probe], amplitude)
    return dict(
        scope="512x512 SI04 signed half-difference. Late arrivals include far-side "
        "scattering. Local diagnostics only, independent of ordinary SI04.",
        phase="Windowed excess reverse A relative to incident A in ref; "
        "transmission B relative to ref B. Null denotes unresolved phase.",
        amplitude=amplitude,
        phase_period_steps=pulse.PERIOD,
        windows={name: [times[0], times[-1]] for name, times in WINDOWS.items()},
        probes={name: _compare(values) for name, values in signals.items()},
    )


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
