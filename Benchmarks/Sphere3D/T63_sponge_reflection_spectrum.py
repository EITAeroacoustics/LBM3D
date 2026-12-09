"""Summarize the windowed acoustic-wave spectrum from the sponge response log."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


INCIDENT_STEPS = range(0, 31)
REFLECTED_STEPS = range(80, 111)
SOUND_SPEED = 1.0 / math.sqrt(3.0)


def read_samples(
    path: Path,
) -> tuple[dict[int, dict[str, float]], int, tuple[float, ...]]:
    samples = {}
    probe_x = None
    strengths = None
    for line in path.read_text().splitlines():
        if line.startswith("SPONGE_WAVE probe_x="):
            fields = dict(part.split("=", 1) for part in line.split()[1:])
            probe_x = int(fields["probe_x"])
            strengths = tuple(float(value) for value in fields["strengths"].split(","))
        if not line.startswith("SPONGE_WAVE_SAMPLE "):
            continue
        fields = dict(part.split("=", 1) for part in line.split()[1:])
        step = int(fields.pop("step"))
        values = {name: float(value) for name, value in fields.items()}
        if (
            step in samples
            or len(values) != 6
            or not all(math.isfinite(value) for value in values.values())
        ):
            raise ValueError(f"Invalid sponge wave sample at step {step}")
        samples[step] = values
    expected = set(INCIDENT_STEPS) | set(REFLECTED_STEPS)
    if samples.keys() != expected or probe_x is None or strengths is None:
        raise ValueError("Sponge log lacks a complete pair of 31-step wave windows")
    if len(strengths) != 3 or not all(math.isfinite(value) for value in strengths):
        raise ValueError("Sponge log has invalid wave strengths")
    return samples, probe_x, strengths


def hann_magnitude(values: list[float], frequency_bin: int) -> float:
    count = len(values)
    real = 0.0
    imaginary = 0.0
    for index, value in enumerate(values):
        window = 0.5 * (1.0 - math.cos(2.0 * math.pi * index / (count - 1)))
        phase = 2.0 * math.pi * frequency_bin * index / count
        real += value * window * math.cos(phase)
        imaginary -= value * window * math.sin(phase)
    return math.hypot(real, imaginary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-bin", type=int, default=5)
    parser.add_argument("--min-incident-fraction", type=float, default=0.01)
    args = parser.parse_args()
    if not 1 <= args.max_bin < len(INCIDENT_STEPS) // 2:
        parser.error("--max-bin must be in [1, 14]")
    if not 0.0 < args.min_incident_fraction <= 1.0:
        parser.error("--min-incident-fraction must be in (0, 1]")
    samples, probe_x, strengths = read_samples(args.log)
    incident_series = [
        [samples[step][f"right{index}"] for step in INCIDENT_STEPS]
        for index in range(len(strengths))
    ]
    reflected_series = [
        [samples[step][f"left{index}"] for step in REFLECTED_STEPS]
        for index in range(len(strengths))
    ]
    incident_peak = [
        max(
            hann_magnitude(values, frequency_bin)
            for frequency_bin in range(1, len(INCIDENT_STEPS) // 2)
        )
        for values in incident_series
    ]
    if not all(peak > 0.0 and math.isfinite(peak) for peak in incident_peak):
        raise ValueError("Sponge log has no finite incident wave spectrum")
    spectrum = []
    for frequency_bin in range(1, args.max_bin + 1):
        frequency_dt = frequency_bin / len(INCIDENT_STEPS)
        amplitudes = []
        for index, strength in enumerate(strengths):
            incident = hann_magnitude(incident_series[index], frequency_bin)
            reflected = hann_magnitude(reflected_series[index], frequency_bin)
            supported = incident >= args.min_incident_fraction * incident_peak[index]
            amplitudes.append(
                {
                    "strength": strength,
                    "incident_magnitude": incident,
                    "reflected_magnitude": reflected,
                    "incident_fraction_of_peak": incident / incident_peak[index],
                    "supported_by_pulse": supported,
                    "windowed_amplitude_ratio": reflected / incident
                    if supported
                    else None,
                }
            )
        spectrum.append(
            {
                "bin": frequency_bin,
                "frequency_dt": frequency_dt,
                "wavelength_cells": SOUND_SPEED / frequency_dt,
                "amplitudes": amplitudes,
            }
        )
    report = {
        "status": "diagnostic_only",
        "input_log": str(args.log),
        "probe_x": probe_x,
        "incident_steps": [INCIDENT_STEPS.start, INCIDENT_STEPS.stop - 1],
        "reflected_steps": [REFLECTED_STEPS.start, REFLECTED_STEPS.stop - 1],
        "method": "31-sample Hann-windowed DFT of plane-averaged linear acoustic characteristics",
        "min_incident_fraction": args.min_incident_fraction,
        "spectrum": spectrum,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
