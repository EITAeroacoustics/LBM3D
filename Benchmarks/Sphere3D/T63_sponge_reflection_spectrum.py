"""Summarize the windowed acoustic-wave spectrum from the sponge response log."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


SOUND_SPEED = 1.0 / math.sqrt(3.0)


def parse_window(value: str) -> range:
    first, last = (int(part) for part in value.split(":"))
    if first < 0 or last < first:
        raise ValueError(f"Invalid sponge wave window: {value}")
    return range(first, last + 1)


def read_samples(
    path: Path,
) -> tuple[dict[int, dict[str, float]], int, float, tuple[float, ...], range, range]:
    samples = {}
    probe_x = None
    background_ux = 0.0
    strengths = None
    incident_steps = None
    reflected_steps = None
    for line in path.read_text().splitlines():
        if line.startswith("SPONGE_WAVE probe_x="):
            fields = dict(part.split("=", 1) for part in line.split()[1:])
            probe_x = int(fields["probe_x"])
            background_ux = float(fields.get("background_ux", "0"))
            strengths = tuple(float(value) for value in fields["strengths"].split(","))
            incident_steps = parse_window(fields["incident_steps"])
            reflected_steps = parse_window(fields["reflected_steps"])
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
    if (
        probe_x is None
        or strengths is None
        or incident_steps is None
        or reflected_steps is None
        or len(incident_steps) != len(reflected_steps)
        or len(incident_steps) < 4
        or set(incident_steps) & set(reflected_steps)
        or samples.keys() != set(incident_steps) | set(reflected_steps)
        or not math.isfinite(background_ux)
        or abs(background_ux) >= SOUND_SPEED
    ):
        raise ValueError("Sponge log lacks complete, equal-length wave windows")
    if len(strengths) != 3 or not all(math.isfinite(value) for value in strengths):
        raise ValueError("Sponge log has invalid wave strengths")
    return samples, probe_x, background_ux, strengths, incident_steps, reflected_steps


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
    if not 0.0 < args.min_incident_fraction <= 1.0:
        parser.error("--min-incident-fraction must be in (0, 1]")
    (
        samples,
        probe_x,
        background_ux,
        strengths,
        incident_steps,
        reflected_steps,
    ) = read_samples(args.log)
    if not 1 <= args.max_bin < len(incident_steps) // 2:
        parser.error(f"--max-bin must be in [1, {len(incident_steps) // 2 - 1}]")
    incident_series = [
        [samples[step][f"right{index}"] for step in incident_steps]
        for index in range(len(strengths))
    ]
    reflected_series = [
        [samples[step][f"left{index}"] for step in reflected_steps]
        for index in range(len(strengths))
    ]
    incident_peak = [
        max(
            hann_magnitude(values, frequency_bin)
            for frequency_bin in range(1, len(incident_steps) // 2)
        )
        for values in incident_series
    ]
    if not all(peak > 0.0 and math.isfinite(peak) for peak in incident_peak):
        raise ValueError("Sponge log has no finite incident wave spectrum")
    spectrum = []
    for frequency_bin in range(1, args.max_bin + 1):
        frequency_dt = frequency_bin / len(incident_steps)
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
                "incident_wavelength_cells": (SOUND_SPEED + background_ux)
                / frequency_dt,
                "reflected_wavelength_cells": (SOUND_SPEED - background_ux)
                / frequency_dt,
                "amplitudes": amplitudes,
            }
        )
    report = {
        "status": "diagnostic_only",
        "input_log": str(args.log),
        "probe_x": probe_x,
        "background_ux": background_ux,
        "incident_steps": [incident_steps.start, incident_steps.stop - 1],
        "reflected_steps": [reflected_steps.start, reflected_steps.stop - 1],
        "method": "Hann-windowed DFT of plane-averaged linear acoustic characteristics",
        "min_incident_fraction": args.min_incident_fraction,
        "spectrum": spectrum,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
