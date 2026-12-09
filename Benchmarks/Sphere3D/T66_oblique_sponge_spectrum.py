"""Compare finite-window returned-wave spectra at three nominal angles."""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
SAMPLE_FIELDS = {
    "open_right_cos",
    "open_right_sin",
    "sponge_right_cos",
    "sponge_right_sin",
    "open_left_cos",
    "open_left_sin",
    "sponge_left_cos",
    "sponge_left_sin",
}
DEFAULT_LAST_STEP = 220
EXTENDED_LAST_STEP = 440
LONG_LAST_STEP = 880
INCIDENT_END = 45
RETURN_START = 50
TAIL_WINDOW_STEPS = 50
MAX_BIN = 16
MIN_INCIDENT_FRACTION = 0.01
MIN_OPEN_RETURN_FRACTION = 0.05
PROBE_CASES = ((0, 40), (1, 40), (2, 36), (2, 40), (2, 44))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_samples(log: Path, mode: int, last_step: int) -> dict[int, dict[str, float]]:
    samples = {}
    summaries = []
    for line in log.read_text().splitlines():
        if line.startswith("OBLIQUE_SPONGE "):
            summaries.append(dict(part.split("=", 1) for part in line.split()[1:]))
        if not line.startswith("SPONGE_OBLIQUE_SAMPLE "):
            continue
        fields = dict(part.split("=", 1) for part in line.split()[1:])
        step = int(fields.pop("step"))
        if step in samples or fields.keys() != SAMPLE_FIELDS:
            raise ValueError(f"Invalid oblique wave sample at step {step}: {log}")
        values = {name: float(value) for name, value in fields.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite oblique wave sample at step {step}: {log}")
        samples[step] = values
    if (
        len(summaries) != 1
        or int(summaries[0]["transverse_mode"]) != mode
        or sorted(samples) != list(range(last_step + 1))
    ):
        raise ValueError(f"Incomplete mode {mode} wave record: {log}")
    return samples


def mode_series(
    samples: dict[int, dict[str, float]], prefix: str, steps: range
) -> list[complex]:
    return [
        complex(samples[step][f"{prefix}_cos"], samples[step][f"{prefix}_sin"])
        for step in steps
    ]


def hann_magnitude(values: list[complex], frequency_dt: float) -> float:
    count = len(values)
    return abs(
        sum(
            value
            * 0.5
            * (1.0 - math.cos(2.0 * math.pi * index / (count - 1)))
            * cmath.exp(-2j * math.pi * frequency_dt * index)
            for index, value in enumerate(values)
        )
    )


def tail_fraction_of_peak(values: list[complex]) -> float:
    peak = max(map(abs, values))
    return abs(values[-1]) / peak if peak > 0.0 else 0.0


def tail_window_peak_fraction(values: list[complex]) -> float:
    peak = max(map(abs, values))
    return max(map(abs, values[-TAIL_WINDOW_STEPS:])) / peak if peak > 0.0 else 0.0


def run_case(
    binary: Path, inputs: Path, output: Path, mode: int, probe_x: int, last_step: int
) -> dict:
    log = output / f"mode{mode}_probe{probe_x}.log"
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    with log.open("w") as stream:
        subprocess.run(
            [
                "mpirun",
                "-np",
                "1",
                str(binary),
                str(inputs),
                f"test.transverse_mode={mode}",
                f"test.probe_x={probe_x}",
                "test.sponge_width_cells=16",
                "test.sponge_maximum=0.3",
                f"test.last_step={last_step}",
                "test.record_wave=1",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
            check=True,
        )
    samples = read_samples(log, mode, last_step)
    incident = mode_series(samples, "open_right", range(INCIDENT_END + 1))
    open_return = mode_series(samples, "open_left", range(RETURN_START, last_step + 1))
    sponge_return = mode_series(
        samples, "sponge_left", range(RETURN_START, last_step + 1)
    )
    incident_peak = max(
        hann_magnitude(incident, bin_index / (last_step + 1))
        for bin_index in range(1, MAX_BIN + 1)
    )
    open_return_peak = max(
        hann_magnitude(open_return, bin_index / (last_step + 1))
        for bin_index in range(1, MAX_BIN + 1)
    )
    if (
        incident_peak <= 0.0
        or open_return_peak <= 0.0
        or not math.isfinite(incident_peak)
        or not math.isfinite(open_return_peak)
    ):
        raise ValueError(f"Mode {mode} has no finite incident or returned spectrum")
    bins = []
    for bin_index in range(1, MAX_BIN + 1):
        frequency_dt = bin_index / (last_step + 1)
        incident_magnitude = hann_magnitude(incident, frequency_dt)
        open_magnitude = hann_magnitude(open_return, frequency_dt)
        sponge_magnitude = hann_magnitude(sponge_return, frequency_dt)
        supported_by_pulse = incident_magnitude >= MIN_INCIDENT_FRACTION * incident_peak
        supported_by_return = (
            open_magnitude >= MIN_OPEN_RETURN_FRACTION * open_return_peak
        )
        bins.append(
            {
                "bin": bin_index,
                "frequency_dt": frequency_dt,
                "incident_magnitude": incident_magnitude,
                "incident_fraction_of_peak": incident_magnitude / incident_peak,
                "open_return_magnitude": open_magnitude,
                "open_return_fraction_of_peak": open_magnitude / open_return_peak,
                "sponge_return_magnitude": sponge_magnitude,
                "supported_by_pulse": supported_by_pulse,
                "supported_by_return": supported_by_return,
                "sponge_over_open": sponge_magnitude / open_magnitude
                if supported_by_pulse and supported_by_return
                else None,
            }
        )
    return {
        "transverse_mode": mode,
        "probe_x": probe_x,
        "nominal_angle_deg": math.degrees(math.atan2(mode, 2)),
        "open_return_tail_fraction_of_peak": tail_fraction_of_peak(open_return),
        "sponge_return_tail_fraction_of_peak": tail_fraction_of_peak(sponge_return),
        "open_return_tail_window_peak_fraction": tail_window_peak_fraction(open_return),
        "sponge_return_tail_window_peak_fraction": tail_window_peak_fraction(
            sponge_return
        ),
        "log_sha256": sha256(log),
        "bins": bins,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--last-step",
        type=int,
        choices=(DEFAULT_LAST_STEP, EXTENDED_LAST_STEP, LONG_LAST_STEP),
        default=DEFAULT_LAST_STEP,
    )
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [
        run_case(binary, inputs, args.output, mode, probe_x, args.last_step)
        for mode, probe_x in PROBE_CASES
    ]
    report = {
        "status": "diagnostic_only",
        "method": (
            "Complex transverse Fourier modes at x=40 and additional 45-degree "
            "probes at x=36 and x=44; Hann-windowed time DFT "
            "of the 0-45 step incident right-going signal and the returned "
            "left-going signal after subtracting an expanded periodic reference. "
            "The reported ratio compares returned sponge and open amplitudes "
            "at the same frequency and angle."
        ),
        "mesh_open": [64, 64, 8],
        "sponge_width_cells": 16,
        "sponge_maximum": 0.3,
        "incident_steps": [0, INCIDENT_END],
        "returned_steps": [RETURN_START, args.last_step],
        "tail_window_steps": TAIL_WINDOW_STEPS,
        "min_incident_fraction_of_peak": MIN_INCIDENT_FRACTION,
        "min_open_return_fraction_of_peak": MIN_OPEN_RETURN_FRACTION,
        "binary_sha256": sha256(binary),
        "source_sha256": sha256(
            HERE.parent.parent / "Tests/Core/oblique_sponge_response.cpp"
        ),
        "script_sha256": sha256(Path(__file__)),
        "input_sha256": sha256(inputs),
        "cases": cases,
        "limitations": (
            "The unequal finite windows and Gaussian carrier limit spectral "
            "resolution; the endpoint fraction is phase-sensitive, so the "
            f"last {TAIL_WINDOW_STEPS} samples also report their peak relative "
            "to the full return window. This amplitude "
            "comparison is not a "
            "reflection coefficient or a sphere-flow validation."
        ),
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
