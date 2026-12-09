"""Measure outlet sponge response across strengths and three wave directions."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
WIDTHS = (8, 12, 16)
MAXIMA = (0.15, 0.3, 0.5)
RANK_CHECK = (16, 0.3)
INTEGER_FIELDS = {
    "transverse_mode",
    "sponge_width_cells",
    "open_incident_step",
    "sponge_incident_step",
    "open_reflected_step",
    "sponge_reflected_step",
}
RANK_COMPARISON = (
    "open_incident",
    "sponge_incident",
    "open_reflected",
    "sponge_reflected",
    "open_ratio",
    "sponge_ratio",
    "open_return_l2",
    "sponge_return_l2",
    "window_l2_ratio",
    "open_reflected_step",
    "sponge_reflected_step",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_case(
    binary: Path,
    inputs: Path,
    output: Path,
    width: int,
    maximum: float,
    ranks: int,
    transverse_mode: int = 2,
) -> dict:
    name = f"mode{transverse_mode}_width{width}_maximum{maximum:g}_ranks{ranks}"
    log = output / f"{name}.log"
    command = [
        "mpirun",
        "-np",
        str(ranks),
        str(binary),
        str(inputs),
        f"test.sponge_width_cells={width}",
        f"test.sponge_maximum={maximum}",
        f"test.transverse_mode={transverse_mode}",
    ]
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    with log.open("w") as stream:
        subprocess.run(
            command,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )
    lines = [
        line
        for line in log.read_text().splitlines()
        if line.startswith("OBLIQUE_SPONGE ")
    ]
    if len(lines) != 1:
        raise ValueError(f"Expected one oblique-wave result in {log}")
    fields = dict(part.split("=", 1) for part in lines[0].split()[1:])
    values = {
        key: int(value) if key in INTEGER_FIELDS else float(value)
        for key, value in fields.items()
    }
    values["ranks"] = ranks
    values["attenuation_factor"] = values["open_ratio"] / values["sponge_ratio"]
    if (
        values["sponge_width_cells"] != width
        or values["sponge_maximum"] != maximum
        or values["transverse_mode"] != transverse_mode
        or abs(values["angle_deg"] - math.degrees(math.atan2(transverse_mode, 2)))
        > 1e-3
        or not all(
            math.isfinite(value)
            for key, value in values.items()
            if key not in INTEGER_FIELDS and key != "ranks"
        )
    ):
        raise ValueError(f"Invalid oblique-wave result in {log}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    runs = [
        run_case(binary, inputs, args.output, width, maximum, 1)
        for width, maximum in itertools.product(WIDTHS, MAXIMA)
    ]
    for mode in (0, 1):
        runs.append(run_case(binary, inputs, args.output, *RANK_CHECK, 1, mode))
    for mode in (0, 1, 2):
        for ranks in (2, 4):
            runs.append(run_case(binary, inputs, args.output, *RANK_CHECK, ranks, mode))
    for run in runs:
        if run["ranks"] > 1:
            reference = next(
                candidate
                for candidate in runs
                if candidate["ranks"] == 1
                and candidate["transverse_mode"] == run["transverse_mode"]
                and (candidate["sponge_width_cells"], candidate["sponge_maximum"])
                == RANK_CHECK
            )
            if any(run[key] != reference[key] for key in RANK_COMPARISON):
                raise ValueError("Printed oblique-wave results differ across ranks")
    report = {
        "status": "diagnostic_only",
        "method": (
            "Gaussian acoustic packet with transverse Fourier modes 0, 1, 2 "
            "(nominal incidence angles 0, 26.565, 45 degrees); "
            "x-characteristic; subtract the same mode from a doubled periodic-x "
            "reference before measuring the returned peak and the L2 amplitude "
            "over steps 50-160"
        ),
        "mesh_open": [64, 64, 8],
        "mesh_periodic_reference": [128, 64, 8],
        "probe_x": 40,
        "incident_steps": [5, 45],
        "returned_steps": [50, 160],
        "outlet_sponge_width_cells": list(WIDTHS),
        "tested_transverse_modes": [0, 1, 2],
        "units": "dimensionless",
        "run_count": len(runs),
        "binary_sha256": sha256(binary),
        "source_sha256": sha256(
            HERE.parent.parent / "Tests/Core/oblique_sponge_response.cpp"
        ),
        "input_sha256": sha256(inputs),
        "script_sha256": sha256(Path(__file__)),
        "runs": runs,
        "limitations": (
            "Three transverse modes and a finite return window ending at step 160; "
            "the endpoint can retain a substantial signal. The window L2 ratio "
            "is a single-probe amplitude comparison, not a frequency-resolved "
            "reflection coefficient; the three nominal angles do not establish "
            "all-angle performance, and sphere loads are untested."
        ),
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
