"""Measure one-dimensional sponge reflection across pulse width, layer width and flow."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
WIDTHS = (8, 12, 16)
PULSE_WIDTHS = (2, 4)
BACKGROUND_UX = (0.0, 0.05)
STRICT_DEFAULT = (12, 4, 0.0)
RANK_CHECK = (16, 2, 0.05)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split()[1:])


def run_case(
    binary: Path,
    inputs: Path,
    output: Path,
    width: int,
    pulse_width: int,
    background_ux: float,
    ranks: int,
    strict: bool,
) -> dict:
    name = f"width{width}_pulse{pulse_width}_flow{background_ux:g}_ranks{ranks}"
    log = output / f"{name}.log"
    spectrum_path = output / f"{name}.json"
    command = [
        "mpirun",
        "-np",
        str(ranks),
        str(binary),
        str(inputs),
        f"test.sponge_width_cells={width}",
        f"test.pulse_width_cells={pulse_width}",
        f"test.background_ux={background_ux}",
        f"test.diagnostic_only={int(not strict)}",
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
    subprocess.run(
        [
            sys.executable,
            str(HERE / "T63_sponge_reflection_spectrum.py"),
            str(log),
            str(spectrum_path),
        ],
        check=True,
    )
    lines = log.read_text().splitlines()
    wave = fields(next(line for line in lines if line.startswith("SPONGE_WAVE ")))
    route = fields(
        next(line for line in lines if line.startswith("SPONGE_ROUTE_EQUIVALENCE "))
    )
    if int(route["mismatched_populations"]) != 0:
        raise ValueError(f"Legacy and sparse sponge routes differ in {name}")
    ratios = [float(wave[key]) for key in ("ratio0", "ratio015", "ratio03")]
    if not all(math.isfinite(value) for value in ratios):
        raise ValueError(f"Nonfinite reflection measurement in {name}")
    spectrum = json.loads(spectrum_path.read_text())
    return {
        "width_cells": width,
        "pulse_width_cells": pulse_width,
        "background_ux": background_ux,
        "ranks": ranks,
        "strict_default_gate": strict,
        "probe_x": int(wave["probe_x"]),
        "incident_steps": wave["incident_steps"],
        "reflected_steps": wave["reflected_steps"],
        "peak_reflection_ratio": ratios,
        "route_mismatches": 0,
        "spectrum": spectrum["spectrum"],
        "log_sha256": sha256(log),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    runs = []
    for width, pulse_width, flow in itertools.product(
        WIDTHS, PULSE_WIDTHS, BACKGROUND_UX
    ):
        strict = (width, pulse_width, flow) == STRICT_DEFAULT
        runs.append(
            run_case(
                binary,
                inputs,
                args.output,
                width,
                pulse_width,
                flow,
                1,
                strict,
            )
        )
    for ranks in (2, 4):
        runs.append(run_case(binary, inputs, args.output, *STRICT_DEFAULT, ranks, True))
        runs.append(run_case(binary, inputs, args.output, *RANK_CHECK, ranks, False))
    one_rank = {
        (run["width_cells"], run["pulse_width_cells"], run["background_ux"]): run
        for run in runs
        if run["ranks"] == 1
    }
    for run in (item for item in runs if item["ranks"] > 1):
        reference = one_rank[
            (run["width_cells"], run["pulse_width_cells"], run["background_ux"])
        ]
        if any(
            not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
            for actual, expected in zip(
                run["peak_reflection_ratio"], reference["peak_reflection_ratio"]
            )
        ):
            raise ValueError("Representative wave reflection differs across ranks")
    report = {
        "status": "diagnostic_only",
        "binary_sha256": sha256(binary),
        "input_sha256": sha256(inputs),
        "method": "Finite-window plane-averaged acoustic characteristic ratio",
        "runs": runs,
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
