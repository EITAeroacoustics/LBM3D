"""Shared parsing helpers for V13/V14 sphere tests."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import (  # noqa: E402
    RANK_WRAPPER as RANK_WRAPPER,
    sha256_file as sha256_file,
)

METRICS = re.compile(
    r"^LBM_COMPOSITE_METRICS step=(\d+) levels=(\d+) mass=([^ ]+) "
    r"momentum=([^ ]+) kinetic=([^\n]+)$",
    re.M,
)
IBM_LOAD = re.compile(r"^LBM_IBM_LOAD step=(\d+) force=([^ ]+) torque=([^\n]+)$", re.M)
FLUID_MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^\n]+)$",
    re.M,
)
FLUID_MASS_SAMPLE = re.compile(
    r"^LBM_IBM_FLUID_MASS step=(\d+) fluid_volume=([^ ]+) "
    r"fluid_mass=([^\n]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([^ ]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
RUN = re.compile(
    r"^LBM_RUN_REFINED package=.+ version=(\S+) units=(\S+) "
    r"ranks=(\d+) levels=(\d+) level_cells=([\d,]+) ratio=2 nu=([^ \n]+)(?: [^\n]*)?$",
    re.M,
)
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) (used|allocated)\s+"
    r"spread across MPI: \[(\d+) \.\.\. (\d+)\]"
)
REFINED_CHECK = re.compile(
    r"^REFINED_SURFEL_CHECK ranks=(\d+) surfels=(\d+) "
    r"level_steps=([\d,]+) time=([\d.eE+-]+) "
    r"coarse_dt=([\d.eE+-]+) fluid_volume=([\d.eE+-]+) "
    r"fluid_mass=([\d.eE+-]+)$",
    re.M,
)
REFINED_LOAD = re.compile(
    r"^REFINED_SURFEL_LOAD step=(\d+) force=([\d.eE+,-]+) "
    r"torque=([\d.eE+,-]+)$",
    re.M,
)


def format_real(value: float) -> str:
    return f"{value:.17g}"


def parse_vector(text: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in text.split(","))
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Invalid three-component vector: {text}")
    return values


def parse_loads(
    log: str, pattern: re.Pattern[str], steps: int
) -> list[tuple[float, ...]]:
    matches = pattern.findall(log)
    if [int(step) for step, _, _ in matches] != list(range(1, steps + 1)):
        raise ValueError(f"Expected one load for each coarse step 1..{steps}")
    loads = []
    for _, force_text, torque_text in matches:
        values = tuple(
            float(value) for value in (*force_text.split(","), *torque_text.split(","))
        )
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("Surfel load has a non-finite or missing component")
        loads.append(values)
    return loads


def same_loads(
    actual: list[tuple[float, ...]], reference: list[tuple[float, ...]]
) -> bool:
    return len(actual) == len(reference) and all(
        abs(value - expected) <= 1.0e-10
        for row, baseline in zip(actual, reference)
        for value, expected in zip(row, baseline)
    )
