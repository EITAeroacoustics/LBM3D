"""Summarize sphere load history and an optional center-plane wake sample."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


LOAD = re.compile(
    r"^LBM_IBM_LOAD step=(\d+) force=([^,]+),([^,]+),([^ ]+) torque=",
    re.M,
)
METRICS = re.compile(
    r"^LBM_METRICS step=(\d+) .*?nonfinite=(\d+) "
    r"min_rho=([^ ]+) min_f=([^\n]+)$",
    re.M,
)


def wake_length(
    plane: Path, center_x: float, center_z: float, radius: float
) -> float | None:
    with plane.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({int(row["j"]) for row in rows}) != 1:
        raise ValueError("The wake sample must be a nonempty constant-y plane")
    center_k = min(
        {int(row["k"]) for row in rows}, key=lambda k: abs(k + 0.5 - center_z)
    )
    centerline = sorted(
        (int(row["i"]) + 0.5, float(row["ux"]))
        for row in rows
        if int(row["k"]) == center_k
    )
    after_sphere = [point for point in centerline if point[0] > center_x + radius]
    for (x0, u0), (x1, u1) in zip(after_sphere, after_sphere[1:]):
        if u0 < 0.0 <= u1:
            crossing = x0 + (x1 - x0) * (-u0) / (u1 - u0)
            return (crossing - center_x - radius) / (2.0 * radius)
    return None


def shedding_strouhal(
    samples: list[tuple[int, float]], speed: float, diameter: float
) -> tuple[float | None, float | None]:
    sample_step = statistics.median(
        next_step - first_step
        for (first_step, _), (next_step, _) in zip(samples, samples[1:])
    )
    radius = max(0, round(diameter / (2.0 * speed * sample_step)))
    smoothed = [
        (
            step,
            statistics.mean(
                value
                for _, value in samples[max(0, index - radius) : index + radius + 1]
            ),
        )
        for index, (step, _) in enumerate(samples)
    ]
    mean_lift = statistics.mean(value for _, value in smoothed)
    crossings = []
    for (first_step, first_lift), (next_step, next_lift) in zip(smoothed, smoothed[1:]):
        if first_lift < mean_lift <= next_lift:
            fraction = (mean_lift - first_lift) / (next_lift - first_lift)
            crossings.append(
                (first_step + fraction * (next_step - first_step)) * speed / diameter
            )
    if len(crossings) < 6:
        return None, None
    periods = [b - a for a, b in zip(crossings, crossings[1:])]
    mean_period = statistics.mean(periods)
    if mean_period <= 0.0:
        return None, None
    period_cv = statistics.pstdev(periods) / mean_period
    return (1.0 / mean_period if period_cv <= 0.2 else None), period_cv


def summarize(
    log: Path,
    diameter: float,
    speed: float,
    start_tstar: float,
    density: float,
    center_x: float,
    center_z: float,
    plane: Path | None,
) -> dict:
    if diameter <= 0.0 or speed <= 0.0 or density <= 0.0:
        raise ValueError("Diameter, speed and density must be positive")
    content = log.read_text(errors="replace")
    loads = [
        (int(step), float(fx), float(fy), float(fz))
        for step, fx, fy, fz in LOAD.findall(content)
    ]
    if not loads or not re.search(r"^AMReX \([^)]+\) finalized$", content, re.M):
        raise ValueError(f"Incomplete sphere run: {log}")
    if any(not all(math.isfinite(force) for force in row[1:]) for row in loads):
        raise ValueError(f"Nonfinite sphere load: {log}")
    metrics = [
        (int(step), int(nonfinite), float(min_rho), float(min_f))
        for step, nonfinite, min_rho, min_f in METRICS.findall(content)
    ]
    if not metrics or any(
        nonfinite or min_rho <= 0.0 or min_f <= 0.0
        for _, nonfinite, min_rho, min_f in metrics
    ):
        raise ValueError(f"Nonphysical sphere state: {log}")
    if loads[-1][0] != metrics[-1][0]:
        raise ValueError(f"Load and state diagnostics end at different steps: {log}")
    area = math.pi * diameter * diameter / 4.0
    dynamic_force = 0.5 * density * speed * speed * area
    selected = [
        (step, fx / dynamic_force, fy / dynamic_force, fz / dynamic_force)
        for step, fx, fy, fz in loads
        if step * speed / diameter >= start_tstar
    ]
    if len(selected) < 2:
        raise ValueError("The selected load window needs at least two samples")
    drag = [row[1] for row in selected]
    half = len(drag) // 2
    lift_mean = [statistics.mean(row[axis] for row in selected) for axis in (2, 3)]
    lift_std = [statistics.pstdev(row[axis] for row in selected) for axis in (2, 3)]
    shedding_axis = 2 if lift_std[0] >= lift_std[1] else 3
    strouhal, period_cv = (None, None)
    if lift_std[shedding_axis - 2] > 0.001 * abs(statistics.mean(drag)):
        strouhal, period_cv = shedding_strouhal(
            [(row[0], row[shedding_axis]) for row in selected], speed, diameter
        )
    result = {
        "final_step": metrics[-1][0],
        "final_tstar": metrics[-1][0] * speed / diameter,
        "window_start_tstar": start_tstar,
        "window_samples": len(selected),
        "drag_mean": statistics.mean(drag),
        "drag_std": statistics.pstdev(drag),
        "drag_last": drag[-1],
        "drag_half_window_difference": statistics.mean(drag[half:])
        - statistics.mean(drag[:half]),
        "lift_mean": lift_mean,
        "lift_mean_magnitude": math.hypot(*lift_mean),
        "lift_std": lift_std,
        "lift_half_window_difference": [
            statistics.mean(row[axis] for row in selected[half:])
            - statistics.mean(row[axis] for row in selected[:half])
            for axis in (2, 3)
        ],
        "shedding_strouhal": strouhal,
        "shedding_period_cv": period_cv,
        "minimum_density": min(row[2] for row in metrics),
        "minimum_population": min(row[3] for row in metrics),
    }
    if plane is not None:
        result["wake_length_over_diameter"] = wake_length(
            plane, center_x, center_z, diameter / 2.0
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--diameter", type=float, required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--start-tstar", type=float, required=True)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--center-x", type=float, default=0.0)
    parser.add_argument("--center-z", type=float, default=0.0)
    parser.add_argument("--plane", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(
                args.log,
                args.diameter,
                args.speed,
                args.start_tstar,
                args.density,
                args.center_x,
                args.center_z,
                args.plane,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
