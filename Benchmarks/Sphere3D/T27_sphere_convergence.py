"""Compare three grid resolutions of one fixed tessellated sphere case."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def extrapolate(diameters: list[float], values: list[float]) -> dict:
    first_change = values[0] - values[1]
    second_change = values[1] - values[2]
    result = {
        "first_change": first_change,
        "second_change": second_change,
        "monotonic": first_change * second_change > 0.0,
        "observed_order": None,
        "zero_grid_limit": None,
    }
    if not result["monotonic"]:
        return result
    h = [1.0 / diameter for diameter in diameters]
    observed_ratio = first_change / second_change

    def ratio(order: float) -> float:
        return (h[0] ** order - h[1] ** order) / (h[1] ** order - h[2] ** order)

    low, high = 0.001, 6.0
    if not ratio(low) <= observed_ratio <= ratio(high):
        return result
    for _ in range(60):
        middle = 0.5 * (low + high)
        if ratio(middle) < observed_ratio:
            low = middle
        else:
            high = middle
    order = 0.5 * (low + high)
    first_power = h[1] ** order
    second_power = h[2] ** order
    limit = (values[2] * first_power - values[1] * second_power) / (
        first_power - second_power
    )
    result["observed_order"] = order
    result["zero_grid_limit"] = limit
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument("--reference-drag", type=float, default=1.087)
    parser.add_argument("--reference-wake", type=float, default=0.885)
    args = parser.parse_args()
    runs = [json.loads(path.read_text()) for path in args.runs]
    runs.sort(key=lambda run: run["diameter_cells"])
    diameters = [run["diameter_cells"] for run in runs]
    if len(set(diameters)) != 3:
        raise ValueError("The three sphere diameters must differ")
    first = runs[0]
    for run in runs[1:]:
        same_case = (
            run["solver_sha256"] == first["solver_sha256"]
            and run["preprocess_sha256"] == first["preprocess_sha256"]
            and run["rank_count"] == first["rank_count"]
            and run["reynolds"] == first["reynolds"]
            and run["speed"] == first["speed"]
            and run.get("subdivisions", 3) == first.get("subdivisions", 3)
            and run.get("wake_perturbation_amplitude", 0.0)
            == first.get("wake_perturbation_amplitude", 0.0)
            and run["diagnostics"]["window_start_tstar"]
            == first["diagnostics"]["window_start_tstar"]
            and run["diagnostics"]["final_tstar"] == first["diagnostics"]["final_tstar"]
            and run["sponge_width_cells"] / run["diameter_cells"]
            == first["sponge_width_cells"] / first["diameter_cells"]
            and all(
                a / run["diameter_cells"] == b / first["diameter_cells"]
                for a, b in zip(run["cells"], first["cells"])
            )
            and all(
                a / run["diameter_cells"] == b / first["diameter_cells"]
                for a, b in zip(run["center"], first["center"])
            )
        )
        if not same_case:
            raise ValueError("Sphere runs differ beyond spatial resolution")
    drag = [run["diagnostics"]["drag_mean"] for run in runs]
    wake = [run["diagnostics"]["wake_length_over_diameter"] for run in runs]
    if any(value is None or not math.isfinite(value) for value in wake):
        raise ValueError("Every run needs a finite wake length")
    report = {
        "diameters": diameters,
        "reynolds": first["reynolds"],
        "sphere_subdivisions": first.get("subdivisions", 3),
        "geometry_model": "fixed_tessellation",
        "solver_sha256": first["solver_sha256"],
        "drag": {
            "values": drag,
            "reference": args.reference_drag,
            "relative_errors": [
                (value - args.reference_drag) / args.reference_drag for value in drag
            ],
            **extrapolate(diameters, drag),
        },
        "wake": {
            "values": wake,
            "reference": args.reference_wake,
            "relative_errors": [
                (value - args.reference_wake) / args.reference_wake for value in wake
            ],
            **extrapolate(diameters, wake),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
