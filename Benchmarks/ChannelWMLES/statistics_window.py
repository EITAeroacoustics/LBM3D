"""Reduce the final ten friction times of the perturbed channel pilot."""

import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import fmean

FRICTION = 0.004
DRIVE = FRICTION**2
BULK_PLUS = 18.65393
CF = 0.00574764


def summarize(log, history=False):
    bins = {}
    steps = {}
    layer = None
    for line in log.read_text().splitlines():
        if line.startswith("BIN "):
            _, step, index, *values = line.split()
            rows = bins.setdefault(int(step), {})
            if int(index) in rows or len(values) != 5:
                raise ValueError("duplicate or malformed profile")
            rows[int(index)] = list(map(float, values))
        if line.startswith("CHANNEL step="):
            record = dict(pair.split("=") for pair in line.split()[1:])
            step = int(record["step"])
            values = {k: float(v) for k, v in record.items()}
            if step in steps or not all(isfinite(v) for v in values.values()):
                raise ValueError("duplicate or nonfinite channel metric")
            steps[step] = values
        if line.startswith("CHANNEL_OK layer=") and "contract=0" in line:
            layer = int(line.split()[1].split("=")[1])
    if (
        not layer
        or not bins
        or 0 not in steps
        or sorted(bins) != sorted(set(steps) - {0})
    ):
        raise ValueError("expected a completed pilot with paired profiles and metrics")
    end = max(bins)
    half = len(bins[end]) // 2
    if not 1 <= layer <= half:
        raise ValueError("sample outside half channel")
    dt = min(bins)
    width = round(2 * half / FRICTION)
    start = end - 5 * width
    if start < 0 or width % dt or sorted(bins) != list(range(dt, end + 1, dt)):
        raise ValueError(
            "need ten friction times with equally spaced samples per window"
        )
    for rows in bins.values():
        if sorted(rows) != list(range(2 * half)) or not all(
            isfinite(v) for row in rows.values() for v in row
        ):
            raise ValueError("invalid or incomplete profile")

    def window(first, last):
        selected = range(first + dt, last + 1, dt)
        bulk = fmean(steps[t]["bulk"] for t in selected)
        stresses = [
            fmean(bins[t][j][4] for t in selected)
            for j in (layer - 1, 2 * half - layer)
        ]
        # Older pilot logs reported the volume mean only.
        quantity = "momentum" if "momentum" in steps[last] else "bulk"
        slope = (steps[last][quantity] - steps[first][quantity]) * half / (last - first)
        return dict(
            end=last,
            drift_quantity=quantity,
            bulk=bulk,
            bulk_error=bulk / (BULK_PLUS * FRICTION) - 1,
            cf_error=2 * DRIVE / bulk**2 / CF - 1,
            stress=stresses,
            estimated_balance=(slope + fmean(stresses)) / DRIVE - 1,
            rms_y=sqrt(max(0, fmean(steps[t]["variance_y"] for t in selected))),
        )

    profile = []
    for j in range(half * 2):
        u, v, uv, vv, stress = [
            fmean(bins[t][j][key] for t in range(start + dt, end + 1, dt))
            for key in range(5)
        ]
        profile.append(
            dict(
                j=j,
                u_plus=u / FRICTION,
                v_rms_plus=sqrt(max(0, vv - v * v)) / FRICTION,
                minus_uv_plus=(u * v - uv) / DRIVE,
                wall_stress=stress,
            )
        )
    summary = dict(
        layer=layer,
        half=half,
        nominal_y_plus=(layer - 0.5) * 587.19 / half,
        peak_ma=max(row["peak_Ma"] for row in steps.values()),
        mass_drift=max(abs(row["rho"] - steps[0]["rho"]) for row in steps.values()),
        tail=window(start, end),
        windows=[window(i, i + width) for i in range(start, end, width)],
        profile=profile,
    )
    if history:
        # Align disjoint blocks with the final ten friction times.
        span = end - start
        summary["blocks"] = [
            window(t - span, t) for t in reversed(range(end, span - 1, -span))
        ]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument(
        "--history",
        action="store_true",
        help="include consecutive ten-friction-time budgets",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            [summarize(path, args.history) for path in args.logs],
            allow_nan=False,
            indent=2,
        )
    )
