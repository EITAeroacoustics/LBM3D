"""Reduce the final ten friction times of the perturbed channel pilot."""

import argparse
from array import array
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from statistics import fmean

FRICTION = 0.004
DRIVE = FRICTION**2
BULK_PLUS = 18.65393
CF = 0.00574764


def read_metrics(log):
    # The layer is printed at completion. Locate the final statistics window
    # before allocating profile storage, including for long spin-up runs.
    steps = {}
    config = None
    sums = {}
    row_count = 0
    with log.open() as stream:
        for line in stream:
            if line.startswith("BIN "):
                row_count += 1
            elif line.startswith("CHANNEL step="):
                record = dict(pair.split("=") for pair in line.split()[1:])
                step = int(record["step"])
                values = {k: float(v) for k, v in record.items()}
                if step in steps or not all(isfinite(v) for v in values.values()):
                    raise ValueError("duplicate or nonfinite channel metric")
                steps[step] = values
            elif line.startswith("CHANNEL_WALL "):
                record = dict(pair.split("=", 1) for pair in line.split()[1:])
                end = int(record.pop("end"))
                values = {k: float(v) for k, v in record.items()}
                if (
                    end in sums
                    or set(values)
                    != {"begin", "low_x", "low_z", "high_x", "high_z", "min_f"}
                    or not all(map(isfinite, values.values()))
                    or values["min_f"] <= 0
                ):
                    raise ValueError("duplicate or invalid integrated wall record")
                sums[end] = values
            elif line.startswith("CHANNEL_OK "):
                if config is not None:
                    raise ValueError("multiple channel completions")
                config = dict(pair.split("=", 1) for pair in line.split()[1:])
    if not config or config.get("contract") != "0":
        raise ValueError("expected a completed pilot")
    layer = int(config["layer"])
    if not layer or not row_count or 0 not in steps or len(steps) < 2:
        raise ValueError("expected a completed pilot with paired profiles and metrics")
    half, remainder = divmod(row_count, 2 * (len(steps) - 1))
    if remainder or not 1 <= layer <= half:
        raise ValueError("incomplete profiles or sample outside half channel")
    if bool(sums) != (config.get("integrate", "0") == "1"):
        raise ValueError("missing or unexpected integrated wall records")
    if sums:
        ordered = sorted(steps)
        if (
            ordered[0] != 0
            or sorted(sums) != ordered[1:]
            or any(sums[t]["begin"] != start for start, t in zip(ordered, ordered[1:]))
            or any(
                not {"momentum", "momentum_z", "stress"} <= row.keys()
                for row in steps.values()
            )
        ):
            raise ValueError("gap, overlap or missing momentum in wall integral")
    return steps, layer, half, sums, config


def read_profiles(log, steps, half, layer, start, end, dt):
    # Keep only two wall values per earlier sample. Packed FP64 columns in
    # time order preserve fmean's input even if BIN rows are interleaved.
    wall = {j: {} for j in (layer - 1, 2 * half - layer)}
    # Fold the first cell and sampling height across both walls for drift.
    near = {j: {} for j in {0, layer - 1}}
    seen = {t: 0 for t in steps if t}
    peak_ma = max(row["peak_Ma"] for t, row in steps.items() if t <= end)
    count = (end - start) // dt
    tail = [[array("d", [0.0]) * count for _ in range(5)] for _ in range(2 * half)]
    with log.open() as stream:
        for line in stream:
            # Optional per-step audits fill the gaps between profiles.
            # Include spin-up through the cutoff without storing each step.
            if line.startswith("CHANNEL_MACH "):
                record = dict(pair.split("=") for pair in line.split()[1:])
                if int(record["step"]) <= end:
                    peak_ma = max(peak_ma, float(record["peak_Ma"]))
                continue
            if not line.startswith("BIN "):
                continue
            _, step, index, *fields = line.split()
            t, j = int(step), int(index)
            if t not in seen or not 0 <= j < 2 * half or seen[t] & (1 << j):
                raise ValueError("unexpected or duplicate profile row")
            seen[t] |= 1 << j
            values = list(map(float, fields))
            if len(values) != 5 or not all(map(isfinite, values)):
                raise ValueError("invalid or incomplete profile")
            if j in wall:
                wall[j][t] = values[4]
            index = min(j, 2 * half - 1 - j)
            if index in near:
                near[index][t] = near[index].get(t, 0.0) + 0.5 * values[0] / FRICTION
            if start < t <= end:
                slot = (t - start) // dt - 1
                for column, value in zip(tail[j], values):
                    column[slot] = value
    if any(mask != (1 << (2 * half)) - 1 for mask in seen.values()):
        raise ValueError("incomplete profile")
    return wall, tail, near, peak_ma


def integrated_wall(steps, sums, half, first, last, interval):
    # A sample at last describes the NEXT update. Integrated records ending
    # there contain only old states in [first,last), including odd AA steps.
    span = last - first

    def mean(key):
        return (
            fsum(sums[t][key] for t in range(first + interval, last + 1, interval))
            / span
        )

    def slope(key):
        return (steps[last][key] - steps[first][key]) * half / span

    tx = [mean("low_x"), mean("high_x")]
    tz = [mean("low_z"), mean("high_z")]
    return dict(
        begin=first,
        steps=span,
        stress=tx,
        stress_z=tz,
        balance=(slope("momentum") + fmean(tx)) / DRIVE - 1,
        balance_z=(slope("momentum_z") + fmean(tz)) / DRIVE,
    )


def check_impulses(log):
    steps, layer, half, sums, _ = read_metrics(log)
    end = max(steps)
    if not sums or len(steps) != end + 1 or end % 100:
        raise ValueError("need complete 100-step groups at unit cadence")
    wall, _, _, _ = read_profiles(log, steps, half, layer, end, end, 1)
    worst = 0.0
    for t in range(end):
        a, b, c = steps[t], steps[t + 1], sums[t + 1]
        if abs(a["stress"] - 0.5 * (c["low_x"] + c["high_x"])) > 1e-14:
            raise ValueError(f"stress not aligned with old state {t}")
        if t and any(
            abs(wall[j][t] - c[key]) > 1e-14
            for j, key in ((layer - 1, "low_x"), (2 * half - layer, "high_x"))
        ):
            raise ValueError(f"wrong side of channel at {t}")
        worst = max(
            worst,
            abs(2 * half * (b["rho"] - a["rho"])),
            abs(
                2 * half * (b["momentum"] - a["momentum"])
                - 2 * DRIVE
                + c["low_x"]
                + c["high_x"]
            ),
            abs(
                2 * half * (b["momentum_z"] - a["momentum_z"])
                + c["low_z"]
                + c["high_z"]
            ),
        )
    if worst >= 5e-8:
        raise ValueError(f"step impulse residual {worst}")
    budget = integrated_wall(steps, sums, half, 0, end, 1)
    actual = fmean(budget["stress"])
    return dict(
        half=half,
        layer=layer,
        worst=worst,
        integral=budget,
        old_sample_error=fmean(steps[t]["stress"] for t in range(0, end, 100)) / actual
        - 1,
        end_sample_error=fmean(steps[t]["stress"] for t in range(100, end + 1, 100))
        / actual
        - 1,
    )


def summarize(log, history=False, through=None):
    steps, layer, half, sums, config = read_metrics(log)
    samples = sorted(set(steps) - {0})
    dt = samples[0]
    width = round(2 * half / FRICTION)
    # Compare the same physical interval across resolutions without reruns.
    # Keep validating the entire file, including profiles past this cutoff.
    end = samples[-1] if through is None else through * (width // 2)
    start = end - 5 * width
    if (
        end not in steps
        or start < 0
        or dt <= 0
        or width % dt
        or any(t != i * dt for i, t in enumerate(samples, 1))
    ):
        raise ValueError(
            "need ten friction times with equally spaced samples per window"
        )
    wall, tail, near, peak_ma = read_profiles(log, steps, half, layer, start, end, dt)

    def window(first, last):
        selected = range(first + dt, last + 1, dt)
        bulk = fmean(steps[t]["bulk"] for t in selected)
        stresses = [
            fmean(wall[j][t] for t in selected) for j in (layer - 1, 2 * half - layer)
        ]
        # Older pilot logs reported the volume mean only.
        quantity = "momentum" if "momentum" in steps[last] else "bulk"
        slope = (steps[last][quantity] - steps[first][quantity]) * half / (last - first)
        result = dict(
            end=last,
            drift_quantity=quantity,
            bulk=bulk,
            bulk_error=bulk / (BULK_PLUS * FRICTION) - 1,
            cf_error=2 * DRIVE / bulk**2 / CF - 1,
            stress=stresses,
            estimated_balance=(slope + fmean(stresses)) / DRIVE - 1,
            rms_y=sqrt(max(0, fmean(steps[t]["variance_y"] for t in selected))),
        )

        if sums:
            exact = integrated_wall(steps, sums, half, first, last, dt)
            mean_stress = fmean(exact["stress"])
            result.update(
                integral=exact,
                wall_cf_error=2 * mean_stress / bulk**2 / CF - 1,
                sampled_stress_error=fmean(stresses) / mean_stress - 1,
                first_u_plus=fmean(near[0][t] for t in selected),
                sample_u_plus=fmean(near[layer - 1][t] for t in selected),
            )
        return result

    profile = []
    for j in range(half * 2):
        u, v, uv, vv, stress = map(fmean, tail[j])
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
        peak_ma=peak_ma,
        mass_drift=max(
            abs(row["rho"] - steps[0]["rho"]) for t, row in steps.items() if t <= end
        ),
        tail=window(start, end),
        windows=[window(i, i + width) for i in range(start, end, width)],
        profile=profile,
    )
    if sums:
        summary.update(
            interval=dt,
            minimum_sampled_f=min(r["min_f"] for t, r in sums.items() if t <= end),
            **{key: int(config[key]) for key in ("asymmetric", "box_mode", "wide")},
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--through", type=int, help="end the comparison at this many friction times"
    )
    mode.add_argument(
        "--check-impulses",
        action="store_true",
        help="check a short, unit-cadence integrated pilot and its 100-step subsamples",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            [
                check_impulses(path)
                if args.check_impulses
                else summarize(path, args.history, args.through)
                for path in args.logs
            ],
            allow_nan=False,
            indent=2,
        )
    )
