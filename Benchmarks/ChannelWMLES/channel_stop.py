"""Advise whether to extend a completed, fixed-drive V3.1 channel segment."""

import argparse
import json
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from . import channel_production as prod
else:
    import channel_production as prod

stats = prod.stats
# Equal physical blocks preserve wall integrals and avoid cadence-dependent ESS.
PER_TIME = 5
NAMES = ("bulk", "low_shear", "high_shear", "normal_variance")


def estimate(values):
    """Initial positive monotone sequence of adjacent autocovariance pairs."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 4 or not np.isfinite(x).all():
        raise ValueError("Need finite samples")
    mean = float(x.mean())
    if np.ptp(x) == 0 or mean <= 0:
        return None
    centered = x - mean
    # Zero padding excludes wraparound. All lags have denominator n.
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, size)
    cov = np.fft.irfft(abs(spectrum) ** 2, size)[:n] / n
    pairs = cov[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    positive = np.minimum.accumulate(pairs)
    factor = max(1.0, float(2 * positive[positive > 0].sum() / cov[0] - 1))
    effective = n / factor
    return dict(
        mean=mean,
        correlation_time=factor / (2 * PER_TIME),
        effective=effective,
        relative_sem=sqrt(float(x.var(ddof=1)) / effective) / mean,
    )


def pilot(path):
    steps, layer, half, sums, config = stats.read_metrics(path)
    width = 250 * half // PER_TIME
    stride = sorted(steps)[1]
    if (
        not sums
        or config["box_mode"] != "1"
        or config["asymmetric"] != "1"
        or config["wide"] != "0"
        or width % stride
        or max(steps) % width
        or sorted(steps) != list(range(0, max(steps) + 1, stride))
        or any(
            not 0 <= row["peak_Ma"] < 0.3 or row["rho"] <= 0 for row in steps.values()
        )
    ):
        raise ValueError("Expected the complete asymmetric V3.1 pilot")
    rows = []
    for start in range(0, max(steps), width):
        wall = stats.integrated_wall(steps, sums, half, start, start + width, stride)
        if max(abs(wall["balance"]), abs(wall["balance_z"])) > 0.01:
            raise ValueError("Pilot momentum balance outside 1%")
        samples = [steps[i] for i in range(start + stride, start + width + 1, stride)]
        rows.append(
            [
                np.mean([s["bulk"] for s in samples]),
                *wall["stress"],
                np.mean([s["variance_y"] for s in samples]),
            ]
        )
    return half, layer, np.asarray(rows)


def production(logs, interval):
    # Use the completed absolute steps, not a count of files or restart frames.
    if not logs or interval < 1:
        raise ValueError("Expected logs and a positive sampling interval")
    begin = 0
    for path in logs:
        half = None
        seen = []
        end = None
        restart = []
        with path.open() as stream:
            for line in stream:
                if line.startswith("LBM_RUN "):
                    run = prod.fields(line)
                    if (
                        run.get("boundary") != "0,0,1,1,0,0"
                        or run.get("prob_lo") != "0,0,0"
                        or run.get("prob_hi") != "6,2,3"
                        or int(run["metrics_interval"]) != interval
                    ):
                        raise ValueError(
                            "Expected standard V3.1 domain and metric interval"
                        )
                    half = int(run["cells"].split(",")[1]) // 2
                elif line.startswith("LBM_RESTART "):
                    restart.append(int(prod.fields(line)["step"]))
                elif line.startswith("LBM_METRICS "):
                    row = prod.fields(line)
                    if not half:
                        raise ValueError("Channel metric before run header")
                    prod.sampled_state(row, half)
                    seen.append(int(row["step"]))
                elif line.startswith("# completed step="):
                    end = int(prod.fields(line)["step"])
        if (
            not half
            or not end
            or end <= begin
            or end % interval
            or restart != ([begin] if begin else [])
        ):
            raise ValueError("Need aligned contiguous completed runs from step zero")
        expected = list(range(begin + interval, end + 1, interval))
        if not begin and interval > 1:
            expected.insert(0, 1)
        if seen != expected:
            raise ValueError("Missing scheduled channel state")
        begin = end
    width = 250 * half // PER_TIME
    if width % interval or end % width:
        raise ValueError("Statistics blocks must contain whole measurement intervals")
    layer, planes, walls, ends = prod.reduce_runs(logs, 0, end, interval, end // width)
    change = half * np.diff(ends, axis=0) / width
    residual = (change + walls.reshape(-1, 2, 2).mean(axis=2)) / stats.DRIVE
    residual[:, 0] -= 1
    if not np.isfinite(residual).all() or np.max(abs(residual)) > 0.01:
        raise ValueError("Production momentum balance outside 1%")
    # First and second moments are time-averaged before centering per plane.
    variance = (planes[:, :, 3] - planes[:, :, 1] ** 2).mean(axis=1)
    return (
        half,
        layer,
        np.column_stack((planes[:, :, 0].mean(axis=1), walls[:, :2], variance)),
    )


def short_order(values):
    """Describe ordering separately from the established drift thresholds."""
    changes = np.diff(values)
    if np.all(changes > 0):
        return "increasing"
    if np.all(changes < 0):
        return "decreasing"
    return "mixed_or_tied"


def assess(rows, spinup, budget, min_effective, max_relative_sem):
    if (
        spinup < 0
        or budget < spinup + 30
        or not isfinite(min_effective)
        or min_effective < 2
        or not isfinite(max_relative_sem)
        or max_relative_sem <= 0
    ):
        raise ValueError("Invalid spin-up, budget or precision request")
    count = len(rows)
    if (
        not count
        or rows.shape != (count, len(NAMES))
        or not np.isfinite(rows).all()
        or np.min(rows[:, 0]) <= 0
        or np.min(rows[:, 3]) < 0
        or count > budget * PER_TIME
    ):
        raise ValueError("Invalid channel trajectory or exceeded time budget")
    end = count / PER_TIME
    result = dict(end=end)
    reasons = []
    # Three disjoint ten-time windows, all after the requested spin-up.
    series = rows[spinup * PER_TIME :]
    if len(series) < 30 * PER_TIME:
        reasons.append("insufficient_history")
    else:
        bulk = series[:, 0] / (stats.BULK_PLUS * stats.FRICTION)
        long = 100 * (bulk[-30 * PER_TIME :].reshape(3, -1).mean(axis=1) - 1)
        short = 100 * (bulk[-10 * PER_TIME :].reshape(5, -1).mean(axis=1) - 1)
        span = float(np.ptp(long))
        change = float(long[-1] - long[-2])
        scatter = float(np.ptp(short))
        result.update(
            bulk_error_percent=long.tolist(),
            last_five_percent=short.tolist(),
            last_five_order=short_order(short),
            span_pp=span,
            change_pp=change,
            scatter_pp=scatter,
            statistics={},
        )
        if span > 0.5 or abs(change) > scatter:
            reasons.append("bulk_drift")
        for name, values in zip(NAMES, series.T):
            item = estimate(values)
            result["statistics"][name] = item
            if item is None:
                reasons.append(name + "_degenerate")
            elif item["effective"] < min_effective:
                reasons.append(name + "_correlated")
            elif item["relative_sem"] > max_relative_sem:
                reasons.append(name + "_precision")
    status = (
        "ready" if not reasons else ("budget_exhausted" if end >= budget else "extend")
    )
    # A monotone tail can inflate scatter. Require review before using
    # "ready" to stop, without prescribing another GPU segment for it.
    if status == "ready" and result["last_five_order"] != "mixed_or_tied":
        status = "review"
        reasons.append("monotone_bulk_tail")
    return dict(**result, status=status, reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot", action="store_true")
    source.add_argument("--interval", type=int)
    for name, kind in (
        ("spinup", int),
        ("budget", int),
        ("min-effective", float),
        ("max-relative-sem", float),
    ):
        parser.add_argument("--" + name, type=kind, required=True)
    args = parser.parse_args()
    if args.pilot:
        if len(args.logs) != 1:
            parser.error("Pilot requires one complete log")
        half, layer, rows = pilot(args.logs[0])
    else:
        if args.interval < 1:
            parser.error("Expected a positive common interval")
        half, layer, rows = production(args.logs, args.interval)
    policy = dict(
        spinup=args.spinup,
        budget=args.budget,
        min_effective=args.min_effective,
        max_relative_sem=args.max_relative_sem,
    )
    # Replay each prefix independently without observing its future samples.
    decisions = [
        assess(rows[:n], **policy)
        for n in range(10 * PER_TIME, len(rows), 10 * PER_TIME)
    ]
    decisions.append(assess(rows, **policy))
    last = decisions[-1]
    # V3.1 has 250 H steps per friction time. Never change a running solver.
    next_stop = None
    if last["status"] == "extend":
        next_time = min(args.budget, int(last["end"] // 10 + 1) * 10)
        next_stop = next_time * 250 * half
        if not args.pilot and next_stop % args.interval:
            raise ValueError("Next endpoint is not a metric boundary")
    print(
        json.dumps(
            dict(
                half=half,
                layer=layer,
                source="pilot_target" if args.pilot else "production_actual",
                policy=policy,
                suggested_absolute_stop_step=next_stop,
                decisions=decisions,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
