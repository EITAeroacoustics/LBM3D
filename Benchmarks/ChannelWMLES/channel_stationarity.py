"""Separate slow outer-layer variation from near-wall drift on a single trajectory."""

import argparse
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
from statistics import fmean

if __package__:
    from . import channel_stresses as stress
else:
    import channel_stresses as stress

stats = stress.stats


def lag_one(values):
    # Descriptive only: adjacent block correlations can also reflect a trend.
    mean = fmean(values)
    centered = [v - mean for v in values]
    variance = fsum(x * x for x in centered)
    if variance == 0:
        return None
    return fsum(x * y for x, y in zip(centered, centered[1:])) / variance


def fractions(velocity):
    # Contributions use the SAME full-channel normalization. Never average
    # the inner and outer regions separately and then give them equal weight.
    half = len(velocity) // 2
    if not half or len(velocity) != 2 * half:
        raise ValueError("Inconsistent channel height")
    scale = 2 * half * stats.FRICTION * stats.BULK_PLUS
    inner, outer = [], []
    for j, u in enumerate(velocity):
        distance = (min(j, len(velocity) - 1 - j) + 0.5) / half
        (outer if distance >= 0.2 else inner).append(u)
    return fsum(inner) / scale, fsum(outer) / scale


def audit(log, report):
    with log.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != report["log_sha256"]:
        raise ValueError("Wrong trajectory")
    steps, layer, half, sums, _ = stats.read_metrics(log)
    end = max(steps)
    cadence = report["interval"]
    width = round(2 * half / stats.FRICTION)
    if (
        (half, layer, end) != (report["half"], report["layer"], report["tail"]["end"])
        or sorted(steps) != list(range(0, end + 1, cadence))
        or not sums
        or width % cadence
        or end % (5 * width)
        or end < 30 * width
    ):
        raise ValueError("Unexpected channel sampling")
    windows = []
    total = [0.0] * (2 * half)
    for t, planes in stress.frames(log, half, cadence, end):
        for j, row in enumerate(planes):
            total[j] += row[0]
        if t % width:
            continue
        profile = [v / (width // cadence) for v in total]
        total = [0.0] * (2 * half)
        inner, outer = fractions(profile)
        bulk = fmean(
            steps[i]["bulk"] for i in range(t - width + cadence, t + 1, cadence)
        )
        if not isclose(
            inner + outer,
            bulk / (stats.BULK_PLUS * stats.FRICTION),
            abs_tol=1e-11,
            rel_tol=0,
        ):
            raise ValueError("Velocity bins do not reproduce the flux")
        wall = stats.integrated_wall(steps, sums, half, t - width, t, cadence)
        windows.append(
            dict(
                end=t,
                bulk_error=inner + outer - 1,
                inner=inner,
                outer=outer,
                shear_excess=fmean(wall["stress"]) / stats.DRIVE - 1,
                balance=wall["balance"],
                balance_z=wall["balance_z"],
            )
        )
    blocks = []
    for start in range(0, len(windows), 5):
        group = windows[start : start + 5]
        record = {
            k: fmean(r[k] for r in group)
            for k in ("bulk_error", "inner", "outer", "shear_excess")
        }
        old = report["blocks"][len(blocks)]
        if (
            old["end"] != group[-1]["end"]
            or abs(record["bulk_error"] - old["bulk_error"]) > 1e-11
        ):
            raise ValueError("Inconsistent 10-time block")
        blocks.append(dict(end=old["end"], **record))
    return dict(
        log_sha256=report["log_sha256"],
        half=half,
        layer=layer,
        two_time_windows=windows,
        ten_time_blocks=blocks,
        last_change_pp={
            k: 100 * (blocks[-1][k] - blocks[-2][k])
            for k in ("bulk_error", "inner", "outer")
        },
        last_30_lag_one={
            k: lag_one([w[k] for w in windows[-15:]])
            for k in ("bulk_error", "inner", "outer", "shear_excess")
        },
        drift=stress.drift(report),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.log, json.loads(args.report.read_text())),
            indent=2,
            allow_nan=False,
        )
    )
