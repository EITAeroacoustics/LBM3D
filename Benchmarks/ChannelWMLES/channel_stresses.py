"""V3.1 fixed-drive MKM channel, wall-local moments and drift screening."""

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean

if __package__:
    from . import compare_mkm, statistics_window as stats
else:
    import compare_mkm
    import statistics_window as stats


def drift(run):
    half = run["half"]
    blocks, windows = run["blocks"], run["windows"]
    step = round(half / stats.FRICTION)
    end = run["tail"]["end"]
    if (
        len(blocks) < 6
        or [r["end"] for r in blocks] != list(range(10 * step, end + 1, 10 * step))
        or [r["end"] for r in windows] != list(range(end - 8 * step, end + 1, 2 * step))
    ):
        raise ValueError("Need aligned 10-time blocks and five 2-time windows")
    last = [100 * r["bulk_error"] for r in blocks[-3:]]
    short = [100 * r["bulk_error"] for r in windows]
    if not all(map(isfinite, last + short)):
        raise ValueError("Nonfinite drift")
    change = last[-1] - last[-2]
    span = max(last) - min(last)
    scatter = max(short) - min(short)
    return dict(
        sample_y=(run["layer"] - 0.5) / half,
        last_three_percent=last,
        change_pp=change,
        span_pp=span,
        scatter_pp=scatter,
        investigate=span > 0.5 or abs(change) > scatter,
    )


def moments(values, sign):
    # y points into the fluid on either side. Reflect v, uv, vw and xy only.
    u, v, uv, vv, _, w, uu, ww, uw, vw, molecular, sgs = values
    variance = [uu - u * u, vv - v * v, ww - w * w]
    if min(variance) < -1e-14:
        raise ValueError("Negative velocity variance")
    uv_local = sign * (uv - u * v) / stats.DRIVE
    viscous = sign * molecular / stats.DRIVE
    modeled = sign * sgs / stats.DRIVE
    return dict(
        u_plus=u / stats.FRICTION,
        v_plus=sign * v / stats.FRICTION,
        w_plus=w / stats.FRICTION,
        rms_plus=[sqrt(max(x, 0)) / stats.FRICTION for x in variance],
        uv_plus=uv_local,
        uw_plus=(uw - u * w) / stats.DRIVE,
        vw_plus=sign * (vw - v * w) / stats.DRIVE,
        molecular_plus=viscous,
        sgs_plus=modeled,
        total_plus=viscous + modeled - uv_local,
    )


def frames(path, half, interval, end, start=0):
    # One output in memory. Reject duplicate, truncated and misaligned planes.
    expected = start + interval
    planes = {}
    with path.open() as stream:
        for line in stream:
            if not line.startswith(("BIN ", "SHEAR ")):
                continue
            kind, t, j, *raw = line.split()
            j = int(j)
            values = list(map(float, raw))
            if (
                int(t) != expected
                or expected > end
                or not 0 <= j < 2 * half
                or (kind, j) in planes
                or len(values) != (5 if kind == "BIN" else 7)
                or not all(map(isfinite, values))
            ):
                raise ValueError("Invalid channel plane")
            planes[kind, j] = values
            if len(planes) == 4 * half:
                yield (
                    expected,
                    [planes["BIN", j] + planes["SHEAR", j] for j in range(2 * half)],
                )
                planes.clear()
                expected += interval
    if planes or expected != end + interval:
        raise ValueError("Incomplete stress profiles")


def reference(folder):
    # Check both file hashes before interpreting additional MKM columns.
    table = compare_mkm.reference(folder)

    def rows(name):
        return [
            list(map(float, r.split()))
            for r in (folder / f"chan590.{name}").read_text().splitlines()
            if r.strip() and not r.startswith("#")
        ]

    return [
        (y, u, m[3] / 587.19, *s[2:8])
        for (y, u, _, _), m, s in zip(table, rows("means"), rows("reystress"))
    ]


def side(profile, table, layer, sign, *, bulk_plus=stats.BULK_PLUS, name="mkm"):
    half = len(profile) // 2
    rows = []
    for index in range(half):
        y = (index + 0.5) / half
        hi = bisect_left(table, (y,))
        a, b = table[hi - 1 : hi + 1]
        f = (y - a[0]) / (b[0] - a[0])
        ref, viscous, uu, vv, ww, uv, uw, vw = [
            x + f * (z - x) for x, z in zip(a[1:], b[1:])
        ]
        j = index if sign == 1 else 2 * half - 1 - index
        row = moments(profile[j], sign)
        rows.append(
            {
                "y": y,
                f"{name}_u_plus": ref,
                f"{name}_rms_plus": [sqrt(x) for x in (uu, vv, ww)],
                f"{name}_uv_uw_vw_plus": [uv, uw, vw],
                f"{name}_total_plus": viscous - uv,
                f"delta_{name}_total_plus": row["total_plus"] - (viscous - uv),
                "delta_u_plus": row["u_plus"] - ref,
                "delta_total_plus": row["total_plus"] - (1 - y),
                **row,
            }
        )
    subset = [r for r in rows[layer - 1 :] if r["y"] <= 0.5]
    if not subset:
        raise ValueError("Empty profile comparison")
    return {
        "velocity_rms": sqrt(fmean(r["delta_u_plus"] ** 2 for r in subset)) / bulk_plus,
        "stress_rms": sqrt(fmean(r["delta_total_plus"] ** 2 for r in subset)),
        f"{name}_stress_rms": sqrt(
            fmean(r[f"delta_{name}_total_plus"] ** 2 for r in subset)
        ),
        "rows": rows,
    }


def assess(log, folder):
    table = reference(folder)
    run = stats.summarize(log, history=True)
    half, layer = run["half"], run["layer"]
    if (
        run["wide"]
        or not run["box_mode"]
        or not run["asymmetric"]
        or run["peak_ma"] >= 0.3
        or run["minimum_sampled_f"] <= 0
    ):
        raise ValueError("Incompatible pilot")
    end = run["tail"]["end"]
    start = end - round(10 * half / stats.FRICTION)
    # Keep only five plane accumulators. Form the full-window covariance
    # from raw moments, not from an average of subwindow covariances.
    bins = [[[0.0] * 12 for _ in range(2 * half)] for _ in range(5)]
    width = (end - start) // 5
    screen = drift(run)
    indices = (0, 1, layer - 1, half - 1)
    probes = {label: [[0.0] * 4 for _ in run["blocks"]] for label in ("low", "high")}
    count = 0
    for t, rows in frames(log, half, run["interval"], end):
        group = (t - 1) // (end - start)
        for column, j in enumerate(indices):
            probes["low"][group][column] += rows[j][0]
            probes["high"][group][column] += rows[-1 - j][0]
        if t > start:
            count += 1
            for sums, row in zip(bins[(t - start - 1) // width], rows):
                for i, value in enumerate(row):
                    sums[i] += value
    profiles = [[[v / (count // 5) for v in row] for row in group] for group in bins]
    profile = [[fmean(col) for col in zip(*rows)] for rows in zip(*profiles)]
    legacy = run.pop("profile")
    walls = {}
    for label, sign in (("low", 1), ("high", -1)):
        result = side(profile, table, layer, sign)
        for j, row in enumerate(result["rows"]):
            old = legacy[j if sign == 1 else -1 - j]
            for a, b in (
                (row["u_plus"], old["u_plus"]),
                (row["rms_plus"][1], old["v_rms_plus"]),
                (row["uv_plus"], -sign * old["minus_uv_plus"]),
            ):
                if not isclose(a, b, abs_tol=1e-10):
                    raise ValueError("Inconsistent window reduction")
        scale = stats.FRICTION * ((end - start) // run["interval"])
        result["block_delta_u_plus"] = [
            [
                u / scale - result["rows"][j]["mkm_u_plus"]
                for u, j in zip(group, indices)
            ]
            for group in probes[label]
        ]
        result["windows"] = []
        for window, partial in zip(run["windows"], profiles):
            segment = side(partial, table, layer, sign)
            samples = segment.pop("rows")
            result["windows"].append(
                dict(
                    end=window["end"],
                    **segment,
                    delta_u_plus=[
                        samples[i]["delta_u_plus"] for i in (0, 1, layer - 1, half - 1)
                    ],
                    sample_sgs_plus=samples[layer - 1]["sgs_plus"],
                )
            )
        walls[label] = result
    return dict(
        dns_sha256=compare_mkm.CHECKSUMS,
        drift=screen,
        samples=count,
        walls=walls,
        **run,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("mkm", type=Path)
    args = parser.parse_args()
    archive = Path(__file__).parent / "control_20261215/channel.json"
    data = json.loads(archive.read_text())
    if (
        data["dns_sha256"] != compare_mkm.CHECKSUMS
        or data["re_tau"] != 587.19
        or data["cs"] != 0.1
    ):
        raise ValueError("Different reference")
    report = assess(args.log, args.mkm)
    report["historical_drift"] = {
        k: drift(data["runs"][k]["last"]) for k in ("h32l3", "h32l4", "h32l5", "h48l7")
    }
    report["archive_sha256"] = sha256(archive.read_bytes()).hexdigest()
    with args.log.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    report["log_sha256"] = digest.hexdigest()
    print(json.dumps(report, allow_nan=False, indent=2))
