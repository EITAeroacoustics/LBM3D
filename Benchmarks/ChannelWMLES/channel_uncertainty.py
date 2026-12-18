"""V3.1 sampling sensitivity from equal-duration blocks of raw plane moments."""

import argparse
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

if __package__:
    from . import channel_gradient as gradient
    from . import channel_stresses as stress
    from .channel_stationarity import lag_one
else:
    import channel_gradient as gradient
    import channel_stresses as stress
    from channel_stationarity import lag_one

stats = stress.stats
HERE = Path(__file__).resolve().parent
# NIST e-Handbook 1.3.6.7.2, p=.975, keyed by degrees of freedom.
T975 = {4: 2.776, 5: 2.571, 9: 2.262, 14: 2.145, 29: 2.045, 24: 2.064, 49: 2.010}


def collect(log, report, *, observe_frame=None):
    digest = hashlib.sha256()
    with log.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != report["log_sha256"]:
        raise ValueError("Trajectory checksum mismatch")
    steps, layer, half, sums, _ = stats.read_metrics(log)
    end = max(steps)
    unit = round(half / stats.FRICTION)
    dt = report["interval"]
    if (
        (half, layer, end) != (report["half"], report["layer"], report["tail"]["end"])
        or (half, layer, end // unit)
        not in ((32, 4, 60), (32, 5, 60), (48, 7, 70), (48, 7, 90))
        or report["wide"]
        or not report["box_mode"]
        or not report["asymmetric"]
        or report["peak_ma"] >= 0.3
        or report["minimum_sampled_f"] <= 0
        or dt != 100
        or unit % dt
        or end % unit
        or not sums
        or sorted(steps) != list(range(0, end + 1, dt))
    ):
        raise ValueError("Unexpected V3.1 sampling")
    # Component 12 stores the wall shear averaged over [a,b), repeated
    # across its half channel. All other moments are sampled on (a,b].
    data = np.zeros((end // unit, 2 * half, 13))
    for t, rows in stress.frames(log, half, dt, end):
        i = (t - 1) // unit
        data[i, :, :12] += rows
        if observe_frame is not None:
            observe_frame(t, rows)
        if t % unit == 0:
            data[i, :, :12] /= unit // dt
            actual = stats.integrated_wall(steps, sums, half, t - unit, t, dt)
            data[i, :half, 12], data[i, half:, 12] = actual["stress"]
            bulk = fmean(steps[j]["bulk"] for j in range(t - unit + dt, t + 1, dt))
            if not isclose(data[i, :, 0].mean(), bulk, abs_tol=1.0e-12, rel_tol=0):
                raise ValueError("Inconsistent bulk velocity")
    return data


def matched_budget(rows):
    # Clip the piecewise-linear stress profile at common heights. Use
    # the same interpolation for velocities and the DNS on each grid.
    lo, hi = 1.5 / 32, 8.5 / 64
    if not rows[0]["y"] <= lo < hi <= rows[-1]["y"]:
        raise ValueError("Common band outside plane centers")

    def endpoint(y):
        i = next(j for j, r in enumerate(rows) if r["y"] >= y)
        if rows[i]["y"] == y:
            return rows[i]
        a, b = rows[i - 1 : i + 1]
        f = (y - a["y"]) / (b["y"] - a["y"])
        result = {
            k: a[k] + f * (b[k] - a[k])
            for k in (
                "u_plus",
                "mkm_u_plus",
                "molecular_plus",
                "sgs_plus",
                "uv_plus",
                "total_plus",
                "mkm_total_plus",
            )
        }
        result["y"] = y
        result["mkm_uv_uw_vw_plus"] = [
            a["mkm_uv_uw_vw_plus"][0] * (1 - f) + b["mkm_uv_uw_vw_plus"][0] * f
        ]
        return result

    nodes = [endpoint(lo), *(r for r in rows if lo < r["y"] < hi), endpoint(hi)]
    links = [gradient.increment(a, b) for a, b in zip(nodes, nodes[1:])]
    return {key: sum(link[key] for link in links) for key in links[0]}


def metrics(mean, table, layer):
    half = len(mean) // 2
    bulk = float(mean[:, 0].mean())
    cf = 2 * float(mean[:, 12].mean()) / bulk**2
    result = dict(
        bulk_error=bulk / (stats.FRICTION * stats.BULK_PLUS) - 1,
        cf_error=2 * stats.DRIVE / bulk**2 / stats.CF - 1,
        wall_cf_error=cf / stats.CF - 1,
    )
    for name, sign in (("low", 1), ("high", -1)):
        wall = stress.side(mean[:, :12], table, layer, sign)
        rows = wall["rows"]
        for key, value in matched_budget(rows).items():
            result[f"{name}_band_{key}"] = value
        result[name + "_u_rms"] = wall["velocity_rms"]
        result[name + "_stress_rms"] = wall["mkm_stress_rms"]
        for j in (*range(layer), half - 1):
            result[f"{name}_du{j + 1}"] = rows[j]["delta_u_plus"]
        result[name + "_excess"] = (
            rows[layer - 1]["delta_u_plus"] - rows[1]["delta_u_plus"]
        )
    return result


def blocking(data, width, measure):
    # Recompute nonlinear statistics after leaving each block out, e.g.
    # velocity covariances must include between-block mean differences.
    if width <= 0 or not np.isfinite(data).all():
        raise ValueError("Invalid block width or sample")
    n, rem = divmod(len(data), width)
    if rem or n < 3:
        raise ValueError("Require equal complete blocks")
    blocks = data.reshape(n, width, *data.shape[1:]).mean(axis=1)
    total = blocks.sum(axis=0)
    omitted = [measure((total - b) / (n - 1)) for b in blocks]
    direct = [measure(b) for b in blocks]
    values = {}
    for key in direct[0]:
        series = [float(r[key]) for r in direct]
        # sqrt((n-1)/n sum((theta_-i - mean(theta_-i))^2)).
        se = stdev(float(r[key]) for r in omitted) * (n - 1) / sqrt(n)
        values[key] = dict(
            se=se,
            lag_one=lag_one(series),
            minimum=min(series),
            maximum=max(series),
            conditional_half_width=T975[n - 1] * se if n - 1 in T975 else None,
        )
    return dict(count=n, metrics=values)


def analyze(log, folder, record):
    report = json.loads(record.read_text())
    table = stress.reference(folder)
    if report["dns_sha256"] != stress.compare_mkm.CHECKSUMS:
        raise ValueError("Unexpected MKM identity")
    data = collect(log, report)

    def measure(mean):
        return metrics(mean, table, report["layer"])

    windows = {}
    for end in range(60, len(data) + 1, 10):
        # Keep the original ten-time result and rolling 30-time diagnostics.
        # Only H48 reaches the prespecified 40..90 five-long-block check.
        choices = [(10, (1, 2)), (30, (1, 2, 3, 5, 6, 10))]
        if end == 90:
            choices.append((50, (1, 2, 5, 10)))
        for duration, widths in choices:
            start = end - duration
            raw = data[start:end]
            estimate = measure(raw.mean(axis=0))
            windows[f"{start}-{end}"] = dict(
                estimate=estimate,
                blocks={str(w): blocking(raw, w, measure) for w in widths},
            )
    last = windows[f"{len(data) - 10}-{len(data)}"]
    expected = {
        k: report["tail"][k] for k in ("bulk_error", "cf_error", "wall_cf_error")
    }
    for name, side in report["walls"].items():
        expected[name + "_u_rms"] = side["velocity_rms"]
        expected[name + "_stress_rms"] = side["mkm_stress_rms"]
        expected[name + "_du2"] = side["rows"][1]["delta_u_plus"]
    if any(abs(last["estimate"][k] - v) > 1.0e-10 for k, v in expected.items()):
        raise ValueError("Disagreement with archived tail")
    return dict(
        half=report["half"],
        layer=report["layer"],
        log_sha256=report["log_sha256"],
        dns_sha256=report["dns_sha256"],
        windows=windows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="directory containing the H32 and H48 logs and MKM tables",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--h48-report", type=Path, default=HERE / "v31_uncertainty_20261216/h48t90.json"
    )
    args = parser.parse_args()
    stop = json.loads(args.h48_report.read_text())["tail"]["end"] // 12000
    args.output.mkdir()
    for half, log, record in (
        (32, "long.log", "v31_20261216/h32l5.json"),
        (48, f"h48/to{stop}.log", args.h48_report.resolve()),
    ):
        result = analyze(args.folder / log, args.folder, HERE / record)
        (args.output / f"h{half}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
        print(half, list(result["windows"]))
