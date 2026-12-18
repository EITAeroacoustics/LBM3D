"""Window sensitivity of the H35/L4 long channel, in friction time units."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import channel_high_re as high
    from .channel_stationarity import lag_one
else:
    import channel_high_re as high
    from channel_stationarity import lag_one

HERE = Path(__file__).resolve().parent / "high_re_20261216" / "long"
HALF = 35
STEP = 8750


def window(series, end):
    if end < 30 or end > len(series):
        raise ValueError("Need three complete windows")
    values = series[end - 30 : end]
    means = values.reshape(3, 10).mean(axis=1)
    short = values[-10:].reshape(5, 2).mean(axis=1)
    change = means[2] - means[1]
    span = np.ptp(means)
    scatter = np.ptp(short)
    return dict(
        end=end,
        change_pp=change.item(),
        span_pp=span.item(),
        scatter_pp=scatter.item(),
        investigate=bool(span > 0.5 or abs(change) > scatter),
    )


def spectrum(x):
    # Demeaned, rectangular window. Omit DC. Frequencies are discrete bins.
    centered = x - x.mean()
    power = abs(np.fft.rfft(centered)) ** 2
    power[0] = 0
    power[1 : (len(x) + 1) // 2] *= 2
    if power.sum() == 0:
        return None
    peak = int(power.argmax())
    return dict(
        period=len(x) / peak,
        cycles=peak,
        share=float(power[peak] / power.sum()),
        lag_one=lag_one(x.tolist()),
    )


def pooled_summary(table, means, walls, ends, domain):
    # Merge all raw moments before forming the 60-time covariance and Cf.
    begin = 80
    stop = 140
    if len(means) != stop or len(walls) != stop or len(ends) != stop + 1:
        raise ValueError("Incomplete extended record")
    run = high.prod.summarize(
        table,
        begin * STEP,
        stop * STEP,
        125,
        4,
        means[begin:],
        walls[begin:],
        ends[begin:],
        replace(high.DNS, domain=domain),
    )
    return run["full"]


def audit(folder, *, holdout=False, extended=False):
    holdout = holdout or extended
    source = json.loads((HERE / "report80.json").read_text())
    logs = [folder / key for key in source["log_sha256"]]
    domain = (12, 2, 3)
    stop = 140 if extended else (110 if holdout else 80)
    if holdout:
        logs.append(folder / "t110.log")
    if extended:
        logs.append(folder / "t140.log")
    hashes, samples = high.check(logs, HALF, stop * STEP, domain)
    if any(hashes[k] != v for k, v in source["log_sha256"].items()):
        raise ValueError("Different channel trajectory")
    layer, means, walls, ends = high.prod.reduce_runs(
        logs, 0, stop * STEP, 125, stop, reference=replace(high.DNS, domain=domain)
    )
    if layer != 4:
        raise ValueError("Expected L4")
    stats = high.prod.stats
    velocity = means[:, :, 0] * 100 / (stats.FRICTION * high.BULK_PLUS)
    bulk = velocity.mean(axis=1) - 100
    # Preserve full-channel weights on both sides of y/delta=0.2.
    inner = velocity[:, np.r_[0:7, 63:70]].sum(axis=1) / 70
    shear = walls[:, :2].mean(axis=1) / stats.DRIVE
    residual = np.diff(ends[:, 0]) * HALF / STEP / stats.DRIVE + shear - 1
    table = high.reference(folder.parent)
    records = []
    targets = range(90, stop + 1, 10) if holdout else range(60, 81)
    for end in targets:
        item = window(bulk, end)
        item["inner_change_pp"] = window(inner, end)["change_pp"]
        item["outer_change_pp"] = item["change_pp"] - item["inner_change_pp"]
        if end <= 80 and end % 10 == 0:
            old = json.loads((HERE / f"report{end}.json").read_text())["drift"]
            for key in ("change_pp", "span_pp", "scatter_pp", "investigate"):
                if abs(item[key] - old[key]) > 1e-10:
                    raise ValueError("Drift result differs from archived window")

        # Match the five two-time subwindows, pooling raw moments first.
        def pairs(x):
            return x[end - 10 : end].reshape(5, 2, *x.shape[1:]).mean(axis=1)

        run = high.prod.summarize(
            table,
            (end - 10) * STEP,
            end * STEP,
            125,
            layer,
            pairs(means),
            pairs(walls),
            ends[end - 10 : end + 1 : 2],
            replace(high.DNS, domain=domain),
        )
        full = run["full"]
        item["metrics"] = dict(
            abs_bulk_error=abs(full["bulk_error"]),
            abs_cf_error=abs(full["cf_error"]),
            max_abs_balance=max(abs(w["balance"]) for w in run["windows"]),
            max_velocity_rms=max(full[w]["velocity_rms"] for w in ("low", "high")),
            max_lm_stress_rms=max(full[w]["lm_stress_rms"] for w in ("low", "high")),
        )
        item["outside_limits"] = [
            k for k, v in item["metrics"].items() if v > source["criteria"][k][1]
        ]
        if holdout:
            item["bulk_error"] = full["bulk_error"]
            item["cf_error"] = full["cf_error"]
            item["profiles"] = {side: full[side]["rows"] for side in ("low", "high")}
        records.append(item)
    if holdout:
        extra = {}
        if extended:
            old = json.loads((HERE / "holdout.json").read_text())
            if records[:3] != old["windows"] or any(
                hashes[k] != v for k, v in old["log_sha256"].items()
            ):
                raise ValueError("Original holdout changed")
            extra["pooled_80_140"] = pooled_summary(table, means, walls, ends, domain)
            records = records[3:]
        return dict(
            **extra,
            windows=records,
            log_sha256=hashes,
            trajectory_samples=samples,
            bulk_error_percent=bulk[80:].tolist(),
            shear_over_drive=shear[80:].tolist(),
            max_abs_balance=float(np.max(abs(residual[80:]))),
            spectra={
                begin: dict(bulk=spectrum(bulk[begin:]), shear=spectrum(shear[begin:]))
                for begin in (30, 50, 80)
            },
        )
    return dict(
        windows=records,
        trigger_count=sum(r["investigate"] for r in records),
        max_abs_balance=float(np.max(abs(residual))),
        bulk_error_percent=bulk.tolist(),
        shear_over_drive=shear.tolist(),
        spectra={
            begin: dict(bulk=spectrum(bulk[begin:]), shear=spectrum(shear[begin:]))
            for begin in (20, 30, 40, 50)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.folder, holdout=args.holdout, extended=args.extended),
            indent=2,
            allow_nan=False,
        )
    )
