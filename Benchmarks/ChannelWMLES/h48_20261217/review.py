"""H48 fixed ten-time windows. Input logs remain separate across the switch."""

import json
import sys
from pathlib import Path
import numpy as np
import channel_production as prod
from channel_stop import estimate

DNS = Path("../v31")
LIMITS = {
    "bulk_error": 0.05,
    "cf_error": 0.1,
    "velocity_rms": 0.05,
    "mkm_stress_rms": 0.1,
    "balance": 0.01,
    "balance_z": 0.01,
}


def measure(row):
    result = {k: row[k] for k in ("bulk_error", "cf_error", "balance", "balance_z")}
    for side, i in (("low", 0), ("high", 1)):
        result[side + "_cf_error"] = (
            2 * row["wall"][i] / row["bulk"] ** 2 / prod.stats.CF - 1
        )
        for key in ("velocity_rms", "mkm_stress_rms"):
            result[side + "_" + key] = row[side][key]
    return result


def analyze(path, begin):
    end = begin + 120000
    safety = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("LBM_METRICS "):
                r = prod.fields(line)
                if int(r["step"]) != begin + 100 * (len(safety) + 1):
                    raise ValueError("cadence")
                safety.append((*prod.sampled_state(r, 48), float(r["min_rho"])))
    if len(safety) != 1200:
        raise ValueError("incomplete")
    ma, f, rho, rmin = np.array(safety).T
    table = prod.stress.reference(DNS)
    layer, means, walls, ends = prod.reduce_runs([path], begin, end, 100, 50)
    if layer != 7 or means.shape[1] != 96:
        raise ValueError("wrong H/L")

    def group(start):
        blocks = (50 - start) // 10
        return prod.summarize(
            table,
            begin + 2400 * start,
            end,
            100,
            layer,
            means[start:].reshape(blocks, 10, 96, 16).mean(axis=1),
            walls[start:].reshape(blocks, 10, 4).mean(axis=1),
            ends[start::10],
            prod.Reference(),
        )

    data = group(0)
    windows = [measure(w) for w in data["windows"]]
    full = measure(data["full"])
    series = {k: np.array([w[k] for w in windows]) for k in full}
    bulk = means[:, :, 0].mean(axis=1)
    corr = {
        "bulk": estimate(bulk),
        "cf": estimate(walls[:, :2].mean(axis=1) * 2 / bulk**2),
    }
    for i, side in enumerate(("low", "high")):
        corr[side] = estimate(walls[:, i])
    # Descriptive Student-t intervals on five two-time blocks; independence unproven.
    half = {
        k: float(2.7764451052 * v.std(ddof=1) / np.sqrt(5)) for k, v in series.items()
    }
    failed = {}
    for key, value in full.items():
        limit = LIMITS[key.removeprefix("low_").removeprefix("high_")]
        peak = max(abs(value), max(abs(series[key])))
        if peak > limit:
            failed[key] = peak
    return dict(
        health=dict(
            samples=len(ma),
            ma=ma.max(),
            min_f=f.min(),
            min_rho=rmin.min(),
            mass=max(abs(rho - 1)),
        ),
        full=full,
        windows=windows,
        correlation=corr,
        conditional_half95=half,
        bulk_span_pp=100 * np.ptp(series["bulk_error"]),
        last_three_span_pp=100 * np.ptp(series["bulk_error"][-3:]),
        last_six=measure(group(20)["full"]),
        flags=failed,
        stats=data,
    )


if __name__ == "__main__":
    name = sys.argv[1]
    begin = {"transition": 1200000, "formal": 1320000}[name]
    report = analyze(Path(name + ".log"), begin)
    Path(name + ".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["health"], report["flags"])
    for row in [*report["windows"], report["full"], report["last_six"]]:
        print(" ".join(f"{100 * v:.4f}" for v in row.values()))
    print(report["correlation"])
