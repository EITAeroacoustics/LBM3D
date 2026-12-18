"""Assess correlation and block-length sensitivity on fixed ten-time windows."""

from pathlib import Path
import json
import sys
import numpy as np
from assess import config
from channel_stop import estimate
import channel_production as prod


def assess(name, h, names):
    _, _, layer, ref, table = config(h)
    data = [np.load(k + ".npz") for k in names]
    m, w = [np.concatenate([z[k] for z in data]) for k in ("means", "walls")]
    result = {}
    for width in [1, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60]:
        if len(m) % width or len(m) // width < 5:
            continue
        group = []
        for i in range(0, len(m), width):
            profile = m[i : i + width].mean(axis=0)
            wall = w[i : i + width].mean(axis=0)
            u = profile[:, 0].mean()
            metrics = dict(
                bulk=u / (ref.bulk_plus * 0.004) - 1,
                cf=wall[:2].sum() / u**2 / ref.cf - 1,
            )
            for j, side in enumerate(("low", "high")):
                r = prod.stress.side(
                    profile[:, :12],
                    table,
                    layer,
                    1 - 2 * j,
                    bulk_plus=ref.bulk_plus,
                    name=ref.name,
                )
                metrics[side + "_u"] = r["velocity_rms"]
                metrics[side + "_stress"] = r[ref.name + "_stress_rms"]
                metrics[side + "_cf"] = 2 * wall[j] / u**2 / ref.cf - 1
            group.append(metrics)
        n = len(group)
        crit = {
            5: 2.77645,
            6: 2.57059,
            10: 2.26216,
            15: 2.14479,
            20: 2.09303,
            25: 2.0639,
            30: 2.04523,
        }.get(n)
        rows = {}
        for k in group[0]:
            vals = np.array([r[k] for r in group])
            # Adding a constant keeps all signed errors positive without changing autocovariance.
            est = estimate(vals + 1)
            rows[k] = dict(
                ess=est["effective"],
                tau=est["correlation_time"] * width,
                half95=crit * vals.std(ddof=1) / np.sqrt(n) if crit else None,
                mean=vals.mean(),
                first=vals[0],
                last=vals[-1],
            )
        result[str(width / 5)] = dict(n=n, rows=rows)
    Path(name + "_confidence.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for width in ("0.2", "2.0", "5.0", "6.0"):
        if width in result:
            print(
                width,
                [
                    (k, round(v["ess"], 2), round(v["tau"], 2))
                    for k, v in result[width]["rows"].items()
                ],
            )


if __name__ == "__main__":
    assess(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
