"""Summarize both independent production trajectories without pooling them."""

from pathlib import Path
import json
import sys
import numpy as np
from channel_production import stats
from channel_high_re_repeat import DNS


def read(name):
    return json.loads(Path(name + ".json").read_text())


def review(case, end):
    name = f"{case}/through{end}"
    pooled = read(name)
    conf = read(name + "_confidence")
    jk = read(name + "_jackknife")
    health = [read(f"{case}/t{t}")["health"] for t in range(190, end + 1, 10)]
    bounds = {}
    for key, value in jk["full"].items():
        half = max(row["half95"][key] for n, row in jk.items() if n != "full")
        limit = 0.05 if key == "bulk" or key.endswith("_u") else 0.10
        bounds[key] = dict(
            value=value, half95=half, remaining=limit - abs(value) - half
        )
    blocks = {}
    for width, row in conf.items():
        items = row["rows"]
        least = min(items, key=lambda k: items[k]["ess"])
        blocks[width] = dict(
            count=row["n"],
            least=least,
            ess=items[least]["ess"],
            max_tau=max(x["tau"] for x in items.values()),
        )
    diagnostics = []
    previous = None
    for t in range(190, end + 1, 10):
        z = np.load(f"{case}/t{t}.npz")
        q = z["planes"][:, :, 0].mean(axis=1)
        loss = z["walls"][:, :2].mean(axis=1)
        u = z["means"][:, :, 0].mean(axis=0)
        change = None
        if previous is not None:
            local = (u - previous) * 100 / (DNS.bulk_plus * stats.FRICTION)
            j = np.minimum(np.arange(70), np.arange(69, -1, -1))
            change = dict(
                total=local.mean(),
                below_L4=local[j < 3].sum() / 70,
                L4_to_half=local[(j >= 3) & (j <= 17)].sum() / 70,
                outer=local[j > 17].sum() / 70,
            )
        expected = (1750 / 35) * (stats.DRIVE - loss)
        if max(abs(np.diff(q) - expected)) / (stats.DRIVE * 50) > 0.01:
            raise ValueError(t)
        diagnostics.append(
            dict(
                end=t,
                change=change,
                momentum=q[-1] - q[0],
                predicted=expected.sum(),
                max_gap=max(abs(np.diff(q) - expected)),
            )
        )
        previous = u
    worst = {k: max(abs(r[k]) for r in pooled["blocks"]) for k in pooled["full"]}
    modes = {
        k: max(
            read(f"{case}/modes{t}")[side][str(step)][k][wave]["fraction"]
            for t in range(190, end + 1, 10)
            for side in ("low", "high")
            for step in range((t - 10) * 8750, t * 8750 + 1, 17500)
            for wave in ("210", "209", "52")
        )
        for k in ("rho", "u", "w")
    }
    return dict(
        bounds=bounds,
        blocks=blocks,
        drift=pooled["drift"],
        health=dict(
            count=sum(x["samples"] for x in health),
            max_ma=max(x["max_ma"] for x in health),
            min_f=min(x["min_f"] for x in health),
            min_rho=min(x["min_rho"] for x in health),
        ),
        flags=pooled["flags"],
        worst=worst,
        diagnostics=diagnostics,
        sampled_modes=modes,
    )


if __name__ == "__main__":
    end = int(sys.argv[1])
    data = {case: review(case, end) for case in ("long", "reverse")}
    for case, d in data.items():
        print(case, d["flags"], d["drift"][-1:] or "short")
        print(
            "blocks",
            [
                (k, v["least"], round(v["ess"], 2), round(v["max_tau"], 2))
                for k, v in d["blocks"].items()
                if k in ("0.2", "4.0", "5.0", "6.0")
            ],
        )
    Path(f"summary{end}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
