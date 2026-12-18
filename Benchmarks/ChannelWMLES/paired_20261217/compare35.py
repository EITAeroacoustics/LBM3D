"""Audit the full 10-time interval, layer-4 mode histories and last three subwindows."""

import json
import sys
from pathlib import Path
import numpy as np
from assess import config
from channel_face_budget import faces
from channel_production import summarize


def inspect(name, end):
    base = Path(name)
    r = json.loads((base / f"t{end}.json").read_text())
    data = json.loads((base / f"modes{end}.json").read_text())
    modes = {}
    for side in ("low", "high"):
        for field in ("rho", "u", "w"):
            for k in ("210", "209", "52"):
                records = [frame[field][k] for frame in data[side].values()]
                modes[f"{side}_{field}_{k}"] = {
                    m: [records[0][m], max(rec[m] for rec in records), records[-1][m]]
                    for m in ("rms", "fraction")
                }
    rate, dt, layer, ref, table = config(35)
    with np.load(base / f"t{end}.npz") as z:
        q = z["planes"]
        m = z["means"]
        w = z["walls"]
    closure = []
    for i in range(0, 50, 10):
        cv, _ = faces(q[i + 10] - q[i], w[i : i + 10].mean(axis=0), rate * 2)
        stats = summarize(
            table,
            0,
            rate * 2,
            dt,
            layer,
            m[i : i + 10].mean(axis=0)[None],
            w[i : i + 10].mean(axis=0)[None],
            q[[i, i + 10]].mean(axis=1),
            ref,
        )["full"]
        item = {}
        for j, side in enumerate(("low", "high")):
            b = stats[side]["rows"][3:18]
            budget = (cv[j, 3:18, 0] + cv[j, 4:19, 0]) / 2
            item[side] = dict(
                rms=float(
                    np.mean((budget - [a["lm_total_plus"] for a in b]) ** 2) ** 0.5
                ),
                gap=float(np.mean((budget - [a["total_plus"] for a in b]) ** 2) ** 0.5),
            )
        closure.append(item)
    x = [100 * a["bulk_error"] for a in r["blocks"]]
    result = dict(
        bulk=x,
        span_last_three=np.ptp(x[-3:]),
        modes=modes,
        cv=closure,
        flags=r["flags"],
    )
    print(name, end, np.round(x, 3), result["span_last_three"], r["flags"])
    for field in ("rho", "u", "w"):
        print(
            field,
            np.round(
                100
                * np.max(
                    [v["fraction"] for k, v in modes.items() if "_" + field + "_" in k],
                    axis=0,
                ),
                4,
            ),
        )
    return result


for arg in sys.argv[1:]:
    out = {case: inspect(case, int(arg)) for case in ("long", "reverse")}
    Path("pair" + arg + ".json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
