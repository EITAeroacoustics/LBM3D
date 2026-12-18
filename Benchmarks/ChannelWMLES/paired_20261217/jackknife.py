"""Leave contiguous blocks out, recomputing the nonlinear profiles from raw moments."""

import sys
import json
from pathlib import Path
import numpy as np
from assess import config
import channel_production as p


def metrics(m, w, layer, ref, table):
    a = m.mean(axis=0)
    stress = w.mean(axis=0)
    bulk = a[:, 0].mean()
    r = dict(
        bulk=bulk / (ref.bulk_plus * 0.004) - 1,
        cf=stress[:2].sum() / bulk**2 / ref.cf - 1,
    )
    for i, k in enumerate(("low", "high")):
        side = p.stress.side(
            a[:, :12], table, layer, 1 - 2 * i, bulk_plus=ref.bulk_plus, name=ref.name
        )
        r[k + "_cf"] = 2 * stress[i] / bulk**2 / ref.cf - 1
        r[k + "_u"] = side["velocity_rms"]
        r[k + "_stress"] = side[ref.name + "_stress_rms"]
    return r


def bounds(names, h):
    _, _, layer, ref, table = config(h)
    raw = [np.load(n + ".npz") for n in names]
    m, w = [np.concatenate([r[k] for r in raw]) for k in ("means", "walls")]
    full = metrics(m, w, layer, ref, table)
    result = {"full": full}
    for count, t in (
        (5, 2.77645),
        (6, 2.57059),
        (8, 2.36463),
        (10, 2.26216),
        (15, 2.14479),
        (20, 2.09303),
        (25, 2.06390),
        (30, 2.04523),
        (7, 2.446912),
        (9, 2.306004),
        (12, 2.200985),
        (14, 2.160369),
        (16, 2.131450),
        (18, 2.109816),
        (35, 2.032245),
        (40, 2.022691),
        (45, 2.015368),
        (50, 2.009575),
    ):
        if len(m) % count or len(m) // count < 10:
            continue
        estimates = []
        for i in range(count):
            keep = np.arange(len(m)) // (len(m) // count) != i
            estimates.append(metrics(m[keep], w[keep], layer, ref, table))
        result[str(count)] = dict(
            width=len(m) / count / 5,
            half95={
                k: float(t * np.std([r[k] for r in estimates]) * np.sqrt(count - 1))
                for k in full
            },
        )
    return result


if __name__ == "__main__":
    result = bounds(sys.argv[3:], int(sys.argv[2]))
    print(result["5"])
    Path(sys.argv[1] + "_jackknife.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
