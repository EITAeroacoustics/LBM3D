"""Reconstruct fixed windows from 0.2 friction-time blocks, excluding restart samples."""

import json
import sys
from pathlib import Path
import numpy as np
import channel_production as p
from channel_stop import estimate
from channel_high_re_repeat import DNS, high
from channel_face_budget import faces


def config(h):
    if h == 48:
        return 12000, 100, 7, p.Reference(), p.stress.reference(Path("../v31"))
    if h == 35:
        return 8750, 125, 4, DNS, high.reference(Path("../v32"))
    raise ValueError(h)


def collect(name, h, begin):
    rate, interval, layer, ref, _ = config(h)
    log = Path(name + ".log")
    health = []
    with log.open() as src:
        for line in src:
            if line.startswith("LBM_METRICS "):
                r = p.fields(line)
                if int(r["step"]) != begin * rate + (len(health) + 1) * interval:
                    raise ValueError("cadence")
                health.append(
                    (*p.sampled_state(r, h, domain=ref.domain), float(r["min_rho"]))
                )
            if (
                line.startswith("SPALDING ")
                and p.fields(line)["reflection"] != "shifted_centered"
            ):
                raise ValueError("reflection")
    if len(health) != rate * 10 // interval:
        raise ValueError("count")
    actual, m, w, q = p.reduce_planes(
        [log], begin * rate, (begin + 10) * rate, interval, 50, reference=ref
    )
    if layer != actual or m.shape != (50, 2 * h, 16):
        raise ValueError("layout")
    ma, f, rho, rmin = np.array(health).T
    np.savez_compressed(name + ".npz", means=m, walls=w, planes=q)
    return dict(
        samples=len(ma),
        max_ma=ma.max(),
        min_f=f.min(),
        min_rho=rmin.min(),
        density_drift=max(abs(rho - 1)),
    )


def summarize(names, h, begin):
    rate, interval, layer, ref, table = config(h)
    groups = []
    for name in names:
        with np.load(name + ".npz") as z:
            groups.append([z[k] for k in ("means", "walls", "planes")])
    for left, right in zip(groups, groups[1:]):
        if np.max(abs(left[2][-1] - right[2][0])) > 1e-12:
            raise ValueError("endpoint")
    m, w, q = [
        np.concatenate([g[i][1 if i == 2 and j else 0 :] for j, g in enumerate(groups)])
        for i in range(3)
    ]
    n = len(m)

    def stats(start, end):
        return p.summarize(
            table,
            (begin + start // 5) * rate,
            (begin + end // 5) * rate,
            interval,
            layer,
            m[start:end].reshape(-1, 10, 2 * h, 16).mean(axis=1),
            w[start:end].reshape(-1, 10, 4).mean(axis=1),
            q[start : end + 1 : 10].mean(axis=1),
            ref,
        )

    def row(r):
        out = {k: r[k] for k in ("bulk_error", "cf_error", "balance", "balance_z")}
        for i, s in enumerate(("low", "high")):
            out[s + "_cf"] = 2 * r["wall"][i] / r["bulk"] ** 2 / ref.cf - 1
            out[s + "_u"] = r[s]["velocity_rms"]
            out[s + "_shear"] = r[s][ref.name + "_stress_rms"]
        return out

    main = stats(0, n)
    blocks = [row(r) for r in main["windows"]]
    windows = [row(stats(i, i + 50)["full"]) for i in range(0, n, 50)]
    full = row(main["full"])
    limits = [0.05, 0.1, 0.01, 0.01, 0.1, 0.05, 0.1, 0.1, 0.05, 0.1]
    flags = {
        k: max(abs(r[k]) for r in [full, *windows, *blocks])
        for k, v in zip(full, limits, strict=True)
        if any(abs(r[k]) > v for r in [full, *windows, *blocks])
    }

    def correlation(i):
        u = m[i:, :, 0].mean(axis=1)
        return {
            k: estimate(v)
            for k, v in dict(
                bulk=u, cf=w[i:, :2].sum(axis=1) / u**2, low=w[i:, 0], high=w[i:, 1]
            ).items()
        }

    # Fixed 2-time blocks. Student-t bounds only conditional on independence.
    t = {
        5: 2.77645,
        10: 2.26216,
        15: 2.14479,
        20: 2.09302,
        25: 2.0639,
        30: 2.04523,
        35: 2.032245,
        40: 2.022691,
        45: 2.015368,
        50: 2.009575,
    }
    half = {
        k: float(
            t[len(blocks)]
            * np.std([r[k] for r in blocks], ddof=1)
            / np.sqrt(len(blocks))
        )
        for k in full
    }
    drift = []
    for j in range(2, len(windows)):
        x = np.array([r["bulk_error"] * 100 for r in windows[j - 2 : j + 1]])
        scatter = np.ptp([r["bulk_error"] * 100 for r in blocks[5 * j : 5 * j + 5]])
        drift.append(
            dict(
                end=begin + 10 * (j + 1),
                span=np.ptp(x),
                change=x[-1] - x[-2],
                scatter=scatter,
                investigate=bool(np.ptp(x) > 0.5 or abs(x[-1] - x[-2]) > scatter),
            )
        )
    mismatch = []
    for j in range(0, n, 10):
        _, err = faces(q[j + 10] - q[j], w[j : j + 10].mean(axis=0), rate * 2)
        mismatch.append(err / 2)
    return dict(
        begin=begin,
        end=begin + n // 5,
        full=full,
        windows=windows,
        blocks=blocks,
        flags=flags,
        drift=drift,
        conditional_half95=half,
        starts={
            str(begin + i // 5): dict(
                correlation=correlation(i), metrics=row(stats(i, n)["full"])
            )
            for i in sorted(set([0, 10, 20] + list(range(50, n, 50))))
        },
        cv_closure=max(mismatch),
        profile=main["full"],
    )


if __name__ == "__main__":
    name, h, begin, *names = sys.argv[1:]
    h, begin = int(h), int(begin)
    if not names:
        health = collect(name, h, begin)
        names = [name]
    else:
        health = None
    data = summarize(names, h, begin)
    data["health"] = health
    Path(name + ".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for key in ("health", "flags", "full", "drift"):
        print(key, data[key])
