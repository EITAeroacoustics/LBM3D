"""Recheck completed data at matching timestamps and reproduce the monitor issue."""

import json
from pathlib import Path
import numpy as np
from watch import audit, fields

results = {}
for key in ("long", "reverse"):
    d = Path(key)
    with (d / "t150.log").open() as stream:
        worst = audit(stream, 35)

    def frames(log):
        data = {}
        for line in log.open():
            if line.startswith("PLANAR_PROFILE "):
                r = fields(line)
                t = int(r["step"])
                if t > 1312750:
                    break
                data.setdefault(t, []).append([float(r[k]) for k in ("rho_u", "rho_w")])
            elif line.startswith("PLANAR_WALL_ACTUAL "):
                r = fields(line)
                if int(r["end"]) == 1312625:
                    impulse = 125 * np.array(
                        [
                            sum(float(r[s + "_" + k]) for s in ("low", "high"))
                            for k in ("x", "z")
                        ]
                    )
        return np.array(list(data.values())), impulse

    a, w = frames(d / "monitor-stop.log")
    b, v = frames(d / "t160.log")
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    np.testing.assert_allclose(w, v, atol=1e-12, rtol=0)
    change = (a.sum(axis=1) - a[0].sum(axis=0) + w) / 0.004 - [1, 0]
    results[key] = dict(
        worst150=worst,
        frame_delta=float(abs(a - b).max()),
        impulse_delta=float(abs(w - v).max()),
        matched=change[1].tolist(),
        mismatched=change[2].tolist(),
    )
for name in [
    "../w21h/transition",
    "../w21h/formal",
    "h130",
    "h140",
    "h150",
    "h160",
    "h170",
]:
    with np.load(name + ".npz") as z:
        q = z["planes"].sum(axis=1)
        w = z["walls"].reshape(-1, 2, 2).sum(axis=2)
    residual = (np.diff(q, axis=0) / 2400 + w) / 3.2e-5 - [1, 0]
    if abs(residual).max() > 0.01:
        raise ValueError(name)
    results[name] = abs(residual).max()
print(json.dumps(results, indent=2))
