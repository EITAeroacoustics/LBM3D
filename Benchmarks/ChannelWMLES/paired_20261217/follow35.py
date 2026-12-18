"""Single preselected reverse follow-up. Leave the paired estimator unchanged."""

from pathlib import Path
import json
import numpy as np
import modes
from channel_production import fields, FIELDS


def frame(file):
    a = []
    with file.open() as stream:
        for line in stream:
            if line.startswith("PLANAR_PROFILE step=2450000 "):
                r = fields(line)
                if int(r["j"]) != len(a):
                    raise ValueError("plane order")
                a.append([float(r[k]) for k in FIELDS])
                if len(a) == 70:
                    return np.array(a)
    raise ValueError(file)


case = Path("reverse")
modes.run(case, 290)
gap = abs(frame(case / "t280.log") - frame(case / "t290.log")).max()
if not gap <= 1e-12:
    raise ValueError(gap)
prior = json.loads((case / "through280.json").read_text())
last = json.loads((case / "t290.json").read_text())
values = [100 * r["bulk_error"] for r in [*prior["windows"][-2:], last["full"]]]
scatter = np.ptp([b["bulk_error"] * 100 for b in last["blocks"]])
span = np.ptp(values)
change = values[-1] - values[-2]
with np.load(case / "t280.npz") as old, np.load(case / "t290.npz") as new:
    delta = (new["means"][:, :, 0] - old["means"][:, :, 0]).mean(axis=0)
    outer = delta[18:52].sum() / 70
    q = new["planes"][:, :, 0].mean(axis=1)
    predicted = (1.6e-5 - new["walls"][:, :2].mean(axis=1)) * 50
    err = abs(np.diff(q) - predicted).max()
    if err / (1.6e-5 * 50) > 0.01:
        raise ValueError(err)
result = dict(
    seam=gap,
    bulk_pp=values,
    span=span,
    change=change,
    scatter=scatter,
    investigate=bool(span > 0.5 or abs(change) > scatter),
    outer_delta_u=outer,
    momentum_change=q[-1] - q[0],
    predicted=predicted.sum(),
    gap=err,
    flags=last["flags"],
)
Path("followup.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(result)
