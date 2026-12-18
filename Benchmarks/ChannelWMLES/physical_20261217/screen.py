"""Run in the H32 log directory with ChannelWMLES on PYTHONPATH."""

import json
import numpy as np
from channel_production import fields, sampled_state, WALL


def read(path):
    profile = np.full((401, 64, 3), np.nan)
    shear = np.full((2, 400, 4), np.nan)
    metrics = {}
    min_density = float("inf")
    local = []
    for file in ["zero.log", path]:
        with open(file) as stream:
            for line in stream:
                tag = line.partition(" ")[0]
                if tag == "LBM_METRICS":
                    row = fields(line)
                    t = int(row["step"])
                    if t in metrics:
                        raise ValueError(t)
                    metrics[t] = sampled_state(row, 32)
                    min_density = min(min_density, float(row["min_rho"]))
                elif file == path and tag == "PLANAR_PROFILE":
                    row = fields(line)
                    t, j = int(row["step"]), int(row["j"])
                    if np.isfinite(profile[t, j, 0]):
                        raise ValueError((t, j))
                    profile[t, j] = [float(row[k]) for k in ("rho", "rho_u", "rho_w")]
                elif file == path and tag in (
                    "PLANAR_WALL_TARGET",
                    "PLANAR_WALL_ACTUAL",
                ):
                    row = fields(line)
                    i = int(tag.endswith("ACTUAL"))
                    t = int(row["begin"])
                    if int(row["end"]) != t + 1 or np.isfinite(shear[i, t, 0]):
                        raise ValueError(t)
                    shear[i, t] = [float(row[k]) for k in WALL]
                    if i:
                        local.append(
                            [float(row[k]) for k in ("max_abs_mass", "max_abs_error")]
                        )
    if set(metrics) != set(range(401)) or not all(
        np.isfinite(x).all() for x in (profile, shear, local)
    ):
        raise ValueError("coverage")
    health = np.array([metrics[t] for t in range(401)])
    if np.max(abs(profile[:, :, 0].mean(axis=1) - health[:, 2])) > 1e-12:
        raise ValueError("density")
    delta = np.diff(profile.sum(axis=1), axis=0)
    delta[:, 1] -= 2 * 0.004**2
    result = dict(
        steps=400,
        min_rho=min_density,
        max_ma=health[:, 0].max(),
        min_f=health[:, 1].min(),
        density_drift=max(abs(health[:, 2] - health[0, 2])),
        local_max=np.max(local, axis=0).tolist(),
    )
    for name, w in zip(("target", "actual"), shear, strict=True):
        r = delta.copy()
        r[:, 1:] += w.reshape(400, 2, 2).sum(axis=2)
        total = w[:, :2].mean(axis=1)
        np.savetxt(
            name + ".csv",
            np.column_stack((np.arange(1, 401), w, r)),
            delimiter=",",
            header="end,low_x,high_x,low_z,high_z,mass,x,z",
            comments="",
            fmt="%.17g",
        )
        result[name] = dict(
            mean=w.mean(axis=0).tolist(),
            max_abs=abs(r).max(axis=0).tolist(),
            sparse_relative=[total[k::100].mean() / total.mean() - 1 for k in (0, 99)],
        )
        result[name]["normalized"] = (r.sum(axis=0)[1:] / (400 * 2 * 0.004**2)).tolist()
        if (
            abs(r).max() >= 5e-8
            or max(abs(np.array(result[name]["normalized"]))) > 0.01
        ):
            raise ValueError(result)
    return result


if __name__ == "__main__":
    print(json.dumps(read("run.log"), indent=2))
