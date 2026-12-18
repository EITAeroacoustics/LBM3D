"""Compare unmodified MKM metrics and a separate momentum-budget diagnostic."""

import json
import sys
from pathlib import Path
import numpy as np
from channel_face_budget import faces
from review import prod, measure, DNS


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def report(name):
    raw = json.loads(Path(name + ".json").read_text())
    table = prod.stress.reference(DNS)
    output = {}
    with np.load(name + ".npz") as data:
        means, walls, planes = (data[k] for k in ("means", "walls", "planes"))
        for start, end in [(i, i + 10) for i in range(0, 50, 10)] + [
            (0, 50),
            (10, 50),
            (20, 50),
        ]:
            steps = (end - start) * 2400
            wall = walls[start:end].mean(axis=0)
            profile = means[start:end].mean(axis=0)
            flow, closure = faces(planes[end] - planes[start], wall, steps)
            begin = raw["stats"]["begin"] + 2400 * start
            both = prod.summarize(
                table,
                begin,
                begin + steps,
                100,
                7,
                profile[None],
                wall[None],
                planes[[start, end]].mean(axis=1),
                prod.Reference(),
            )["full"]
            item = {"closure": closure, "metrics": measure(both)}
            for i, side in enumerate(("low", "high")):
                rows = both[side]["rows"]
                stress = np.array([r["total_plus"] for r in rows[6:24]])
                dns = np.array([r["mkm_total_plus"] for r in rows[6:24]])
                cv = (flow[i, 6:24, 0] + flow[i, 7:25, 0]) * 0.5
                item[side] = dict(
                    moment_vs_dns=rms(stress - dns),
                    budget_vs_dns=rms(cv - dns),
                    moment_vs_budget=rms(stress - cv),
                    near=[
                        {
                            key: rows[j][key]
                            for key in (
                                "y",
                                "u_plus",
                                "mkm_u_plus",
                                "delta_u_plus",
                                "molecular_plus",
                                "sgs_plus",
                                "uv_plus",
                                "total_plus",
                            )
                        }
                        for j in (0, 1, 6)
                    ],
                )
                if abs(rms(stress - dns) - both[side]["mkm_stress_rms"]) > 1e-12:
                    raise ValueError(side)
            output[f"{begin // 12000}-{(begin + steps) // 12000}"] = item
    return output


if __name__ == "__main__":
    name = sys.argv[1]
    output = report(name)
    Path(name + "_profiles.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    for k, item in output.items():
        print(
            k,
            *[
                round(100 * item[side][metric], 3)
                for side in ("low", "high")
                for metric in ("moment_vs_dns", "budget_vs_dns", "moment_vs_budget")
            ],
        )
