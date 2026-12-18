"""Validate compact evidence and summarize the observed bounds for reporting."""

import json
import sys
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(Path(p + ".json").read_text())


end = int(sys.argv[1])
data = read(f"summary{end}")
weights = read(f"weights{end}")
for case, row in data.items():
    if row["flags"] or row["health"]["count"] != (end - 180) * 70:
        raise ValueError(case)
    details = read(f"{case}/through{end}")
    for t in range(190, end + 1, 10):
        base = f"{case}/t{t}"
        s = read(base)
        if s["begin"] != t - 10 or s["end"] != t:
            raise ValueError(base)
        with np.load(base + ".npz") as f:
            if (
                f["means"].shape != (50, 70, 16)
                or f["walls"].shape != (50, 4)
                or f["planes"].shape != (51, 70, 2)
            ):
                raise ValueError(base)
            if not all(np.isfinite(f[k]).all() for k in f):
                raise ValueError(base)
        for k, v in details["windows"][(t - 190) // 10].items():
            if abs(v - s["full"][k]) > 1e-12:
                raise ValueError((base, k))
    print(case, row["health"], row["sampled_modes"])
    print("min margin", min(v["remaining"] for v in row["bounds"].values()))
    for k, v in weights[case].items():
        print(
            k,
            [
                round(100 * v[i], 4)
                for i in ("bulk", "cf_min", "cf_max", "velocity_rms", "stress_rms")
            ],
            v["balance"],
        )
    print("max closure", max(abs(x["max_gap"]) for x in row["diagnostics"]))
    print(
        "max seam",
        max(max(read(f"seam{t}")[case].values()) for t in range(200, end + 1, 10)),
    )
    print(
        "starts",
        [
            (k, round(v["metrics"]["bulk_error"] * 100, 3))
            for k, v in details["starts"].items()
        ],
    )
