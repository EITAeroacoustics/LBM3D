"""Compact diagnostic groups of 0.2 friction time, excluding restart samples."""

import sys
from pathlib import Path
import numpy as np
import channel_production as prod


def samples(name, begin):
    rows = []
    planes = []
    walls = []
    path = Path(name + ".log")
    with path.open() as stream:
        for line in stream:
            if line.startswith("PLANAR_PROFILE "):
                r = prod.fields(line)
                if int(r["step"]) <= begin:
                    continue
                if not line.endswith("\n"):
                    break
                planes.append([float(r[k]) for k in ("u", "v", "vv")])
            if line.startswith("PLANAR_WALL_ACTUAL "):
                if not line.endswith("\n"):
                    break
                r = prod.fields(line)
                walls.append([float(r[k]) for k in ("low_x", "high_x")])
    count = min(len(planes) // (96 * 24), len(walls) // 24)
    for i in range(count):
        values = np.asarray(planes[i * 2304 : (i + 1) * 2304]).reshape(24, 96, 3)
        low, high = np.mean(walls[i * 24 : (i + 1) * 24], axis=0)
        bulk = values[:, :, 0].mean()
        normal = (values[:, :, 2] - values[:, :, 1] ** 2).mean()
        rows.append(
            [
                begin / 12000 + (i + 1) / 5,
                bulk,
                100 * (bulk / (prod.stats.BULK_PLUS * 0.004) - 1),
                100 * ((low + high) / bulk**2 / prod.stats.CF - 1),
                low,
                high,
                normal,
                *[values[:, j, 0].mean() / 0.004 for j in (0, -1, 1, -2, 6, -7)],
            ]
        )
    return np.array(rows)


if __name__ == "__main__":
    name = sys.argv[1]
    values = samples(
        name,
        {"transition": 1200000, "formal": 1320000, "../holdout/window": 1080000}[name],
    )
    print(len(values))
    for i in range(0, len(values), 10):
        print(values[i : i + 10].mean(axis=0).round(7))
    if len(values) == 50:
        np.savetxt(
            Path(name).name + ".csv",
            values,
            delimiter=",",
            header="end,bulk,bulk_error_pct,cf_error_pct,low_x,high_x,normal_variance,low1,high1,low2,high2,low7,high7",
            comments="",
        )
