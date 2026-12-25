"""Record matched coarse-step observations, without decimating the force signal."""

import csv
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
with (
    open("late.csv", "w", newline="") as out,
    open("paired.csv", "w", newline="") as paired,
):
    wr = csv.writer(out, lineterminator="\n")
    pairs = csv.writer(paired, lineterminator="\n")
    wr.writerow("grid step time cd_sp cd_pg ma_sp ma_pg rho_sp rho_pg".split())
    pairs.writerow("grid correlation mean_pg_minus_sp std_pg_minus_sp".split())
    for d in (48, 72, 96):
        rate = 5 * d // 4
        data = []
        for law in ("spalding", "pge"):
            with np.load(root / f"{law}-{d}-more.npz") as a:
                data.append(
                    (a["loads"][:, 0] / (0.005 * 36 * np.pi), a["max_ma"], a["min_rho"])
                )
        cd, ma, rho = map(np.array, zip(*data))
        diff = cd[1] - cd[0]
        pairs.writerow([d, np.corrcoef(cd)[0, 1], diff.mean(), diff.std()])
        for i in range(25 * rate):
            step = 50 * rate + i + 1
            wr.writerow([d, step, step / rate, *cd[:, i], *ma[:, i], *rho[:, i]])
