"""Lightweight flow check on complete 2-time intervals only."""

from pathlib import Path
import numpy as np
import sys
from channel_high_re_repeat import DNS
from channel_production import fields

for name in ("long", "reverse"):
    values = []
    end = int(sys.argv[1])
    with (Path(name) / f"t{end}.log").open() as src:
        for line in src:
            if line.startswith("PLANAR_PROFILE ") and line.endswith("\n"):
                r = fields(line)
                if int(r["step"]) > (end - 10) * 8750:
                    values.append(float(r["u"]))
    size = 70 * 140
    count = len(values) // size
    if count:
        print(
            name,
            count,
            (
                np.array(values[: count * size]).reshape(count, size).mean(axis=1)
                / (DNS.bulk_plus * 0.004)
                - 1
            )
            * 100,
        )
