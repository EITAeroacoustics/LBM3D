"""Verify all 16 plane fields at restarts including both mature production sources."""

from pathlib import Path
import json
import sys
import numpy as np
from channel_production import fields, FIELDS


def read(log, t):
    rows = []
    with log.open() as src:
        for line in src:
            if line.startswith(f"PLANAR_PROFILE step={t} "):
                row = fields(line)
                if int(row["j"]) != len(rows):
                    raise ValueError("order")
                rows.append([float(row[k]) for k in FIELDS])
                if len(rows) == 70:
                    return np.array(rows)
    raise ValueError(log)


end = int(sys.argv[1])
data = {}
for name in ("long", "reverse"):
    t = (end - 10) * 8750
    prev = (Path("../v32") if end == 150 else Path(".")) / name / f"t{end - 10}.log"
    err = float(np.max(abs(read(prev, t) - read(Path(name) / f"t{end}.log", t))))
    if not err <= 1e-12:
        raise ValueError((name, err))
    data[name] = err
print(json.dumps(data, indent=2))
