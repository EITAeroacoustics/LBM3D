"""Match exact checkpoint hashes and the available momentum and plane endpoints."""

from pathlib import Path
import json
import sys
import numpy as np
from channel_production import fields, FIELDS


def extract(path, t):
    data = []
    with path.open() as f:
        for line in f:
            if line.startswith(f"PLANAR_PROFILE step={t} "):
                row = fields(line)
                if int(row["j"]) != len(data):
                    raise ValueError(path)
                data.append([float(row[k]) for k in FIELDS])
                if len(data) == 70:
                    return np.array(data)
    raise ValueError(path)


end = int(sys.argv[1])
report = {}
for name in ("long", "reverse"):
    folder = Path(name)
    old = folder / f"t{end - 10}"
    new = folder / f"t{end}"
    step = (end - 10) * 8750
    first = extract(new.with_suffix(".log"), step)
    with np.load(old.with_suffix(".npz")) as z:
        delta = np.max(abs(first[:, 12:14] - z["planes"][-1]))
    if not delta <= 1e-12:
        raise ValueError(delta)
    report[name] = {"momentum": delta}
    if end > 200:
        full = np.max(abs(first - extract(old.with_suffix(".log"), step)))
        if not full <= 1e-12:
            raise ValueError(full)
        report[name]["all"] = full
    data = json.loads(new.with_suffix(".json").read_text())
    if data["flags"]:
        raise ValueError(data["flags"])
print(json.dumps(report, indent=2))
