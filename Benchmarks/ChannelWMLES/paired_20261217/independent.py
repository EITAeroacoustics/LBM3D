"""Check delete-block widths against the project's independent blocking implementation."""

from pathlib import Path
import sys
import json
import numpy as np
from channel_uncertainty import blocking
from jackknife import metrics
from assess import config

name, h, *names = sys.argv[1:]
h = int(h)
_, _, layer, ref, table = config(h)
data = []
for run in names:
    with np.load(run + ".npz") as z:
        data.append(np.column_stack((z["means"].reshape(50, -1), z["walls"])))
samples = np.vstack(data)


def measure(values):
    return metrics(
        values[:-4].reshape(1, 2 * h, -1), values[-4:][None], layer, ref, table
    )


expected = json.loads(Path(name + "_jackknife.json").read_text())
errors = {}
for size in (5, 10, 15, 25, 30):
    if str(size) not in expected:
        continue
    actual = blocking(samples, len(samples) // size, measure)
    for k, row in actual["metrics"].items():
        half = expected[str(size)]["half95"][k]
        if not np.isclose(
            row["conditional_half_width"], half, rtol=0.00025, atol=1e-12
        ):
            raise ValueError((size, k, row, half))
    errors[size] = actual
Path(name + "_crosscheck.json").write_text(json.dumps(errors, indent=2) + "\n")
