"""Preserve block-integrated profile moments and endpoints for later analysis."""

from pathlib import Path
import sys
import json
import numpy as np
from channel_reuse import archive
from review import prod

name = sys.argv[1]
begin = {"transition": 1200000, "formal": 1320000}[name]
end = begin + 120000
log = Path(name + ".log")
report = json.loads(Path(name + ".json").read_text())
state = archive(Path(f"{name}_{end}"), end, 48)
layer, means, walls, planes = prod.reduce_planes([log], begin, end, 100, 50)
old = {"transition": Path("../holdout/window.log"), "formal": Path("transition.log")}[
    name
]


def boundary(path, t):
    frame = []
    with path.open() as stream:
        for line in stream:
            if line.startswith(f"PLANAR_PROFILE step={t} "):
                r = prod.fields(line)
                if int(r["j"]) != len(frame):
                    raise ValueError(t)
                frame.append([float(r[k]) for k in prod.FIELDS])
                if len(frame) == 96:
                    return np.array(frame)
    raise ValueError(path)


delta = np.max(abs(boundary(old, begin) - boundary(log, begin)))
if delta > 1e-12:
    raise ValueError(delta)
dest = Path(name + ".npz")
np.savez_compressed(dest, means=means, walls=walls, planes=planes)
table = prod.stress.reference(Path("../v31"))
with np.load(dest) as data:
    stats = prod.summarize(
        table,
        begin,
        end,
        100,
        layer,
        data["means"].reshape(5, 10, 96, 16).mean(axis=1),
        data["walls"].reshape(5, 10, 4).mean(axis=1),
        data["planes"].mean(axis=1)[::10],
        prod.Reference(),
    )
    if json.loads(json.dumps(stats)) != report["stats"]:
        raise ValueError("round trip")
Path(name + "_state.json").write_text(
    json.dumps(
        dict(archive=state, boundary_error=delta, fields=prod.FIELDS, wall=prod.WALL),
        indent=2,
    )
    + "\n"
)
print(name, state, delta)
