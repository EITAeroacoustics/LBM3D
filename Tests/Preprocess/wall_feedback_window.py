"""Compare EB2 production logs sampled at every coarse step across partitions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from sphere_test_common import (  # noqa: E402
    ARENA,
    DONE,
    IBM_LOAD,
    RUN,
    parse_loads,
    same_loads,
)

LIMIT = re.compile(
    r"^LBM_IBM_WALL_LIMIT step=(\d+) fine_step=(\d+) groups=(\d+) "
    r"limited=(\d+) requested_l1=(\S+) withheld_l1=(\S+)$",
    re.M,
)


def read(path, steps):
    text = path.read_text()
    (run,) = RUN.findall(text)
    (end,) = DONE.findall(text)
    stride = 1 << (int(run[3]) - 1)
    if int(end[0]) != steps or int(end[2]) != steps * stride:
        raise ValueError(f"Unexpected step window in {path}")
    loads = parse_loads(text, IBM_LOAD, steps)
    records = LIMIT.findall(text)
    if len(records) != steps:
        raise ValueError(f"Missing limit samples in {path}")
    limits = []
    for index, row in enumerate(records, 1):
        step, fine, groups, limited = map(int, row[:4])
        requested, withheld = map(float, row[4:])
        if (
            step != index
            or fine != stride * step
            or groups != int(records[0][2])
            or groups <= 0
            or not 0 <= limited <= groups
            or not 0 <= withheld <= requested < math.inf
        ):
            raise ValueError(f"Invalid limit sample in {path}: {row}")
        limits.append((groups, limited, requested, withheld))
    (sampling,) = re.findall(r"^LBM_IBM_WALL_SAMPLING (.+)$", text, re.M)
    stats = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", sampling)}
    (peak,) = [int(hi) for kind, _, hi in ARENA.findall(text) if kind == "used"]
    return run, loads, limits, dict(sampling=stats, arena_max_mb=peak)


def compare(paths, steps):
    if steps < 1 or len(paths) < 2:
        raise ValueError("Need a positive window and at least two rank counts")
    run, loads, limits, stats = read(paths[0], steps)
    partitions = {run[2]: stats}
    worst = 0.0
    for path in paths[1:]:
        other, forces, values, stats = read(path, steps)
        if other[2] in partitions or other[:2] + other[3:] != run[:2] + run[3:]:
            raise ValueError(f"Unexpected partition or grid in {path}")
        partitions[other[2]] = stats
        if not same_loads(forces, loads):
            raise AssertionError(f"Force or torque mismatch in {path}")
        worst = max(
            worst, max(abs(a - b) for x, y in zip(forces, loads) for a, b in zip(x, y))
        )
        for i, (a, b) in enumerate(zip(limits, values), 1):
            if a[:2] != b[:2] or not all(
                math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-14)
                for x, y in zip(a[2:], b[2:])
            ):
                raise AssertionError((path, i, a, b))
    groups, limited, requested, withheld = zip(*limits)
    total = math.fsum(requested)
    return dict(
        coarse_steps=steps,
        last_fine_substep_only=True,
        groups=groups[0],
        limited_samples=sum(n > 0 for n in limited),
        peak_limited_groups=max(limited),
        limited_group_fraction=sum(limited) / sum(groups),
        withheld_fraction=math.fsum(withheld) / total if total else None,
        max_abs_load_difference=worst,
        first_load=loads[0],
        final_load=loads[-1],
        partitions=partitions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.logs, args.steps), indent=2))
