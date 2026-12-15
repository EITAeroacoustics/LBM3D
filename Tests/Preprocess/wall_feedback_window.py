"""Check last-substep production logs or reassemble all-fine validation windows."""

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


WINDOW = re.compile(
    r"LBM_IBM_WINDOW begin=(\d+) end=(\d+) fine_begin=(\d+) fine_end=(\d+) "
    r"parity=([01]) steps=(\d+) groups=(\d+) limited=(\d+) first=(\d+) "
    r"minimum=(\S+) requested_l1=(\S+) withheld_l1=(\S+)"
)


def check_row(row):
    groups, limited = row["groups"], row["limited"]
    minimum = row["minimum"]
    requested, withheld = row["requested"], row["withheld"]
    if not (
        0 <= limited <= groups
        and groups > 0
        and 0 < minimum <= 1
        and bool(limited) == (minimum < 1)
        and bool(limited) == bool(row["first"])
        and 0 <= withheld <= requested < math.inf
        and (limited or withheld == 0)
    ):
        raise ValueError(f"Invalid final wall correction: {row}")


def combine(rows):
    # Ratios of sums. A window with no requests has no defined loss fraction.
    rows = list(rows)
    total = {k: sum(r[k] for r in rows) for k in ("steps", "groups", "limited")}
    for k in ("requested", "withheld"):
        total[k] = math.fsum(r[k] for r in rows)
    total["minimum"] = min(r["minimum"] for r in rows)
    total["first"] = min((r["first"] for r in rows if r["first"]), default=0)
    check_row(total)
    total["limited_fraction"] = total["limited"] / total["groups"]
    total["withheld_fraction"] = (
        total["withheld"] / total["requested"] if total["requested"] else None
    )
    return total


def compare_totals(actual, reference):
    for key in ("steps", "groups", "limited", "first"):
        if actual[key] != reference[key]:
            raise AssertionError((key, actual, reference))
    for key in ("requested", "withheld", "minimum"):
        if not math.isclose(actual[key], reference[key], rel_tol=1e-11, abs_tol=1e-14):
            raise AssertionError((key, actual, reference))


def read_windows(paths, steps):
    """Reassemble one uninterrupted clock from consecutive completed segments."""
    previous, identity, roots = 0, None, None
    windows, loads, partitions = {}, {}, []
    for path in paths:
        text = path.read_text()
        (run,) = RUN.findall(text)
        (finish,) = DONE.findall(text)
        (case,) = re.findall(r"^WINDOW_CASE sha256=([a-f0-9]{64})$", text, re.M)
        (start,) = re.findall(
            r"^LBM_IBM_WINDOW_START coarse=(\d+) fine=(\d+) width=(\d+) loads=(\d+)$",
            text,
            re.M,
        )
        begin, fine, width, interval = map(int, start)
        stride = 1 << (int(run[3]) - 1)
        end = int(finish[0])
        current = (case, run[:2], run[3:], width)
        if identity is not None and current != identity:
            raise ValueError(f"Window identity mismatch at {path}")
        identity = current
        if (
            not width
            or stride < 2
            or begin != previous
            or end <= begin
            or begin * stride != fine
            or int(finish[2]) != end * stride
            or list(map(int, finish[3].split(",")))
            != [end << level for level in range(int(run[3]))]
        ):
            raise ValueError(f"Window clock mismatch at {path}")
        partitions.append(int(run[2]))
        load_rows = IBM_LOAD.findall(text)
        expected = (
            list(range((begin // interval + 1) * interval, end + 1, interval))
            if interval
            else []
        )
        if [int(t) for t, _, _ in load_rows] != expected:
            raise ValueError(f"Missing or unexpected body loads at {path}")
        for t, force, torque in load_rows:
            values = tuple(map(float, (force + "," + torque).split(",")))
            if len(values) != 6 or not all(map(math.isfinite, values)):
                raise ValueError(f"Invalid load at {path}")
            loads[int(t)] = values
        lines = [
            line for line in text.splitlines() if line.startswith("LBM_IBM_WINDOW ")
        ]
        index = 0
        while previous < end:
            aligned = previous // width * width
            stop = min(end, aligned + width)
            parts = windows.setdefault(aligned, [[], []])
            for parity in (0, 1):
                match = WINDOW.fullmatch(lines[index]) if index < len(lines) else None
                if not match:
                    raise ValueError(f"Missing or malformed window at {path}")
                index += 1
                a, b, lo, hi, p, count, groups, limited, first = map(
                    int, match.groups()[:9]
                )
                if (
                    (a, b, lo, hi, p)
                    != (previous, stop, previous * stride, stop * stride, parity)
                    or count != (hi - lo) // 2
                    or groups % count
                    or (first and (not lo < first <= hi or (first - 1) % 2 != parity))
                ):
                    raise ValueError(f"Invalid coverage at {path}: {match.group(0)}")
                if roots is not None and groups != roots * count:
                    raise ValueError("Root group count changed within a fixed layout")
                roots = groups // count
                minimum, requested, withheld = map(float, match.groups()[9:])
                row = dict(
                    steps=count,
                    groups=groups,
                    limited=limited,
                    first=first,
                    minimum=minimum,
                    requested=requested,
                    withheld=withheld,
                )
                check_row(row)
                parts[p].append(row)
            previous = stop
        if index != len(lines):
            raise ValueError(f"Duplicate or trailing window at {path}")
    if previous != steps or not windows:
        raise ValueError("Incomplete trajectory")
    records = [
        dict(
            begin=a,
            end=min(a + width, steps),
            parity=[combine(phase) for phase in parts],
        )
        for a, parts in windows.items()
    ]
    totals = combine(r for item in records for r in item["parity"])
    return dict(
        case=case,
        partitions=partitions,
        coarse_steps=steps,
        last_fine_substep_only=False,
        roots=roots,
        windows=records,
        totals=totals,
    ), loads


def compare_windows(actual, reference):
    result, loads = actual
    baseline, forces = reference
    if result["case"] != baseline["case"] or len(result["windows"]) != len(
        baseline["windows"]
    ):
        raise AssertionError("Cannot compare different cases or window lengths")
    compare_totals(result["totals"], baseline["totals"])
    for a, b in zip(result["windows"], baseline["windows"]):
        if (a["begin"], a["end"]) != (b["begin"], b["end"]):
            raise AssertionError((a, b))
        for x, y in zip(a["parity"], b["parity"]):
            compare_totals(x, y)
    for step, force in loads.items():
        if step not in forces or not same_loads([force], [forces[step]]):
            raise AssertionError(f"Body load mismatch at step {step}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument(
        "--all-fine",
        action="store_true",
        help="one trajectory, segments in chronological order",
    )
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    result = (
        read_windows(args.logs, args.steps)[0]
        if args.all_fine
        else compare(args.logs, args.steps)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
