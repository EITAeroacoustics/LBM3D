"""Read archived SI checkpoints and compare AA slices."""

import numpy as np


def _slots(folder, ranks, steps):
    """Independently require both complete valid regions, in global x order."""
    result = {}
    width = 48 // ranks
    for step in steps:
        for lo in range(0, 48, width):
            path = folder / f"slots-{step}-{lo}.txt"
            rows = [
                list(map(int, line.split())) for line in path.read_text().splitlines()
            ]
            if len(rows) != width:
                raise ValueError(f"{path}: missing AA planes")
            for i, row in enumerate(rows, lo):
                if (
                    len(row) != 3
                    or row[0] != i
                    or not all(0 <= v < 2**64 for v in row[1:])
                ):
                    raise ValueError(f"{path}: invalid AA slot digest")
                result[f"{step}-{i}"] = row[1:]
        fixed, moving = zip(*(result[f"{step}-{i}"] for i in range(48)))
        if fixed == moving or min(len(set(fixed)), len(set(moving))) < 2:
            raise ValueError("Degenerate D24 raw slot digests")
    return result


def _history(text, state, first, ranks):
    line = (state / "Complete").read_text().splitlines()[0]
    records = [row for row in text.splitlines() if row.startswith("SI_RESTORED ")]
    if (
        len(line.split()) != 21
        or int(line.split()[0]) != first
        or records != ["SI_RESTORED " + line] * ranks
    ):
        raise ValueError("Missing or mismatched SI history before advancement")


def _compare(reference, segment, first, last):
    physical, slots, pressures, loads, budget = segment
    full, raw, trace, wall, totals = reference
    for name, expected, actual in (
        ("arrival", full, physical),
        ("valid AA", raw, slots),
    ):
        for key, value in actual.items():
            if expected.get(key) != value:
                raise ValueError(f"{name} mismatch at {key}")
    if not np.array_equal(pressures, trace[first : last + 1]):
        raise ValueError("Pressure trace mismatch at restart")
    # A stopped prefix can have one extra wall record at its own final step.
    common = loads[np.isin(loads[:, 0], wall[:, 0])]
    target = wall[(wall[:, 0] > first) & (wall[:, 0] <= last)]
    if common.shape != target.shape or not np.allclose(
        common, target, rtol=0, atol=1e-11
    ):
        raise ValueError("Wall load mismatch at restart")
    if last == len(trace) - 1 and not np.array_equal(budget, totals):
        raise ValueError("Cumulative conservation mismatch at restart")


def _schedule(spin, two_turns):
    if two_turns:
        if abs(spin) != 0.001:
            raise ValueError("Two-turn D24 control requires |spin|=0.001")
        # The first whole revolution lies strictly between these two steps.
        return 6283, 12568
    return 31, 65


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
