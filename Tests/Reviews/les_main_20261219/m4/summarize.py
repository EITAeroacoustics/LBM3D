"""Summarize the three alternating repeats. Keep longer checks separate."""

from pathlib import Path
from statistics import median
import sys
import re

from measure import CASES


def resources(folder, n):
    rows = []
    kernels = []
    for rank in range(n):
        first, *detail = (folder / f"trace-{rank}.txt").read_text().splitlines()
        rows.append([int(v) for v in first.split()])
        for line in detail:
            reg, local, calls, threads, symbol = line.split()
            if symbol == "unknown":
                raise ValueError(folder)
            kernels.append((int(reg), int(local), int(calls), int(threads), symbol))
    device, s, r, ns, nr, cs, cr, na, nred, red, bc = zip(*rows)
    if (
        sum(s) != sum(r)
        or sum(ns) != sum(nr)
        or sum(cs) != sum(cr)
        or any(nred + red + bc)
    ):
        raise ValueError(rows)
    arena = [
        int(x)
        for x in re.findall(
            r" arena_reserved_bytes=(\d+)", (folder / "stdout").read_text()
        )
    ]
    return [
        max(k[0] for k in kernels),
        max(k[1] for k in kernels),
        max(device),
        max(arena),
        sum(s) // 4,
        sum(cs) // 4,
        sum(ns) // 4,
        max(na) // 4,
        sum(k[2] for k in kernels) // 4,
    ]


def report(data):
    print(
        "case ranks build width ms1 ms2 ms3 median_ms delta_pct regs local_B device_B arena_B p2p_B alltoall_B sends a2a_per_rank launches"
    )
    for name, (ref, width) in CASES.items():
        for n in (1, 2):
            for start in [0, 3] if name in ("stl", "les") and n == 2 else [0]:
                for key in (ref, "clean"):
                    prefix = f"{name}-{key}-{n}-"
                    steps = []
                    for i in range(start, start + 3):
                        job = data / (prefix + str(i))
                        timers = [
                            [
                                float(x)
                                for x in (job / f"timer-{rank}.txt").read_text().split()
                            ]
                            for rank in range(n)
                        ]
                        if not all(len(t) == 5 and min(t) > 0 for t in timers):
                            raise ValueError(job)
                        steps.append(median(max(w) for w in zip(*timers)))
                    ms = median(steps)
                    if key == ref:
                        baseline = ms
                    print(
                        name,
                        n,
                        key,
                        width * (4 if start else 1),
                        *(f"{t:.6f}" for t in steps + [ms]),
                        f"{(ms / baseline - 1) * 100:+.2f}",
                        *resources(data / (prefix + "trace"), n),
                    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
