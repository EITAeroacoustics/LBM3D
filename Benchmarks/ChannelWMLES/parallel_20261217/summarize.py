"""Check elapsed times, AA agreement, MPI volumes and two-wall force."""

from collections import Counter
import json
from pathlib import Path
import statistics
import math


def read(name):
    return json.loads(Path(name + ".json").read_text())


def lines(key):
    return Path(key + ".log").read_text().splitlines()


result = {}
for case, data in read("matrix").items():
    if len(data["edge1"]) != 10 or not data["edge1"] == data["edge2"] == data["full"]:
        raise ValueError(case)
    for rank in (1, 2):
        for step in (1, 2):
            if data[f"from{rank}at{step}"] != data["full"][-1]:
                raise ValueError("Restart mismatch")

for n in (1, 2):
    summary = {}
    for key in ("old", "same", "full", "edge"):
        rows = [r for r in read("times") if r["ranks"] == n and r["variant"] == key]
        if len(rows) != 3:
            raise ValueError(key)
        times = []
        for row in rows:
            if len(row["intervals"]) != 9 or not math.isclose(
                statistics.mean(row["intervals"]), row["ms"]
            ):
                raise ValueError(row)
            times.append(row["ms"])
        wait = []
        if n == 2:
            for line in sorted(Path(key + ".wait").read_text().splitlines()):
                if line.startswith("WAITS "):
                    _, rank, count, calls, halo, extra, wall = line.split()
                    if (
                        int(count) != 1100
                        or int(calls) != 1800
                        or int(extra) != (1800 if key in ("edge", "full") else 0)
                    ):
                        raise ValueError(line)
                    wait.append(
                        [int(rank), float(halo) * 1e6 / 900, float(wall) * 1e6 / 900]
                    )
            if len(wait) != 2:
                raise ValueError(key)
        summary[key] = dict(
            ms=statistics.median(times), low=min(times), high=max(times), wait_us=wait
        )
    print(n, summary)
    for key in ("old", "same", "full"):
        print("edge vs", key, 100 * (summary["edge"]["ms"] / summary[key]["ms"] - 1))
    result[str(n)] = summary

traces = {}
for key, expected in {
    "memoryold2": [292320],
    "memorysame2": [292320],
    "memoryedge2": [292320, 5040],
    "memoryfull2": [292320, 23520],
    "oddedge2": [12512, 1584],
    "thinedge2": [7904, 1008],
    "slabedge2": [18000],
    "remoteedge2": [72000],
}.items():
    sends = [
        list(map(int, r.split()[1:5])) for r in lines(key) if r.startswith("EDGE_SEND ")
    ]
    for rank in (0, 1):
        want = expected + ([28800] if key == "remoteedge2" and rank == 1 else [])
        if Counter(
            row[3] for row in sends if row[0] == rank and row[1] == 1 - rank
        ) != Counter(want * 9):
            raise ValueError(key)
    traces[key] = sends
Path("traces.json").write_text(json.dumps(traces) + "\n")
for case, rows in read("links").items():
    log = lines(
        "remote/run" if case == "remote2" and Path("remote/run.log").exists() else case
    )

    def parse(tag):
        return [
            dict(t.split("=") for t in line.split()[1:])
            for line in log
            if line.startswith(tag + " ")
        ]

    target = parse("PLANAR_WALL_TARGET")
    actual = parse("PLANAR_WALL_ACTUAL")
    if not len(target) == len(actual) == len(rows):
        raise ValueError(case)
    for i, row in enumerate(rows):
        for label, k in (("max_abs_error", "impulse"), ("max_abs_mass", "mass")):
            if abs(float(actual[i][label]) - row[k]) > 1e-15:
                raise ValueError((case, label))
    delta = max(
        abs(float(a[key]) - float(t[key]))
        for a, t in zip(actual, target, strict=True)
        for key in ("low_x", "low_z", "high_x", "high_z")
    )
    if delta > max(r["roundoff_bound"] for r in rows):
        raise ValueError(case)
    result[case] = dict(
        mean_force_error=delta,
        mass=max(r["mass"] for r in rows),
        impulse=max(r["impulse"] for r in rows),
    )
    print(case, result[case])
Path("summary.json").write_text(json.dumps(result, indent=2) + "\n")
