"""Validate and compact the two H35 timing series and MPI samples."""

import json
from pathlib import Path
from statistics import median
from collections import Counter
import re


def records(name):
    return json.loads(Path(name).read_text())


def extract(key, ext=".log"):
    return (Path(key + ext)).read_text().splitlines()


def brief(key):
    lines = extract(key)
    steps = [x for x in lines if x.startswith("LBM_METRICS step=1100 ")]
    if (
        len(steps) != 1
        or "nonfinite=0" not in steps[0]
        or not any("# completed step=1100 " in x for x in lines)
    ):
        raise ValueError(key)
    return {
        "state": steps[0],
        "arena": [x for x in lines if "Arena]" in x],
        "storage": next(x for x in lines if x.startswith("# storage")),
    }


report = {}
for prefix, n in [("", 1), ("", 2), ("balanced-", 2)]:
    values = records(prefix + "times.json")
    rows = {}
    for k in ["old", "same", "full", "edge"]:
        samples = [r for r in values if r["ranks"] == n and r["variant"] == k]
        if len(samples) != 3:
            raise ValueError(samples)
        logs = [brief(f"{prefix}{k}-{n}-{i}") for i in range(3)]
        if not all(row["state"] == logs[0]["state"] for row in logs):
            raise ValueError(k)
        rows[k] = dict(ms=median(r["ms"] for r in samples), **logs[0])
        if n == 2 and Path(prefix + k + ".wait").exists():
            rows[k]["waits"] = [
                line
                for line in extract(prefix + k, ".wait")
                if line.startswith("WAITS ")
            ]
    for left, right in [("old", "same"), ("full", "edge")]:
        if rows[left]["state"] != rows[right]["state"]:
            raise ValueError("Different final metrics")
    report[prefix + str(n)] = rows
    print(prefix, n, {k: v["ms"] for k, v in rows.items()})
trace = Counter(
    int(line.split()[4])
    for line in extract("balanced/trace")
    if line.startswith("EDGE_SEND ")
)
if trace != Counter({292320: 2200, 5040: 2200}):
    raise ValueError(trace)
report["balanced_bytes"] = trace
for k in ("edge", "full", "old", "same"):
    left = report["balanced-2"][k]["state"].split()
    right = report["2"][k]["state"].split()
    for x, y in zip(left, right, strict=True):
        if x != y and not (
            x.startswith("mean_rho=")
            and y.startswith("mean_rho=")
            and abs(float(x.split("=")[1]) - float(y.split("=")[1])) <= 5e-16
        ):
            raise ValueError(k)
reg = {}
for file in ["edge.regs", "old.regs", "exaflow.regs", "sass.txt"]:
    data = Path(file).read_text().splitlines()
    details = []
    for i, line in enumerate(data):
        m = re.search(r"(Apply|AfterStep|Sample).*?instance (\d+)", line)
        if m:
            info = line.split()[-2:] if file == "sass.txt" else data[i + 1].split()[:4]
            details.append([*m.groups(), *info])
    reg[file] = details
report["kernels"] = reg
Path("resources.json").write_text(json.dumps(report, indent=2) + "\n")
