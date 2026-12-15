"""Check visibility, stencil reuse and rank-independent EB2 sample plans."""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess


def run(binary, cases, ranks):
    result = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            str(binary),
            "test.sampling=1",
            "test.shape=" + " ".join(shape for shape, _, _ in cases),
            "test.shift=" + " ".join(str(shift) for _, shift, _ in cases),
            "test.subdivisions=" + " ".join(str(steps) for _, _, steps in cases),
        ],
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError((cases, ranks, result.stdout[-900:], result.stderr[-900:]))
    lines = [
        line for line in result.stdout.splitlines() if line.startswith("sampling ")
    ]
    rejected = {
        int(i)
        for i in re.findall(r"No visible fluid stencil case=(\d+) ", result.stderr)
    }
    if len(lines) != len(cases) or not rejected.issubset(range(len(cases))):
        raise AssertionError(f"Missing or unexpected sampling case on {ranks} ranks")
    return [
        validate(line, i, shape, steps, i in rejected)
        for i, ((shape, _, steps), line) in enumerate(zip(cases, lines))
    ]


def validate(line, index, shape, steps, rejected):
    row = {k: json.loads(v) for k, v in (item.split("=") for item in line.split()[1:])}
    if row.pop("case") != index:
        raise AssertionError(f"Unexpected sampling case {line}")
    accepted = row["facets"] - row["rejected"]
    if not (
        row["facets"] > 0
        and 0 <= accepted <= row["facets"]
        and accepted <= row["entries"] <= 8 * accepted
        and 0 <= row["local_unique"] <= row["entries"]
        and all(
            math.isfinite(row[key]) and 0 <= row[key] < 1.0e-13
            for key in ("error", "stress_error")
        )
    ):
        raise AssertionError(line)
    if (row["rejected"] > 0) != rejected:
        raise AssertionError((shape, line, rejected))
    if shape == "gap":
        valid = accepted == 0 and row["facets"] == (12 * steps) ** 2
    elif shape == "slit":
        valid = (
            row["blocked"] == 2 * (12 * steps) ** 2 and accepted == (11 * steps) ** 2
        )
    elif shape == "plane":
        valid = accepted == (12 if steps == 1 else 11 * steps) ** 2
    elif shape == "sphere":
        valid = row["rejected"] == 0 and row["off_box"] > 0
    elif shape == "corner":
        valid = (
            row["facets"] == {1: 134, 2: 656, 4: 2618}[steps]
            and row["rejected"] == 0
            and row["extended"] == (10 if steps == 4 else 0)
            and (row["cut_links"] > 0) == (steps > 1)
            and (row["simplex"] > 0) == (steps > 1)
        )
    else:
        valid = row["rejected"] == {1: 35, 2: 111, 4: 453}[steps]
    if not valid:
        raise AssertionError((shape, steps, line))
    return row


def check(shape, shift, steps, rows):
    sources = [r.pop("local_unique") for r in rows]
    if not rows[0] == rows[1] == rows[2]:
        raise AssertionError((shape, steps, rows))
    return dict(
        shape=shape,
        shift=shift,
        subdivisions=steps,
        unique_by_rank_count=sources,
        **rows[0],
    )


SHAPES = ("sphere", "corner", "plane", "oblique", "slit", "gap")


def sampling_cases(only):
    for shape in dict.fromkeys(only or SHAPES):
        for shift in (0, 0.17) if shape == "sphere" else (0,):
            for steps in (4,) if shape in ("slit", "gap") else (1, 2, 4):
                yield shape, shift, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--only", action="append", choices=SHAPES)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    selected = list(sampling_cases(args.only))
    by_rank = [run(binary, selected, n) for n in (1, 2, 4)]
    cases = [
        check(*case, [rows[i] for rows in by_rank]) for i, case in enumerate(selected)
    ]
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                ranks=[1, 2, 4],
                cases=cases,
            ),
            allow_nan=False,
            indent=2,
        )
    )
