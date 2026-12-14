"""Serial EB2/BGK replay of ordered wall contacts. No full-field output."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def run(binary, shape, subdivisions, shift):
    command = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        "1",
        str(binary),
        "test.replay=1",
        f"test.shape={shape}",
        f"test.subdivisions={subdivisions}",
        f"test.shift={shift}",
    ]
    process = subprocess.run(
        command,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        text=True,
        capture_output=True,
        timeout=300,
    )
    if process.returncode:
        raise RuntimeError(
            f"{command}: {process.stdout[-2000:]} {process.stderr[-2000:]}"
        )
    rows = []
    for line in process.stdout.splitlines():
        if not line.startswith("replay "):
            continue
        row = {}
        for item in line.split()[1:]:
            key, raw = item.split("=")
            row[key] = (
                int(raw)
                if key in {"iterations", "repeated", "groups", "active"}
                else float(raw)
            )
        if not all(map(math.isfinite, row.values())) or not (
            row["minimum"] >= 0.999999e-5
            and row["correction"] <= 0.25 + 1e-12
            and row["iterations"] == 10
            and row["mass"] < 1e-11
            and max(
                row["control"],
                row["ledger"],
                row["balance"],
                row["spin_error"],
                row["projection"],
            )
            < 1e-10
            and row["noneq"] > 0
            and row["peak_ma"] < 0.3
            and (row["repeated"] > 0) == (shape == "corner")
        ):
            raise AssertionError(line)
        rows.append(row)
    speeds = [0, 0.005, -0.005, 0.03, -0.03]
    if shape == "corner":
        speeds = [speed / 2 for speed in speeds]
    if [row["omega"] for row in rows] != speeds or len(
        {row["groups"] for row in rows}
    ) != 1:
        raise AssertionError(rows)
    static = rows[0]
    if static["active"] or static["correction"]:
        raise AssertionError(static)
    for row in rows[1:]:
        if (row["torque"] - static["torque"]) * row["omega"] >= 0:
            raise AssertionError(row)
    return dict(shape=shape, subdivisions=subdivisions, shift=shift, runs=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    cases = [
        run(binary, "sphere", n, shift) for shift in (0.0, 0.17) for n in (1, 2, 4)
    ]
    cases.extend(run(binary, "corner", n, 0.0) for n in (2, 4))
    if not any(row["active"] for case in cases for row in case["runs"]):
        raise AssertionError("no active positivity or correction bound was exercised")
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                cases=cases,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
