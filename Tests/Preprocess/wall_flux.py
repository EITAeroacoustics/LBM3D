"""Check EB2 wall-event mass against independent fine-link fluxes."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def run(binary, shape, shift, subdivisions, spin):
    command = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        "1",
        str(binary),
        "test.flux=1",
        f"test.shape={shape}",
        f"test.shift={shift}",
        f"test.subdivisions={subdivisions}",
        f"test.spin={spin}",
    ]
    process = subprocess.run(
        command,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    if process.returncode:
        raise RuntimeError(
            f"{command}: {process.stdout[-1000:]} {process.stderr[-1000:]}"
        )
    (line,) = [line for line in process.stdout.splitlines() if line.startswith("flux ")]
    data = {
        key: float(value)
        for key, value in (item.split("=") for item in line.split()[1:])
    }
    if (
        not all(map(math.isfinite, data.values()))
        or max(
            data["full"],
            data["residual"],
            data["variable_error"],
            abs(data["raw"] - data["boundary"]),
            abs(data["raw"] - data["outward"]),
            abs(data["half_raw"] - data["half_boundary"]),
        )
        >= 1e-10
    ):
        raise AssertionError(line)
    if shape == "sphere":
        if abs(data["raw"]) >= 1e-10 or data["projection"] < 1e-10:
            raise AssertionError(line)
    elif data["projection"] >= 1e-11:
        raise AssertionError(line)
    if (data["active"] > 0) != (shape != "plane"):
        raise AssertionError(line)
    return dict(shape=shape, shift=shift, n=subdivisions, spin=spin, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    cases = []
    for n in (1, 2, 4):
        for shape in ("plane", "oblique"):
            cases.append(run(binary, shape, 0.083, n, 0))
        for shift in (0.0, 0.17):
            forward = run(binary, "sphere", shift, n, 0.03)
            reverse = run(binary, "sphere", shift, n, -0.03)
            for key in (
                "raw",
                "variable",
                "projected",
                "half_raw",
                "boundary",
                "half_boundary",
            ):
                if abs(forward[key] + reverse[key]) >= 1e-11:
                    raise AssertionError((key, forward, reverse))
            cases.extend([forward, reverse])
    if (
        max(abs(case["projected"]) for case in cases if case["shape"] == "sphere")
        < 1e-10
    ):
        raise AssertionError("projected sphere mass counterexample missing")
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                cases=cases,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
