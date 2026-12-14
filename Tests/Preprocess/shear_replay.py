"""Check the incremental wall impulse and torque on ordered EB2 paths."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def check(
    binary,
    shape,
    subdivisions,
    shift,
    coupled_steps=0,
    gradient=False,
    speed=0.003,
    *,
    gain=None,
    compact=False,
    storage=False,
):
    result = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "1",
            str(binary),
            "test.shear_replay=1",
            f"test.coupled_steps={coupled_steps}",
            f"test.gradient={int(gradient)}",
            f"test.speed={speed}",
            *(
                [
                    "test.positivity=1",
                    f"test.storage={int(storage)}",
                    f"test.stress_gain={gain}",
                    f"test.compact={int(compact)}",
                ]
                if gain is not None
                else []
            ),
            f"test.shape={shape}",
            f"test.subdivisions={subdivisions}",
            f"test.shift={shift}",
        ],
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        text=True,
        capture_output=True,
        timeout=240,
    )
    if result.returncode:
        raise RuntimeError(
            f"{shape} {subdivisions} {shift} {result.stdout[-900:]} {result.stderr[-900:]}"
        )
    states = []
    if gain is not None:
        for line in result.stdout.splitlines():
            if line.startswith("guard_state "):
                state = {
                    k: json.loads(v)
                    for k, v in (pair.split("=") for pair in line.split()[1:])
                }
                if not (
                    all(math.isfinite(v) for v in state.values())
                    and state["min_cell"] > 0
                    and 0 < state["scale"] <= 1
                    and state["momentum_error"] < 1.0e-10
                    and (state["paths"] == 0) == compact
                    and (state["contacts"] == 0) == compact
                ):
                    raise AssertionError(state)
                states.append(state)
        if [r["step"] for r in states] != list(range(1, coupled_steps + 1)):
            raise AssertionError(states)
        if compact:
            return states
    rows = []
    for line in result.stdout.splitlines():
        if not line.startswith("shear_path "):
            continue
        row = {
            key: float(value)
            for key, value in (field.split("=") for field in line.split()[1:])
        }
        if not (
            all(math.isfinite(v) for v in row.values())
            and row["paths"] > 0
            and (row["repeated"] > 0) == (shape == "corner" and subdivisions > 1)
            and (row["affected"] > 0) == (row["repeated"] > 0)
            and 0 <= row["affected"] < row["facets"]
            and (row["reference_iterations"] > 1)
            == (row["speed"] != 0 and row["repeated"] > 0)
            and row["iterations"] == 0
            and row["sparse_blocks"] == 0
            and (row["groups"] > 0) == (row["repeated"] > 0)
            and row["largest"] <= 8
            and row["inverse_error"] < 1.0e-12
            and row["difference"] < 1.0e-10
            and row["samples"] > 0
            and row["repeats"] == 7
            and min(row["min_f"], row["min_cell"]) > 0
            and row["residual"] <= 1.0e-13
            and max(
                row[k]
                for k in (
                    "mass_error",
                    "endpoint_error",
                    "restored_error",
                    "spin_error",
                )
            )
            < 1.0e-10
        ):
            raise AssertionError((shape, subdivisions, shift, line))
        if row["speed"] == 0 and any(
            row[k]
            for k in (
                "centroid_gap",
                "projection_gap",
                "extra_gap",
                "spin_peak",
                "torque",
            )
        ):
            raise AssertionError(line)
        rows.append(row)
    if coupled_steps:
        if [r["step"] for r in rows] != list(range(1, coupled_steps + 1)):
            raise AssertionError(rows)
        for row in rows:
            if not (
                row["sample_error"] < 1.0e-13
                and row["drift"] < 1.0e-11
                and row["momentum_error"] < 1.0e-10
                and row["stress_max"] > 0
                and row["sources"] > 0
                and (
                    0 < row["noneq"] < 2**-24 * speed
                    if storage and row["step"] == 1
                    else (row["noneq"] > 1.0e-12) == (row["step"] > 1)
                )
            ):
                raise AssertionError(row)
            if gradient and not (
                row["speed"] == speed
                and row["affine_error"] < 1.0e-11
                and row["closure"] < 1.0e-12
                and row["gather_error"] < 1.0e-12
                and row["route_error"] < 1.0e-12
                and row["angular_error"] < 1.0e-12
                and row["odd_error"] < 1.0e-10
                and row["deposits"] > 0
                and row["moment_bytes"] == 24 * row["samples"]
                and (row["gradient_max"] > 1.0e-12) == (row["step"] > 1)
                and 0 < row["probe_limiter"] <= 1
                and (subdivisions == 1 or row["probe_limiter"] < 1)
                and 0 < row["limiter"] <= 1
                and (row["limited"] > 0) == (row["limiter"] < 1)
            ):
                raise AssertionError(row)
        if len({r["stress_max"] for r in rows}) < 2:
            raise AssertionError("wall stress did not respond to the evolving state")
    elif [(r["speed"], r["varying"]) for r in rows] != [
        (0, 0),
        (0.03, 0),
        (-0.03, 0),
        (0.03, 1),
    ]:
        raise AssertionError(rows)
    for key in (
        "setup_us",
        "groups",
        "samples",
        "plan_bytes",
        "condition",
        "factor_us",
    ):
        if len({row[key] for row in rows}) != 1:
            raise AssertionError(f"geometry changed between samples: {key}")
    report = dict(shape=shape, subdivisions=subdivisions, shift=shift, runs=rows)
    if gain is not None:
        report["states"] = states
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="advance five steps per geometry and repeat the finest corner for twenty steps",
    )
    parser.add_argument(
        "--gradient",
        action="store_true",
        help="enable coupled runs with departure gradients, compressed deposits and two 50-step higher-speed cases",
    )
    args = parser.parse_args()
    coupled = args.coupled or args.gradient
    binary = args.binary.resolve(strict=True)
    cases = [
        check(binary, shape, n, shift, 5 if coupled else 0, args.gradient)
        for shape, shift in (("sphere", 0), ("sphere", 0.17), ("corner", 0))
        for n in (1, 2, 4)
    ]
    report = dict(
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), cases=cases
    )
    if coupled:
        extended = check(binary, "corner", 4, 0, 20, args.gradient)
        short = next(
            c for c in cases if c["shape"] == "corner" and c["subdivisions"] == 4
        )
        for index, row in enumerate(short["runs"]):
            if any(
                row[k] != extended["runs"][index][k]
                for k in row
                if not k.endswith("_us")
            ):
                raise AssertionError(f"corner prefix changed at step {index + 1}")
        report["corner_extension"] = extended
    if args.gradient:
        report["higher_speed"] = [
            check(binary, shape, 4, 0, 50, True, 0.03) for shape in ("corner", "sphere")
        ]
    print(json.dumps(report, allow_nan=False, indent=2))
