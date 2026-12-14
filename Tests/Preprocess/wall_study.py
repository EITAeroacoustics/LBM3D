"""A02-5. Compare unprojected, source-density and tangent sphere reflection."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


def parse(line):
    row = {}
    for item in line.split()[1:]:
        key, value = item.split("=")
        if key == "rule":
            row[key] = value
        elif key in {"source_index", "completed", "q", "path"}:
            row[key] = int(value)
        else:
            row[key] = float(value)
            if not math.isfinite(row[key]):
                raise AssertionError(line)
    return row


def run(binary, n, shift, omega, steps):
    command = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        "1",
        str(binary),
        "test.shape=sphere",
        f"test.shift={shift}",
        f"test.subdivisions={n}",
        f"test.spin={omega}",
        f"test.study_steps={steps}",
    ]
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    if proc.returncode:
        raise RuntimeError(f"{command} {proc.stdout[-2000:]} {proc.stderr[-1000:]}")

    def rows(tag):
        return [
            parse(line)
            for line in proc.stdout.splitlines()
            if line.startswith(tag + " ")
        ]

    (geometry,) = rows("kinematics")
    second = (
        geometry["offset_rms"] ** 2 + geometry["tilt_rms"] ** 2 + geometry["cross_term"]
    )
    if abs(second - geometry["contact_rms"] ** 2) > 1e-12:
        raise AssertionError(geometry)
    cases = rows("study")
    if [row["rule"] for row in cases] != ["rigid", "local", "tangent"]:
        raise AssertionError(cases)
    for row in cases:
        mode = row["rule"]
        if not (
            row["ma"] < 0.3
            and row["noneq"] > 0
            and row["min_post"] > 0
            and max(row["mass_error"], row["half_error"]) < 1e-10
        ):
            raise AssertionError(row)
        if abs(row["incident"] + row["increment"] - row["min_out"]) > 1e-13:
            raise AssertionError(row)
        row["loads"] = [r for r in rows("load") if r.pop("rule") == mode]
        row["probes"] = [r for r in rows("probe") if r.pop("rule") == mode]
        if row["completed"] != steps:
            if abs(omega) != 0.03 or row["min_out"] > 0 or row["probes"]:
                raise AssertionError(row)
            row["status"] = "rejected_nonpositive"
            if not row["completed"]:
                for field in (
                    "min_target",
                    "last_flux",
                    "last_half",
                    "cumulative",
                    "peak_source",
                    "half_error",
                    "mass_error",
                    "reference_error",
                ):
                    row[field] = None
            continue
        row["status"] = "completed"
        if min(row["min_out"], row["min_target"]) <= 0:
            raise AssertionError(row)
        if (
            mode == "rigid"
            and max(row["reference_error"], abs(row["cumulative"]), row["peak_source"])
            >= 1e-10
        ):
            raise AssertionError(row)
        if [r["radius"] for r in row["probes"]] != [2.0, 2.5] or max(
            r["affine"] for r in row["probes"]
        ) >= 1e-10:
            raise AssertionError(row)
        (load,) = row["loads"]
        if mode == "rigid" and abs(load["torque"] - load["relative_torque"]) >= 1e-10:
            raise AssertionError("rigid axial identity failed")
        if (
            max(
                load["control_error"],
                load["exchange_error"],
                load["relative_error"],
                abs(load["centroid_torque"] - load["averaging"] - load["torque"]),
            )
            >= 1e-10
        ):
            raise AssertionError(load)
    if (n, shift, omega) == (1, 0.0, 0.03):
        # N=1, q16=(0,-1,-1). Reconstruct all possible y,z half-link
        # positions independently of the C++ event collector.
        witness = cases[0]
        if witness["completed"] or witness["q"] != 16 or witness["source_index"] != 777:
            raise AssertionError(witness)
        _, yz = divmod(witness["source_index"], 144)
        j, k = divmod(yz, 12)
        candidates = []
        for y in (j - 0.5 - 6.2, j + 0.5 - 6.2):
            for z in (k - 0.5 - 5.95, k + 0.5 - 5.95):
                s = omega * (z - y)
                change = -s * (6 + 9 * (s * s - omega**2 * (y * y + z * z)))
                if abs(change - witness["increment"]) < 1.0e-13:
                    candidates.append(math.hypot(y, z))
        (radius,) = candidates
        if radius <= 3.17:
            raise AssertionError(radius)
        witness["axis_distance"] = radius
    if omega == 0 and not all(
        {k: v for k, v in row.items() if k != "rule"}
        == {k: v for k, v in cases[0].items() if k != "rule"}
        for row in cases
    ):
        raise AssertionError("zero spin comparison")
    return dict(
        n=n, shift=shift, omega=omega, steps=steps, geometry=geometry, cases=cases
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    matrix = []
    for n in (1, 2, 4):
        for shift in (0.0, 0.17):
            block = [
                run(binary, n, shift, omega, 12)
                for omega in (0.0, 0.005, -0.005, 0.03, -0.03)
            ]
            for case in block[1:]:
                for base, row in zip(block[0]["cases"], case["cases"], strict=True):
                    if (
                        row["status"] == "completed"
                        and (row["loads"][0]["torque"] - base["loads"][0]["torque"])
                        * case["omega"]
                        >= 0
                    ):
                        raise AssertionError(row)
            matrix.extend(block)
    matrix.append(run(binary, 2, 0.0, 0.005, 128))
    if not any(
        r["status"] == "rejected_nonpositive" for c in matrix for r in c["cases"]
    ):
        raise AssertionError("Missing high-speed counterexample")
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                matrix=matrix,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
