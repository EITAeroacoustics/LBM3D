"""Check test-only EB2 event moments and contact multiplicity across mappings."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess


def sample(binary, shape, subdivisions, shift, ranks):
    inspect = shape == "sphere" and ranks == 1
    result = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            str(binary),
            f"test.shape={shape}",
            f"test.facets={int(inspect)}",
            f"test.subdivisions={subdivisions}",
            f"test.shift={shift}",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=240,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    if result.returncode:
        raise RuntimeError(
            f"{result.args}: {result.stdout[-2048:]} {result.stderr[-2048:]}"
        )
    (line,) = [row for row in result.stdout.splitlines() if row.startswith("events ")]
    fields = dict(item.split("=") for item in line.split()[4:])
    values = {
        name: float(value)
        if name.startswith(("volume", "support", "mixed", "error"))
        else int(value)
        for name, value in fields.items()
    }
    if not all(map(math.isfinite, values.values())):
        raise AssertionError(line)
    if shape == "plane" and values["paths"] != values["hits1"]:
        raise AssertionError("flat wall should have no repeated reflections")
    if shape == "oblique" and subdivisions == 4 and not values["hits4"]:
        raise AssertionError("missing repeated-reflection fixture")
    studies = []
    if inspect:
        for row in result.stdout.splitlines():
            if not row.startswith("facet "):
                continue
            study = {}
            for pair in row.split()[1:]:
                name, raw = pair.split("=")
                if name in ("policy", "arm"):
                    study[name] = raw
                elif name == "witness":
                    study[name] = [int(index) for index in raw.split(",")]
                else:
                    study[name] = float(raw) if "." in raw or "e" in raw else int(raw)
                    if not math.isfinite(study[name]):
                        raise AssertionError(row)
            if study["active"] <= 0 or study["joint"] <= 0:
                raise AssertionError(row)
            if study["omega"] == 0 and any(
                study[key]
                for key in ("unbalanced", "single_max", "joint_max", "paired_max")
            ):
                raise AssertionError(f"static limit changed: {row}")
            if (
                study["paired_bad"]
                or study["paired_neg"]
                or max(study["paired_mass"], study["paired_res"]) >= 1e-10
            ):
                raise AssertionError(f"paired correction failed: {row}")
            studies.append(study)
        if len(studies) != 20 or {
            (row["policy"], row["arm"], row["omega"]) for row in studies
        } != {
            (policy, arm, omega)
            for omega in (0.0, 0.005, -0.005, 0.03, -0.03)
            for policy in ("split", "nearest")
            for arm in ("contact", "centroid")
        }:
            raise AssertionError("missing or repeated facet study")
    return values, studies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    rows = []
    for shape, shift in [("plane", 0), ("oblique", 0), ("sphere", 0), ("sphere", 0.17)]:
        for subdivisions in (1, 2, 4):
            baseline, studies = sample(
                args.binary.resolve(), shape, subdivisions, shift, 1
            )
            for ranks in (2, 4):
                current, _ = sample(
                    args.binary.resolve(), shape, subdivisions, shift, ranks
                )
                for key, value in baseline.items():
                    if key.startswith(("volume", "support")):
                        equal = math.isclose(
                            current[key], value, rel_tol=2e-12, abs_tol=1e-13
                        )
                    else:
                        equal = current[key] == value
                    if not equal:
                        raise AssertionError(
                            (
                                shape,
                                shift,
                                subdivisions,
                                ranks,
                                key,
                                value,
                                current[key],
                            )
                        )
            rows.append(
                dict(
                    shape=shape,
                    shift=shift,
                    subdivisions=subdivisions,
                    studies=studies,
                    **baseline,
                )
            )
    print(json.dumps(dict(ranks=[1, 2, 4], rows=rows), indent=2))


if __name__ == "__main__":
    main()
