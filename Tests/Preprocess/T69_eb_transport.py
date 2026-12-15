"""Verify EB2-only D3Q19 transport across MPI partitions and EB resolutions."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from sphere_test_common import write_sphere_stl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    radius = 3.17

    def run(
        shape: str, ranks: int, subdivisions: int = 2, *extra: str
    ) -> dict[str, str]:
        command = [
            args.mpirun,
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            str(binary),
            f"test.shape={shape}",
            f"test.subdivisions={subdivisions}",
            *extra,
        ]
        result = subprocess.run(
            command,
            cwd=temporary,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS="2"),
            timeout=180,
        )
        lines = result.stdout.splitlines()
        rows = [line for line in lines if line.startswith("EB2 shape=")]
        if (
            result.returncode
            or len(rows) != 1
            or lines.count("EB_TEST_MPI_FINALIZED") != 1
            or "exiting improperly" in result.stdout
        ):
            raise RuntimeError(
                f"launcher returncode={result.returncode} command={command}\n"
                f"{result.stdout}"
            )
        for line in lines:
            if line.startswith("EB_METRIC "):
                print(line, flush=True)
        print(f"ranks={ranks} {rows[0]}", flush=True)
        values = dict(item.split("=", 1) for item in rows[0].split()[1:])
        if shape in ("sphere", "stl") and int(values["multiple"]):
            raise AssertionError("Repeated reflections outside a convex sphere")
        return values

    with tempfile.TemporaryDirectory(prefix="lbm3d_eb_transport_") as temporary:
        write_sphere_stl(Path(temporary) / "sphere.stl", (6.1, 6.2, 5.95), radius, 4)
        reference = {}
        for shape in ("plane", "oblique", "sphere", "corner", "stl"):
            extra = (
                ("eb2.geom_type=stl", "eb2.stl_file=sphere.stl")
                if shape == "stl"
                else ()
            )
            records = [run(shape, ranks, 2, *extra) for ranks in (1, 2, 4)]
            if len({record["fingerprint"] for record in records}) != 1:
                raise AssertionError(f"Partition-dependent routes for {shape}")
            reference[shape] = records[0]
        for shape in ("sphere", "cylinder"):
            for subdivisions in (1, 2, 4):
                run(shape, 2, subdivisions, "test.shift=0.23", "test.radius=2.83")
        for wall in (6.0, 6.17):
            run("plane", 2, 2, f"test.wall={wall}")
        # One box for four ranks exercises empty owners.
        single = run("sphere", 4, 2, "test.block=12")
        if single["fingerprint"] != reference["sphere"]["fingerprint"]:
            raise AssertionError("Sphere routes changed with block size")

        area = math.pi * radius**2
        errors = []
        for subdivisions in (1, 2, 4, 8):
            row = (
                reference["sphere"]
                if subdivisions == 2
                else run("sphere", 4, subdivisions)
            )
            errors.append(abs(float(row["projected"]) / area - 1))
        print("Sphere relative projected area errors", errors)
        if not all(a > b for a, b in zip(errors, errors[1:])):
            raise AssertionError(
                "Sphere projected area does not converge on this fixture"
            )

        # A ray in either inward diagonal hits both walls if 2*a+b < 1,
        # where a,b are distances to the first and second wall at departure.
        # This triangle has area 1/4. Extrude it through the 5.5-cell height.
        expected_multiple = 2 * 0.25 * 5.5
        corner_errors = []
        for subdivisions in (2, 4, 8):
            row = (
                reference["corner"]
                if subdivisions == 2
                else run("corner", 4, subdivisions)
            )
            corner_errors.append(
                abs(float(row["multi_volume"]) / expected_multiple - 1)
            )
        print("Corner relative repeated-reflection volume errors", corner_errors)
        if not all(a > b for a, b in zip(corner_errors, corner_errors[1:])):
            raise AssertionError(
                "Concave corner transport does not converge on this fixture"
            )


if __name__ == "__main__":
    main()
