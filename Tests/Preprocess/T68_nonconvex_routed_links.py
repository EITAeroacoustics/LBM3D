"""Compare distributed first-hit link supports across MPI decompositions."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


SIGNATURE = re.compile(r"support_signature=(\d+) plan_signature=(\d+)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()

    generator = Path(__file__).with_name("make_l_shape_stl.py")
    signatures: dict[int, tuple[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="lbm3d_nonconvex_links_") as temporary:
        surface = Path(temporary) / "l_shape.stl"
        subprocess.run([sys.executable, str(generator), str(surface)], check=True)
        for ranks in (1, 2, 3, 4):
            environment = dict(os.environ, OMP_NUM_THREADS="1")
            command = [args.mpirun, "-np", str(ranks), str(args.binary), str(surface)]
            result = subprocess.run(
                command, capture_output=True, text=True, env=environment, check=False
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"{ranks} rank contract failed:\n{result.stdout}\n{result.stderr}"
                )
            match = SIGNATURE.search(result.stdout)
            if match is None:
                raise RuntimeError(
                    f"{ranks} rank contract omitted signature:\n{result.stdout}"
                )
            signatures[ranks] = (match.group(1), match.group(2))

    if len(set(signatures.values())) != 1:
        raise AssertionError(
            f"First-hit supports differ by MPI rank count: {signatures}"
        )
    print(f"T68 nonconvex routed links passed: {signatures}")


if __name__ == "__main__":
    main()
