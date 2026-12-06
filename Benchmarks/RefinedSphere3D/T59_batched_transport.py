"""Verify V13 transport with several collective fragment-exchange rounds."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from T58_fluid_routing import static_records, write_inputs


def write_layout(path: Path) -> None:
    lines = ["LBM3D_REFINEMENT_LAYOUT_V1", "4 88"]
    for level, coordinates in enumerate(
        ((0, 16), (16, 32), (48, 64), (112, 120, 128, 136))
    ):
        width = 8 if level == 3 else 16
        for x, y, z in product(coordinates, repeat=3):
            lines.append(f"{level} {x} {y} {z} {x + width} {y + width} {z + width}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="lbm3d-batched-transport-") as temp:
        root = Path(temp)
        layout = root / "layout.txt"
        write_layout(layout)
        reference = None
        for ranks in (1, 2, 4):
            package = root / f"package-{ranks}"
            inputs = root / f"inputs-{ranks}"
            write_inputs(inputs, layout, package)
            environment = os.environ.copy()
            environment.pop("CUDA_VISIBLE_DEVICES", None)
            result = subprocess.run(
                [
                    args.mpirun,
                    "-np",
                    str(ranks),
                    "--bind-to",
                    "none",
                    str(preprocess),
                    str(inputs),
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Preprocessing failed with {ranks} ranks:\n"
                    f"{result.stdout}\n{result.stderr}"
                )
            records = static_records(package)
            if reference is None:
                reference = records
            elif records != reference:
                raise RuntimeError(f"V13 static records differ with {ranks} ranks")
            print(f"ranks={ranks} finest_boxes=64 static_files={len(records)}")


if __name__ == "__main__":
    main()
