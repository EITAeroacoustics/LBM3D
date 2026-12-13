"""Verify V20 geometry and ranks without local surface work."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from itertools import product
from block_archive import blocks  # noqa: E402
from pathlib import Path

from sphere_test_common import write_sphere_stl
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


def run_preprocess(preprocess: Path, inputs: Path, ranks: int, mpirun: str) -> None:
    result = subprocess.run(
        [mpirun, "-np", str(ranks), "--bind-to", "none", str(preprocess), str(inputs)],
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
        stl_file = root / "sphere.stl"
        write_sphere_stl(stl_file, (16, 16, 16), 0.75, 2)
        reference = None
        for ranks in (1, 2, 4):
            package = root / f"package-{ranks}"
            inputs = root / f"inputs-{ranks}"
            write_inputs(inputs, layout, package, stl_file)
            run_preprocess(preprocess, inputs, ranks, args.mpirun)
            records = static_records(package)
            if reference is None:
                reference = records
            elif records != reference:
                raise RuntimeError(f"V20 static records differ with {ranks} ranks")
            print(f"ranks={ranks} finest_boxes=64 static_files={len(records)}")

        stl_file = root / "isolated.stl"
        write_sphere_stl(stl_file, (15.5, 15.5, 15.5), 0.35, 2)
        isolated_reference = None
        for ranks in (1, 4):
            package = root / f"isolated-package-{ranks}"
            inputs = root / f"isolated-inputs-{ranks}"
            write_inputs(
                inputs,
                layout,
                package,
                stl_file,
                radius=0.35,
                center=(15.5, 15.5, 15.5),
            )
            run_preprocess(preprocess, inputs, ranks, args.mpirun)
            records = static_records(package)
            surfel_files = blocks(package / "Level3" / "Surfels")
            with_boundary = 0
            for file in surfel_files:
                with file.open() as stream:
                    if int(stream.readline().split()[2]) > 0:
                        with_boundary += 1
            if len(surfel_files) != 64 or with_boundary != 1:
                raise RuntimeError("Isolated sphere must have one producer box")
            if isolated_reference is None:
                isolated_reference = records
            elif records != isolated_reference:
                raise RuntimeError("Isolated-sphere static records differ by rank")
            print(f"isolated ranks={ranks} producer_boxes={with_boundary}")


if __name__ == "__main__":
    main()
