"""Check configurable Surfel geometry tolerances on a small CPU case."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


DEFAULT_OPTIONS = (
    "surfel.clipping_fraction=1e-12",
    "surfel.area_fraction=1e-12",
    "surfel.grazing_fraction=1e-12",
    "surfel.fluid_zero_fraction=1e-12",
    "surfel.target_partition_fraction=1e-10",
)


def run_case(
    preprocess: Path, inputs: Path, output: Path, name: str, options: tuple[str, ...]
) -> tuple[int, str]:
    package = output / name
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "2"
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(
        [str(preprocess), str(inputs), f"package.path={package}", *options],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (output / f"{name}.log").write_text(result.stdout)
    return result.returncode, result.stdout


def surfel_files(package: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes() for path in (package / "Surfels").glob("Box_*")
    }


def direction_count(files: dict[str, bytes]) -> int:
    return sum(int(content.split(b"\n", 1)[0].split()[3]) for content in files.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    preprocess = arguments.preprocess.resolve(strict=True)
    output = arguments.output
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 24 24 24\n"
        "geometry.is_periodic = 1 1 1\n"
        "amr.n_cell = 24 24 24\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = sphere_static\n"
        "sphere.radius = 5\n"
        "sphere.subdivisions = 1\n"
        "amrex.the_arena_init_size = 0\n"
    )
    default_status, _ = run_case(preprocess, inputs, output, "default", ())
    explicit_status, explicit_log = run_case(
        preprocess, inputs, output, "explicit", DEFAULT_OPTIONS
    )
    changed_status, changed_log = run_case(
        preprocess, inputs, output, "changed", ("surfel.area_fraction=0.05",)
    )
    invalid_status, invalid_log = run_case(
        preprocess, inputs, output, "invalid", ("surfel.area_fraction=0",)
    )
    if default_status or explicit_status or changed_status or invalid_status == 0:
        raise RuntimeError("Surfel tolerance case returned an unexpected status")
    if (
        "SURFEL_TOLERANCES" not in explicit_log
        or "area_fraction=0.05" not in changed_log
    ):
        raise RuntimeError("Effective Surfel tolerances were not reported")
    if "surfel.area_fraction must be finite" not in invalid_log:
        raise RuntimeError("Invalid Surfel tolerance lacks a clear input error")
    default_files = surfel_files(output / "default")
    explicit_files = surfel_files(output / "explicit")
    changed_files = surfel_files(output / "changed")
    if default_files != explicit_files:
        raise RuntimeError("Explicit defaults changed the Surfel package")
    default_directions = direction_count(default_files)
    changed_directions = direction_count(changed_files)
    if changed_directions >= default_directions:
        raise RuntimeError("Area tolerance did not remove small Surfel facets")
    report = {
        "status": "passed",
        "boxes": len(default_files),
        "default_directions": default_directions,
        "changed_directions": changed_directions,
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
