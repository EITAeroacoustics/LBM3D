"""Locate connected strong reverse-flow patches in final sphere cut-cell samples."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from T36_near_wall import SAMPLE_COLUMNS, cell_center, sha256_file, verify_t35_evidence


MIN_FLUID_FRACTION = 0.01
MAX_TANGENT_SPEED_OVER_U = -0.01
NEIGHBORS = tuple(
    (di, dj, dk)
    for di in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for dk in (-1, 0, 1)
    if (di, dj, dk) != (0, 0, 0)
)


def read_samples(path: Path, count: int) -> dict[int, dict]:
    samples = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(SAMPLE_COLUMNS) <= set(
            reader.fieldnames
        ):
            raise ValueError("Solver sample output has missing columns")
        for row in reader:
            point = int(row["point"])
            density = float(row["rho"])
            velocity = tuple(float(row[name]) for name in ("ux", "uy", "uz"))
            if (
                point in samples
                or not 0 <= point < count
                or not math.isfinite(density)
                or density <= 0.0
                or not all(map(math.isfinite, velocity))
            ):
                raise ValueError(f"Invalid solver sample point {point}")
            samples[point] = {
                "level": int(row["level"]),
                "cell": tuple(int(row[name]) for name in ("i", "j", "k")),
                "velocity": velocity,
            }
    if len(samples) != count:
        raise ValueError("Solver sample output does not cover every prepared point")
    return samples


def analyze_patches(metadata: dict, samples: dict[int, dict]) -> dict:
    width = metadata["cell_width"]
    center = metadata["center"]
    diameter = 2.0 * metadata["radius"]
    candidates = {}
    minimum_tangent = None
    selected_count = 0
    for record in metadata["records"]:
        if record["fluid_fraction"] < MIN_FLUID_FRACTION:
            continue
        selected_count += 1
        cell = tuple(record["cell"])
        sample = samples[record["cut_point"]]
        if sample["level"] != metadata["finest_level"] or sample["cell"] != cell:
            raise ValueError(
                f"Cut-cell sample differs from L{metadata['finest_level']}: {cell}"
            )
        tangent_speed = (
            sum(
                value * tangent
                for value, tangent in zip(
                    sample["velocity"], record["streamwise_tangent"]
                )
            )
            / metadata["speed"]
        )
        minimum_tangent = (
            tangent_speed
            if minimum_tangent is None
            else min(minimum_tangent, tangent_speed)
        )
        if tangent_speed < MAX_TANGENT_SPEED_OVER_U:
            candidates[cell] = (record["fluid_fraction"] * width**3, tangent_speed)

    remaining = set(candidates)
    components = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        cells = []
        while stack:
            cell = stack.pop()
            cells.append(cell)
            for offset in NEIGHBORS:
                neighbor = tuple(cell[axis] + offset[axis] for axis in range(3))
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        volume = sum(candidates[cell][0] for cell in cells)
        centroid = tuple(
            sum(
                candidates[cell][0]
                * cell_center(cell, metadata["prob_lo"], width)[axis]
                for cell in cells
            )
            / volume
            for axis in range(3)
        )
        bounds = [
            [
                min(
                    cell_center(cell, metadata["prob_lo"], width)[axis]
                    for cell in cells
                ),
                max(
                    cell_center(cell, metadata["prob_lo"], width)[axis]
                    for cell in cells
                ),
            ]
            for axis in range(3)
        ]
        components.append(
            {
                "cell_count": len(cells),
                "fluid_volume_over_d3": volume / diameter**3,
                "minimum_tangent_speed_over_u": min(
                    candidates[cell][1] for cell in cells
                ),
                "centroid_over_d": [
                    (centroid[axis] - center[axis]) / diameter for axis in range(3)
                ],
                "bounds_over_d": [
                    [(value - center[axis]) / diameter for value in bounds[axis]]
                    for axis in range(3)
                ],
            }
        )
    components.sort(
        key=lambda item: (-item["cell_count"], -item["fluid_volume_over_d3"])
    )
    return {
        "status": "diagnostic_only",
        "adjacency": "26-neighbor finest-level cut cells",
        "minimum_fluid_fraction": MIN_FLUID_FRACTION,
        "maximum_tangent_speed_over_u": MAX_TANGENT_SPEED_OVER_U,
        "selected_cut_cell_count": selected_count,
        "minimum_selected_tangent_speed_over_u": minimum_tangent,
        "strong_reverse_cut_cell_count": len(candidates),
        "connected_patch_count": sum(item["cell_count"] > 1 for item in components),
        "isolated_cut_cell_count": sum(item["cell_count"] == 1 for item in components),
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("t35_result", type=Path)
    parser.add_argument("sample_output", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    result = json.loads(args.t35_result.read_text())
    verify_t35_evidence(metadata, result, args.sample_output)
    report = analyze_patches(
        metadata, read_samples(args.sample_output, metadata["sample_count"])
    )
    report["evidence"] = {
        "metadata_sha256": sha256_file(args.metadata),
        "t35_result_sha256": sha256_file(args.t35_result),
        "sample_output_sha256": sha256_file(args.sample_output),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"T50 {report['connected_patch_count']} patches, "
        f"{report['isolated_cut_cell_count']} isolated cells"
    )


if __name__ == "__main__":
    main()
