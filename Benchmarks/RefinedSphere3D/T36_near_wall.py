"""Prepare and analyze V24 EB2 cut-cell velocities near the sphere's front wall.

This is a diagnostic, not a physical acceptance test. It uses the solver's
existing final-state sample_points interface and needs no solver changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from block_archive import blocks  # noqa: E402
from pathlib import Path


FRACTION_BINS = (
    (0.0, 1.0e-4),
    (1.0e-4, 1.0e-3),
    (1.0e-3, 1.0e-2),
    (1.0e-2, 0.1),
    (0.1, 0.5),
    (0.5, 1.0),
)
SAMPLE_COLUMNS = ("point", "level", "i", "j", "k", "rho", "ux", "uy", "uz")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def case_inputs_and_layout(package: Path) -> tuple[Path, Path]:
    package = package.resolve(strict=True)
    inputs = package.parent / "inputs"
    lines = inputs.read_text().splitlines()

    def entry_path(name: str) -> Path:
        values = []
        for line in lines:
            key, separator, value = line.partition("=")
            if separator and key.strip() == name:
                values.append(value.strip())
        if len(values) != 1:
            raise ValueError(f"Expected one {name} in {inputs}")
        path = Path(values[0])
        return (path if path.is_absolute() else inputs.parent / path).resolve(
            strict=True
        )

    if entry_path("package.path") != package:
        raise ValueError("Case inputs refer to a different package")
    return inputs, entry_path(
        "refinement.layout_output"
        if any(line.startswith("refinement.layout_output") for line in lines)
        else "refinement.layout_file"
    )


def read_fluid_cells(
    package: Path,
) -> tuple[int, dict[tuple[int, int, int], tuple[float, ...]]]:
    directories = list(package.glob("Level*/Surfels"))
    if not directories:
        raise ValueError("No refined Surfel directories in the package")
    surfels = max(
        directories,
        key=lambda directory: int(directory.parent.name.removeprefix("Level")),
    )
    paths = blocks(surfels)
    if not paths:
        raise ValueError(f"No finest-level Surfel boxes in {surfels}")
    finest_level = int(surfels.parent.name.removeprefix("Level"))
    cells = {}
    for path in paths:
        with path.open() as stream:
            header = stream.readline().split()
            if (
                len(header) != 4
                or header[0] != "LBM3D_EB2_FLUID_V24"
                or header[3] != "0"
                or int(header[2]) < 0
                or int(header[1]) != int(path.name[4:])
            ):
                raise ValueError(f"Invalid Surfel box header: {path}")
            for _ in range(int(header[2])):
                row = stream.readline().split()
                if len(row) != 7:
                    raise ValueError(f"Incomplete fluid-cell record: {path}")
                cell = tuple(map(int, row[:3]))
                values = tuple(map(float, row[3:]))
                if cell in cells or not all(map(math.isfinite, values)):
                    raise ValueError(f"Duplicate or nonfinite fluid cell: {cell}")
                cells[cell] = values
            if stream.read().strip():
                raise ValueError(f"Extra V24 fluid records: {path}")
    return finest_level, cells


def outward_reference(
    cell: tuple[int, int, int],
    normal: tuple[float, float, float],
    special: dict[tuple[int, int, int], tuple[float, ...]],
) -> tuple[int, int, int] | None:
    axis = max(range(3), key=lambda index: abs(normal[index]))
    sign = 1 if normal[axis] > 0.0 else -1
    for distance in range(1, 5):
        candidate = list(cell)
        candidate[axis] += sign * distance
        candidate_cell = tuple(candidate)
        if candidate_cell not in special:
            return candidate_cell
    return None


def cell_center(
    cell: tuple[int, int, int], prob_lo: tuple[float, float, float], cell_width: float
) -> tuple[float, float, float]:
    return tuple(prob_lo[axis] + (cell[axis] + 0.5) * cell_width for axis in range(3))


def prepare(args: argparse.Namespace) -> None:
    package = args.package.resolve(strict=True)
    version = (package / "Header").read_text().splitlines()[0]
    if (
        version != "LBM3D_CASE_V24"
        or (package / "Complete").read_text().strip() != version
    ):
        raise ValueError("Near-wall samples require a completed V24 EB2 package")
    if (
        args.cell_width <= 0.0
        or args.speed <= 0.0
        or args.radius <= 0.0
        or not all(map(math.isfinite, (*args.center, *args.prob_lo)))
    ):
        raise ValueError("Cell width, speed, radius and coordinates must be valid")

    inputs, layout = case_inputs_and_layout(package)
    finest_level, cells = read_fluid_cells(package)
    cell_volume = args.cell_width**3
    records = []
    points = []
    center = tuple(args.center)
    prob_lo = tuple(args.prob_lo)
    for cell, (volume, *centroid) in sorted(cells.items()):
        fraction = volume / cell_volume
        if not 0.0 < fraction < 1.0 - 1.0e-12:
            continue
        cell_position = cell_center(cell, prob_lo, args.cell_width)
        if any(
            abs(centroid[axis] - cell_position[axis]) > 0.5 * args.cell_width + 1.0e-10
            for axis in range(3)
        ):
            raise ValueError(
                "Cut-cell centroid is outside its voxel; check --cell-width "
                "and --prob-lo"
            )
        radius_vector = tuple(centroid[axis] - center[axis] for axis in range(3))
        distance = math.sqrt(sum(component**2 for component in radius_vector))
        if distance == 0.0:
            continue
        normal = tuple(component / distance for component in radius_vector)
        if not -0.9 <= normal[0] <= -0.2:
            continue
        if abs(distance - args.radius) > math.sqrt(3.0) * args.cell_width:
            raise ValueError("Cut-cell centroid is inconsistent with the sphere radius")
        tangent = (1.0 - normal[0] ** 2, -normal[0] * normal[1], -normal[0] * normal[2])
        tangent_length = math.sqrt(sum(component**2 for component in tangent))
        tangent = tuple(component / tangent_length for component in tangent)
        reference = outward_reference(cell, normal, cells)
        point_index = len(points)
        points.append(cell_position)
        reference_index = None
        if reference is not None:
            reference_index = len(points)
            points.append(cell_center(reference, prob_lo, args.cell_width))
        records.append(
            {
                "cell": cell,
                "fluid_fraction": fraction,
                "fluid_centroid": centroid,
                "radial_normal": normal,
                "streamwise_tangent": tangent,
                "cut_point": point_index,
                "reference_cell": reference,
                "reference_point": reference_index,
            }
        )
    if not records:
        raise ValueError("No upstream attached-region cut cells were found")

    args.sample_input.parent.mkdir(parents=True, exist_ok=True)
    with args.sample_input.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z"))
        writer.writerows(points)
    metadata = {
        "package_header_sha256": sha256_file(package / "Header"),
        "input_sha256": sha256_file(inputs),
        "layout_sha256": sha256_file(layout),
        "sample_points_input_sha256": sha256_file(args.sample_input),
        "center": center,
        "prob_lo": prob_lo,
        "radius": args.radius,
        "cell_width": args.cell_width,
        "finest_level": finest_level,
        "speed": args.speed,
        "region": "front attached hemisphere; -0.9 <= radial_nx <= -0.2",
        "sample_count": len(points),
        "cut_cell_count": len(records),
        "records": records,
    }
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(records)} cut cells and {len(points)} sample points")


def bin_label(lower: float, upper: float) -> str:
    return f"({lower:g},{upper:g}]"


def verify_t35_evidence(metadata: dict, result: dict, sample_output: Path) -> None:
    if result.get("status") != "trial_complete":
        raise ValueError("T35 result is not a completed trial")
    for name in ("input_sha256", "layout_sha256"):
        if name not in metadata:
            raise ValueError(f"Near-wall metadata lacks {name}; rerun prepare")
    evidence = result.get("evidence", {})
    expected = {
        "package_header_sha256": metadata["package_header_sha256"],
        "input_sha256": metadata["input_sha256"],
        "layout_sha256": metadata["layout_sha256"],
        "sample_points_input_sha256": metadata["sample_points_input_sha256"],
        "sample_points_output_sha256": sha256_file(sample_output),
    }
    for name, digest in expected.items():
        if evidence.get(name) != digest:
            raise ValueError(f"T35 result {name} does not match near-wall samples")


def analyze(args: argparse.Namespace) -> None:
    metadata = json.loads(args.metadata.read_text())
    result = json.loads(args.t35_result.read_text())
    verify_t35_evidence(metadata, result, args.sample_output)
    finest_level = metadata.get("finest_level", 3)
    with args.sample_output.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(SAMPLE_COLUMNS) <= set(
            reader.fieldnames
        ):
            raise ValueError("Solver sample output has missing columns")
        sampled = {}
        for row in reader:
            point = int(row["point"])
            if point in sampled:
                raise ValueError(f"Duplicate solver sample point {point}")
            values = tuple(float(row[name]) for name in ("rho", "ux", "uy", "uz"))
            if not all(map(math.isfinite, values)) or values[0] <= 0.0:
                raise ValueError(f"Invalid solver sample point {point}")
            sampled[point] = {
                "level": int(row["level"]),
                "cell": tuple(int(row[name]) for name in ("i", "j", "k")),
                "rho": values[0],
                "velocity": values[1:],
            }
    if set(sampled) != set(range(metadata["sample_count"])):
        raise ValueError("Solver sample output does not cover every prepared point")
    selected_records = [
        record
        for record in metadata["records"]
        if record["radial_normal"][0] <= args.normal_x_max
    ]
    if not selected_records:
        raise ValueError("No cut cells match the requested radial-normal bound")

    groups = {
        bin_label(lower, upper): {
            "count": 0,
            "negative_count": 0,
            "fluid_volume": 0.0,
            "negative_fluid_volume": 0.0,
            "weighted_tangent_speed_over_u_sum": 0.0,
            "minimum_tangent_speed_over_u": None,
            "paired_count": 0,
            "paired_inversion_count": 0,
            "reference_outside_finest_count": 0,
        }
        for lower, upper in FRACTION_BINS
    }
    attached_fluid_volume = 0.0
    attached_negative_fluid_volume = 0.0
    attached_cut_cells = 0
    small_density = None
    small_tangent = None
    for record in selected_records:
        fraction = record["fluid_fraction"]
        lower, upper = next(
            (low, high) for low, high in FRACTION_BINS if low < fraction <= high
        )
        group = groups[bin_label(lower, upper)]
        cut = sampled[record["cut_point"]]
        if cut["level"] != finest_level or tuple(record["cell"]) != cut["cell"]:
            raise ValueError(
                f"Cut cell was not sampled on L{finest_level}: {record['cell']}"
            )
        tangent = record["streamwise_tangent"]
        cut_speed = sum(a * b for a, b in zip(cut["velocity"], tangent))
        normalized = cut_speed / metadata["speed"]
        fluid_volume = fraction * metadata["cell_width"] ** 3
        group["count"] += 1
        group["negative_count"] += normalized < 0.0
        group["fluid_volume"] += fluid_volume
        group["negative_fluid_volume"] += fluid_volume if normalized < 0.0 else 0.0
        group["weighted_tangent_speed_over_u_sum"] += fluid_volume * normalized
        if fraction >= 0.01:
            attached_cut_cells += 1
            attached_fluid_volume += fluid_volume
            if normalized < 0.0:
                attached_negative_fluid_volume += fluid_volume
        else:
            # The plotting bin includes 0.01, the small-cell gate excludes it.
            small_density = (
                cut["rho"] if small_density is None else min(small_density, cut["rho"])
            )
            small_tangent = (
                normalized if small_tangent is None else min(small_tangent, normalized)
            )
        old_minimum = group["minimum_tangent_speed_over_u"]
        group["minimum_tangent_speed_over_u"] = (
            normalized if old_minimum is None else min(old_minimum, normalized)
        )
        reference_index = record["reference_point"]
        if reference_index is not None:
            reference = sampled[reference_index]
            if reference["level"] != finest_level:
                group["reference_outside_finest_count"] += 1
                continue
            if tuple(record["reference_cell"]) != reference["cell"]:
                raise ValueError(f"Reference cell changed: {record['cell']}")
            reference_speed = sum(a * b for a, b in zip(reference["velocity"], tangent))
            group["paired_count"] += 1
            group["paired_inversion_count"] += cut_speed < 0.0 < reference_speed
    for group in groups.values():
        count = group["count"]
        group["negative_fraction"] = group["negative_count"] / count if count else None
        volume = group["fluid_volume"]
        group["negative_fluid_volume_fraction"] = (
            group["negative_fluid_volume"] / volume if volume else None
        )
        weighted_tangent_speed = group.pop("weighted_tangent_speed_over_u_sum")
        group["volume_weighted_mean_tangent_speed_over_u"] = (
            weighted_tangent_speed / volume if volume else None
        )
        paired = group["paired_count"]
        group["paired_inversion_fraction"] = (
            group["paired_inversion_count"] / paired if paired else None
        )
    report = {
        "status": "diagnostic_only",
        "finest_level": finest_level,
        "package_header_sha256": metadata["package_header_sha256"],
        "input_sha256": metadata["input_sha256"],
        "layout_sha256": metadata["layout_sha256"],
        "t35_result_sha256": sha256_file(args.t35_result),
        "region": (
            metadata["region"]
            if args.normal_x_max == -0.2
            else f"front attached hemisphere; -0.9 <= radial_nx <= {args.normal_x_max:g}"
        ),
        "normal_x_max": args.normal_x_max,
        "sample_count": metadata["sample_count"],
        "cut_cell_count": len(selected_records),
        "alpha_lt_001": {
            "cut_cell_count": len(selected_records) - attached_cut_cells,
            "minimum_density": small_density,
            "minimum_tangent_speed_over_u": small_tangent,
        },
        "alpha_ge_001": {
            "cut_cell_count": attached_cut_cells,
            "fluid_volume": attached_fluid_volume,
            "negative_fluid_volume": attached_negative_fluid_volume,
            "negative_fluid_volume_fraction": (
                attached_negative_fluid_volume / attached_fluid_volume
                if attached_fluid_volume
                else None
            ),
        },
        "fluid_fraction_groups": groups,
        "interpretation": (
            "Negative attached-side tangential velocity and a positive outward "
            "reference flag possible cut-cell inversion. This script does not "
            "establish wall accuracy or Re=250 acceptance."
        ),
    }
    args.summary.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Analyzed {len(selected_records)} cut cells")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("package", type=Path)
    prepare_command.add_argument("sample_input", type=Path)
    prepare_command.add_argument("metadata", type=Path)
    prepare_command.add_argument(
        "--center", nargs=3, type=float, default=(96.0, 96.0, 96.0)
    )
    prepare_command.add_argument(
        "--prob-lo", nargs=3, type=float, default=(0.0, 0.0, 0.0)
    )
    prepare_command.add_argument("--radius", type=float, default=6.0)
    prepare_command.add_argument("--cell-width", type=float, default=0.25)
    prepare_command.add_argument("--speed", type=float, default=0.1)
    analyze_command = commands.add_parser("analyze")
    analyze_command.add_argument("metadata", type=Path)
    analyze_command.add_argument("t35_result", type=Path)
    analyze_command.add_argument("sample_output", type=Path)
    analyze_command.add_argument("summary", type=Path)
    analyze_command.add_argument("--normal-x-max", type=float, default=-0.2)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        if not -0.9 <= args.normal_x_max <= -0.2:
            parser.error("--normal-x-max must lie within the prepared -0.9..-0.2 range")
        analyze(args)


if __name__ == "__main__":
    main()
