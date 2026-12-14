"""Prepare and analyze Re=100 sphere wake and axisymmetry point samples.

The solver samples final macroscopic fields through its composite-grid reader.
Static fluid fractions are taken from the completed package so a cut or solid
cell cannot create a spurious centreline reattachment zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from block_archive import blocks  # noqa: E402
from pathlib import Path

from T35_re250_sparse import case_settings, input_vector, sha256_file


FORNBERG_CENTER_RADIUS = 2.747
FORNBERG_REAR_DIAMETER = (FORNBERG_CENTER_RADIUS - 1.0) / 2.0
FORNBERG_SOURCE = (
    "https://www.colorado.edu/amath/sites/default/files/attached-files/"
    "jfm_88_sphere.pdf#page=8"
)
FORNBERG_DRAG_SOURCE = (
    "https://www.colorado.edu/amath/sites/default/files/attached-files/"
    "jfm_88_sphere.pdf#page=17"
)
SAMPLE_COLUMNS = (
    "point",
    "level",
    "i",
    "j",
    "k",
    "cell_x",
    "cell_y",
    "cell_z",
    "rho",
    "ux",
    "uy",
    "uz",
)


def surfel_paths(package: Path, level_count: int) -> list[Path]:
    paths = []
    for level in range(level_count):
        level_paths = blocks(package / f"Level{level}" / "Surfels")
        if not level_paths:
            raise ValueError(f"Package has no Surfel volume boxes at level {level}")
        paths.extend(level_paths)
    return paths


def surfel_snapshot_sha256(package: Path, level_count: int) -> str:
    digest = hashlib.sha256()
    for path in surfel_paths(package, level_count):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def prepare(inputs: Path, sample_input: Path, metadata_path: Path) -> dict:
    inputs = inputs.resolve(strict=True)
    settings = case_settings(inputs)
    center = settings["center"]
    diameter = settings["diameter"]
    radius = diameter / 2.0
    rear = center[0] + radius
    finest_width = settings["coarse_dt"] / (1 << (len(settings["level_cells"]) - 1))
    input_text = inputs.read_text()
    prob_lo = input_vector(input_text, "geometry.prob_lo", float)
    prob_hi = input_vector(input_text, "geometry.prob_hi", float)
    if rear + 2.0 * diameter >= prob_hi[0]:
        raise ValueError("Re=100 axisymmetry rings need 2D of downstream domain")
    if any(
        center[axis] - 0.5 * diameter <= prob_lo[axis]
        or center[axis] + 0.5 * diameter >= prob_hi[axis]
        for axis in (1, 2)
    ):
        raise ValueError("Re=100 axisymmetry rings extend outside the domain")
    maximum_distance = min(3.0 * diameter, prob_hi[0] - rear - finest_width)
    count = int(maximum_distance / finest_width)
    if (count - 0.5) * finest_width <= 1.5 * diameter:
        raise ValueError("Composite centreline cannot extend 1.5D behind the sphere")
    offset = 0.25 * finest_width
    points = [
        (
            rear + (index + 0.5) * finest_width,
            center[1] + y_sign * offset,
            center[2] + z_sign * offset,
        )
        for index in range(count)
        for y_sign in (-1, 1)
        for z_sign in (-1, 1)
    ]
    ring_groups = []
    for downstream_d in (0.5, 1.0, 2.0):
        for radius_d in (0.25, 0.5):
            start = len(points)
            for index in range(16):
                angle = 2.0 * math.pi * index / 16
                points.append(
                    (
                        rear + downstream_d * diameter,
                        center[1] + radius_d * diameter * math.cos(angle),
                        center[2] + radius_d * diameter * math.sin(angle),
                    )
                )
            ring_groups.append(
                {
                    "first_point": start,
                    "point_count": 16,
                    "downstream_d": downstream_d,
                    "radius_d": radius_d,
                }
            )
    sample_input.parent.mkdir(parents=True, exist_ok=True)
    with sample_input.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z"))
        writer.writerows(points)
    metadata = {
        "status": "prepared",
        "package": str(settings["package"]),
        "layout": str(settings["layout"]),
        "sample_input": str(sample_input.resolve()),
        "input_sha256": sha256_file(inputs),
        "package_header_sha256": sha256_file(settings["package"] / "Header"),
        "layout_sha256": sha256_file(settings["layout"]),
        "surfel_snapshot_sha256": surfel_snapshot_sha256(
            settings["package"], len(settings["level_cells"])
        ),
        "sample_points_input_sha256": sha256_file(sample_input),
        "center": center,
        "diameter": diameter,
        "speed": settings["speed"],
        "coarse_width": settings["coarse_dt"],
        "finest_width": finest_width,
        "level_count": len(settings["level_cells"]),
        "rear_x": rear,
        "centerline_station_count": count,
        "centerline_count": 4 * count,
        "axis_probe_offset": offset,
        "centerline_range_from_rear_d": [
            0.5 * finest_width / diameter,
            (count - 0.5) * finest_width / diameter,
        ],
        "ring_groups": ring_groups,
        "sample_count": len(points),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def read_samples(path: Path, expected_count: int) -> list[dict]:
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(SAMPLE_COLUMNS) <= set(
            reader.fieldnames
        ):
            raise ValueError("Solver point samples lack cell location or velocity")
        rows = []
        for row in reader:
            point = int(row["point"])
            values = {name: float(row[name]) for name in SAMPLE_COLUMNS[5:]}
            if (
                point != len(rows)
                or not all(math.isfinite(value) for value in values.values())
                or values["rho"] <= 0.0
            ):
                raise ValueError("Solver point samples are unordered or nonphysical")
            rows.append(
                {
                    "point": point,
                    "level": int(row["level"]),
                    "cell": tuple(int(row[name]) for name in ("i", "j", "k")),
                    **values,
                }
            )
    if len(rows) != expected_count:
        raise ValueError("Solver point sample count differs from prepared input")
    return rows


def fluid_fractions(
    rows: list[dict],
    package: Path,
    coarse_width: float,
    level_count: int,
) -> None:
    wanted: dict[int, set[tuple[int, int, int]]] = {}
    for row in rows:
        level = row["level"]
        if not 0 <= level < level_count:
            raise ValueError("Sampled cell has a level outside the package")
        wanted.setdefault(level, set()).add(row["cell"])
    fractions = {}
    for path in surfel_paths(package, level_count):
        level = int(path.parent.parent.name.removeprefix("Level"))
        box_id = int(path.name.removeprefix("Box_"))
        width = coarse_width / (1 << level)
        with path.open() as stream:
            header = stream.readline().split()
            if len(header) != 4 or header[:2] != ["LBM3D_EB2_FLUID_V23", str(box_id)]:
                raise ValueError(f"Invalid Surfel volume box: {path}")
            for _ in range(int(header[2])):
                fields = stream.readline().split()
                if len(fields) != 7:
                    raise ValueError(f"Incomplete Surfel volume record: {path}")
                cell = tuple(map(int, fields[:3]))
                if cell in wanted.get(level, set()):
                    fraction = float(fields[3]) / width**3
                    if not 0.0 <= fraction <= 1.0 + 1.0e-12:
                        raise ValueError("Sampled cell has invalid fluid fraction")
                    key = (level, cell)
                    if key in fractions:
                        raise ValueError(
                            "Sampled cell has duplicate fluid-volume records"
                        )
                    fractions[key] = min(1.0, fraction)
    for row in rows:
        row["fluid_fraction"] = fractions.get((row["level"], row["cell"]), 1.0)


def reattachment(
    centerline: list[dict], rear: float, diameter: float, coarse_width: float
) -> dict:
    def contiguous(left: dict, right: dict) -> bool:
        left_width = coarse_width / (1 << left["level"])
        right_width = coarse_width / (1 << right["level"])
        expected_gap = 0.5 * (left_width + right_width)
        tolerance = 1.0e-9 * max(left_width, right_width)
        gap = right["cell_x"] - left["cell_x"]
        return 0.0 < gap <= expected_gap + tolerance

    unique = {}
    for row in centerline:
        key = (row["level"], row["cell"])
        if row["fluid_fraction"] >= 1.0 - 1.0e-12:
            unique[key] = row
    cells = sorted(unique.values(), key=lambda row: row["cell_x"])
    crossing = None
    rejected_candidates = 0
    support_target_x = rear + 1.5 * diameter
    first_negative = next((row for row in cells if row["ux"] < 0.0), None)
    for index, (left, right) in enumerate(zip(cells, cells[1:])):
        if (
            left["ux"] < 0.0 <= right["ux"]
            and left["cell_x"] > rear
            and first_negative is not None
            and first_negative["cell_x"] <= rear + 0.5 * diameter
            and contiguous(left, right)
        ):
            support = [right]
            for downstream in cells[index + 2 :]:
                previous = support[-1]
                if downstream["ux"] <= 0.0 or not contiguous(previous, downstream):
                    break
                support.append(downstream)
                if downstream["cell_x"] >= support_target_x:
                    break
            if (
                support[-1]["cell_x"] < support_target_x
                or support[-1]["cell_x"] <= right["cell_x"]
            ):
                rejected_candidates += 1
                continue
            fraction = -left["ux"] / (right["ux"] - left["ux"])
            x_zero = left["cell_x"] + fraction * (right["cell_x"] - left["cell_x"])
            crossing = {
                "x": x_zero,
                "from_center_in_radius": (x_zero - (rear - diameter / 2.0))
                / (diameter / 2.0),
                "from_rear_in_diameter": (x_zero - rear) / diameter,
                "bracketing_cells": [
                    {
                        "x": row["cell_x"],
                        "ux": row["ux"],
                        "level": row["level"],
                        "fluid_fraction": row["fluid_fraction"],
                    }
                    for row in (left, right)
                ],
                "downstream_positive_support": {
                    "target_x": support_target_x,
                    "last_cell_x": support[-1]["cell_x"],
                    "full_fluid_cell_count": len(support),
                    "minimum_ux_after_crossing": min(row["ux"] for row in support[1:]),
                    "verified_distance_from_rear_d": (support[-1]["cell_x"] - rear)
                    / diameter,
                },
            }
            break
    return {
        "fully_fluid_unique_cells": len(cells),
        "first_full_cell_x": cells[0]["cell_x"] if cells else None,
        "last_full_cell_x": cells[-1]["cell_x"] if cells else None,
        "first_negative_full_cell_x": (
            first_negative["cell_x"] if first_negative is not None else None
        ),
        "rejected_short_or_interrupted_crossings": rejected_candidates,
        "required_positive_support_to_x": support_target_x,
        "first_recovery_zero": crossing,
    }


def interpolate_axis(
    rows: list[dict], center: tuple[float, float, float]
) -> tuple[list[dict], dict]:
    if len(rows) % 4:
        raise ValueError("Centreline needs four transverse probes per station")
    axis_rows = []
    skipped = 0
    maximum_radial_offset = 0.0
    for start in range(0, len(rows), 4):
        probe = rows[start : start + 4]
        if min(row["fluid_fraction"] for row in probe) < 1.0 - 1.0e-12:
            skipped += 1
            continue
        y0, y1 = probe[0]["cell_y"], probe[2]["cell_y"]
        z0, z1 = probe[0]["cell_z"], probe[1]["cell_z"]
        x = probe[0]["cell_x"]
        if (
            not y0 < center[1] < y1
            or not z0 < center[2] < z1
            or any(row["level"] != probe[0]["level"] for row in probe)
            or any(row["cell_x"] != x for row in probe)
            or probe[1]["cell_y"] != y0
            or probe[3]["cell_y"] != y1
            or probe[2]["cell_z"] != z0
            or probe[3]["cell_z"] != z1
        ):
            skipped += 1
            continue
        y_weight = (center[1] - y0) / (y1 - y0)
        z_weight = (center[2] - z0) / (z1 - z0)
        ux = sum(
            row["ux"]
            * (y_weight if index >= 2 else 1.0 - y_weight)
            * (z_weight if index % 2 else 1.0 - z_weight)
            for index, row in enumerate(probe)
        )
        axis_rows.append(
            {
                "level": probe[0]["level"],
                "cell": probe[0]["cell"],
                "cell_x": x,
                "ux": ux,
                "fluid_fraction": 1.0,
            }
        )
        maximum_radial_offset = max(
            maximum_radial_offset,
            *(
                math.hypot(row["cell_y"] - center[1], row["cell_z"] - center[2])
                for row in probe
            ),
        )
    return axis_rows, {
        "four_point_stations": len(rows) // 4,
        "fully_fluid_interpolated_stations": len(axis_rows),
        "skipped_stations": skipped,
        "maximum_probe_radial_offset": maximum_radial_offset,
        "sampled_levels": sorted({row["level"] for row in axis_rows}),
        "last_interpolated_cell_x": axis_rows[-1]["cell_x"] if axis_rows else None,
        "method": "bilinear interpolation of four symmetric composite-grid cell values",
    }


def ring_metrics(
    rows: list[dict], groups: list[dict], center: tuple, speed: float
) -> list[dict]:
    reports = []
    for group in groups:
        ring = rows[group["first_point"] : group["first_point"] + group["point_count"]]
        actual_radii = []
        radius_groups: list[dict] = []
        for row in ring:
            dy, dz = row["cell_y"] - center[1], row["cell_z"] - center[2]
            radius = math.hypot(dy, dz)
            if radius <= 0.0:
                raise ValueError("Axisymmetry ring sample lies on the axis")
            actual_radii.append(radius)
            if row["fluid_fraction"] < 1.0 - 1.0e-12:
                continue
            match = next(
                (
                    item
                    for item in radius_groups
                    if item["level"] == row["level"]
                    and item["cell_x"] == row["cell_x"]
                    and math.isclose(
                        item["radius_squared"],
                        dy * dy + dz * dz,
                        rel_tol=1.0e-12,
                    )
                ),
                None,
            )
            if match is None:
                match = {
                    "level": row["level"],
                    "cell_x": row["cell_x"],
                    "radius": radius,
                    "radius_squared": dy * dy + dz * dz,
                    "values": {},
                    "quadrants": set(),
                }
                radius_groups.append(match)
            if dy != 0.0 and dz != 0.0:
                match["quadrants"].add((dy > 0.0, dz > 0.0))
            match["values"][(row["level"], row["cell"])] = (
                row["ux"],
                (row["uy"] * dy + row["uz"] * dz) / radius,
                (-row["uy"] * dz + row["uz"] * dy) / radius,
            )
        matched = []
        for item in radius_groups:
            values = list(item["values"].values())
            if len(values) < 4 or len(item["quadrants"]) < 4:
                continue
            axial, radial, azimuthal = zip(*values)
            matched.append(
                {
                    "level": item["level"],
                    "cell_x": item["cell_x"],
                    "actual_radius": item["radius"],
                    "distinct_cells": len(values),
                    "quadrants": 4,
                    "axial_peak_to_peak_over_u": (max(axial) - min(axial)) / speed,
                    "radial_peak_to_peak_over_u": (max(radial) - min(radial)) / speed,
                    "azimuthal_peak_to_peak_over_u": (max(azimuthal) - min(azimuthal))
                    / speed,
                    "maximum_absolute_swirl_over_u": max(map(abs, azimuthal)) / speed,
                }
            )
        reports.append(
            {
                "downstream_d": group["downstream_d"],
                "radius_d": group["radius_d"],
                "actual_radius_range": [min(actual_radii), max(actual_radii)],
                "distinct_composite_cells": len(
                    {(row["level"], row["cell"]) for row in ring}
                ),
                "minimum_fluid_fraction": min(row["fluid_fraction"] for row in ring),
                "status": "assessed" if matched else "not_evaluable",
                "matched_radius_groups": matched,
                "axial_peak_to_peak_over_u": (
                    max(item["axial_peak_to_peak_over_u"] for item in matched)
                    if matched
                    else None
                ),
                "radial_peak_to_peak_over_u": (
                    max(item["radial_peak_to_peak_over_u"] for item in matched)
                    if matched
                    else None
                ),
                "maximum_absolute_swirl_over_u": (
                    max(item["maximum_absolute_swirl_over_u"] for item in matched)
                    if matched
                    else None
                ),
            }
        )
    return reports


def analyze(metadata: dict, result: dict, samples: list[dict]) -> dict:
    if metadata.get("status") != "prepared" or result.get("status") != "trial_complete":
        raise ValueError("T47 requires prepared samples and a complete T35 trial")
    if result["case"]["reynolds"] != 100:
        raise ValueError("T47 requires a Re=100 run")
    evidence = result["evidence"]
    for name in (
        "input_sha256",
        "package_header_sha256",
        "layout_sha256",
        "sample_points_input_sha256",
    ):
        if evidence.get(name) != metadata[name]:
            raise ValueError(f"T35 and Re=100 probe {name} differ")
    if (
        surfel_snapshot_sha256(Path(metadata["package"]), metadata["level_count"])
        != metadata["surfel_snapshot_sha256"]
    ):
        raise ValueError("Sphere fluid-volume snapshot changed after probe preparation")
    window = result["summary"]["window"]
    if window["start_tstar"] <= 0.0 or not math.isclose(
        window["end_tstar"], result["summary"]["completed_tstar"], rel_tol=1.0e-12
    ):
        raise ValueError("Re=100 requires an explicitly selected final-tail window")
    if window["cd_mean"] <= 0.0:
        raise ValueError("Re=100 final-tail drag must be positive")
    fluid_fractions(
        samples,
        Path(metadata["package"]),
        metadata["coarse_width"],
        metadata["level_count"],
    )
    axis_rows, axis_diagnostic = interpolate_axis(
        samples[: metadata["centerline_count"]], metadata["center"]
    )
    if (
        not axis_rows
        or axis_rows[-1]["cell_x"] <= metadata["rear_x"] + 1.5 * metadata["diameter"]
    ):
        raise ValueError("Composite wake-axis samples do not reach 1.5D behind sphere")
    axis_diagnostic["maximum_probe_radial_offset_over_radius"] = (
        2.0 * axis_diagnostic["maximum_probe_radial_offset"] / metadata["diameter"]
    )
    wake = reattachment(
        axis_rows,
        metadata["rear_x"],
        metadata["diameter"],
        metadata["coarse_width"],
    )
    rings = ring_metrics(
        samples, metadata["ring_groups"], metadata["center"], metadata["speed"]
    )
    zero = wake["first_recovery_zero"]
    if zero is None:
        status = "no_sustained_reattachment"
    elif any(ring["status"] == "not_evaluable" for ring in rings):
        status = "axisymmetry_not_evaluable"
    else:
        status = "diagnostic_complete"
    return {
        "status": status,
        "full_p2_ibm_acceptance": "not_assessed",
        "window": window,
        "cd_reference": 1.0852,
        "cd_reference_source": {
            "source": FORNBERG_DRAG_SOURCE,
            "printed_page": 487,
            "table": 4,
        },
        "cd_relative_reference_difference": abs(window["cd_mean"] - 1.0852) / 1.0852,
        "mean_lift_vector_magnitude": math.hypot(
            window["cl_y_mean"], window["cl_z_mean"]
        ),
        "stationarity_indicators": {
            "cd_half_window_relative_difference": abs(
                window["cd_half_window_difference"]
            )
            / abs(window["cd_mean"]),
            "mean_lift_vector_half_window_difference": math.hypot(
                window["cl_y_half_window_difference"],
                window["cl_z_half_window_difference"],
            ),
            "thresholds": "not_frozen_for_Re100",
        },
        "reattachment": wake,
        "axis_interpolation": axis_diagnostic,
        "fornberg_reference": {
            "source": FORNBERG_SOURCE,
            "printed_page": 478,
            "table": 2,
            "wake_length_from_center_in_radius": FORNBERG_CENTER_RADIUS,
            "wake_length_from_rear_in_diameter": FORNBERG_REAR_DIAMETER,
            "conversion": "(centre-to-reattachment/radius - 1) / 2",
        },
        "reattachment_relative_reference_difference": (
            abs(zero["from_rear_in_diameter"] - FORNBERG_REAR_DIAMETER)
            / FORNBERG_REAR_DIAMETER
            if zero is not None
            else None
        ),
        "axisymmetry_rings": rings,
        "not_assessed": [
            "Re=100 physical tolerances and full-field axisymmetry",
            "grid, tessellation, interface and boundary sensitivity",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_command = commands.add_parser("prepare")
    prepare_command.add_argument("inputs", type=Path)
    prepare_command.add_argument("sample_input", type=Path)
    prepare_command.add_argument("metadata", type=Path)
    analyze_command = commands.add_parser("analyze")
    analyze_command.add_argument("metadata", type=Path)
    analyze_command.add_argument("t35_result", type=Path)
    analyze_command.add_argument("sample_output", type=Path)
    analyze_command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        report = prepare(args.inputs, args.sample_input, args.metadata)
        print(f"Prepared {report['sample_count']} Re=100 samples")
        return
    metadata_path = args.metadata.resolve(strict=True)
    result_path = args.t35_result.resolve(strict=True)
    sample_path = args.sample_output.resolve(strict=True)
    metadata = json.loads(metadata_path.read_text())
    result = json.loads(result_path.read_text())
    if result["evidence"].get("sample_points_output_sha256") != sha256_file(
        sample_path
    ):
        raise ValueError("Solver point samples differ from the T35 result")
    samples = read_samples(sample_path, metadata["sample_count"])
    report = analyze(metadata, result, samples)
    report["evidence"] = {
        "t35_result_sha256": sha256_file(result_path),
        "re100_probe_metadata_sha256": sha256_file(metadata_path),
        "sample_points_output_sha256": sha256_file(sample_path),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T47 {report['status']}: {output}")
    raise SystemExit(report["status"] != "diagnostic_complete")


if __name__ == "__main__":
    main()
