"""Analyze a late Re=300 sphere load window without declaring P2 acceptance.

The signed oscillation is the principal component of the two *demeaned*
transverse load coefficients. Its axis is reported separately from the mean
lift vector, whose magnitude is compared with published mean CL values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from T35_re250_sparse import sha256_file


REFERENCE = {
    "cd_mean": 0.656,
    "cl_mean_magnitude": 0.069,
    "strouhal": 0.137,
    "cd_oscillation_amplitude": 0.0035,
    "cl_oscillation_amplitude": 0.016,
}
MIN_SAMPLES_PER_REFERENCE_PERIOD = 20
MIN_MEAN_TO_OSCILLATION_AXIS_ALIGNMENT = 0.999
REFERENCE_SOURCE = (
    "https://user.engineering.uiowa.edu/~me_260/2024_Spring/Chapter%203/"
    "flow-past-a-sphere-up-to-a-reynolds-number-of-300.pdf"
)


def load_rows(path: Path, expected_sha256: str) -> list[dict[str, float]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("Load CSV differs from the completed T35 result")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = ("coarse_step", "tstar", "cd", "cl_y", "cl_z")
        if reader.fieldnames is None or not set(required) <= set(reader.fieldnames):
            raise ValueError(
                "Load CSV lacks physical time or signed force coefficients"
            )
        rows = []
        for row in reader:
            values = {name: float(row[name]) for name in required}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("Load CSV contains a nonfinite coefficient")
            if values["coarse_step"] != int(values["coarse_step"]):
                raise ValueError("Load CSV contains a fractional coarse step")
            rows.append(values)
    if len(rows) < 3 or any(
        right["coarse_step"] <= left["coarse_step"] or right["tstar"] <= left["tstar"]
        for left, right in zip(rows, rows[1:])
    ):
        raise ValueError("Load CSV must contain ordered, distinct samples")
    return rows


def principal_axis(rows: list[dict[str, float]]) -> dict:
    mean_y = statistics.mean(row["cl_y"] for row in rows)
    mean_z = statistics.mean(row["cl_z"] for row in rows)
    yy = statistics.mean((row["cl_y"] - mean_y) ** 2 for row in rows)
    yz = statistics.mean(
        (row["cl_y"] - mean_y) * (row["cl_z"] - mean_z) for row in rows
    )
    zz = statistics.mean((row["cl_z"] - mean_z) ** 2 for row in rows)
    discriminant = math.hypot(yy - zz, 2.0 * yz)
    major = 0.5 * (yy + zz + discriminant)
    minor = 0.5 * (yy + zz - discriminant)
    if major <= 0.0:
        raise ValueError("Transverse load has no measurable oscillation")
    if abs(yz) > 1.0e-14 * major:
        axis = (major - zz, yz)
    else:
        axis = (1.0, 0.0) if yy >= zz else (0.0, 1.0)
    length = math.hypot(*axis)
    axis = tuple(component / length for component in axis)
    if axis[max(range(2), key=lambda index: abs(axis[index]))] < 0.0:
        axis = tuple(-component for component in axis)
    mean_magnitude = math.hypot(mean_y, mean_z)
    return {
        "mean_lift_vector": [mean_y, mean_z],
        "mean_lift_magnitude": mean_magnitude,
        "absolute_mean_to_oscillation_axis_alignment": (
            abs(axis[0] * mean_y + axis[1] * mean_z) / mean_magnitude
            if mean_magnitude > 0.0
            else None
        ),
        "cl_y_std": math.sqrt(yy),
        "cl_z_std": math.sqrt(zz),
        "oscillation_axis": list(axis),
        "major_variance": major,
        "minor_variance": max(0.0, minor),
        "minor_to_major_variance_ratio": max(0.0, minor) / major,
    }


def upward_crossings(times: list[float], values: list[float]) -> list[float]:
    crossings = []
    for index in range(len(values) - 1):
        lower, upper = values[index : index + 2]
        if lower < 0.0 <= upper and upper > lower:
            fraction = -lower / (upper - lower)
            crossings.append(
                times[index] + fraction * (times[index + 1] - times[index])
            )
    return crossings


def complete_cycles(
    rows: list[dict[str, float]], projected: list[float], crossings: list[float]
) -> list[dict]:
    cycles = []
    for start, end in zip(crossings, crossings[1:]):
        within = [
            index for index, row in enumerate(rows) if start <= row["tstar"] <= end
        ]
        if len(within) < 3:
            continue
        lift = [0.0, *(projected[index] for index in within), 0.0]
        drag = [rows[index]["cd"] for index in within]
        cycles.append(
            {
                "start_tstar": start,
                "end_tstar": end,
                "period_tstar": end - start,
                "cl_half_peak_to_peak": 0.5 * (max(lift) - min(lift)),
                "cd_half_peak_to_peak": 0.5 * (max(drag) - min(drag)),
                "cd_mean": statistics.mean(drag),
                "sample_count": len(within),
            }
        )
    return cycles


def analyze(result: dict, rows: list[dict[str, float]]) -> dict:
    if result.get("status") != "trial_complete" or result["case"]["reynolds"] != 300:
        raise ValueError("T48 requires a completed Re=300 T35 trial")
    window = result["summary"]["window"]
    start, end = window["start_tstar"], window["end_tstar"]
    completed_tstar = result["summary"]["completed_tstar"]
    if start <= 0.0 or not math.isclose(end, completed_tstar, rel_tol=1.0e-12):
        raise ValueError("Re=300 requires an explicitly selected final-tail window")
    selected = [row for row in rows if start <= row["tstar"] <= end]
    if len(selected) != window["sample_count"] or len(selected) < 3:
        raise ValueError("Load CSV does not match the completed diagnostic window")
    mean_cd = statistics.mean(row["cd"] for row in selected)
    axis = principal_axis(selected)
    if not math.isclose(mean_cd, window["cd_mean"], rel_tol=1.0e-12):
        raise ValueError("Load CSV drag mean differs from the T35 summary")
    for index, name in enumerate(("cl_y_mean", "cl_z_mean")):
        if not math.isclose(
            axis["mean_lift_vector"][index],
            window[name],
            rel_tol=1.0e-12,
            abs_tol=1.0e-14,
        ):
            raise ValueError("Load CSV lift mean differs from the T35 summary")
    projected = [
        sum(
            axis["oscillation_axis"][index]
            * (row[name] - axis["mean_lift_vector"][index])
            for index, name in enumerate(("cl_y", "cl_z"))
        )
        for row in selected
    ]
    times = [row["tstar"] for row in selected]
    maximum_sample_spacing = max(right - left for left, right in zip(times, times[1:]))
    samples_per_reference_period = 1.0 / (
        REFERENCE["strouhal"] * maximum_sample_spacing
    )
    crossings = upward_crossings(times, projected)
    cycles = complete_cycles(selected, projected, crossings)
    minimum_samples_per_measured_cycle = (
        min(cycle["period_tstar"] / maximum_sample_spacing for cycle in cycles)
        if cycles
        else None
    )
    if cycles:
        periods = [cycle["period_tstar"] for cycle in cycles]
        amplitudes = [cycle["cl_half_peak_to_peak"] for cycle in cycles]
        period_mean = statistics.mean(periods)
        strouhal = 1.0 / period_mean
        amplitude_mean = statistics.mean(amplitudes)
        amplitude_half = len(amplitudes) // 2
        amplitude_drift = (
            abs(
                statistics.mean(amplitudes[amplitude_half:])
                - statistics.mean(amplitudes[:amplitude_half])
            )
            / amplitude_mean
            if amplitude_half and amplitude_mean > 0.0
            else None
        )
        period_cv = statistics.pstdev(periods) / period_mean
        cd_amplitude = statistics.mean(
            cycle["cd_half_peak_to_peak"] for cycle in cycles
        )
    else:
        strouhal = amplitude_mean = amplitude_drift = period_cv = cd_amplitude = None
    values = {
        "cd_mean": mean_cd,
        "cl_mean_magnitude": axis["mean_lift_magnitude"],
        "strouhal": strouhal,
        "cd_oscillation_amplitude": cd_amplitude,
        "cl_oscillation_amplitude": amplitude_mean,
    }
    reference_differences = {
        name: abs(value - REFERENCE[name]) / REFERENCE[name]
        if value is not None
        else None
        for name, value in values.items()
    }
    alignment = axis["absolute_mean_to_oscillation_axis_alignment"]
    lift_amplitude_comparable = (
        alignment is not None and alignment >= MIN_MEAN_TO_OSCILLATION_AXIS_ALIGNMENT
    )
    if not lift_amplitude_comparable:
        reference_differences["cl_oscillation_amplitude"] = None
    adequately_sampled = (
        samples_per_reference_period >= MIN_SAMPLES_PER_REFERENCE_PERIOD
        and (
            minimum_samples_per_measured_cycle is None
            or minimum_samples_per_measured_cycle >= MIN_SAMPLES_PER_REFERENCE_PERIOD
        )
    )
    if not adequately_sampled:
        status = "undersampled_loads"
    elif len(cycles) < 5:
        status = "insufficient_cycles"
    else:
        status = "diagnostic_complete"
    return {
        "status": status,
        "full_p2_ibm_acceptance": "not_assessed",
        "window": {
            "start_tstar": start,
            "end_tstar": end,
            "sample_count": len(selected),
            "mean_sample_spacing_tstar": (selected[-1]["tstar"] - selected[0]["tstar"])
            / (len(selected) - 1),
            "maximum_sample_spacing_tstar": maximum_sample_spacing,
            "samples_per_reference_period_at_max_gap": samples_per_reference_period,
            "minimum_samples_per_measured_cycle_at_max_gap": (
                minimum_samples_per_measured_cycle
            ),
            "minimum_samples_per_reference_period": MIN_SAMPLES_PER_REFERENCE_PERIOD,
        },
        "mean_lift_and_oscillation": axis,
        "strouhal_method": (
            "reciprocal mean interval between upward zero crossings of the "
            "signed, demeaned transverse-force principal component"
        ),
        "amplitude_method": (
            "mean half peak-to-peak over complete PCA lift cycles; drag sampled "
            "over the same cycles"
        ),
        "upward_crossing_times_tstar": crossings,
        "complete_cycle_count": len(cycles),
        "cycles": cycles,
        "period_coefficient_of_variation": period_cv,
        "first_to_last_half_cl_amplitude_relative_change": amplitude_drift,
        "measured": values,
        "reference": REFERENCE,
        "lift_amplitude_reference_comparison": {
            "status": (
                "comparable"
                if lift_amplitude_comparable
                else "not_comparable_mean_and_oscillation_axes"
            ),
            "minimum_absolute_axis_alignment": (MIN_MEAN_TO_OSCILLATION_AXIS_ALIGNMENT),
            "basis": "temporary diagnostic comparability convention; not a physical acceptance threshold",
        },
        "reference_source": {
            "force_coefficients_and_amplitudes": {
                "url": REFERENCE_SOURCE + "#page=24",
                "printed_page": 42,
            },
            "strouhal": {
                "url": REFERENCE_SOURCE + "#page=25",
                "printed_page": 43,
            },
        },
        "relative_reference_difference": reference_differences,
        "not_assessed": [
            "physics tolerances, single-plane symmetry and amplitude stationarity",
            "lift amplitude comparison if the mean and oscillation axes differ",
            "grid, tessellation, interface and boundary sensitivity",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t35_result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result_path = args.t35_result.resolve(strict=True)
    result = json.loads(result_path.read_text())
    rows = load_rows(
        result_path.parent / "loads.csv", result["evidence"]["loads_csv_sha256"]
    )
    report = analyze(result, rows)
    report["evidence"] = {
        "t35_result_sha256": sha256_file(result_path),
        "loads_csv_sha256": sha256_file(result_path.parent / "loads.csv"),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T48 {report['status']}: {output}")
    raise SystemExit(report["status"] != "diagnostic_complete")


if __name__ == "__main__":
    main()
