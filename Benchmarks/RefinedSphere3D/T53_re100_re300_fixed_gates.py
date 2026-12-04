"""Evaluate the predeclared Re=100/300 scalar gates from completed sphere trials."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from T40_re250_fixed_gates import criterion, finite_number, sha256_file

PROTOCOL = Path(__file__).with_name("RE100_RE300_ACCEPTANCE.md")
WINDOWS = {100: ((100.0, 150.0), (150.0, 200.0)), 300: ((140.0, 200.0), (200.0, 260.0))}


def check(value: float | None, limit: float) -> dict:
    return criterion(
        value,
        limit,
        None if value is None else value <= limit,
    )


def re100_checks(diagnostic: dict) -> dict:
    stationarity = diagnostic["stationarity_indicators"]
    rings = diagnostic["axisymmetry_rings"]
    groups = [group for ring in rings for group in ring["matched_radius_groups"]]
    ring_complete = len(rings) == 6 and all(
        ring["status"] == "assessed" and ring["matched_radius_groups"] for ring in rings
    )
    ring_checks = {}
    for name in (
        "axial_peak_to_peak_over_u",
        "radial_peak_to_peak_over_u",
        "azimuthal_peak_to_peak_over_u",
        "maximum_absolute_swirl_over_u",
    ):
        ring_checks[name] = check(
            max(finite_number(group[name], name) for group in groups)
            if ring_complete
            else None,
            0.01,
        )
    return {
        "diagnostic_complete": criterion(
            diagnostic["status"],
            "diagnostic_complete",
            diagnostic["status"] == "diagnostic_complete",
        ),
        "cd_half_window_relative_difference": check(
            finite_number(
                stationarity["cd_half_window_relative_difference"], "Cd half difference"
            ),
            0.005,
        ),
        "cl_half_window_vector_difference": check(
            finite_number(
                stationarity["mean_lift_vector_half_window_difference"],
                "CL half difference",
            ),
            0.002,
        ),
        "mean_lift_vector_magnitude": check(
            finite_number(diagnostic["mean_lift_vector_magnitude"], "mean CL"),
            0.005,
        ),
        "cd_reference_relative_difference": check(
            finite_number(
                diagnostic["cd_relative_reference_difference"],
                "Cd reference difference",
            ),
            0.05,
        ),
        "reattachment_relative_reference_difference": check(
            finite_number(
                diagnostic["reattachment_relative_reference_difference"],
                "wake length difference",
            )
            if diagnostic["reattachment_relative_reference_difference"] is not None
            else None,
            0.10,
        ),
        "axisymmetry_rings_complete": criterion(
            len(rings),
            6,
            ring_complete,
        ),
        **ring_checks,
    }


def re300_checks(t35: dict, diagnostic: dict) -> dict:
    window = t35["summary"]["window"]
    mean_cd = finite_number(window["cd_mean"], "mean Cd")
    if mean_cd <= 0:
        raise ValueError("Re=300 mean Cd must be positive")
    differences = diagnostic["relative_reference_difference"]
    return {
        "diagnostic_complete": criterion(
            diagnostic["status"],
            "diagnostic_complete",
            diagnostic["status"] == "diagnostic_complete",
        ),
        "complete_cycles": criterion(
            diagnostic["complete_cycle_count"],
            5,
            diagnostic["complete_cycle_count"] >= 5,
        ),
        "minimum_samples_per_cycle": criterion(
            diagnostic["window"]["minimum_samples_per_measured_cycle_at_max_gap"],
            20,
            None
            if diagnostic["window"]["minimum_samples_per_measured_cycle_at_max_gap"]
            is None
            else diagnostic["window"]["minimum_samples_per_measured_cycle_at_max_gap"]
            >= 20,
        ),
        "period_coefficient_of_variation": check(
            diagnostic["period_coefficient_of_variation"],
            0.05,
        ),
        "cl_amplitude_half_window_relative_change": check(
            diagnostic["first_to_last_half_cl_amplitude_relative_change"],
            0.10,
        ),
        "cd_half_window_relative_difference": check(
            abs(
                finite_number(window["cd_half_window_difference"], "Cd half difference")
            )
            / mean_cd,
            0.01,
        ),
        "cd_reference_relative_difference": check(
            differences["cd_mean"],
            0.05,
        ),
        "cl_reference_relative_difference": check(
            differences["cl_mean_magnitude"],
            0.15,
        ),
        "strouhal_reference_relative_difference": check(
            differences["strouhal"],
            0.10,
        ),
    }


def assess(t35: dict, diagnostic: dict, t35_sha256: str, reynolds: int) -> dict:
    if reynolds not in WINDOWS or t35.get("status") != "trial_complete":
        raise ValueError("T53 requires a completed Re=100 or Re=300 trial")
    if t35["case"]["reynolds"] != reynolds:
        raise ValueError("T53 Reynolds number differs from T35")
    if diagnostic["evidence"]["t35_result_sha256"] != t35_sha256:
        raise ValueError("T53 diagnostic refers to a different T35 result")
    window = t35["summary"]["window"]
    selected = (window["start_tstar"], window["end_tstar"])
    fixed_window = selected in WINDOWS[reynolds] and math.isclose(
        t35["summary"]["completed_tstar"],
        selected[1],
        rel_tol=1e-12,
    )
    checks = {
        "predeclared_final_window": criterion(selected, WINDOWS[reynolds], fixed_window)
    }
    if fixed_window:
        checks.update(
            re100_checks(diagnostic)
            if reynolds == 100
            else re300_checks(t35, diagnostic)
        )
    outcomes = [item["passed"] for item in checks.values()]
    status = (
        "automatic_subset_failed"
        if False in outcomes
        else "automatic_subset_incomplete"
        if None in outcomes
        else "automatic_subset_passed"
    )
    return {
        "status": status,
        "scope": f"Fixed Re={reynolds} T35/T47-or-T48 scalar subset",
        "full_p2_ibm_acceptance": "not_assessed",
        "evidence": {
            "t35_result_sha256": t35_sha256,
            "protocol_sha256": sha256_file(PROTOCOL),
        },
        "checks": checks,
        "not_assessed": [
            "persistent oscillation at Re=100 or visible boundary interference at Re=300",
            "D144/D192 grid convergence and all required near-wall checks",
            "mass, positivity, package and rank-bitwise evidence",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reynolds", type=int, choices=(100, 300))
    parser.add_argument("t35_result", type=Path)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t35_path = args.t35_result.resolve(strict=True)
    diagnostic_path = args.diagnostic.resolve(strict=True)
    report = assess(
        json.loads(t35_path.read_text()),
        json.loads(diagnostic_path.read_text()),
        sha256_file(t35_path),
        args.reynolds,
    )
    report["evidence"]["diagnostic_sha256"] = sha256_file(diagnostic_path)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T53 {report['status']}: {output}")
    raise SystemExit(report["status"] != "automatic_subset_passed")


if __name__ == "__main__":
    main()
