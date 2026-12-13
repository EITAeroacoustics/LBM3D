"""Compare the fixed Re=100/300 D144 and D192 sphere grid results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from T34_sparse_sphere_bits import manifest_geometry
from T35_re250_sparse import case_settings
from sphere_layout_reference import read_layout
from T40_re250_fixed_gates import finite_number, sha256_file
from T45_three_grid_static import SPECS, physical_box_sets, physical_hashes
from T53_re100_re300_fixed_gates import assess as assess_fixed_gates


GRID_NAMES = tuple(SPECS)
LIMITS = {
    100: {"cd_mean": 0.02, "wake_length_from_rear_in_diameter": 0.05},
    300: {"cd_mean": 0.02, "cl_mean_magnitude": 0.05, "strouhal": 0.05},
}
STABILITY_CHECKS = {
    100: (
        "predeclared_final_window",
        "diagnostic_complete",
        "cd_half_window_relative_difference",
        "cl_half_window_vector_difference",
        "axisymmetry_rings_complete",
    ),
    300: (
        "predeclared_final_window",
        "diagnostic_complete",
        "complete_cycles",
        "minimum_samples_per_cycle",
        "period_coefficient_of_variation",
        "cl_amplitude_half_window_relative_change",
        "cd_half_window_relative_difference",
    ),
}


def load_case(name: str, entry: dict, reynolds: int) -> dict:
    case = Path(entry["case"]).resolve(strict=True)
    inputs = case / "inputs"
    layout = case / "refinement_layout.txt"
    manifest_path = case / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    settings = case_settings(inputs)
    _, viscosity = manifest_geometry(manifest_path, inputs.read_text(), inputs, layout)
    t35_path = Path(entry["t35"]).resolve(strict=True)
    diagnostic_path = Path(entry["diagnostic"]).resolve(strict=True)
    t35 = json.loads(t35_path.read_text())
    diagnostic = json.loads(diagnostic_path.read_text())
    source = Path(manifest["source_case"]).resolve(strict=True)
    source_manifest = source / "manifest.json"
    source_record = json.loads(source_manifest.read_text())
    source_package_header = source / "package/Header"
    _, width, cells, _ = SPECS[name]
    physical = physical_box_sets(read_layout(layout, expected_levels=6), width)
    hashes = physical_hashes(physical)
    if (
        manifest["reynolds"] != reynolds
        or manifest["source_manifest_sha256"] != sha256_file(source_manifest)
        or manifest["source_package_header_sha256"]
        != sha256_file(source_package_header)
        or manifest["input_sha256"] != sha256_file(inputs)
        or manifest["layout_sha256"] != sha256_file(layout)
        or tuple(manifest["base_cells"]) != cells
        or not math.isclose(manifest["coarse_width"], float(width))
        or source_record["variant"] != f"grid_convergence_{name}"
        or source_record["physical_refined_box_sha256_by_level"] != hashes
        or t35["status"] != "trial_complete"
        or t35["case"]["reynolds"] != reynolds
        or not math.isclose(t35["case"]["viscosity"], viscosity)
        or t35["case"]["package_version"] != settings["version"]
        or t35["case"]["center"] != list(settings["center"])
        or t35["case"]["sphere_subdivisions"] != settings["subdivisions"]
        or t35["case"]["speed"] != settings["speed"]
        or t35["case"]["diameter"] != settings["diameter"]
        or t35["case"]["domain_cells"] != list(cells)
        or t35["case"]["level_cells"] != manifest["level_cells"]
        or t35["summary"]["level_cells"] != manifest["level_cells"]
        or t35["case"]["wake_perturbation_amplitude"]
        != manifest["wake_perturbation_amplitude"]
        or t35["evidence"]["input_sha256"] != sha256_file(inputs)
        or t35["evidence"]["layout_sha256"] != sha256_file(layout)
        or t35["evidence"]["package_header_sha256"]
        != sha256_file(settings["package"] / "Header")
    ):
        raise ValueError(f"{name}: grid case or T35 provenance differs")
    fixed = assess_fixed_gates(t35, diagnostic, sha256_file(t35_path), reynolds)
    window = t35["summary"]["window"]
    values = {"cd_mean": finite_number(window["cd_mean"], "mean Cd")}
    if reynolds == 100:
        zero = diagnostic["reattachment"]["first_recovery_zero"]
        values["wake_length_from_rear_in_diameter"] = (
            finite_number(zero["from_rear_in_diameter"], "wake length")
            if zero is not None
            else None
        )
    else:
        values["cl_mean_magnitude"] = math.hypot(
            finite_number(window["cl_y_mean"], "mean Cl_y"),
            finite_number(window["cl_z_mean"], "mean Cl_z"),
        )
        values["strouhal"] = (
            finite_number(diagnostic["measured"]["strouhal"], "Strouhal")
            if diagnostic["measured"]["strouhal"] is not None
            else None
        )
    return {
        "name": name,
        "case": str(case),
        "source_b_layout_sha256": source_record["source_b_layout_sha256"],
        "physical_box_hashes": hashes,
        "physical": {
            "prob_lo": manifest["prob_lo"],
            "prob_hi": manifest["prob_hi"],
            "sphere_center": manifest["sphere_center"],
            "sphere_diameter": manifest["sphere_diameter"],
            "sphere_subdivisions": manifest["sphere_subdivisions"],
            "speed": manifest["speed"],
            "wake_perturbation_amplitude": manifest["wake_perturbation_amplitude"],
            "periodic": manifest["periodic"],
            "x_min_sponge_thickness": (
                manifest["coarse_width"] * manifest["x_min_sponge_thickness_cells"]
            ),
            "x_max_sponge_thickness": (
                manifest["coarse_width"] * manifest["x_max_sponge_thickness_cells"]
            ),
        },
        "solver_sha256": t35["evidence"]["solver_sha256"],
        "window": [window["start_tstar"], window["end_tstar"]],
        "values": values,
        "stability_passed": all(
            fixed["checks"].get(check, {}).get("passed") is True
            for check in STABILITY_CHECKS[reynolds]
        ),
        "fixed_scalar_status": fixed["status"],
        "evidence": {
            "manifest_sha256": sha256_file(manifest_path),
            "t35_result_sha256": sha256_file(t35_path),
            "diagnostic_sha256": sha256_file(diagnostic_path),
            "fixed_protocol_sha256": fixed["evidence"]["protocol_sha256"],
        },
    }


def evaluate(cases: dict[str, dict], reynolds: int) -> dict:
    if reynolds not in LIMITS or set(cases) != set(GRID_NAMES):
        raise ValueError("T54 requires Re=100 or Re=300 and D96/D144/D192")
    reference = cases["D192"]
    comparable = all(
        case["physical_box_hashes"] == reference["physical_box_hashes"]
        and case["physical"] == reference["physical"]
        and case["source_b_layout_sha256"] == reference["source_b_layout_sha256"]
        and case["solver_sha256"] == reference["solver_sha256"]
        for case in cases.values()
    )
    required_names = GRID_NAMES if reynolds == 100 else ("D144", "D192")
    stable = all(cases[name]["stability_passed"] for name in required_names)
    differences = {}
    for key, limit in LIMITS[reynolds].items():
        coarse = cases["D144"]["values"][key]
        fine = reference["values"][key]
        difference = (
            abs(coarse - fine) / abs(fine)
            if coarse is not None and fine is not None and fine != 0
            else None
        )
        differences[key] = {
            "D144": coarse,
            "D192": fine,
            "relative_difference": difference,
            "limit": limit,
            "passed": None if difference is None else difference <= limit,
        }
    passed = (
        comparable
        and stable
        and reference["fixed_scalar_status"] == "automatic_subset_passed"
        and all(item["passed"] is True for item in differences.values())
    )
    return {
        "status": "grid_scalar_subset_passed"
        if passed
        else "grid_scalar_subset_failed",
        "full_p2_ibm_acceptance": "not_assessed",
        "reynolds": reynolds,
        "shared_physical_grid_and_solver": comparable,
        "required_grids_stable": stable,
        "D192_fixed_scalar_status": reference["fixed_scalar_status"],
        "D144_to_D192": differences,
        "cases": cases,
        "not_assessed": [
            "near-wall convergence and connected reverse-flow patches",
            "persistent oscillation or outer-boundary interference",
            "mass, positivity and rank-bitwise evidence",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    suite_path = args.suite.resolve(strict=True)
    suite = json.loads(suite_path.read_text())
    reynolds = suite["reynolds"]
    if set(suite["grids"]) != set(GRID_NAMES) or reynolds not in LIMITS:
        raise ValueError("Suite needs Re=100/300 and D96/D144/D192")
    cases = {
        name: load_case(name, suite["grids"][name], reynolds) for name in GRID_NAMES
    }
    report = evaluate(cases, reynolds)
    report["evidence"] = {
        "suite_sha256": sha256_file(suite_path),
        "script_sha256": sha256_file(Path(__file__)),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T54 {report['status']}: {output}")
    raise SystemExit(report["status"] != "grid_scalar_subset_passed")


if __name__ == "__main__":
    main()
