"""Compare Re=250 sphere grid and one-factor trials without declaring P2 acceptance."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from T35_re250_sparse import case_settings, input_vector
from T34_sparse_sphere_bits import input_sponge_thicknesses
from sphere_layout_reference import level_counts, read_layout
from T40_re250_fixed_gates import assess as assess_fixed_gates
from T40_re250_fixed_gates import (
    finite_number,
    matches_protocol_final_window,
    sha256_file,
)
from T45_three_grid_static import SPECS, physical_box_sets, physical_hashes
from generate_l5_sensitivity_cases import (
    VARIANTS,
    input_settings,
    load_baseline,
    variant,
)


CD_SENSITIVITY_LIMIT = 0.01
CL_SENSITIVITY_LIMIT = 0.03
CD_GRID_LIMIT = 0.02
CL_GRID_LIMIT = 0.05
GRID_NAMES = tuple(SPECS)
PATH_KEYS = {"package.path", "refinement.layout_file"}
PROTOCOL = Path(__file__).with_name("ACCEPTANCE.md")


def linked_report(path: Path, case: dict, expected_status: set[str]) -> dict:
    report = json.loads(path.read_text())
    if report["status"] not in expected_status:
        raise ValueError(f"{path} has no completed result")
    if (
        Path(report["package"]).resolve() != case["package"]
        or report["package_header_sha256"] != case["header_sha256"]
        or report["input_sha256"] != case["input_sha256"]
        or report["layout_sha256"] != case["layout_sha256"]
    ):
        raise ValueError(f"{path} refers to a different package, input or layout")
    return report


def auxiliary_gates(entry: dict, case: dict) -> dict:
    result = {
        "t40": "not_run",
        "t40_protocol_current": None,
        "t40_steady_passed": None,
        "t41": "not_run",
        "t34": "not_run",
        "report_sha256": {},
    }
    if "t40" in entry or "t36" in entry:
        if "t40" not in entry or "t36" not in entry:
            raise ValueError("T36 and T40 must be supplied together")
        t36_path = Path(entry["t36"]).resolve(strict=True)
        t40_path = Path(entry["t40"]).resolve(strict=True)
        wall = json.loads(t36_path.read_text())
        actual = json.loads(t40_path.read_text())
        loads = None
        if "load_fluctuations" in actual:
            loads = Path(entry["t35"]).resolve().with_name("loads.csv")
            if not loads.exists():
                loads = loads.with_suffix(".csv.gz")
        recalculated = assess_fixed_gates(case["t35"], wall, case["t35_sha256"], loads)
        if (
            actual["status"] != recalculated["status"]
            or actual.get("scalar_status") != recalculated.get("scalar_status")
            or actual.get("load_fluctuations") != recalculated.get("load_fluctuations")
            or actual["checks"] != recalculated["checks"]
            or actual["evidence"]["t35_result_sha256"] != case["t35_sha256"]
            or actual["evidence"]["near_wall_summary_sha256"] != sha256_file(t36_path)
        ):
            raise ValueError("T40 differs from the linked T35/T36 evidence")
        result["t40"] = actual["status"]
        result["t40_protocol_current"] = actual["evidence"][
            "protocol_sha256"
        ] == sha256_file(PROTOCOL)
        result["t40_steady_passed"] = actual[
            "status"
        ] != "load_fluctuation_alert" and all(
            actual["checks"][name]["passed"] is True
            for name in (
                "cd_half_window_relative_difference",
                "cl_half_window_vector_difference",
            )
        )
        result["report_sha256"]["t36"] = sha256_file(t36_path)
        result["report_sha256"]["t40"] = sha256_file(t40_path)
    if "t41" in entry:
        path = Path(entry["t41"]).resolve(strict=True)
        report = linked_report(
            path,
            case,
            {"l5_support_verified", "l5_solver_contract_verified"},
        )
        mode = case["manifest"]["coverage_mode"]
        expected = (
            "l5_solver_contract_verified"
            if mode == "solver_contract"
            else "l5_support_verified"
        )
        if (
            report["status"] != expected
            or report["coverage_mode"] != mode
            or Path(report["layout"]).resolve() != case["layout"]
            or report["manifest_sha256"] != case["manifest_sha256"]
        ):
            raise ValueError("T41 does not audit this case and coverage mode")
        result["t41"] = report["status"]
        result["report_sha256"]["t41"] = sha256_file(path)
    if "t34" in entry:
        runs = set()
        failed = False
        result["report_sha256"]["t34"] = []
        for name in entry["t34"]:
            path = Path(name).resolve(strict=True)
            report = linked_report(path, case, {"passed", "failed"})
            if report["level_cells"] != case["manifest"]["level_cells"]:
                raise ValueError("T34 level sizes differ from the case")
            if case["name"] != "baseline" and (
                Path(report["case_manifest"]).resolve()
                != case["directory"] / "manifest.json"
            ):
                raise ValueError("T34 was not run with this case manifest")
            runs.update((run["steps"], run["ranks"]) for run in report["runs"])
            failed |= report["status"] == "failed"
            result["report_sha256"]["t34"].append(sha256_file(path))
        expected = {(step, rank) for step in (0, 1, 2, 10) for rank in (1, 2, 4)}
        result["t34"] = (
            "failed" if failed else "passed" if runs == expected else "incomplete"
        )
    return result


def required_automatic_gates(name: str, gates: dict) -> bool:
    if (
        not gates["t40_protocol_current"]
        or gates["t41"] not in ("l5_support_verified", "l5_solver_contract_verified")
        or gates["t34"] != "passed"
    ):
        return False
    if name in ("baseline", "D192"):
        return gates["t40"] == "automatic_subset_passed"
    return gates["t40_steady_passed"] is True


def load_case(entry: dict, name: str) -> dict:
    directory = Path(entry["case"]).resolve(strict=True)
    inputs = directory / "inputs"
    layout = directory / "refinement_layout.txt"
    package = directory / "package"
    manifest_path = directory / "manifest.json"
    t35_path = Path(entry["t35"]).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    t35 = json.loads(t35_path.read_text())
    settings = case_settings(inputs)
    input_sha256 = sha256_file(inputs)
    layout_sha256 = sha256_file(layout)
    header_sha256 = sha256_file(package / "Header")
    if (
        manifest["status"] not in ("static_candidate_only", "prepared_not_run")
        or manifest["input_sha256"] != input_sha256
        or manifest["layout_sha256"] != layout_sha256
        or manifest.get("level_count", 6) != 6
        or manifest["support_buffer_cells"] != 2
    ):
        raise ValueError(f"{name}: case files differ from their static manifest")
    version = (package / "Complete").read_text().strip()
    if version != manifest.get("package_version_requested", "LBM3D_CASE_V20"):
        raise ValueError(f"{name}: package version differs from its case")
    levels = read_layout(layout, expected_levels=6)
    if (
        level_counts(levels) != manifest["level_cells"]
        or [len(boxes) for boxes in levels] != manifest["level_boxes"]
        or settings["level_cells"] != manifest["level_cells"]
    ):
        raise ValueError(f"{name}: layout counts differ from the case")
    source = inputs.read_text()
    values = input_settings(source)
    prob_lo = input_vector(source, "geometry.prob_lo", float)
    prob_hi = input_vector(source, "geometry.prob_hi", float)
    sponge_thicknesses = input_sponge_thicknesses(source)
    reserved_widths = tuple(
        map(int, (package / "Header").read_text().splitlines()[5].split())
    )
    has_sponge = (package / "Header").read_text().splitlines()[6].split()[-1] == "1"
    if reserved_widths != (0, 0) or has_sponge != any(sponge_thicknesses):
        raise ValueError(f"{name}: V20 sponge metadata disagrees with inputs")
    physical = {
        "prob_lo": prob_lo,
        "prob_hi": prob_hi,
        "base_cells": settings["domain_cells"],
        "sphere_center": settings["center"],
        "sphere_diameter": settings["diameter"],
        "sphere_subdivisions": settings["subdivisions"],
        "speed": settings["speed"],
        "wake_perturbation_amplitude": settings["perturbation"],
        "coarse_width": settings["coarse_dt"],
        "reynolds": 250,
        "runtime_viscosity_required": settings["speed"] * settings["diameter"] / 250,
        "x_min_sponge_thickness_cells": sponge_thicknesses[0],
        "x_max_sponge_thickness_cells": sponge_thicknesses[1],
        "periodic": input_vector(source, "geometry.is_periodic", int),
    }
    for key, expected in physical.items():
        if key not in manifest:
            continue
        actual = tuple(manifest[key]) if isinstance(expected, tuple) else manifest[key]
        matched = (
            math.isclose(actual, expected, rel_tol=1.0e-13)
            if isinstance(expected, float)
            else actual == expected
        )
        if not matched:
            raise ValueError(f"{name}: {key} differs from the case manifest")
    evidence = t35["evidence"]
    summary = t35["summary"]
    window = summary["window"]
    window_key = (window["start_tstar"], window["end_tstar"])
    expected_evidence = {
        "input_sha256": input_sha256,
        "layout_sha256": layout_sha256,
        "package_header_sha256": header_sha256,
    }
    if (
        t35["status"] != "trial_complete"
        or any(evidence.get(key) != digest for key, digest in expected_evidence.items())
        or not evidence.get("solver_sha256")
        or t35["case"]["reynolds"] != 250
        or not math.isclose(
            t35["case"]["viscosity"],
            settings["speed"] * settings["diameter"] / 250,
            rel_tol=1.0e-13,
        )
        or t35["case"]["sphere_subdivisions"] != settings["subdivisions"]
        or t35["case"]["wake_perturbation_amplitude"] != settings["perturbation"]
        or t35["case"]["domain_cells"] != list(settings["domain_cells"])
        or summary["level_cells"] != manifest["level_cells"]
        or not matches_protocol_final_window(summary)
    ):
        raise ValueError(f"{name}: T35 is not this case's fixed Re=250 window")
    cd = finite_number(window["cd_mean"], f"{name} Cd")
    cl = math.hypot(
        finite_number(window["cl_y_mean"], f"{name} CL_y"),
        finite_number(window["cl_z_mean"], f"{name} CL_z"),
    )
    if cd <= 0:
        raise ValueError(f"{name}: mean Cd must be positive")
    result = {
        "name": name,
        "directory": directory,
        "package": package,
        "layout": layout,
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "inputs": values,
        "levels": levels,
        "settings": settings,
        "t35": t35,
        "t35_sha256": sha256_file(t35_path),
        "input_sha256": input_sha256,
        "layout_sha256": layout_sha256,
        "header_sha256": header_sha256,
        "solver_sha256": evidence["solver_sha256"],
        "window": {
            "start_tstar": window_key[0],
            "end_tstar": window_key[1],
            "sample_count": window["sample_count"],
            "completed_tstar": summary["completed_tstar"],
        },
        "prob_lo": prob_lo,
        "prob_hi": prob_hi,
        "cd": cd,
        "cl": cl,
    }
    result["gates"] = auxiliary_gates(entry, result)
    return result


def relative_change(a: float, b: float) -> float | None:
    return abs(a - b) / abs(b) if b != 0.0 else None


def comparison(
    a: dict, b: dict, cd_limit: float | None, cl_limit: float | None
) -> dict:
    cd_change = relative_change(a["cd"], b["cd"])
    cl_change = relative_change(a["cl"], b["cl"])
    return {
        "cd_relative_change": cd_change,
        "cd_limit": cd_limit,
        "cd_passed": (
            cd_change <= cd_limit
            if cd_change is not None and cd_limit is not None
            else None
        ),
        "cl_relative_change": cl_change,
        "cl_limit": cl_limit,
        "cl_passed": (
            cl_change <= cl_limit
            if cl_change is not None and cl_limit is not None
            else None
        ),
    }


def compare_sensitivities(baseline: dict, cases: dict[str, dict]) -> dict:
    if set(cases) != set(VARIANTS):
        raise ValueError("Sensitivity suite needs all seven one-factor cases")
    results = {}
    baseline_settings = {
        key: value for key, value in baseline["inputs"].items() if key not in PATH_KEYS
    }
    for name in VARIANTS:
        case = cases[name]
        expected_levels, input_changes, factor, _ = variant(name, baseline["levels"])
        case_settings_without_paths = {
            key: value for key, value in case["inputs"].items() if key not in PATH_KEYS
        }
        if (
            case["manifest"]["variant"] != name
            or case["manifest"]["baseline_layout_sha256"] != baseline["layout_sha256"]
            or case["manifest"]["baseline_input_sha256"] != baseline["input_sha256"]
            or case["manifest"]["changed_factor"] != factor
            or case["manifest"]["input_changes_excluding_paths"] != input_changes
            or case_settings_without_paths != {**baseline_settings, **input_changes}
            or [sorted(level) for level in case["levels"]]
            != [sorted(level) for level in expected_levels]
            or case["settings"]["speed"] != baseline["settings"]["speed"]
            or case["settings"]["diameter"] != baseline["settings"]["diameter"]
            or case["settings"]["center"] != baseline["settings"]["center"]
            or case["settings"]["perturbation"] != baseline["settings"]["perturbation"]
        ):
            raise ValueError(
                f"{name}: more than the declared sensitivity factor changed"
            )
        results[name] = comparison(
            case, baseline, CD_SENSITIVITY_LIMIT, CL_SENSITIVITY_LIMIT
        )
    return results


def compare_grids(cases: dict[str, dict], baseline: dict) -> dict:
    if set(cases) != set(GRID_NAMES):
        raise ValueError("Grid suite needs D96, D144 and D192")
    physical = None
    reference = cases["D192"]
    for name in GRID_NAMES:
        case = cases[name]
        _, width, cells, _ = SPECS[name]
        boxes = physical_box_sets(case["levels"], width)
        if (
            case["manifest"]["variant"] != f"grid_convergence_{name}"
            or tuple(case["manifest"]["base_cells"]) != cells
            or case["manifest"]["cells_per_diameter"] != int(name[1:])
            or case["manifest"]["physical_refined_box_sha256_by_level"]
            != physical_hashes(boxes)
            or case["manifest"]["source_b_layout_sha256"] != baseline["layout_sha256"]
            or not math.isclose(case["settings"]["coarse_dt"], float(width))
            or case["settings"]["speed"] != reference["settings"]["speed"]
            or case["settings"]["diameter"] != reference["settings"]["diameter"]
            or case["settings"]["center"] != reference["settings"]["center"]
            or case["settings"]["perturbation"] != reference["settings"]["perturbation"]
            or case["settings"]["subdivisions"] != reference["settings"]["subdivisions"]
            or case["prob_lo"] != reference["prob_lo"]
            or case["prob_hi"] != reference["prob_hi"]
            or case["settings"]["speed"] != baseline["settings"]["speed"]
            or case["settings"]["diameter"] != baseline["settings"]["diameter"]
            or case["settings"]["center"] != baseline["settings"]["center"]
            or case["settings"]["perturbation"] != baseline["settings"]["perturbation"]
            or case["settings"]["subdivisions"] != baseline["settings"]["subdivisions"]
            or case["prob_lo"] != baseline["prob_lo"]
            or case["prob_hi"] != baseline["prob_hi"]
            or case["manifest"]["physical_sponge_width"] != 24
            or not math.isclose(
                case["settings"]["coarse_dt"]
                * case["manifest"]["x_min_sponge_thickness_cells"],
                24,
            )
            or not math.isclose(
                case["settings"]["coarse_dt"]
                * case["manifest"]["x_max_sponge_thickness_cells"],
                24,
            )
        ):
            raise ValueError(f"{name}: physical grid controls differ")
        if physical is None:
            physical = boxes
        elif boxes != physical:
            raise ValueError("Three grid cases do not share all physical refined boxes")
    return {
        "D96_to_D144": comparison(cases["D96"], cases["D144"], None, None),
        "D144_to_D192": comparison(
            cases["D144"], cases["D192"], CD_GRID_LIMIT, CL_GRID_LIMIT
        ),
        "shared_refined_box_sha256_by_level": physical_hashes(physical),
    }


def evaluate(suite: dict) -> dict:
    baseline = load_case(suite["baseline"], "baseline")
    load_baseline(baseline["directory"])
    sensitivities = {
        name: load_case(entry, name) for name, entry in suite["sensitivities"].items()
    }
    grids = {name: load_case(entry, name) for name, entry in suite["grids"].items()}
    sensitivity_results = compare_sensitivities(baseline, sensitivities)
    grid_results = compare_grids(grids, baseline)
    numeric = [
        passed
        for item in (
            *sensitivity_results.values(),
            grid_results["D144_to_D192"],
        )
        for passed in (item["cd_passed"], item["cl_passed"])
    ]
    cases = {"baseline": baseline, **sensitivities, **grids}
    solver_hashes = sorted({case["solver_sha256"] for case in cases.values()})
    windows = sorted(
        {
            (case["window"]["start_tstar"], case["window"]["end_tstar"])
            for case in cases.values()
        }
    )
    comparable = len(solver_hashes) == 1 and len(windows) == 1
    if not comparable:
        for item in (*sensitivity_results.values(), grid_results["D144_to_D192"]):
            item["cd_passed"] = None
            item["cl_passed"] = None
    status = (
        "cross_case_not_comparable_solver"
        if len(solver_hashes) != 1
        else "cross_case_not_comparable_window"
        if len(windows) != 1
        else "cross_case_numeric_failed"
        if False in numeric
        else "cross_case_numeric_incomplete"
        if None in numeric
        else "cross_case_numeric_passed"
    )
    return {
        "status": status,
        "full_p2_ibm_acceptance": "not_assessed",
        "solver_binary_sha256_values": solver_hashes,
        "same_solver_binary": len(solver_hashes) == 1,
        "comparison_window": list(windows[0]) if len(windows) == 1 else None,
        "same_comparison_window": len(windows) == 1,
        "numeric_comparisons_valid": comparable,
        "numeric_comparisons": {
            "sensitivities_relative_to_baseline": sensitivity_results,
            "three_grids": grid_results,
        },
        "case_evidence": {
            name: {
                "case": str(case["directory"]),
                "input_sha256": case["input_sha256"],
                "layout_sha256": case["layout_sha256"],
                "package_header_sha256": case["header_sha256"],
                "solver_sha256": case["solver_sha256"],
                "window": case["window"],
                "t35_result_sha256": case["t35_sha256"],
                "automatic_gates": case["gates"],
                "required_automatic_gates_passed": required_automatic_gates(
                    name, case["gates"]
                ),
                "cd": case["cd"],
                "cl_mean_vector_magnitude": case["cl"],
            }
            for name, case in cases.items()
        },
        "pending_manual_or_separate_checks": [
            "persistent load oscillation and final steady regime",
            "near-wall connected reverse-flow patches across grid levels",
            "alpha<0.01 positivity and minimum-speed interpretation",
            "initial macro fields on common physical centers across sensitivity cases",
            "required T34/T41 and case-specific T40 gates when incomplete or failed",
            "Re100 and Re300 regime validation after Re250 acceptance",
        ],
        "protocol_sha256": sha256_file(PROTOCOL),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    suite_path = args.suite.resolve(strict=True)
    report = evaluate(json.loads(suite_path.read_text()))
    report["suite_sha256"] = sha256_file(suite_path)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T49 {report['status']}: {output}")
    raise SystemExit(
        report["status"] != "cross_case_numeric_passed"
        or not all(
            case["required_automatic_gates_passed"]
            for case in report["case_evidence"].values()
        )
    )


if __name__ == "__main__":
    main()
