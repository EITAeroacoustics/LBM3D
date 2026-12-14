"""Check cross-case Re=250 comparisons and links to completed case evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T33_sparse_sphere import input_text  # noqa: E402
from T40_re250_fixed_gates import assess, sha256_file  # noqa: E402
from sphere_layout_reference import write_layout  # noqa: E402
from T49_re250_cross_case import (  # noqa: E402
    compare_grids,
    compare_sensitivities,
    comparison,
    evaluate,
    load_case,
    required_automatic_gates,
)
from T45_three_grid_static import (  # noqa: E402
    SPECS,
    base_boxes_from_header,
    common_refined_boxes,
    physical_box_sets,
    physical_hashes,
    scale_refined_boxes,
)
from T38_l4_surface_shell import FROZEN_LAYOUT, read_layout  # noqa: E402
from generate_l5_sensitivity_cases import VARIANTS, variant  # noqa: E402


def minimal_case(root: Path) -> tuple[dict, dict]:
    case = root / "case"
    package = case / "package"
    run = root / "run"
    package.mkdir(parents=True)
    run.mkdir()
    layout = case / "refinement_layout.txt"
    inputs = case / "inputs"
    levels = [[(0, 0, 0, 32, 32, 32)] for _ in range(6)]
    write_layout(layout, levels)
    inputs.write_text(input_text(package, layout, 5, 6))
    (package / "Complete").write_text("LBM3D_CASE_V23\n")
    (package / "Header").write_text(
        "LBM3D_CASE_V23\ndimensionless\n2 3 0 0 0 0\n0 0 0\n"
        "0 1 1\n1 0.1 0 0\nAMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0\n0\n0 384 0 192 0 192\n"
    )
    manifest = {
        "status": "static_candidate_only",
        "coverage_mode": "solver_contract",
        "support_buffer_cells": 2,
        "level_cells": [32768] * 6,
        "level_boxes": [1] * 6,
        "input_sha256": sha256_file(inputs),
        "layout_sha256": sha256_file(layout),
    }
    (case / "manifest.json").write_text(json.dumps(manifest))
    t35 = {
        "status": "trial_complete",
        "case": {
            "reynolds": 250,
            "viscosity": 0.0048,
            "sphere_subdivisions": 5,
            "wake_perturbation_amplitude": 0.01,
            "domain_cells": [192, 96, 96],
        },
        "summary": {
            "completed_tstar": 150,
            "level_cells": [32768] * 6,
            "window": {
                "start_tstar": 100,
                "end_tstar": 150,
                "sample_count": 301,
                "cd_mean": 0.701,
                "cd_half_window_difference": 0.003,
                "cl_y_mean": 0.059,
                "cl_z_mean": 0.0,
                "cl_y_half_window_difference": 0.001,
                "cl_z_half_window_difference": 0.0,
            },
        },
        "evidence": {
            "solver_sha256": "f" * 64,
            "input_sha256": sha256_file(inputs),
            "layout_sha256": sha256_file(layout),
            "package_header_sha256": sha256_file(package / "Header"),
        },
    }
    t35_path = run / "result.json"
    t35_path.write_text(json.dumps(t35))
    return {"case": str(case), "t35": str(t35_path)}, t35


def fake_sensitivity_cases() -> tuple[dict, dict[str, dict]]:
    base_levels = [[(0, 0, 0, 32, 32, 32)] for _ in range(6)]
    base_inputs = {
        "geometry.prob_lo": "0 0 0",
        "geometry.prob_hi": "384 192 192",
        "amr.n_cell": "192 96 96",
        "sphere.subdivisions": "5",
        "sponge.x_min.thickness_cells": "12",
        "sponge.x_max.thickness_cells": "12",
    }
    settings = {
        "speed": 0.1,
        "diameter": 12.0,
        "center": (96.0, 96.0, 96.0),
        "perturbation": 0.01,
    }
    baseline = {
        "levels": base_levels,
        "inputs": base_inputs,
        "settings": settings,
        "layout_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "cd": 0.701,
        "cl": 0.059,
    }
    cases = {}
    for name in VARIANTS:
        levels, changes, factor, _ = variant(name, base_levels)
        cases[name] = {
            "levels": levels,
            "inputs": {**base_inputs, **changes},
            "settings": {**settings, "subdivisions": 6 if name.endswith("_6") else 5},
            "manifest": {
                "variant": name,
                "baseline_layout_sha256": "a" * 64,
                "baseline_input_sha256": "b" * 64,
                "changed_factor": factor,
                "input_changes_excluding_paths": changes,
            },
            "cd": 0.701 * 1.005,
            "cl": 0.059 * 1.02,
        }
    return baseline, cases


class Re250CrossCaseTest(unittest.TestCase):
    def test_current_case_hash_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            entry, _ = minimal_case(Path(temporary))
            result = load_case(entry, "baseline")
            self.assertEqual(result["cd"], 0.701)
            package = Path(entry["case"]) / "package"
            (package / "Header").write_text((package / "Header").read_text() + "x\n")
            with self.assertRaisesRegex(ValueError, "fixed Re=250 window"):
                load_case(entry, "baseline")

    def test_only_predeclared_extended_window_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            entry, t35 = minimal_case(Path(temporary))
            result_path = Path(entry["t35"])
            t35["summary"]["window"].update({"start_tstar": 150.0, "end_tstar": 200.0})
            t35["summary"]["completed_tstar"] = 200.0
            result_path.write_text(json.dumps(t35))
            case = load_case(entry, "baseline")
            self.assertEqual(
                case["window"],
                {
                    "start_tstar": 150.0,
                    "end_tstar": 200.0,
                    "sample_count": 301,
                    "completed_tstar": 200.0,
                },
            )
            t35["summary"]["window"].update({"start_tstar": 100.0, "end_tstar": 150.0})
            result_path.write_text(json.dumps(t35))
            with self.assertRaisesRegex(ValueError, "fixed Re=250 window"):
                load_case(entry, "baseline")
            t35["summary"]["window"].update({"start_tstar": 150.0, "end_tstar": 200.0})
            t35["summary"]["completed_tstar"] = 200.0 + 5.0e-11
            result_path.write_text(json.dumps(t35))
            self.assertEqual(load_case(entry, "baseline")["window"]["end_tstar"], 200.0)
            t35["summary"]["window"].update({"start_tstar": 125.0, "end_tstar": 175.0})
            result_path.write_text(json.dumps(t35))
            with self.assertRaisesRegex(ValueError, "fixed Re=250 window"):
                load_case(entry, "baseline")

    def test_failed_t40_does_not_hide_numeric_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            entry, t35 = minimal_case(Path(temporary))
            case = Path(entry["case"])
            run = Path(entry["t35"]).parent
            wall = {
                "status": "diagnostic_only",
                "t35_result_sha256": sha256_file(Path(entry["t35"])),
                "package_header_sha256": t35["evidence"]["package_header_sha256"],
                "input_sha256": t35["evidence"]["input_sha256"],
                "layout_sha256": t35["evidence"]["layout_sha256"],
                "normal_x_max": -0.2,
                "alpha_ge_001": {
                    "cut_cell_count": 4,
                    "fluid_volume": 1.0,
                    "negative_fluid_volume": 0.02,
                },
            }
            t36 = run / "near_wall.json"
            t36.write_text(json.dumps(wall))
            fixed = assess(t35, wall, sha256_file(Path(entry["t35"])))
            fixed["evidence"]["near_wall_summary_sha256"] = sha256_file(t36)
            t40 = run / "fixed.json"
            t40.write_text(json.dumps(fixed))
            entry.update({"t36": str(t36), "t40": str(t40)})
            result = load_case(entry, "baseline")
            self.assertEqual(result["gates"]["t40"], "automatic_subset_failed")
            self.assertTrue(result["gates"]["t40_protocol_current"])
            self.assertTrue(result["gates"]["t40_steady_passed"])
            self.assertEqual(result["cd"], 0.701)
            self.assertEqual(result["directory"], case.resolve())
            fixed["evidence"]["protocol_sha256"] = "0" * 64
            t40.write_text(json.dumps(fixed))
            self.assertFalse(
                load_case(entry, "baseline")["gates"]["t40_protocol_current"]
            )

            # Equal half-window means cannot override a large alternating load.
            loads = run / "loads.csv"
            loads.write_text(
                "coarse_step,tstar,cd,cl_y,cl_z\n"
                + "".join(
                    f"{step},{step / 6},{0.701 + (-1) ** step * 0.01},0.059,0\n"
                    for step in range(1, 901)
                )
            )
            t35["runtime"] = {"load_interval": 1}
            t35["summary"]["completed_coarse_steps"] = 900
            t35["evidence"]["loads_csv_sha256"] = sha256_file(loads)
            Path(entry["t35"]).write_text(json.dumps(t35))
            wall["t35_result_sha256"] = sha256_file(Path(entry["t35"]))
            wall["alpha_ge_001"]["negative_fluid_volume"] = 0
            t36.write_text(json.dumps(wall))
            fixed = assess(t35, wall, wall["t35_result_sha256"], loads)
            fixed["evidence"]["near_wall_summary_sha256"] = sha256_file(t36)
            t40.write_text(json.dumps(fixed))
            gates = load_case(entry, "baseline")["gates"]
            self.assertEqual(gates["t40"], "load_fluctuation_alert")
            self.assertFalse(gates["t40_steady_passed"])
            fixed["load_fluctuations"]["large_fluctuations"] = False
            t40.write_text(json.dumps(fixed))
            with self.assertRaisesRegex(ValueError, "T40 differs"):
                load_case(entry, "baseline")

    def test_coarse_and_sensitivity_cases_require_steady_window(self) -> None:
        gates = {
            "t40": "automatic_subset_failed",
            "t40_protocol_current": True,
            "t40_steady_passed": True,
            "t41": "l5_solver_contract_verified",
            "t34": "passed",
        }
        self.assertTrue(required_automatic_gates("D144", gates))
        self.assertTrue(required_automatic_gates("l3_upstream", gates))
        self.assertFalse(required_automatic_gates("D192", gates))
        self.assertFalse(required_automatic_gates("baseline", gates))
        gates["t40_steady_passed"] = False
        self.assertFalse(required_automatic_gates("D96", gates))
        gates["t40_steady_passed"] = True
        gates["t40_protocol_current"] = False
        self.assertFalse(required_automatic_gates("D144", gates))

    def test_failed_t34_is_reported_without_losing_t35(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            entry, t35 = minimal_case(Path(temporary))
            run = Path(entry["t35"]).parent
            report = {
                "status": "failed",
                "package": str(Path(entry["case"]) / "package"),
                **t35["evidence"],
                "level_cells": [32768] * 6,
                "runs": [],
            }
            t34 = run / "T34_failed.json"
            t34.write_text(json.dumps(report))
            entry["t34"] = [str(t34)]
            loaded = load_case(entry, "baseline")
            self.assertEqual(loaded["gates"]["t34"], "failed")
            self.assertEqual(loaded["cd"], 0.701)

    def test_relative_changes_use_baseline_and_finest_denominators(self) -> None:
        first = {"cd": 0.707, "cl": 0.060}
        second = {"cd": 0.701, "cl": 0.059}
        result = comparison(first, second, 0.01, 0.03)
        self.assertAlmostEqual(result["cd_relative_change"], 0.006 / 0.701)
        self.assertTrue(result["cd_passed"])
        self.assertTrue(result["cl_passed"])
        self.assertIsNone(comparison(first, second, None, None)["cd_passed"])

    def test_sensitivity_detects_extra_input_change_and_limit_failure(self) -> None:
        baseline, cases = fake_sensitivity_cases()
        report = compare_sensitivities(baseline, cases)
        self.assertTrue(all(item["cd_passed"] for item in report.values()))
        cases["l3_upstream"]["cd"] = baseline["cd"] * 1.011
        self.assertFalse(
            compare_sensitivities(baseline, cases)["l3_upstream"]["cd_passed"]
        )
        cases["l3_upstream"]["inputs"]["sphere.ux"] = "0.2"
        with self.assertRaisesRegex(ValueError, "more than the declared"):
            compare_sensitivities(baseline, cases)

    def test_three_grids_require_same_physical_boxes(self) -> None:
        source = read_layout(FROZEN_LAYOUT, expected_levels=5) + [[(0, 0, 0, 8, 8, 8)]]
        common = common_refined_boxes(source)
        headers = HERE / "l0_probe_headers"
        cases = {}
        for name, (factor, width, cells, _) in SPECS.items():
            levels = scale_refined_boxes(common, factor)
            levels[0] = base_boxes_from_header(headers / f"{name}.Header", cells)
            cases[name] = {
                "levels": levels,
                "manifest": {
                    "variant": f"grid_convergence_{name}",
                    "base_cells": cells,
                    "cells_per_diameter": int(name[1:]),
                    "physical_refined_box_sha256_by_level": physical_hashes(
                        physical_box_sets(levels, width)
                    ),
                    "physical_sponge_width": 24,
                    "source_b_layout_sha256": "a" * 64,
                    "x_min_sponge_thickness_cells": int(24 / float(width)),
                    "x_max_sponge_thickness_cells": int(24 / float(width)),
                },
                "settings": {
                    "coarse_dt": float(width),
                    "speed": 0.1,
                    "diameter": 12.0,
                    "center": (96.0, 96.0, 96.0),
                    "perturbation": 0.01,
                    "subdivisions": 5,
                },
                "prob_lo": (0.0, 0.0, 0.0),
                "prob_hi": (384.0, 192.0, 192.0),
                "cd": 0.701,
                "cl": 0.059,
            }
        baseline = {
            "settings": {
                "speed": 0.1,
                "diameter": 12.0,
                "center": (96.0, 96.0, 96.0),
                "perturbation": 0.01,
                "subdivisions": 5,
            },
            "prob_lo": (0.0, 0.0, 0.0),
            "prob_hi": (384.0, 192.0, 192.0),
            "layout_sha256": "a" * 64,
        }
        report = compare_grids(cases, baseline)
        self.assertTrue(report["D144_to_D192"]["cd_passed"])
        changed = copy.deepcopy(cases)
        changed["D144"]["levels"][5][0] = (0, 0, 0, 16, 8, 8)
        with self.assertRaisesRegex(ValueError, "physical grid controls differ"):
            compare_grids(changed, baseline)
        moved = copy.deepcopy(cases)
        for case in moved.values():
            case["settings"]["center"] = (97.0, 96.0, 96.0)
        with self.assertRaisesRegex(ValueError, "physical grid controls differ"):
            compare_grids(moved, baseline)

    def test_suite_requires_one_solver_binary(self) -> None:
        suite = {
            "baseline": {},
            "sensitivities": {name: {} for name in VARIANTS},
            "grids": {name: {} for name in SPECS},
        }

        def fake_case(_entry: dict, name: str) -> dict:
            return {
                "directory": Path("/tmp/baseline"),
                "solver_sha256": "0" * 64 if name == "D144" else "1" * 64,
                "input_sha256": "a" * 64,
                "layout_sha256": "b" * 64,
                "header_sha256": "c" * 64,
                "t35_sha256": "d" * 64,
                "gates": {
                    "t40": "not_run",
                    "t40_protocol_current": None,
                    "t40_steady_passed": None,
                    "t41": "not_run",
                    "t34": "not_run",
                },
                "window": {
                    "start_tstar": 100.0,
                    "end_tstar": 150.0,
                    "sample_count": 301,
                },
                "cd": 0.701,
                "cl": 0.059,
            }

        with (
            patch("T49_re250_cross_case.load_case", side_effect=fake_case),
            patch("T49_re250_cross_case.load_baseline"),
            patch("T49_re250_cross_case.compare_sensitivities", return_value={}),
            patch(
                "T49_re250_cross_case.compare_grids",
                return_value={"D144_to_D192": {"cd_passed": True, "cl_passed": True}},
            ),
        ):
            report = evaluate(suite)
        self.assertEqual(report["status"], "cross_case_not_comparable_solver")
        self.assertFalse(report["same_solver_binary"])
        self.assertIsNone(
            report["numeric_comparisons"]["three_grids"]["D144_to_D192"]["cd_passed"]
        )

    def test_suite_rejects_mixed_protocol_windows(self) -> None:
        suite = {
            "baseline": {},
            "sensitivities": {name: {} for name in VARIANTS},
            "grids": {name: {} for name in SPECS},
        }

        mixed = True

        def fake_case(_entry: dict, name: str) -> dict:
            window = (150.0, 200.0) if not mixed or name == "D144" else (100.0, 150.0)
            return {
                "directory": Path("/tmp/baseline"),
                "solver_sha256": "1" * 64,
                "window": {
                    "start_tstar": window[0],
                    "end_tstar": window[1],
                    "sample_count": 301,
                },
                "input_sha256": "a" * 64,
                "layout_sha256": "b" * 64,
                "header_sha256": "c" * 64,
                "t35_sha256": "d" * 64,
                "gates": {
                    "t40": "not_run",
                    "t40_protocol_current": None,
                    "t40_steady_passed": None,
                    "t41": "not_run",
                    "t34": "not_run",
                },
                "cd": 0.701,
                "cl": 0.059,
            }

        with (
            patch("T49_re250_cross_case.load_case", side_effect=fake_case),
            patch("T49_re250_cross_case.load_baseline"),
            patch("T49_re250_cross_case.compare_sensitivities", return_value={}),
            patch(
                "T49_re250_cross_case.compare_grids",
                side_effect=lambda *_: {
                    "D144_to_D192": {"cd_passed": True, "cl_passed": True}
                },
            ),
        ):
            report = evaluate(suite)
            mixed = False
            extended = evaluate(suite)
        self.assertEqual(report["status"], "cross_case_not_comparable_window")
        self.assertFalse(report["same_comparison_window"])
        self.assertFalse(report["numeric_comparisons_valid"])
        self.assertIsNone(report["comparison_window"])
        self.assertEqual(report["case_evidence"]["D144"]["window"]["end_tstar"], 200)
        self.assertIsNone(
            report["numeric_comparisons"]["three_grids"]["D144_to_D192"]["cd_passed"]
        )
        self.assertEqual(extended["status"], "cross_case_numeric_passed")
        self.assertEqual(extended["comparison_window"], [150.0, 200.0])
        self.assertTrue(extended["numeric_comparisons_valid"])


if __name__ == "__main__":
    unittest.main()
