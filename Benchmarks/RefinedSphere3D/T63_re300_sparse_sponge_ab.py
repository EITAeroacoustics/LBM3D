"""Compare the V15 x sponge with V17 face-attached sparse sponge zones."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path


FACES = (
    ("x_min", 24),
    ("x_max", 24),
    ("y_min", 12),
    ("y_max", 12),
    ("z_min", 12),
    ("z_max", 12),
)
STRENGTH = 0.15
TIMING = re.compile(
    r"^LBM_REFINED_TIMING steps=50 elapsed_max_s=([^ ]+) sec_per_step=([^\n]+)$",
    re.M,
)


def replace_one(text: str, name: str, value: str) -> str:
    pattern = rf"(?m)^{re.escape(name)}\s*=\s*.*$"
    changed, count = re.subn(pattern, f"{name} = {value}", text)
    if count != 1:
        raise ValueError(f"Expected one {name} entry")
    return changed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(source_inputs: Path, output: Path) -> None:
    source = source_inputs.read_text()
    required = {
        "geometry.prob_hi": "384 192 192",
        "amr.n_cell": "384 192 192",
        "geometry.is_periodic": "0 0 0",
        "refinement.n_levels": "4",
        "sphere.radius": "6",
        "sphere.ux": "0.1",
        "sphere.side_far_field": "1",
        "sphere.sponge_width_cells": "24",
        "sphere.wake_perturbation_amplitude": "0.001",
    }
    for key, expected in required.items():
        if not re.search(
            rf"(?m)^{re.escape(key)}\s*=\s*{re.escape(expected)}\s*$", source
        ):
            raise ValueError(f"Source D96 input differs at {key}")
    layout_match = re.search(r"(?m)^refinement.layout_file\s*=\s*(\S+)\s*$", source)
    if layout_match is None:
        raise ValueError("Source D96 layout is missing")
    output.mkdir(parents=True, exist_ok=False)
    layout = output / "refinement_layout.txt"
    shutil.copyfile(layout_match.group(1), layout)
    shared = replace_one(source, "refinement.layout_file", str(layout))
    regions = []
    for face, thickness in FACES:
        prefix = f"sponge.{face}"
        regions.extend(
            (
                f"{prefix}.thickness_cells = {thickness}",
                f"{prefix}.maximum_strength = {STRENGTH}",
            )
        )
    for kind in ("legacy", "sparse"):
        case = output / kind
        case.mkdir()
        text = replace_one(shared, "package.path", str(case / "package"))
        if kind == "sparse":
            text = replace_one(text, "sphere.sponge_width_cells", "0")
            text += "\n".join(regions) + "\n"
        (case / "inputs").write_text(text)
    report = {
        "status": "prepared_inputs",
        "source_inputs_sha256": sha256(source_inputs),
        "layout_sha256": sha256(layout),
        "legacy_inputs_sha256": sha256(output / "legacy/inputs"),
        "sparse_inputs_sha256": sha256(output / "sparse/inputs"),
        "reynolds": 300,
        "viscosity": 0.1 * 12.0 / 300.0,
        "perturbation": 0.001,
        "coarse_steps_to_tstar_100": 12000,
        "comparison_scope": (
            "V15 x-only Type II sponge versus V17 six-face Type II sponge "
            "with one solver binary; region coverage and sparse package format "
            "both differ"
        ),
        "legacy_x_sponge_width_cells": 24,
        "legacy_x_sponge_strength": STRENGTH,
        "sponge_faces": FACES,
        "region_maximum_strength": STRENGTH,
        "overlap_cap": "maximum strength of covering faces",
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def check_packages(output: Path) -> None:
    report_path = output / "comparison.json"
    report = json.loads(report_path.read_text())
    legacy = output / "legacy/package"
    sparse = output / "sparse/package"
    if (legacy / "Complete").read_text().strip() != "LBM3D_CASE_V15":
        raise ValueError("Legacy case package is not complete V15")
    if (sparse / "Complete").read_text().strip() != "LBM3D_CASE_V17":
        raise ValueError("Sparse case package is not complete V17")
    legacy_files = {
        path.relative_to(legacy): path
        for path in legacy.rglob("*")
        if path.is_file() and path.name not in ("Header", "Complete")
    }
    sparse_files = {
        path.relative_to(sparse): path
        for path in sparse.rglob("*")
        if path.is_file()
        and path.name not in ("Header", "Complete")
        and not path.name.startswith("SpongeStrength")
    }
    if legacy_files.keys() != sparse_files.keys():
        raise ValueError("The two packages have different shared static files")
    mismatched = [
        str(name)
        for name in sorted(legacy_files)
        if sha256(legacy_files[name]) != sha256(sparse_files[name])
    ]
    if mismatched:
        raise ValueError(f"The packages differ outside the sponge: {mismatched[:8]}")
    box_pattern = re.compile(
        r"\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)"
    )
    boxes = [
        tuple(map(int, match))
        for match in box_pattern.findall((sparse / "SpongeStrength_H").read_text())
    ]
    active_cells = sum(
        (hi_x - lo_x + 1) * (hi_y - lo_y + 1) * (hi_z - lo_z + 1)
        for lo_x, lo_y, lo_z, hi_x, hi_y, hi_z in boxes
    )
    expected = 384 * 192 * 192 - 336 * 168 * 168
    if active_cells != expected:
        raise ValueError(f"Sparse strength covers {active_cells}, expected {expected}")
    report.update(
        status="packages_matched",
        common_static_file_count=len(legacy_files),
        common_static_bytes=sum(path.stat().st_size for path in legacy_files.values()),
        legacy_active_sponge_cells=2 * 24 * 192 * 192,
        legacy_active_sponge_fraction=2 * 24 / 384,
        active_sponge_cells=active_cells,
        active_sponge_fraction=active_cells / (384 * 192 * 192),
        raw_strength_bytes=8 * active_cells,
        legacy_package_header_sha256=sha256(legacy / "Header"),
        sparse_package_header_sha256=sha256(sparse / "Header"),
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def summarize_runs(output: Path) -> None:
    report_path = output / "comparison.json"
    report = json.loads(report_path.read_text())
    if report.get("status") not in ("packages_matched", "long_runs_reported"):
        raise ValueError("Compare the static packages before summarizing runs")
    results = {
        kind: json.loads((output / kind / "long-t100/result.json").read_text())
        for kind in ("legacy", "sparse")
    }
    for kind, result in results.items():
        if (
            result.get("status") not in ("trial_complete", "failed")
            or result["case"]["reynolds"] != 300
            or result["runtime"]["ranks"] != 4
        ):
            raise ValueError(f"{kind} long-run result is missing or invalid")
    legacy, sparse = results["legacy"], results["sparse"]
    for key in (
        "speed",
        "diameter",
        "sphere_subdivisions",
        "wake_perturbation_amplitude",
        "viscosity",
        "domain_cells",
        "level_cells",
    ):
        if legacy["case"][key] != sparse["case"][key]:
            raise ValueError(f"A/B case setting differs at {key}")
    if legacy["evidence"]["solver_sha256"] != sparse["evidence"]["solver_sha256"]:
        raise ValueError("A/B runs used different solver binaries")
    failure_pattern = re.compile(
        r"Final LBM state .* step=(\d+) level=(\d+) invalid_cells=(\d+) "
        r"first_invalid=([^;]+);"
    )
    load_pattern = re.compile(
        r"^LBM_IBM_LOAD step=(\d+) force=([^,]+),([^,]+),([^ ]+) ", re.M
    )
    outcomes = {}
    loads = {}
    force_scale = 0.5 * 0.1**2 * 3.141592653589793 * 12.0**2 / 4.0
    for kind, result in results.items():
        log_path = output / kind / "long-t100/solver.log"
        log = log_path.read_text(errors="replace")
        loads[kind] = {
            int(step): (float(fx) / force_scale, float(fy) / force_scale)
            for step, fx, fy, _ in load_pattern.findall(log)
        }
        outcome = {
            "status": result["status"],
            "solver_wall_seconds": result["runtime"].get("solver_wall_seconds"),
            "last_load_step": max(loads[kind], default=None),
            "result_sha256": sha256(output / kind / "long-t100/result.json"),
        }
        if result["status"] == "trial_complete":
            summary = result["summary"]
            if (
                summary["completed_tstar"] != 100.0
                or summary["window"]["start_tstar"] != 80.0
                or summary["window"]["end_tstar"] != 100.0
            ):
                raise ValueError(f"{kind} final diagnostic window is incomplete")
            outcome["late_window"] = summary["window"]
            outcome["gpu_arena_mb_range"] = summary["gpu_arena_mb_range"]
        else:
            failure = failure_pattern.search(log)
            if failure is None:
                raise ValueError(f"{kind} failed without a numerical-state marker")
            outcome["failure"] = {
                "step": int(failure.group(1)),
                "tstar": int(failure.group(1)) / 120.0,
                "level": int(failure.group(2)),
                "invalid_cells": int(failure.group(3)),
                "first_invalid": failure.group(4),
            }
        outcomes[kind] = outcome
    common_steps = sorted(loads["legacy"].keys() & loads["sparse"].keys())
    if not common_steps:
        raise ValueError("A/B runs have no common load samples")
    early = {
        "last_common_step": common_steps[-1],
        "sample_count": len(common_steps),
        "max_abs_cd_difference": max(
            abs(loads["legacy"][step][0] - loads["sparse"][step][0])
            for step in common_steps
        ),
        "max_abs_cl_y_difference": max(
            abs(loads["legacy"][step][1] - loads["sparse"][step][1])
            for step in common_steps
        ),
    }
    report.update(
        status="long_runs_reported",
        solver_sha256=legacy["evidence"]["solver_sha256"],
        diagnostic_window_tstar=[80.0, 100.0],
        long_run_outcomes=outcomes,
        common_early_loads=early,
    )
    if all(result["status"] == "trial_complete" for result in results.values()):
        names = (
            "cd_mean",
            "cd_std",
            "cl_y_mean",
            "cl_z_mean",
            "cl_vector_mean_magnitude",
        )
        report["late_window_differences"] = {
            name: sparse["summary"]["window"][name] - legacy["summary"]["window"][name]
            for name in names
        }
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def benchmark_pure_steps(output: Path, solver: Path) -> None:
    report_path = output / "comparison.json"
    report = json.loads(report_path.read_text())
    if report.get("status") not in ("packages_matched", "long_runs_reported"):
        raise ValueError("Compare the static packages before benchmarking")
    wrapper = Path(__file__).resolve().parents[1] / "TGV3D/rank_gpu.py"
    environment = os.environ.copy()
    environment["LBM_GPU_MAP"] = "0,1,2,3"
    environment["OMP_NUM_THREADS"] = "1"
    trials = []
    for kind in ("legacy", "sparse", "sparse", "legacy"):
        case = output / kind
        number = sum(trial["kind"] == kind for trial in trials) + 1
        command = [
            "mpirun",
            "-np",
            "4",
            "python3",
            str(wrapper),
            str(solver),
            str(case / "inputs"),
            f"package.path={case / 'package'}",
            "physics.nu=0.004",
            "max_step=60",
            "lbm3d.wall_time_limit_s=0",
            "lbm3d.progress_interval=1000",
            "lbm3d.metrics_interval=0",
            "ibm.load_interval=1000",
            "lbm3d.timing=1",
            "amrex.the_arena_init_size=0",
        ]
        if kind == "legacy":
            command.append(f"lbm3d.sponge_strength={STRENGTH}")
        log_path = output / f"timing_{kind}_{number}.log"
        with log_path.open("w") as stream:
            subprocess.run(
                command,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=3600,
                check=True,
            )
        match = TIMING.search(log_path.read_text())
        if match is None:
            raise ValueError(f"Pure-step timing marker is missing: {log_path}")
        trials.append(
            {
                "kind": kind,
                "sequence": len(trials) + 1,
                "seconds_per_coarse_step": float(match.group(2)),
                "elapsed_max_seconds": float(match.group(1)),
                "log_sha256": sha256(log_path),
            }
        )
        report["pure_step_timing"] = {"warmup": 10, "measured": 50, "trials": trials}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    median = {
        kind: statistics.median(
            trial["seconds_per_coarse_step"]
            for trial in trials
            if trial["kind"] == kind
        )
        for kind in ("legacy", "sparse")
    }
    report["pure_step_timing"].update(
        median_seconds_per_coarse_step=median,
        sparse_to_legacy_ratio=median["sparse"] / median["legacy"],
        sparse_change_percent=100.0 * (median["sparse"] / median["legacy"] - 1.0),
        solver_sha256=sha256(solver),
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-packages", action="store_true")
    parser.add_argument("--summarize-runs", action="store_true")
    parser.add_argument("--benchmark", type=Path)
    args = parser.parse_args()
    if sum((args.check_packages, args.summarize_runs, args.benchmark is not None)) > 1:
        parser.error("Select one action")
    if args.benchmark is not None:
        benchmark_pure_steps(
            args.output.resolve(strict=True), args.benchmark.resolve(strict=True)
        )
    elif args.summarize_runs:
        summarize_runs(args.output.resolve(strict=True))
    elif args.check_packages:
        check_packages(args.output.resolve(strict=True))
    else:
        prepare(args.source_inputs.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
