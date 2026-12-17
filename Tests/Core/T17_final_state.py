"""Check that a default run accepts a valid state and rejects a bad final state."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs_contract_16"
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from plane_hdf5 import plane_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--only", action="append", choices=("state", "probes", "plane"))
    args = parser.parse_args()
    targets = set(args.only or ("state", "probes", "plane"))
    binary = args.binary.resolve(strict=True)
    # The MPI subprocess runs inside this directory. Keep probe paths absolute.
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.pop("LBM_FIELD_FIFO", None)
    probes = args.run_root / "final_points.csv"
    probes.write_text("x,y,z\n0.5,0.5,0.5\n15.5,8.5,8.5\n")
    probes_hash = hashlib.sha256(probes.read_bytes()).hexdigest()
    sampled = args.run_root / "final_points_out.csv"
    batch_count = 65537
    batch_probes = args.run_root / "batched_points.csv"
    if "probes" in targets:
        with batch_probes.open("w") as stream:
            stream.write("x,y,z\n")
            for index in range(batch_count):
                stream.write(f"{0.5 if index % 2 == 0 else 15.5},8.5,8.5\n")
    batch_sampled = args.run_root / "batched_points_out.csv"
    sampled_plane = args.run_root / "final_plane.xdmf"
    malformed = args.run_root / "malformed_points.csv"
    malformed.write_text("x,y,z\n0.5,invalid,0.5\n")
    outside = args.run_root / "outside_points.csv"
    outside.write_text("x,y,z\n16,0.5,0.5\n")
    report = {
        "status": "running",
        "targets": sorted(targets),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "cases": {},
    }
    invalid_planes = {
        "invalid_plane_axis": (
            "lbm3d.sample_plane_axis=3",
            "lbm3d.sample_plane_axis must be 0, 1, or 2.",
        ),
        "invalid_plane_index": (
            "lbm3d.sample_plane_index=16",
            "lbm3d.sample_plane_index lies outside the domain.",
        ),
        "invalid_plane_position": (
            "lbm3d.sample_plane_position=16",
            "lbm3d.sample_plane_position must lie inside the physical domain.",
        ),
    }
    invalid_points = {
        "missing_points": (
            args.run_root / "missing_points.csv",
            "Cannot open lbm3d.sample_points_input:",
        ),
        "missing_points_r2": (
            args.run_root / "missing_points.csv",
            "Cannot open lbm3d.sample_points_input:",
        ),
        "malformed_points": (
            malformed,
            "Sample point CSV contains an invalid coordinate row at line 2:",
        ),
        "outside_points": (
            outside,
            "Sample point lies outside the physical domain at line 2:",
        ),
        "same_points": (
            probes,
            f"Diagnostic output {probes} overlaps input {probes}",
        ),
    }
    point_modes = ("valid", "valid_points_r2", "valid_points_r3", "valid_points_r4")
    batch_modes = ("valid_points_batch", "valid_points_batch_r4")
    valid_modes = (*point_modes, *batch_modes, "valid_plane_r4", "valid_composite_r2")
    batch_output_hash = None
    state_modes = (
        "valid",
        "valid_composite_r2",
        "invalid_composite_r2",
        "partial_metrics",
        "partial_metrics_r2",
        "nonfinite",
        "negative",
        "negative_with_metrics",
        "nonfinite_with_summary",
        "nonfinite_r2",
    )
    # Preserve the original order. The valid serial baseline covers two targets.
    for mode in (
        *point_modes,
        *batch_modes,
        "valid_plane_r4",
        *state_modes[1:],
        *invalid_planes,
        *invalid_points,
    ):
        if not (
            ("state" in targets and mode in state_modes)
            or (
                "probes" in targets
                and mode in (*point_modes, *batch_modes, *invalid_points)
            )
            or ("plane" in targets and mode in ("valid_plane_r4", *invalid_planes))
        ):
            continue
        test_mode = "valid"
        if mode in ("negative", "negative_with_metrics"):
            test_mode = "negative"
        elif mode.startswith("nonfinite"):
            test_mode = "nonfinite"
        elif mode.startswith("partial_metrics"):
            test_mode = "partial_metrics"
        elif mode.endswith("_composite_r2"):
            test_mode = mode.removesuffix("_r2")
        command = [
            str(binary),
            str(INPUT),
            f"test.mode={test_mode}",
        ]
        if mode == "negative_with_metrics":
            command.append("lbm3d.metrics_interval=1")
        if mode == "nonfinite_with_summary":
            command.append("lbm3d.field_summary=1")
        if mode in (*point_modes, *batch_modes):
            point_input = batch_probes if mode in batch_modes else probes
            point_output = batch_sampled if mode in batch_modes else sampled
            command.extend(
                (
                    f"lbm3d.sample_points_input={point_input}",
                    f"lbm3d.sample_points_output={point_output}",
                )
            )
        if mode.startswith("valid_points_r") or mode == "valid_points_batch_r4":
            command.append("amr.max_grid_size=8")
        if mode == "valid_plane_r4":
            command.extend(
                (
                    "amr.max_grid_size=8",
                    f"lbm3d.sample_plane_path={sampled_plane.with_suffix('')}",
                    "lbm3d.sample_plane_axis=1",
                    "lbm3d.sample_plane_index=8",
                )
            )
        if mode.endswith("_composite_r2"):
            command.append("amr.max_grid_size=8")
        if mode in invalid_planes:
            command.extend(
                (
                    f"lbm3d.sample_plane_path={args.run_root / 'invalid_plane'}",
                    invalid_planes[mode][0],
                )
            )
        if mode in invalid_points:
            point_output = invalid_points[mode][0] if mode == "same_points" else sampled
            command.extend(
                (
                    f"lbm3d.sample_points_input={invalid_points[mode][0]}",
                    f"lbm3d.sample_points_output={point_output}",
                )
            )
        if mode.endswith(("_r2", "_r3", "_r4")):
            ranks = int(mode[-1])
            env["LBM_GPU_MAP"] = ",".join(str(rank) for rank in range(ranks))
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                *command,
            ]
        completed = subprocess.run(
            command,
            cwd=args.run_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
            check=False,
        )
        log_path = args.run_root / f"{mode}.log"
        log_path.write_text(completed.stdout)
        if mode in valid_modes:
            passed = completed.returncode == 0
        elif mode.startswith("partial_metrics"):
            metrics = re.search(
                r"^LBM_METRICS step=0 time=0 cells=(\d+) "
                r"mean_rho=([\d.eE+-]+) mean_kinetic=([\d.eE+-]+)",
                completed.stdout,
                re.M,
            )
            passed = (
                completed.returncode == 0
                and metrics is not None
                and int(metrics[1]) == 2048
                and abs(float(metrics[2]) - 1.0) < 1e-12
                and float(metrics[3]) == 0.0
            )
        elif mode == "invalid_composite_r2":
            passed = (
                completed.returncode != 0
                and "Final LBM state has nonfinite or nonpositive populations"
                in completed.stdout
                and "step=1 level=1 invalid_cells=1" in completed.stdout
            )
        elif mode in invalid_planes:
            passed = (
                completed.returncode != 0
                and invalid_planes[mode][1] in completed.stdout
                and "LBM_STORAGE" not in completed.stdout
            )
        elif mode in invalid_points:
            passed = (
                completed.returncode != 0
                and invalid_points[mode][1] in completed.stdout
                and "LBM_STORAGE" not in completed.stdout
            )
            if mode == "same_points":
                passed = (
                    passed
                    and hashlib.sha256(probes.read_bytes()).hexdigest() == probes_hash
                )
        else:
            expected_error = (
                "LBM state has a nonfinite or nonpositive density or population"
                if mode == "negative_with_metrics"
                else "Final LBM state has nonfinite or nonpositive populations"
            )
            passed = completed.returncode != 0 and expected_error in completed.stdout
            if mode == "negative_with_metrics":
                passed = (
                    passed
                    and "step=1 nonfinite=0" in completed.stdout
                    and "LBM_METRICS" not in completed.stdout
                )
            else:
                passed = passed and "step=1 invalid_cells=1" in completed.stdout
        if mode in point_modes and passed:
            with sampled.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            passed = len(rows) == 2 and all(
                int(row["level"]) == 0
                and int(row["point"]) == index
                and abs(float(row["rho"]) - 1.0) < 1e-7
                and all(
                    math.isfinite(float(row[name])) and abs(float(row[name])) < 1e-7
                    for name in ("ux", "uy", "uz")
                )
                for index, row in enumerate(rows)
            )
        if mode in batch_modes and passed:
            count = 0
            with batch_sampled.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    expected_x = 0.5 if count % 2 == 0 else 15.5
                    if not (
                        int(row["point"]) == count
                        and float(row["x"]) == expected_x
                        and int(row["level"]) == 0
                        and abs(float(row["rho"]) - 1.0) < 1e-7
                        and all(
                            abs(float(row[name])) < 1e-7 for name in ("ux", "uy", "uz")
                        )
                    ):
                        passed = False
                        break
                    count += 1
            passed = passed and count == batch_count
            output_hash = hashlib.sha256(batch_sampled.read_bytes()).hexdigest()
            if mode == "valid_points_batch":
                batch_output_hash = output_hash
            else:
                passed = passed and output_hash == batch_output_hash
        if mode == "valid_plane_r4" and passed:
            rows = plane_rows(sampled_plane)
            passed = len(rows) == 16 * 16 and all(
                int(row["j"]) == 8
                and abs(float(row["rho"]) - 1.0) < 1e-7
                and all(abs(float(row[name])) < 1e-7 for name in ("ux", "uy", "uz"))
                for row in rows
            )
        report["cases"][mode] = {
            "passed": passed,
            "exit_code": completed.returncode,
            "log": str(log_path),
            "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        }
        print(f"{mode}: {'passed' if passed else 'failed'}", flush=True)
        if not passed:
            report["status"] = "failed"
            (args.run_root / "result.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            raise SystemExit(1)
    report["status"] = "selected_passed" if args.only else "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
