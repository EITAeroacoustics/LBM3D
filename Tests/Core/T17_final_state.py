"""Check that a default run accepts a valid state and rejects a bad final state."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs_contract_16"
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.pop("LBM_FIELD_FIFO", None)
    probes = args.run_root / "final_points.csv"
    probes.write_text("x,y,z\n0.5,0.5,0.5\n15.5,8.5,8.5\n")
    sampled = args.run_root / "final_points_out.csv"
    report = {
        "status": "running",
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "cases": {},
    }
    for mode in (
        "valid",
        "nonfinite",
        "negative",
        "negative_with_metrics",
        "nonfinite_with_summary",
        "nonfinite_r2",
    ):
        test_mode = {
            "valid": "valid",
            "negative": "negative",
            "negative_with_metrics": "negative",
        }.get(mode, "nonfinite")
        command = [
            str(binary),
            str(INPUT),
            f"test.mode={test_mode}",
        ]
        if mode == "negative_with_metrics":
            command.append("lbm3d.metrics_interval=1")
        if mode == "nonfinite_with_summary":
            command.append("lbm3d.field_summary=1")
        if mode == "valid":
            command.extend(
                (
                    f"lbm3d.sample_points_input={probes}",
                    f"lbm3d.sample_points_output={sampled}",
                )
            )
        if mode == "nonfinite_r2":
            env["LBM_GPU_MAP"] = "0,1"
            command = [
                args.mpirun,
                "-np",
                "2",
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
        expected_error = (
            "LBM state has a nonfinite or nonpositive density or population"
            if mode == "negative_with_metrics"
            else "Final LBM state has nonfinite or nonpositive populations"
        )
        passed = (
            completed.returncode == 0
            if mode == "valid"
            else completed.returncode != 0
            and expected_error in completed.stdout
        )
        if mode == "valid" and passed:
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
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
