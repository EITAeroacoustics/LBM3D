"""Run case regressions using the built preprocessor and solver only."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CHECKS = ("smoke", "package", "duct", "strong", "weak")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument(
        "--checks",
        default="smoke,package",
        help="comma-separated subset of smoke,package,duct,strong,weak",
    )
    parser.add_argument("--grid", type=int, choices=(128, 256, 512), default=128)
    args = parser.parse_args()
    chosen = args.checks.split(",")
    if (
        not chosen
        or len(chosen) != len(set(chosen))
        or any(check not in CHECKS for check in chosen)
    ):
        parser.error("--checks must name each supported check at most once")
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "checks": {}}
    report_path = args.run_root / "result.json"
    for check in chosen:
        if check == "smoke":
            command = [
                sys.executable,
                str(HERE / "T08_gpu_smoke.py"),
                str(solver),
                str(args.run_root / "smoke"),
                "--preprocess",
                str(preprocess),
            ]
        elif check == "package":
            command = [
                sys.executable,
                str(HERE / "T15_case_package.py"),
                str(preprocess),
                str(solver),
                str(args.run_root / "package"),
            ]
        elif check == "duct":
            command = [
                sys.executable,
                str(HERE.parent / "SquareDuct/T14_square_duct.py"),
                str(solver),
                str(args.run_root / "duct"),
                "--preprocess",
                str(preprocess),
            ]
        else:
            script = (
                "T04_strong_scaling.py" if check == "strong" else "T05_weak_scaling.py"
            )
            command = [
                sys.executable,
                str(HERE / script),
                str(solver),
                str(args.run_root / check),
                str(args.run_root / f"{check}.json"),
                "--preprocess",
                str(preprocess),
                "--grid",
                str(args.grid),
            ]
        completed = subprocess.run(command, check=False)
        report["checks"][check] = {
            "command": command,
            "exit_code": completed.returncode,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        if completed.returncode:
            break
    report["status"] = (
        "passed"
        if len(report["checks"]) == len(chosen)
        and all(row["exit_code"] == 0 for row in report["checks"].values())
        else "failed"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
