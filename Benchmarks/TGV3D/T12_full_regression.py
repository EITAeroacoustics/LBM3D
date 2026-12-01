"""Reproduce the complete historical mixed-precision solver regression."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--bits", required=True, type=Path)
    parser.add_argument("--accepted-bits", required=True, type=Path)
    parser.add_argument("--mpi-bits", required=True, type=Path)
    parser.add_argument("--lifecycle", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--mpi-options", default="")
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    tests = [
        (
            ROOT / "Tests/Core/T10_lifecycle_contract.py",
            [args.lifecycle, args.run_root / "lifecycle"],
        ),
        (
            HERE / "T08_gpu_smoke.py",
            [args.summary, args.run_root / "smoke", "--mpi-options", args.mpi_options],
        ),
        (
            HERE / "T09_128_bitwise.py",
            [
                args.bits,
                args.run_root / "bitwise",
                "--baseline-binary",
                args.accepted_bits,
            ],
        ),
        (
            HERE / "T11_mpi_bitwise.py",
            [args.mpi_bits, args.run_root / "mpi_bitwise"],
        ),
    ]
    results = {}
    for script, arguments in tests:
        command = [sys.executable, str(script), *map(str, arguments)]
        exit_code = subprocess.run(command, check=False).returncode
        results[script.name] = exit_code
        (args.run_root / "result.json").write_text(
            json.dumps({"status": "running", "exit_codes": results}, indent=2) + "\n"
        )
        if exit_code:
            break
    status = (
        "passed"
        if len(results) == len(tests) and not any(results.values())
        else "failed"
    )
    (args.run_root / "result.json").write_text(
        json.dumps({"status": status, "exit_codes": results}, indent=2) + "\n"
    )
    print(f"{status}: {args.run_root / 'result.json'}")
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
