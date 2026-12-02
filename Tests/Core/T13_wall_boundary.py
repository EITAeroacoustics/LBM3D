"""Check AA wall bounce-back and periodic/wall combinations on 1/2/4 GPUs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"
CHECK = re.compile(
    r"^WALL_CHECK scenario=(\w+) step=(\d+) mismatches=(\d+) "
    r"relative_mass_drift=([\d.eE+-]+) physical_mass_difference=([\d.eE+-]+)$",
    re.M,
)
FIELD = re.compile(r"^WALL_FIELD_HASH scenario=(\w+) step=(\d+) value=(\d+)$", re.M)


def run(command: list[str], directory: Path, gpu_map: str) -> tuple[int, str]:
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_map
    completed = subprocess.run(
        command,
        cwd=directory,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
        check=False,
    )
    (directory / "run.log").write_text(completed.stdout)
    return completed.returncode, completed.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "runs": {}, "negative_cases": {}}
    report_path = args.run_root / "result.json"

    for scenario in ("slab", "channel", "box"):
        input_path = HERE / f"inputs_wall_{scenario}_16"
        reference_hashes = None
        for ranks in (1, 2, 4):
            directory = args.run_root / f"{scenario}_r{ranks}"
            directory.mkdir()
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                str(binary),
                str(input_path),
                f"test.boundary={scenario}",
            ]
            code, log = run(command, directory, ",".join(map(str, range(ranks))))
            checks = CHECK.findall(log)
            hashes = {int(step): value for _, step, value in FIELD.findall(log)}
            halo = re.search(r"rank0_send_values=(\d+)/", log)
            passed = (
                code == 0
                and len(checks) == 11
                and [int(row[1]) for row in checks] == list(range(1, 12))
                and all(
                    name == scenario
                    and int(mismatch) == 0
                    and float(drift) < 1e-6
                    and float(physical_difference) < 1e-8
                    for name, _, mismatch, drift, physical_difference in checks
                )
                and set(hashes) == {1, 2, 10, 11}
                and (reference_hashes is None or hashes == reference_hashes)
                and halo is not None
                and (ranks == 1 or int(halo.group(1)) > 0)
                and re.search(r"AMReX \([^)]+\) finalized", log) is not None
            )
            if reference_hashes is None:
                reference_hashes = hashes
            report["runs"][f"{scenario}:{ranks}"] = {
                "passed": passed,
                "wall_checks": len(checks),
                "max_relative_mass_drift": max(
                    (float(row[3]) for row in checks), default=None
                ),
                "field_fingerprints": hashes,
                "log": str(directory / "run.log"),
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"{scenario}, {ranks} ranks: {'passed' if passed else 'failed'}",
                flush=True,
            )
            if not passed:
                report["status"] = "failed"
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                raise SystemExit(1)

    for name, input_name, scenario, expected in (
        (
            "unpaired",
            "inputs_wall_slab_16",
            "unpaired",
            "Periodic boundary conditions must be paired on each axis.",
        ),
        (
            "geometry_mismatch",
            "inputs_wall_box_16",
            "slab",
            "Problem boundary conditions must match geometry.is_periodic.",
        ),
    ):
        directory = args.run_root / name
        directory.mkdir()
        code, log = run(
            [str(binary), str(HERE / input_name), f"test.boundary={scenario}"],
            directory,
            "0",
        )
        passed = code != 0 and expected in log
        report["negative_cases"][name] = {
            "passed": passed,
            "log": str(directory / "run.log"),
        }
        print(f"{name}: {'passed' if passed else 'failed'}", flush=True)
        if not passed:
            report["status"] = "failed"
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            raise SystemExit(1)

    report["status"] = "passed"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"passed: {report_path}")


if __name__ == "__main__":
    main()
