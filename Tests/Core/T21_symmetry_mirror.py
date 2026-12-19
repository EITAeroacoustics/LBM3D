"""Compare symmetry half domains with periodic mirror references on 1/2/4 GPUs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D"))
from rank_gpu import selected_devices  # noqa: E402
from compare_field_summary import sha256  # noqa: E402


CHECK = re.compile(r"^SYMMETRY_MIRROR step=(\d+) mismatches=(\d+)$", re.M)
STEPS = (0, 1, 2, 10)
RANK_WRAPPER = Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D/rank_gpu.py"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument(
        "--short", action="store_true", help="Only compare steps 0, 1 and 2"
    )
    args = parser.parse_args()
    steps = STEPS[:3] if args.short else STEPS
    binary = args.binary.resolve(strict=True)
    devices = selected_devices(os.environ, 4, "0,1,2,3")
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "steps": steps,
        "binary_sha256": sha256(binary),
        "runs": [],
    }
    for all_axes, half_height, z_slab_mapping, open_x, open_y in (
        (0, 8, 0, 0, 0),
        (1, 8, 0, 0, 0),
        (0, 2, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 16, 1, 0, 0),
        (0, 8, 0, 1, 0),
        (0, 8, 0, 0, 1),
        (0, 8, 0, 1, 1),
        (0, 2, 0, 1, 1),
        (0, 1, 0, 1, 1),
    ):
        for ranks in (1, 2, 4):
            name = (
                f"axes_{3 if all_axes else 1}_height_{half_height}"
                f"_slabs_{z_slab_mapping}_openx_{open_x}"
                f"_openy_{open_y}_ranks_{ranks}"
            )
            directory = args.run_root / name
            directory.mkdir()
            command = [
                "mpirun",
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                str(binary),
                "test.grid_size=4",
                f"test.short={int(args.short)}",
                f"test.all_axes={all_axes}",
                f"test.half_height={half_height}",
                f"test.z_slab_mapping={z_slab_mapping}",
                f"test.open_x={open_x}",
                f"test.open_y={open_y}",
                "amrex.the_arena_init_size=0",
            ]
            env = os.environ.copy()
            env["LBM_GPU_MAP"] = ",".join(devices[:ranks])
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
            observed = [
                (int(step), int(count))
                for step, count in CHECK.findall(completed.stdout)
            ]
            passed = completed.returncode == 0 and observed == [
                (step, 0) for step in steps
            ]
            report["runs"].append(
                {
                    "case": name,
                    "command": command,
                    "exit_code": completed.returncode,
                    "passed": passed,
                    "observed": observed,
                }
            )
            print(f"{name}: {'passed' if passed else 'failed'}", flush=True)
            if not passed:
                report["status"] = "failed"
                (args.run_root / "result.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
                raise SystemExit(f"symmetry mirror failed: {directory / 'run.log'}")
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
