"""Compare pure coarse-step time for two solvers on one refined sphere case."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

from sphere_test_common import RANK_WRAPPER, sha256_file
from T35_re250_sparse import TIMING, case_settings, input_value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reynolds", type=int, default=250)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    if args.ranks < 1 or args.repeats < 1:
        parser.error("ranks and repeats must be positive")
    devices = args.gpu_devices.split(",")
    if (
        len(devices) != args.ranks
        or len(set(devices)) != args.ranks
        or not all(devices)
    ):
        parser.error("gpu-devices must list one distinct device per rank")
    inputs = args.inputs.resolve(strict=True)
    baseline = args.baseline.resolve(strict=True)
    candidate = args.candidate.resolve(strict=True)
    settings = case_settings(inputs)
    if input_value(inputs.read_text(), "refinement.n_levels") != "6":
        parser.error("T55 requires six refinement levels")
    if args.reynolds <= 0:
        parser.error("reynolds must be positive")
    viscosity = settings["speed"] * settings["diameter"] / args.reynolds
    args.output.mkdir(parents=True, exist_ok=False)

    environment = os.environ.copy()
    environment["LBM_GPU_MAP"] = args.gpu_devices
    runs: dict[str, list[dict]] = {"baseline": [], "candidate": []}
    for repetition in range(args.repeats):
        for label, binary in (("baseline", baseline), ("candidate", candidate)):
            command = [
                args.mpirun,
                "-np",
                str(args.ranks),
                "python3",
                str(RANK_WRAPPER),
                str(binary),
                str(inputs),
                f"package.path={settings['package']}",
                f"physics.nu={viscosity:.17g}",
                "max_step=60",
                "lbm3d.wall_time_limit_s=0",
                "lbm3d.progress_interval=1000",
                "lbm3d.metrics_interval=0",
                "ibm.load_interval=1000",
                "lbm3d.timing=1",
                "amrex.the_arena_init_size=0",
            ]
            log_path = args.output / f"{label}_{repetition + 1}.log"
            with log_path.open("w") as log:
                completed = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            if completed.returncode:
                raise RuntimeError(f"{label} run failed: {log_path}")
            match = TIMING.search(log_path.read_text())
            if match is None:
                raise ValueError(f"{label} run lacks 10+50 timing: {log_path}")
            runs[label].append(
                {
                    "seconds_per_coarse_step": float(match.group(2)),
                    "elapsed_max_seconds": float(match.group(1)),
                    "command": command,
                    "log": str(log_path),
                }
            )

    baseline_time = statistics.median(
        item["seconds_per_coarse_step"] for item in runs["baseline"]
    )
    candidate_time = statistics.median(
        item["seconds_per_coarse_step"] for item in runs["candidate"]
    )
    report = {
        "status": "timed_not_numerically_validated",
        "case_header_sha256": sha256_file(settings["package"] / "Header"),
        "input_sha256": sha256_file(inputs),
        "baseline_binary_sha256": sha256_file(baseline),
        "candidate_binary_sha256": sha256_file(candidate),
        "reynolds": args.reynolds,
        "runtime_viscosity": viscosity,
        "ranks": args.ranks,
        "gpu_devices": args.gpu_devices,
        "warmup_coarse_steps": 10,
        "measured_coarse_steps": 50,
        "runs": runs,
        "baseline_median_seconds_per_coarse_step": baseline_time,
        "candidate_median_seconds_per_coarse_step": candidate_time,
        "speedup": baseline_time / candidate_time,
        "target_speedup": 2.0,
        "target_met_by_timing": baseline_time / candidate_time >= 2.0,
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "speedup": report["speedup"],
                "target_met_by_timing": report["target_met_by_timing"],
            }
        )
    )


if __name__ == "__main__":
    main()
