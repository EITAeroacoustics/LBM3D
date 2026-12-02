"""Measure 1/2/4 GPU TGV3D weak scaling with a cubic grid per GPU."""

import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import tempfile
from pathlib import Path


CONFIGS = {
    1: ("0", []),
    2: ("0,2", ["mpirun", "--map-by", "ppr:1:numa", "--bind-to", "numa", "-np", "2"]),
    4: (
        "0,1,2,3",
        ["mpirun", "--map-by", "ppr:2:numa", "--bind-to", "numa", "-np", "4"],
    ),
}
TIMING = re.compile(
    r"LBM_BASELINE_TIMING steps=50 elapsed_max_s=([0-9.eE+-]+) "
    r"sec_per_step=([0-9.eE+-]+)"
)
TIMING_START = "LBM_TIMING_START step=10\n"
RUN_ORDER = ((1, 2, 4), (4, 2, 1), (1, 2, 4))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--repeats",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="number of ordered repeats (default: 3)",
    )
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    parser.add_argument("--rank-wrapper", type=Path)
    parser.add_argument("--grid", type=int, choices=(128, 256, 512), default=128)
    parser.add_argument("--max-grid-size", type=int, default=64)
    args = parser.parse_args()

    binary = args.binary.resolve()
    preprocess = args.preprocess.resolve(strict=True)
    if args.max_grid_size <= 0 or args.max_grid_size % 8:
        parser.error("--max-grid-size must be a positive multiple of 8")
    max_grid_size = args.max_grid_size
    inputs = {
        ranks: Path(__file__).with_name(f"inputs_weak_{args.grid}_{ranks}gpu").resolve()
        for ranks in CONFIGS
    }
    args.run_root.mkdir(parents=True, exist_ok=True)
    package_temp = tempfile.TemporaryDirectory(prefix="lbm3d-weak-")
    packages = {}
    prepare_env = os.environ.copy()
    prepare_env["CUDA_VISIBLE_DEVICES"] = "0"
    for ranks, input_path in inputs.items():
        package = Path(package_temp.name) / f"{ranks}gpu"
        prepare = [
            str(preprocess),
            str(input_path),
            "case.kind=tgv",
            f"package.path={package}",
            f"amr.max_grid_size={max_grid_size}",
            "amrex.the_arena_init_size=0",
        ]
        with (args.run_root / f"preprocess-{ranks}gpu.log").open("w") as output:
            subprocess.run(
                prepare,
                env=prepare_env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        packages[ranks] = package
    runs = []

    for repeat, order in enumerate(RUN_ORDER[: args.repeats], start=1):
        for ranks in order:
            visible, launcher = CONFIGS[ranks]
            run_dir = args.run_root / f"{ranks}gpu-r{repeat}"
            run_dir.mkdir(exist_ok=True)
            log = run_dir / "run.log"
            mpi_launcher = (
                [args.mpirun, *shlex.split(args.mpi_options), *launcher[1:]]
                if launcher
                else []
            )
            application = [
                str(binary),
                str(packages[ranks] / "inputs"),
                f"package.path={packages[ranks]}",
                "max_step=60",
                "lbm3d.progress_interval=60",
                "lbm3d.timing=1",
                "amrex.the_arena_init_size=0",
            ]
            if launcher and args.rank_wrapper:
                application = [
                    "python3",
                    str(args.rank_wrapper.resolve()),
                    *application,
                ]
            command = [*mpi_launcher, *application]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = visible
            if args.rank_wrapper:
                env["LBM_GPU_MAP"] = visible
            print(
                f"running {ranks} GPU repeat {repeat}: {' '.join(command)}", flush=True
            )
            with log.open("w") as output:
                result = subprocess.run(
                    command,
                    cwd=run_dir,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(f"run failed ({result.returncode}): {log}")
            output_text = log.read_text(errors="replace")
            match = TIMING.search(output_text)
            start = output_text.find(TIMING_START)
            if (
                not match
                or output_text.count(TIMING_START) != 1
                or start + len(TIMING_START) > match.start()
            ):
                raise RuntimeError(f"missing synchronized 50-step timing: {log}")
            if output_text[start + len(TIMING_START) : match.start()].strip():
                raise RuntimeError(f"I/O occurred during timed steps: {log}")
            full_fields = sorted(
                str(path.relative_to(run_dir))
                for path in run_dir.iterdir()
                if path.name.startswith(("plt", "chk"))
            )
            if full_fields:
                raise RuntimeError(
                    f"unexpected full-field output in {run_dir}: {full_fields}"
                )
            runs.append(
                {
                    "gpus": ranks,
                    "repeat": repeat,
                    "visible_devices": visible,
                    "command": command,
                    "elapsed_max_s": float(match.group(1)),
                    "sec_per_step": float(match.group(2)),
                    "log": str(log.resolve()),
                    "log_sha256": sha256(log),
                    "full_field_outputs": full_fields,
                }
            )
            print(f"  {float(match.group(2)):.6g} sec/step", flush=True)

    summary = {}
    single = statistics.median(row["sec_per_step"] for row in runs if row["gpus"] == 1)
    for ranks in CONFIGS:
        times = [row["sec_per_step"] for row in runs if row["gpus"] == ranks]
        median = statistics.median(times)
        summary[str(ranks)] = {
            "median_sec_per_step": median,
            "min_sec_per_step": min(times),
            "max_sec_per_step": max(times),
            "weak_efficiency": single / median,
        }
    report = {
        "binary_sha256": sha256(binary),
        "preprocess_sha256": sha256(preprocess),
        "progress_interval": 60,
        "timing_scope": "AdvanceOneStep steps 11-60; no I/O or initialization",
        "input_sha256": {str(ranks): sha256(path) for ranks, path in inputs.items()},
        "cells_per_gpu": args.grid**3,
        "grid_size": args.grid,
        "max_grid_size": max_grid_size,
        "blocking_factor": 8,
        "cell_size": [64.0 / args.grid] * 3,
        "warmup_steps": 10,
        "timed_steps": 50,
        "run_order": [list(order) for order in RUN_ORDER[: args.repeats]],
        "runs": runs,
        "summary": summary,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    package_temp.cleanup()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
