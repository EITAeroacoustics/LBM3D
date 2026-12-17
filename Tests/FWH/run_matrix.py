"""Select FW-H workstation checks by change. Print the plan unless --run is given."""

import argparse
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
# One canonical owner for each execution. Group unions keep the order below.
GROUPS = {
    "cpu": ("reference", "reader", "axis"),
    "input": ("controls", "effective"),
    "buffers": ("auto_buffers", "storage"),
    "sampling": ("reference", "sampling", "series"),
    "surface": ("composite", "seams"),
    "archive": ("reader", "axis", "integrity", "trust"),
    "resume": ("reference", "restart", "integrity"),
    "resources": ("axis", "post_resources"),
}


def plan(args):
    root = args.runtime.resolve() if args.runtime else Path("RUNTIME")
    build = args.build.resolve() if args.build else Path("CUDA_BUILD")
    pre = root / "bin/lbm3d_preprocess"
    solver = root / "bin/lbm3d"
    post = args.post.resolve() if args.post else root / "bin/lbm3d_post"
    hooks = root / "verification/bin/lbm3d"
    sampler = build / "lbm3d_fwh_sampling_contract"
    trace = build / "lbm3d_fwh_acceptance"
    common = ["--preprocess", pre, "--solver", solver, "--post", post]
    ids = args.gpus or "GPU_IDS"
    light = ["--light", "--gpus", ids, "--hooks", hooks]
    jobs = {}

    def add(level, key, command):
        # Keep dependencies with the actual command, including implicit bundle members.
        dependencies = [v for v in command if isinstance(v, Path) and v != root]
        if key in {"trust", "post_resources"}:
            dependencies.extend([pre, solver, post])
        if key == "trust":
            dependencies.append(root / "share/lbm3d/Tools/read_fwh.py")
        jobs[key] = (level, list(map(str, command)), dependencies)

    for mode in ("reference", "reader", "axis"):
        add(
            "Q0" if mode == "reference" else "Q1",
            mode,
            ["bash", HERE / "run_cpu.sh", mode]
            + ([] if mode == "reference" else [post]),
        )

    def gpu(key, *params):
        add("Q2", key, [sys.executable, "-B", HERE / f"check_{key}.py", *params])

    gpu("controls", *common, "--empty-rank", "--short-write")
    gpu("effective", *common)
    gpu("auto_buffers", *common)
    gpu("post_resources", root)
    gpu("sampling", pre, sampler, "--max-ranks", 2, "--gpus", ids)
    gpu("composite", *common, "--ranks", 2)
    gpu("series", pre, solver, sampler, *light)
    gpu("storage", pre, solver, "--ranks", 2)
    gpu("restart", pre, solver, *light)
    gpu("integrity", *common)
    gpu("trust", root)
    gpu(
        "seams",
        *common,
        "--trace",
        trace,
        "--output",
        str(args.report or "SEAMS_REPORT"),
    )
    selected = set()
    for name in args.targets:
        if name not in jobs and name not in GROUPS:
            raise ValueError(
                f"unknown target {name}, choose from " + ", ".join([*GROUPS, *jobs])
            )
        selected.update(GROUPS.get(name, (name,)))
    return [(key, *jobs[key]) for key in jobs if key in selected]


def device_environment(level, gpus):
    ids = (gpus or "GPU_IDS") if level == "Q2" else ""
    return {"CUDA_VISIBLE_DEVICES": ids, "LBM_GPU_MAP": ids}


def preflight(args, jobs):
    gpu = any(level == "Q2" for _, level, _, _ in jobs)
    keys = {key for key, _, _, _ in jobs}
    if gpu:
        if (
            not args.runtime
            or not args.gpus
            or not re.fullmatch(r"[0-9]+,[0-9]+", args.gpus)
        ):
            raise ValueError("Q2 requires --runtime and --gpus ID,ID")
        if len(set(map(int, args.gpus.split(",")))) != 2:
            raise ValueError("select two distinct GPUs")
        if args.post:
            raise ValueError("Q2 uses the postprocessor in --runtime")
        if keys & {"sampling", "series", "seams"} and not args.build:
            raise ValueError("provide --build with matching CUDA test targets")
        if "seams" in keys and (
            not args.report
            or args.report.is_symlink()
            or args.report.exists()
            or not args.report.parent.is_dir()
        ):
            raise ValueError(
                "seams requires --report pointing to a new file in an existing directory"
            )
    if keys & {"reader", "axis"} and not (args.runtime or args.post):
        raise ValueError("provide --post or --runtime")
    for tool in ["bash", "python3"] + (["mpirun"] if keys != {"reference"} else []):
        if not shutil.which(tool):
            raise ValueError(f"missing {tool}")
    for key, _, _, dependencies in jobs:
        for path in dependencies:
            if not path.is_file():
                raise ValueError(f"{key}: missing file {path}")
            if path.suffix not in {".py", ".sh"} and not os.access(path, os.X_OK):
                raise ValueError(f"{key}: not executable {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Groups: " + ", ".join(GROUPS)
    )
    parser.add_argument("targets", nargs="+")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--runtime", type=Path, help="unpacked bundle root")
    parser.add_argument("--post", type=Path, help="CPU checks only")
    parser.add_argument("--build", type=Path, help="matching CUDA test build")
    parser.add_argument("--gpus", help="two allocated physical IDs, e.g. 2,3")
    parser.add_argument("--report", type=Path, help="new seams JSON path")
    args = parser.parse_args()
    try:
        jobs = plan(args)
        if args.run:
            preflight(args, jobs)
    except ValueError as exc:
        parser.error(str(exc))
    for key, level, command, _ in jobs:
        devices = device_environment(level, args.gpus)
        prefix = ["env", *(f"{name}={value}" for name, value in devices.items())]
        print(level, key, shlex.join(prefix + command), flush=True)
    if not args.run:
        print("PLAN ONLY")
        return 0
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    env.pop("PYTHONOPTIMIZE", None)
    for key, level, command, _ in jobs:
        env.update(device_environment(level, args.gpus))
        start = time.monotonic()
        result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL)
        if result.returncode:
            print(f"FAILED {key}: {result.returncode}", file=sys.stderr)
            return 1
        print(f"DONE {key} {time.monotonic() - start:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
