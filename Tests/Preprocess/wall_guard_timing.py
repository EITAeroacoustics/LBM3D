"""Interleaved 10+20 coarse-step EB2 runs on the same actual partition."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

from wall_guard_package import ROOT, run


def timed(binary, package, count, smagorinsky_cs, feedback=False, *, nu=0.02):
    model = []
    if smagorinsky_cs is not None:
        model = ["turbulence.model=smagorinsky", f"turbulence.cs={smagorinsky_cs}"]
    if feedback:
        model.append("wall.model=eb_spalding")
    devices = {1: "0", 2: "0,2", 4: "0,1,2,3"}[count]
    proc = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(count),
            "python3",
            str(ROOT / "Benchmarks/TGV3D/rank_gpu.py"),
            str(binary),
            f"package.path={package}",
            f"physics.nu={nu}",
            *model,
            "max_step=30",
            "ibm.load_interval=0",
            "lbm3d.timing=1",
            "package.mapping_detail=1",
            "lbm3d.metrics_interval=0",
            "amrex.the_arena_init_size=0",
        ],
        env=dict(os.environ, LBM_GPU_MAP=devices),
        capture_output=True,
        text=True,
        timeout=200,
    )
    text = proc.stdout
    if (
        proc.returncode
        or "CASE PACKAGE completed step=30" not in text
        or "LBM_TIMING_START step=10" not in text
    ):
        raise RuntimeError(text[-1300:] + proc.stderr[-1000:])
    (dt,) = re.findall(
        r"LBM_REFINED_TIMING steps=20 .*?sec_per_step=([\d.eE+-]+)", text
    )
    (peak,) = re.findall(
        r"\[The +Arena\] max space \(MB\) used +spread across MPI: \[\d+ \.\.\. (\d+)\]",
        text,
    )
    mapping = sorted(
        re.findall(
            r"CASE_MAPPING (?:level=\d+ )?rank=\d+ boxes=\d+ cells=\d+ box_ids=[\d,]+",
            text,
        )
    )
    if len(mapping) != 4 * count:
        raise RuntimeError("Missing mapping details")
    return {
        "layout": hashlib.sha256("\n".join(mapping).encode()).hexdigest(),
        "ms": 1000 * float(dt),
        "arena_max_mb": int(peak),
    }


def benchmark(
    cpu,
    gpu,
    folder,
    sampling=False,
    smagorinsky_cs=None,
    feedback=False,
    baseline_gpu=None,
    geometry="NonconvexSTL",
):
    case = ROOT / "Examples" / geometry
    for name in ("layout.txt", "body.stl"):
        (folder / name).write_bytes((case / name).read_bytes())
    packages = {}
    for guard in (1,) if feedback else (0, 1):
        config = (
            case / "preprocess.inputs"
        ).read_text() + f"\nsurface.eb_wall_guard = {guard}\n"
        if sampling:
            config = (
                (case / "preprocess.inputs").read_text()
                + f"\nsurface.eb_wall_guard=1\nsurface.eb_wall_sampling={guard}\n"
            )
        (folder / "pre.inputs").write_text(config)
        run(folder, cpu, 2, "exaflow_preprocess", "--config", "pre.inputs")
        packages[guard] = (folder / "package").rename(folder / f"case{guard}")
    if feedback:
        packages[0] = packages[1]
    binary = gpu / "lbm3d_solver_contract"
    result = {"sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "ranks": {}}
    result["geometry"] = geometry
    result["smagorinsky_cs"] = smagorinsky_cs
    baseline = (
        baseline_gpu.resolve() / "lbm3d_solver_contract" if baseline_gpu else binary
    )
    if sampling:
        result["comparison"] = "guard vs guard + wall sampling"
    if feedback:
        result["comparison"] = "resolved vs eb_spalding on same sampled package"
    if baseline_gpu:
        result["comparison"] = "baseline vs current eb_spalding on same sampled package"
        result["baseline_sha256"] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    for count in (1, 2, 4):
        samples = [[], []]
        for guard in (0, 1, 1, 0, 0, 1):
            samples[guard].append(
                timed(
                    binary if guard else baseline,
                    packages[guard],
                    count,
                    smagorinsky_cs,
                    feedback and (baseline_gpu is not None or bool(guard)),
                )
            )
        if len({x["layout"] for group in samples for x in group}) != 1:
            raise AssertionError("Different partitions in timed samples")
        plain, guarded = [median(x["ms"] for x in group) for group in samples]
        result["ranks"][count] = dict(
            plain_ms=plain,
            guarded_ms=guarded,
            percent=(guarded / plain - 1) * 100,
            off=samples[0],
            on=samples[1],
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--wall-sampling", action="store_true")
    parser.add_argument("--smagorinsky-cs", type=float)
    parser.add_argument("--wall-feedback", action="store_true")
    parser.add_argument(
        "--geometry", choices=("NonconvexSTL", "FixedSTL"), default="NonconvexSTL"
    )
    parser.add_argument(
        "--baseline-gpu",
        type=Path,
        help="Compare two feedback builds using one package",
    )
    args = parser.parse_args()
    if args.baseline_gpu and not args.wall_feedback:
        parser.error("--baseline-gpu requires --wall-feedback")
    if args.wall_feedback and not (args.smagorinsky_cs and args.smagorinsky_cs > 0):
        parser.error("--wall-feedback requires positive --smagorinsky-cs")
    with tempfile.TemporaryDirectory(prefix="eb-guard-") as location:
        benchmark(
            args.cpu.resolve(),
            args.gpu.resolve(),
            Path(location),
            args.wall_sampling or args.wall_feedback,
            args.smagorinsky_cs,
            args.wall_feedback,
            args.baseline_gpu,
            args.geometry,
        )
