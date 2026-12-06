"""Compare the forced square duct with its analytical velocity profile."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
HALO = re.compile(r"rank0_send_values=(\d+)/")
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) used\s+spread across MPI: "
    r"\[(\d+) \.\.\. (\d+)\]"
)
DOMAIN_WIDTH = 16.0
BASE_RESOLUTION = 16
BASE_TIME = 2000.0
BASE_NU = 0.06
BASE_FORCE_Y = 0.00006


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_input(n: int, path: Path) -> tuple[int, float]:
    dx = DOMAIN_WIDTH / n
    scale = BASE_RESOLUTION / n
    nu = BASE_NU * scale
    force_y = BASE_FORCE_Y * scale * scale
    physical_time = BASE_TIME / scale
    steps = round(physical_time / dx)
    path.write_text(
        f"max_step = {steps}\n"
        "geometry.prob_lo = 0 0 0\n"
        f"geometry.prob_hi = 16 {8 * dx:g} 16\n"
        "geometry.is_periodic = 0 1 0\n"
        f"amr.n_cell = {n} 8 {n}\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 16\n"
        f"physics.nu = {nu}\n"
        f"duct.force_y = {force_y}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    return steps, physical_time


def reference_profile(n: int, nu: float, force_y: float, time: float) -> list[float]:
    odd_modes = range(1, 128, 2)
    sines = {
        mode: [math.sin(mode * math.pi * (index + 0.5) / n) for index in range(n)]
        for mode in odd_modes
    }
    profile = [0.0] * (n * n)
    for mode_x in odd_modes:
        for mode_z in odd_modes:
            wave2 = (mode_x * mode_x + mode_z * mode_z) / DOMAIN_WIDTH**2
            coefficient = 16 * force_y / (nu * math.pi**4 * mode_x * mode_z * wave2)
            if math.isfinite(time):
                coefficient *= 1 - math.exp(-nu * math.pi**2 * wave2 * time)
            for k, sine_z in enumerate(sines[mode_z]):
                weighted = coefficient * sine_z
                for i, sine_x in enumerate(sines[mode_x]):
                    profile[k * n + i] += weighted * sine_x
    return profile


def profile_metrics(
    path: Path, n: int, steps: int, physical_time: float
) -> dict[str, float]:
    scale = BASE_RESOLUTION / n
    nu = BASE_NU * scale
    force_y = BASE_FORCE_Y * scale * scale
    transient = reference_profile(n, nu, force_y, physical_time)
    steady = reference_profile(n, nu, force_y, math.inf)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != n * n:
        raise RuntimeError(f"incomplete duct sample plane: {path}")
    delta_sq = steady_delta_sq = transverse_sq = rho_sum = uy_sum = 0.0
    for row in rows:
        i, k = int(row["i"]), int(row["k"])
        index = k * n + i
        rho, ux, uy, uz = (float(row[name]) for name in ("rho", "ux", "uy", "uz"))
        delta_sq += (uy - transient[index]) ** 2
        steady_delta_sq += (uy - steady[index]) ** 2
        transverse_sq += ux * ux + uz * uz
        rho_sum += rho
        uy_sum += uy
    return {
        "nx": n,
        "ny": 8,
        "nz": n,
        "step": steps,
        "time": physical_time,
        "relative_l2": math.sqrt(delta_sq / sum(v * v for v in transient)),
        "steady_relative_l2": math.sqrt(steady_delta_sq / sum(v * v for v in steady)),
        "transverse_rms": math.sqrt(transverse_sq / (n * n)),
        "mean_rho": rho_sum / (n * n),
        "mean_uy": uy_sum / (n * n),
    }


def run(
    binary: Path, preprocess: Path, mpirun: str, n: int, ranks: int, directory: Path
) -> dict:
    directory.mkdir()
    steps, physical_time = make_input(n, directory / "inputs")
    package_temp = tempfile.TemporaryDirectory(prefix="lbm3d-duct-")
    package = Path(package_temp.name) / "case"
    prepare_env = os.environ.copy()
    prepare_env.pop("CUDA_VISIBLE_DEVICES", None)
    prepare_env.pop("LBM_GPU_MAP", None)
    prepare = [
        str(preprocess),
        str(directory / "inputs"),
        "case.kind=square_duct",
        f"package.path={package}",
    ]
    with (directory / "preprocess.log").open("w") as output:
        subprocess.run(
            prepare,
            env=prepare_env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = ",".join(str(gpu) for gpu in range(ranks))
    command = [
        mpirun,
        "-np",
        str(ranks),
        "python3",
        str(RANK_WRAPPER),
        str(binary),
        f"package.path={package}",
        f"physics.nu={BASE_NU * BASE_RESOLUTION / n:.17g}",
        f"max_step={steps}",
        "amrex.the_arena_init_size=0",
        f"lbm3d.sample_plane_path={directory / 'sample_plane.csv'}",
    ]
    completed = subprocess.run(
        command,
        cwd=directory,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
        check=False,
    )
    (directory / "run.log").write_text(completed.stdout)
    halo = HALO.search(completed.stdout)
    arena = ARENA.search(completed.stdout)
    if completed.returncode or halo is None or arena is None:
        raise RuntimeError(f"incomplete duct run: {directory / 'run.log'}")
    if ranks > 1 and int(halo.group(1)) == 0:
        raise RuntimeError(f"MPI halo was not exercised: {directory / 'run.log'}")
    metrics = profile_metrics(directory / "sample_plane.csv", n, steps, physical_time)
    (directory / "sample_plane.csv").unlink()
    package_temp.cleanup()
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"nonfinite duct metric: {directory / 'run.log'}")
    if (
        metrics["nx"] != n
        or metrics["ny"] != 8
        or metrics["nz"] != n
        or metrics["step"] != steps
        or abs(metrics["time"] - physical_time) > 1e-10
        or abs(metrics["mean_rho"] - 1) > 1e-6
        or metrics["transverse_rms"] > 1e-5
        or metrics["relative_l2"] > 0.02
        or metrics["steady_relative_l2"] > 0.02
    ):
        raise RuntimeError(f"duct metrics failed: {directory / 'run.log'}")
    return {
        "metrics": metrics,
        "input_sha256": sha256(directory / "inputs"),
        "gpu_map": env["LBM_GPU_MAP"],
        "peak_arena_used_mb": [int(arena.group(1)), int(arena.group(2))],
        "log": str(directory / "run.log"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "binary_sha256": sha256(binary),
        "preprocess_sha256": sha256(preprocess),
        "mpirun": args.mpirun,
        "runs": {},
        "convergence": {},
    }
    report_path = args.run_root / "result.json"
    try:
        for n, ranks in ((16, 1), (32, 1), (64, 1), (32, 2), (32, 4)):
            name = f"n{n}_r{ranks}"
            report["runs"][name] = run(
                binary, preprocess, args.mpirun, n, ranks, args.run_root / name
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"{name}: {report['runs'][name]['metrics']['relative_l2']:.8g}",
                flush=True,
            )

        for metric in ("relative_l2", "steady_relative_l2"):
            errors = [
                report["runs"][f"n{n}_r1"]["metrics"][metric] for n in (16, 32, 64)
            ]
            orders = [
                math.log(errors[index] / errors[index + 1], 2) for index in (0, 1)
            ]
            report["convergence"][metric] = {"errors": errors, "orders": orders}
            if min(orders) < 1.5:
                raise RuntimeError(f"duct {metric} order below 1.5: {orders}")
        baseline = report["runs"]["n32_r1"]["metrics"]
        for ranks in (2, 4):
            current = report["runs"][f"n32_r{ranks}"]["metrics"]
            for metric in (
                "relative_l2",
                "steady_relative_l2",
                "transverse_rms",
                "mean_rho",
                "mean_uy",
            ):
                if abs(current[metric] - baseline[metric]) > 1e-8:
                    raise RuntimeError(f"duct {metric} differs on {ranks} ranks")
        report["status"] = "passed"
    except RuntimeError as error:
        report["status"] = "failed"
        report["reason"] = str(error)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
