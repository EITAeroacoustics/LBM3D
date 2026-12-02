"""Compare the forced square duct with its analytical velocity profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
METRICS = re.compile(r"^DUCT_METRICS (.+)$", re.M)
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


def run(binary: Path, mpirun: str, n: int, ranks: int, directory: Path) -> dict:
    directory.mkdir()
    steps, physical_time = make_input(n, directory / "inputs")
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = ",".join(str(gpu) for gpu in range(ranks))
    command = [
        mpirun,
        "-np",
        str(ranks),
        "python3",
        str(RANK_WRAPPER),
        str(binary),
        str(directory / "inputs"),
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
    lines = METRICS.findall(completed.stdout)
    halo = HALO.search(completed.stdout)
    arena = ARENA.search(completed.stdout)
    if completed.returncode or len(lines) != 1 or halo is None or arena is None:
        raise RuntimeError(f"incomplete duct run: {directory / 'run.log'}")
    if ranks > 1 and int(halo.group(1)) == 0:
        raise RuntimeError(f"MPI halo was not exercised: {directory / 'run.log'}")
    values = dict(item.split("=", 1) for item in lines[0].split())
    metrics = {name: float(value) for name, value in values.items()}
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
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "binary_sha256": sha256(binary),
        "mpirun": args.mpirun,
        "runs": {},
        "convergence": {},
    }
    report_path = args.run_root / "result.json"
    try:
        for n, ranks in ((16, 1), (32, 1), (64, 1), (32, 2), (32, 4)):
            name = f"n{n}_r{ranks}"
            report["runs"][name] = run(
                binary, args.mpirun, n, ranks, args.run_root / name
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
