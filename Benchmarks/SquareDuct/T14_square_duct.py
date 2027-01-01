"""Compare the forced square duct with its analytical velocity profile."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from plane_hdf5 import plane_rows  # noqa: E402
from rank_gpu import selected_devices  # noqa: E402

HALO = re.compile(r"rank0_send_values=(\d+)/")
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) used\s+spread across MPI: "
    r"\[(\d+) \.\.\. (\d+)\]"
)
DOMAIN_WIDTH = 16.0
DEFAULT_GPU_MAP = "0,1,2,3"
BASE_RESOLUTION = 16
BASE_TIME = 2000.0
BASE_NU = 0.06
BASE_FORCE_Y = 0.00006


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_input(
    n: int, directory: Path, package: str, steady_run: bool = False
) -> tuple[int, float]:
    dx = DOMAIN_WIDTH / n
    scale = BASE_RESOLUTION / n
    nu = BASE_NU * scale
    force_y = BASE_FORCE_Y * scale * scale
    physical_time = BASE_TIME * (3 if steady_run else 1) / scale
    steps = round(physical_time / dx)
    (directory / "preprocess.inputs").write_text(
        "case.type = square_duct\n"
        f"package.directory = {package}\n"
        "domain.lower_corner = 0 0 0\n"
        f"domain.upper_corner = 16 {8 * dx:g} 16\n"
        f"grid.cell_counts = {n} 8 {n}\n"
        "grid.blocking_factors = 8 8 8\n"
        "grid.max_block_size_cells = 16\n"
        f"force.density_y = {force_y}\n"
        "boundary.x_min.type = no_slip_wall\nboundary.x_max.type = no_slip_wall\n"
        "boundary.y_min.type = periodic\nboundary.y_max.type = periodic\n"
        "boundary.z_min.type = no_slip_wall\nboundary.z_max.type = no_slip_wall\n"
    )
    (directory / "run.inputs").write_text(
        f"package.directory = {package}\n"
        f"fluid.kinematic_viscosity = {nu:.17g}\n"
        f"run.max_steps = {steps}\n"
        "plane.output = sample_plane\nplane.axis = y\nplane.cell_index = 0\n"
        "plane2.output = last_plane\nplane2.axis = y\nplane2.cell_index = 7\n"
    )
    return steps, physical_time


def reference_profile(
    n: int, nu: float, force_y: float, time: float, steady: list[float]
) -> list[float]:
    """Subtract the decaying start-up modes to avoid truncating the steady tail."""
    odd_modes = range(1, 128, 2)
    sines = {
        mode: [math.sin(mode * math.pi * (index + 0.5) / n) for index in range(n)]
        for mode in odd_modes
    }
    profile = steady.copy()
    for mode_x in odd_modes:
        for mode_z in odd_modes:
            wave2 = (mode_x * mode_x + mode_z * mode_z) / DOMAIN_WIDTH**2
            decay = math.exp(-nu * math.pi**2 * wave2 * time)
            if decay == 0:
                break
            coefficient = (
                16 * force_y * decay / (nu * math.pi**4 * mode_x * mode_z * wave2)
            )
            for k, sine_z in enumerate(sines[mode_z]):
                weighted = coefficient * sine_z
                for i, sine_x in enumerate(sines[mode_x]):
                    profile[k * n + i] -= weighted * sine_x
    return profile


def steady_speed(n: int, nu: float, force_y: float) -> list[float]:
    """Strack & Cook (2007), Eq. 19. Evaluate the cosh ratio without overflow."""
    half_width = DOMAIN_WIDTH / 2
    coords = [(2 * i + 1 - n) / n for i in range(n)]
    values = [0.0] * (n * n)
    for mode in range(1, 1024, 2):
        angle = mode * math.pi / 2
        amplitude = (
            16
            * half_width**2
            * force_y
            * (-1) ** (mode // 2)
            / (nu * (mode * math.pi) ** 3)
        )
        cosines = [amplitude * math.cos(angle * x) for x in coords]
        for k, z in enumerate(coords):
            ratio = (math.exp(angle * (z - 1)) + math.exp(-angle * (z + 1))) / (
                1 + math.exp(-2 * angle)
            )
            for i, coefficient in enumerate(cosines):
                values[k * n + i] += coefficient * (1 - ratio)
    return values


def read_plane(path: Path, n: int, y: int) -> dict:
    points = {}
    for row in plane_rows(path):
        i, j, k = (int(row[key]) for key in ("i", "j", "k"))
        if j != y or not 0 <= i < n or not 0 <= k < n or (i, k) in points:
            raise RuntimeError(f"invalid or duplicate duct sample: {path}")
        points[i, k] = tuple(float(row[key]) for key in ("rho", "ux", "uy", "uz"))
    if len(points) != n * n:
        raise RuntimeError(f"incomplete duct sample plane: {path}")
    return points


def profile_metrics(
    path: Path, n: int, steps: int, physical_time: float
) -> dict[str, float]:
    scale = BASE_RESOLUTION / n
    nu = BASE_NU * scale
    force_y = BASE_FORCE_Y * scale * scale
    steady = steady_speed(n, nu, force_y)
    transient = reference_profile(n, nu, force_y, physical_time, steady)
    points = read_plane(path, n, 0)
    if points != read_plane(path.with_name("last_plane.xdmf"), n, 7):
        raise RuntimeError(f"periodic duct end sections disagree: {path}")
    delta_sq = steady_delta_sq = transverse_sq = rho_sum = uy_sum = speed_delta_sq = 0.0
    for (i, k), (rho, ux, uy, uz) in points.items():
        index = k * n + i
        speed_delta_sq += (math.hypot(ux, uy, uz) - steady[index]) ** 2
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
        "speed_relative_l2": math.sqrt(speed_delta_sq / sum(v * v for v in steady)),
        "steady_relative_l2": math.sqrt(steady_delta_sq / sum(v * v for v in steady)),
        "transverse_rms": math.sqrt(transverse_sq / (n * n)),
        "mean_rho": rho_sum / (n * n),
        "mean_uy": uy_sum / (n * n),
        "analytic_mean_uy": math.fsum(transient) / (n * n),
        "steady_mean_uy": math.fsum(steady) / (n * n),
    }


def check_run_log(
    path: Path, content: str, n: int, ranks: int, steps: int, physical_time: float
) -> tuple[int, float]:
    # The plane exports have no time or rank metadata. Bind them to the
    # completed solve, not just to the arguments used to generate its input.
    runs = re.findall(r"^LBM_RUN .+$", content, re.M)
    completed = re.findall(r"^CASE PACKAGE completed .+$", content, re.M)
    finalized = re.findall(r"^AMReX \([^)]+\) finalized$", content, re.M)
    if len(runs) != 1 or len(completed) != 1 or len(finalized) != 1:
        raise RuntimeError(f"incomplete or repeated duct run: {path}")
    if (
        not content.index(runs[0])
        < content.index(completed[0])
        < content.index(finalized[0])
    ):
        raise RuntimeError(f"out-of-order duct run: {path}")
    if re.search(rf"\branks={ranks} boxes=\d+ cells={n},8,{n}(?: |$)", runs[0]) is None:
        raise RuntimeError(f"expected {ranks} ranks and {n}x8x{n} cells: {path}")
    match = re.fullmatch(r"CASE PACKAGE completed step=(\d+) time=(\S+)", completed[0])
    if match is None:
        raise RuntimeError(f"invalid duct completion: {path}")
    try:
        actual_step, actual_time = int(match[1]), float(match[2])
    except ValueError as error:
        raise RuntimeError(f"invalid duct clock: {path}") from error
    if actual_step != steps or not math.isclose(
        actual_time, physical_time, rel_tol=0, abs_tol=1e-10
    ):
        raise RuntimeError(
            f"expected step={steps} time={physical_time}, got {completed[0]}: {path}"
        )
    return actual_step, actual_time


def run(
    binary: Path,
    preprocess: Path,
    mpirun: str,
    n: int,
    ranks: int,
    directory: Path,
    steady_run: bool,
) -> dict:
    devices = selected_devices(os.environ, ranks, DEFAULT_GPU_MAP)
    directory.mkdir()
    package_temp = tempfile.TemporaryDirectory(dir=directory)
    package = Path(package_temp.name).name + "/case"
    steps, physical_time = make_input(n, directory, package, steady_run)
    prepare = [str(preprocess), "--config", "preprocess.inputs"]
    with (directory / "preprocess.log").open("w") as output:
        subprocess.run(
            prepare,
            cwd=directory,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    env = os.environ.copy()
    env["AMREX_THE_ARENA_INIT_SIZE"] = "0"
    env["LBM_GPU_MAP"] = ",".join(devices)
    command = [
        mpirun,
        "-np",
        str(ranks),
        "python3",
        str(RANK_WRAPPER),
        str(binary),
        "--config",
        "run.inputs",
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
    actual_step, actual_time = check_run_log(
        directory / "run.log", completed.stdout, n, ranks, steps, physical_time
    )
    metrics = profile_metrics(
        directory / "sample_plane.xdmf", n, actual_step, actual_time
    )
    for stem in ("sample_plane", "last_plane"):
        for suffix in (".xdmf", ".h5"):
            (directory / (stem + suffix)).unlink()
    package_temp.cleanup()
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"nonfinite duct metric: {directory / 'run.log'}")
    if (
        abs(metrics["mean_rho"] - 1) > 1e-6
        or metrics["transverse_rms"] > 1e-5
        or metrics["relative_l2"] > 0.02
        or metrics["steady_relative_l2"] > 0.02
        or metrics["speed_relative_l2"] > 0.02
    ):
        raise RuntimeError(f"duct metrics failed: {directory / 'run.log'}")
    return {
        "metrics": metrics,
        "input_sha256": sha256(directory / "preprocess.inputs"),
        "run_input_sha256": sha256(directory / "run.inputs"),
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
    parser.add_argument(
        "--strack-cook",
        action="store_true",
        help="triple the run time to suppress the start-up transient",
    )
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    # Reject incomplete allocations before running the three single-rank cases.
    selected_devices(os.environ, 4, DEFAULT_GPU_MAP)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "binary_sha256": sha256(binary),
        "preprocess_sha256": sha256(preprocess),
        "mpirun": args.mpirun,
        "strack_cook": args.strack_cook,
        "periodic_planes": [0, 7],
        "runs": {},
        "convergence": {},
    }
    report_path = args.run_root / "result.json"
    try:
        for n, ranks in ((16, 1), (32, 1), (64, 1), (32, 2), (32, 4)):
            name = f"n{n}_r{ranks}"
            report["runs"][name] = run(
                binary,
                preprocess,
                args.mpirun,
                n,
                ranks,
                args.run_root / name,
                args.strack_cook,
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"{name}: {report['runs'][name]['metrics']['relative_l2']:.8g}",
                flush=True,
            )

        for metric in ("relative_l2", "steady_relative_l2", "speed_relative_l2"):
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
                "speed_relative_l2",
                "transverse_rms",
                "mean_rho",
                "mean_uy",
            ):
                if abs(current[metric] - baseline[metric]) > 1e-8:
                    raise RuntimeError(f"duct {metric} differs on {ranks} ranks")
        if args.strack_cook:
            first, last = report["convergence"]["speed_relative_l2"]["errors"][::2]
            report["speed_order"] = math.log(first / last, 4)
        report["status"] = "passed"
    except RuntimeError as error:
        report["status"] = "failed"
        report["reason"] = str(error)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "passed":
        print(
            "Grid | Steps | Mean uy | Analytic mean uy | Steady mean uy | Transient uy L2 | Steady uy L2 | Steady speed L2 | Transverse RMS"
        )
        for n in (16, 32, 64):
            metrics = report["runs"][f"n{n}_r1"]["metrics"]
            print(
                f"{n:4} | {metrics['step']:5} | {metrics['mean_uy']:.9g} | {metrics['analytic_mean_uy']:.9g} | {metrics['steady_mean_uy']:.9g} | {metrics['relative_l2']:.6%} | {metrics['steady_relative_l2']:.6%} | {metrics['speed_relative_l2']:.6%} | {metrics['transverse_rms']:.3e}"
            )
        for metric, values in report["convergence"].items():
            print(metric, "orders", *(f"{order:.5f}" for order in values["orders"]))
        if args.strack_cook:
            print(
                f"Steady speed order {report['speed_order']:.5f} (two periodic sections checked). Strack & Cook Fig. 2 reports 1.9989 over all nodes."
            )
        print("N=32 metrics agree on 1/2/4 GPUs. Periodic end sections match.")
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
