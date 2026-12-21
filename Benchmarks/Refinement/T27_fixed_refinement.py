"""Validate fixed 2:1 refinement conservation and rank-independent AA bytes."""

from __future__ import annotations

import argparse
import array
from contextlib import suppress
import hashlib
import io
from itertools import accumulate
import json
import math
import os
import re
import select
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parent / "TGV3D" / "rank_gpu.py"
FIELD = re.compile(
    r"^REFINEMENT_FIELD_BITS coarse_cells=(\d+) fine_cells=(\d+) bytes=(\d+)$",
    re.M,
)
METRICS = re.compile(
    r"^REFINEMENT_LEVEL_CHECK ranks=(\d+).*?"
    r"composite_kinetic_final=([\d.eE+-]+).*?"
    r"max_total_mass_drift=([\d.eE+-]+).*?"
    r"max_total_momentum_drift=([\d.eE+-]+)$",
    re.M,
)
TIMING = re.compile(
    r"^REFINEMENT_TIMING warmup=10 measured=50 seconds=([\d.eE+-]+) "
    r"seconds_per_coarse_step=([\d.eE+-]+)$",
    re.M,
)
FULL_FINE_TIMING = re.compile(
    r"^FULL_FINE_TIMING factor=2 warmup_coarse=10 measured_coarse=50 "
    r"seconds=([\d.eE+-]+) "
    r"seconds_per_coarse_equivalent=([\d.eE+-]+)$",
    re.M,
)
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) allocated spread across MPI: "
    r"\[(\d+) \.\.\. (\d+)\]"
)
MACRO = re.compile(
    r"^REFINEMENT_MACRO_STREAM coarse_cells=(\d+) fine_cells=(\d+)$", re.M
)
PRODUCTION_METRICS = re.compile(
    r"^LBM_COMPOSITE_METRICS step=(\d+) levels=2 mass=([\d.eE+-]+) "
    r"momentum=([\d.eE+,-]+) kinetic=([\d.eE+-]+)$",
    re.M,
)
PRODUCTION_DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([\d.eE+-]+) "
    r"fine_step=(\d+) level_steps=(\d+,\d+)$",
    re.M,
)


def input_text(
    kind: str,
    cells: int,
    package: Path,
    physical_width: int | None = None,
    refined: bool = True,
) -> str:
    lo = cells // 4
    hi = 3 * cells // 4 - 1
    refinement = (
        "refinement.n_levels = 2\n"
        f"refinement.level1.parent_boxes = {lo} {lo} {lo} {hi} {hi} {hi}\n"
        if refined
        else "refinement.n_levels = 1\n"
    )
    width = physical_width or cells
    return (
        f"case.kind = {kind}\n"
        f"package.path = {package}\n"
        "geometry.prob_lo = 0 0 0\n"
        f"geometry.prob_hi = {width} {width} {width}\n"
        "geometry.is_periodic = 1 1 1\n"
        f"amr.n_cell = {cells} {cells} {cells}\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 32\n"
        f"{refinement}"
        "case.rho = 1.125\n"
        "tgv.U0 = 0.02\n"
        "physics.nu = 0.06\n"
        "max_step = 0\n"
        "amrex.the_arena_init_size = 0\n"
    )


def run_stream(
    command: list[str],
    gpu_map: str,
    expected_bytes: int,
    log_path: Path,
    timeout: float,
    fifo_env: str,
    *,
    observation: dict | None = None,
    level_bytes: list[int] | None = None,
) -> tuple[int, str, bytes]:
    """Read a complete FIFO and wait for the launcher.

    With level_bytes, report field and per-level SHA-256 in observation
    and return empty bytes. Other callers receive the original full field.
    """
    if level_bytes is not None:
        if (
            observation is None
            or not level_bytes
            or any(type(size) is not int or size < 0 for size in level_bytes)
            or sum(level_bytes) != expected_bytes
        ):
            raise ValueError(
                "Level digests require an observation and exact byte counts"
            )
        level_ends = list(accumulate(level_bytes))
        level_hashes = [hashlib.sha256() for _ in level_bytes]
        level = 0
    digest = hashlib.sha256() if observation is not None else None
    if observation is not None:
        observation.pop("level_sha256", None)
        observation.update(
            launcher_pid=None,
            launcher_status=None,
            received_bytes=0,
            field_sha256=digest.hexdigest(),
            timed_out=False,
        )
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_map
    with tempfile.TemporaryDirectory(prefix="refinement-fifo-") as temporary:
        fifo = Path(temporary) / "field.fifo"
        os.mkfifo(fifo)
        env[fifo_env] = str(fifo)
        with log_path.open("w") as log_file:
            process = None
            field = io.BytesIO() if level_bytes is None else None
            received = 0
            # Only rank zero writes. A read-only endpoint exposes its close,
            # so that an extra write cannot hide behind the expected length.
            read_fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                process = subprocess.Popen(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                if observation is not None:
                    observation["launcher_pid"] = process.pid
                deadline = time.monotonic() + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if observation is not None:
                            observation["timed_out"] = True
                        raise RuntimeError(f"Timed out reading {log_path}")
                    if process.returncode is None:
                        ready, _, _ = select.select(
                            [read_fd], [], [], min(0.5, remaining)
                        )
                        if not ready and process.poll() is None:
                            continue
                    # Stop each read at a level boundary so a FIFO chunk can
                    # feed both digests directly. Continue past the last level
                    # to detect excess bytes and delayed launcher failures.
                    limit = 1024 * 1024
                    if level_bytes is not None and received < expected_bytes:
                        while received == level_ends[level]:
                            level += 1
                        limit = min(limit, level_ends[level] - received)
                    # Drain queued data even when the launcher exited during poll.
                    try:
                        block = os.read(read_fd, limit)
                    except BlockingIOError:
                        if process.returncode is not None:
                            raise RuntimeError(
                                f"FIFO writer outlived launcher: {log_path}"
                            ) from None
                        continue
                    if not block:
                        if process.returncode is not None:
                            break
                        process.wait(timeout=max(0.0, deadline - time.monotonic()))
                        continue
                    received += len(block)
                    if digest is not None:
                        digest.update(block)
                    if received <= expected_bytes:
                        if field is None:
                            level_hashes[level].update(block)
                        else:
                            field.write(block)
                if received < expected_bytes:
                    raise RuntimeError(
                        f"Solver exited before stream completed: {log_path}"
                    )
                if received > expected_bytes:
                    raise RuntimeError(
                        f"Excess stream data ({received} > {expected_bytes}): {log_path}"
                    )
                if level_bytes is not None:
                    observation["level_sha256"] = [
                        item.hexdigest() for item in level_hashes
                    ]
            except subprocess.TimeoutExpired:
                if observation is not None:
                    observation["timed_out"] = True
                raise
            finally:
                os.close(read_fd)
                if process is not None and process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                if observation is not None:
                    observation.update(
                        launcher_status=process.returncode if process else None,
                        received_bytes=received,
                        field_sha256=digest.hexdigest(),
                    )
    return (
        process.returncode,
        log_path.read_text(errors="replace"),
        field.getvalue() if field is not None else b"",
    )


def run_plain(
    command: list[str], gpu_map: str, log_path: Path, timeout: float
) -> tuple[int, str]:
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_map
    with log_path.open("w") as output:
        result = subprocess.run(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout,
            check=False,
        )
    return result.returncode, log_path.read_text(errors="replace")


def parse_macros(
    raw: bytes, widths: tuple[int, ...], *, density_only: bool = False
) -> list[list[array.array]]:
    """Materialize requested components from the four-component box stream."""
    data = memoryview(raw)
    components = 1 if density_only else 4
    offset = 0
    levels: list[list[array.array]] = []
    for width in widths:
        fields = [array.array("d", [0.0]) * width**3 for _ in range(components)]
        (box_count,) = struct.unpack_from("<i", raw, offset)
        offset += 4
        if box_count < 0:
            raise ValueError("Invalid macro box count")
        for _ in range(box_count):
            lo_x, lo_y, lo_z, hi_x, hi_y, hi_z = struct.unpack_from("<6i", raw, offset)
            offset += 24
            if not (
                0 <= lo_x <= hi_x < width
                and 0 <= lo_y <= hi_y < width
                and 0 <= lo_z <= hi_z < width
            ):
                raise ValueError(f"Invalid macro box bounds for width {width}")
            nx = hi_x - lo_x + 1
            ny = hi_y - lo_y + 1
            nz = hi_z - lo_z + 1
            count = nx * ny * nz
            values = array.array("d")
            # Skipped velocity bytes still belong to the current box.
            bytes_count = 4 * count * 8
            if offset + bytes_count > len(raw):
                raise ValueError("Truncated four-component macro box")
            values.frombytes(data[offset : offset + components * count * 8])
            if sys.byteorder != "little":
                values.byteswap()
            offset += bytes_count
            for component in range(components):
                for z in range(lo_z, hi_z + 1):
                    for y in range(lo_y, hi_y + 1):
                        source = component * count + ((z - lo_z) * ny + y - lo_y) * nx
                        target = (z * width + y) * width + lo_x
                        fields[component][target : target + nx] = values[
                            source : source + nx
                        ]
        levels.append(fields)
    if offset != len(raw):
        raise ValueError(f"Unexpected macro stream length: {offset} vs {len(raw)}")
    return levels


def compare_macros(
    coarse: list[array.array],
    fine: list[array.array],
    reference: list[array.array],
    coarse_width: int,
) -> dict[str, float]:
    fine_width = 2 * coarse_width
    lo = coarse_width // 4
    hi = 3 * coarse_width // 4 - 1
    density_squared = 0.0
    velocity_squared = 0.0
    interface_density_squared = 0.0
    interface_velocity_squared = 0.0
    interface_reference_velocity_squared = 0.0
    interface_volume = 0.0
    composite_kinetic = 0.0
    averaged_reference_kinetic = 0.0

    def accumulate(
        actual: tuple[float, float, float, float],
        target: tuple[float, float, float, float],
        volume: float,
        near_interface: bool,
    ) -> None:
        nonlocal density_squared, velocity_squared
        nonlocal interface_density_squared, interface_velocity_squared
        nonlocal interface_reference_velocity_squared
        nonlocal interface_volume, composite_kinetic, averaged_reference_kinetic
        rho_error = (actual[0] - target[0]) ** 2 * volume
        velocity_error = sum((actual[d] - target[d]) ** 2 for d in range(1, 4)) * volume
        density_squared += rho_error
        velocity_squared += velocity_error
        composite_kinetic += (
            0.5 * actual[0] * sum(actual[d] ** 2 for d in range(1, 4)) * volume
        )
        averaged_reference_kinetic += (
            0.5 * target[0] * sum(target[d] ** 2 for d in range(1, 4)) * volume
        )
        if near_interface:
            interface_density_squared += rho_error
            interface_velocity_squared += velocity_error
            interface_reference_velocity_squared += (
                sum(target[d] ** 2 for d in range(1, 4)) * volume
            )
            interface_volume += volume

    for z in range(coarse_width):
        for y in range(coarse_width):
            for x in range(coarse_width):
                if all(lo <= coordinate <= hi for coordinate in (x, y, z)):
                    continue
                coarse_index = (z * coarse_width + y) * coarse_width + x
                actual = tuple(field[coarse_index] for field in coarse)
                mass = 0.0
                momentum = [0.0, 0.0, 0.0]
                for oz in (0, 1):
                    for oy in (0, 1):
                        for ox in (0, 1):
                            reference_index = (
                                ((2 * z + oz) * fine_width + 2 * y + oy) * fine_width
                                + 2 * x
                                + ox
                            )
                            rho = reference[0][reference_index]
                            mass += rho
                            for d in range(3):
                                momentum[d] += rho * reference[d + 1][reference_index]
                target = (
                    mass / 8.0,
                    momentum[0] / mass,
                    momentum[1] / mass,
                    momentum[2] / mass,
                )
                distance = max(
                    max(lo - coordinate, coordinate - hi, 0) for coordinate in (x, y, z)
                )
                accumulate(actual, target, 1.0, distance == 1)
    for z in range(2 * lo, 2 * hi + 2):
        for y in range(2 * lo, 2 * hi + 2):
            for x in range(2 * lo, 2 * hi + 2):
                fine_index = (z * fine_width + y) * fine_width + x
                actual = tuple(field[fine_index] for field in fine)
                target = tuple(field[fine_index] for field in reference)
                distance = min(coordinate - 2 * lo for coordinate in (x, y, z))
                distance = min(
                    distance,
                    *(2 * hi + 1 - coordinate for coordinate in (x, y, z)),
                )
                accumulate(actual, target, 0.125, distance <= 1)
    physical_volume = float(coarse_width**3)
    full_fine_kinetic = 0.0
    for index, rho in enumerate(reference[0]):
        full_fine_kinetic += (
            0.5 * rho * sum(reference[d][index] ** 2 for d in range(1, 4)) * 0.125
        )
    return {
        "density_rms": (density_squared / physical_volume) ** 0.5,
        "velocity_rms": (velocity_squared / physical_volume) ** 0.5,
        "interface_density_rms": (interface_density_squared / interface_volume) ** 0.5,
        "interface_velocity_rms": (interface_velocity_squared / interface_volume)
        ** 0.5,
        "interface_reference_velocity_rms": (
            interface_reference_velocity_squared / interface_volume
        )
        ** 0.5,
        "interface_velocity_relative_error": (
            interface_velocity_squared / interface_reference_velocity_squared
        )
        ** 0.5,
        "composite_kinetic": composite_kinetic,
        "averaged_reference_kinetic": averaged_reference_kinetic,
        "full_fine_kinetic": full_fine_kinetic,
        "kinetic_relative_difference": (
            (composite_kinetic - full_fine_kinetic) / full_fine_kinetic
        ),
    }


def compare_uniform(
    coarse: list[array.array], reference: list[array.array], coarse_width: int
) -> dict[str, float]:
    fine_width = 2 * coarse_width
    density_squared = 0.0
    velocity_squared = 0.0
    coarse_kinetic = 0.0
    fine_kinetic = 0.0
    for z in range(coarse_width):
        for y in range(coarse_width):
            for x in range(coarse_width):
                coarse_index = (z * coarse_width + y) * coarse_width + x
                mass = 0.0
                momentum = [0.0, 0.0, 0.0]
                for oz in (0, 1):
                    for oy in (0, 1):
                        for ox in (0, 1):
                            reference_index = (
                                ((2 * z + oz) * fine_width + 2 * y + oy) * fine_width
                                + 2 * x
                                + ox
                            )
                            rho = reference[0][reference_index]
                            mass += rho
                            for d in range(3):
                                momentum[d] += rho * reference[d + 1][reference_index]
                            fine_kinetic += (
                                0.125
                                * 0.5
                                * rho
                                * sum(
                                    reference[d][reference_index] ** 2
                                    for d in range(1, 4)
                                )
                            )
                target = (
                    mass / 8.0,
                    momentum[0] / mass,
                    momentum[1] / mass,
                    momentum[2] / mass,
                )
                actual = tuple(field[coarse_index] for field in coarse)
                density_squared += (actual[0] - target[0]) ** 2
                velocity_squared += sum(
                    (actual[d] - target[d]) ** 2 for d in range(1, 4)
                )
                coarse_kinetic += (
                    0.5 * actual[0] * sum(actual[d] ** 2 for d in range(1, 4))
                )
    return {
        "density_rms": (density_squared / coarse_width**3) ** 0.5,
        "velocity_rms": (velocity_squared / coarse_width**3) ** 0.5,
        "kinetic_relative_difference": (coarse_kinetic - fine_kinetic) / fine_kinetic,
    }


def compare_local_regions(
    coarse: list[array.array],
    fine: list[array.array],
    baseline: list[array.array],
    reference: list[array.array],
    coarse_width: int,
) -> dict[str, dict[str, float]]:
    fine_width = 2 * coarse_width
    fine_lo = fine_width // 4
    fine_hi = 3 * fine_width // 4 - 1
    zones = {
        name: {
            "count": 0.0,
            "refined_rho2": 0.0,
            "baseline_rho2": 0.0,
            "refined_u2": 0.0,
            "baseline_u2": 0.0,
        }
        for name in ("interface", "fine_interior", "outside")
    }
    for z in range(fine_width):
        for y in range(fine_width):
            for x in range(fine_width):
                coordinate = (x, y, z)
                inside = all(fine_lo <= value <= fine_hi for value in coordinate)
                if inside:
                    depth = min(
                        min(value - fine_lo, fine_hi - value) for value in coordinate
                    )
                    zone = "interface" if depth < 4 else "fine_interior"
                else:
                    distance = max(
                        max(fine_lo - value, value - fine_hi, 0) for value in coordinate
                    )
                    zone = "interface" if distance <= 4 else "outside"
                fine_index = (z * fine_width + y) * fine_width + x
                coarse_index = (z // 2 * coarse_width + y // 2) * coarse_width + x // 2
                actual = fine if inside else coarse
                actual_index = fine_index if inside else coarse_index
                values = zones[zone]
                values["count"] += 1
                values["refined_rho2"] += (
                    actual[0][actual_index] - reference[0][fine_index]
                ) ** 2
                values["baseline_rho2"] += (
                    baseline[0][coarse_index] - reference[0][fine_index]
                ) ** 2
                for d in range(1, 4):
                    values["refined_u2"] += (
                        actual[d][actual_index] - reference[d][fine_index]
                    ) ** 2
                    values["baseline_u2"] += (
                        baseline[d][coarse_index] - reference[d][fine_index]
                    ) ** 2
    comparison: dict[str, dict[str, float]] = {}
    for name, values in zones.items():
        density = (values["refined_rho2"] / values["count"]) ** 0.5
        baseline_density = (values["baseline_rho2"] / values["count"]) ** 0.5
        velocity = (values["refined_u2"] / values["count"]) ** 0.5
        baseline_velocity = (values["baseline_u2"] / values["count"]) ** 0.5
        comparison[name] = {
            "cells": values["count"],
            "density_rms": density,
            "baseline_density_rms": baseline_density,
            "density_ratio_to_coarse": density / baseline_density,
            "velocity_rms": velocity,
            "baseline_velocity_rms": baseline_velocity,
            "velocity_ratio_to_coarse": velocity / baseline_velocity,
        }
    return comparison


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_snapshot_sha256(source_root: Path) -> str:
    digest = hashlib.sha256()
    paths = [source_root / "CMakeLists.txt"]
    for directory in ("Source", "Tests/Core", "Benchmarks/Refinement"):
        paths.extend(
            path
            for path in (source_root / directory).rglob("*")
            if path.is_file() and path.suffix in {".H", ".cpp", ".py"}
        )
    for path in sorted(paths):
        digest.update(str(path.relative_to(source_root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def version_output(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return "unavailable"
    return result.stdout.strip() or result.stderr.strip()


def main() -> None:
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("full_fine_contract", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--population-bytes", type=int, choices=(4, 8), default=4)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--git-commit", default=os.environ.get("LBM_SOURCE_COMMIT"))
    parser.add_argument(
        "--dirty-diff-sha256", default=os.environ.get("LBM_SOURCE_DIFF_SHA256")
    )
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    contract = args.contract.resolve(strict=True)
    full_fine_contract = args.full_fine_contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report_path = args.run_root / "result.json"
    report: dict[str, object] = {
        "status": "running",
        "cases": {},
        "production": {},
        "reference": {},
        "timing": {},
        "evidence": {
            "git_commit": args.git_commit or "unavailable in source snapshot",
            "dirty_diff_sha256": args.dirty_diff_sha256
            or "unavailable in source snapshot",
            "source_snapshot_sha256": source_snapshot_sha256(HERE.parent.parent),
            "binary_sha256": {
                "preprocess": sha256_file(preprocess),
                "solver": sha256_file(solver),
                "refinement_contract": sha256_file(contract),
                "full_fine_contract": sha256_file(full_fine_contract),
            },
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_inventory": version_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ]
            ),
            "gpu_mapping": {"rank1": "0", "rank2": "0,2", "rank4": "0,1,2,3"},
            "meshes": {
                "uniform_32": "coarse 32^3 + center fine 32^3, 2:1",
                "tgv_64": "coarse 64^3 + center fine 64^3, 2:1",
                "tgv_reference": "full fine 128^3",
            },
            "timing_window": "10 warmup + 50 measured coarse steps",
            "peak_memory_definition": "AMReX The Arena max allocated MB per rank",
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
        "physical_criteria": {
            "perturbation_interface_density_rms_max": 1e-5,
            "perturbation_interface_velocity_relative_error_max": 0.1,
            "perturbation_fine_interior_velocity_ratio_to_coarse_max": 0.9,
            "tgv_velocity_rms_max": 1.5e-5,
            "tgv_kinetic_abs_relative_error_max": 0.005,
            "tgv_fine_interior_velocity_ratio_to_coarse_max": 0.9,
            "tgv_64_to_32_error_ratio_max": 0.75,
        },
    }
    physical_failures: list[str] = []

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with tempfile.TemporaryDirectory(prefix="lbm3d-refinement-") as temporary:
            temporary_path = Path(temporary)
            for kind, cells, steps_to_check in (
                ("uniform", 32, (0, 1, 2, 10)),
                ("tgv", 64, (0, 1, 2, 10, 100)),
            ):
                one_step_field: bytes | None = None
                contract_summaries: dict[int, dict[str, object]] = {}
                package = temporary_path / f"{kind}-case"
                inputs = temporary_path / f"{kind}.inputs"
                inputs.write_text(input_text(kind, cells, package))
                preprocess_env = os.environ.copy()
                preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
                preprocess_env.pop("LBM_GPU_MAP", None)
                with (args.run_root / f"{kind}-preprocess.log").open("w") as output:
                    subprocess.run(
                        [str(preprocess), str(inputs)],
                        env=preprocess_env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                        check=True,
                    )
                if kind == "uniform":
                    version_match = re.search(
                        r"AMReX \(([^)]+)\) initialized",
                        (args.run_root / "uniform-preprocess.log").read_text(),
                    )
                    report["evidence"]["amrex_version"] = (
                        version_match.group(1) if version_match else "unavailable"
                    )
                    missing_snapshot_log = args.run_root / "missing-snapshot.log"
                    code, log = run_plain(
                        [
                            args.mpirun,
                            "-np",
                            "1",
                            "python3",
                            str(RANK_WRAPPER),
                            str(contract),
                            str(inputs),
                            "test.reject_missing_snapshot=1",
                        ],
                        "0",
                        missing_snapshot_log,
                        args.timeout,
                    )
                    if (
                        code == 0
                        or "FillFineHalfStep requires the current coarse snapshot"
                        not in log
                    ):
                        raise RuntimeError("Missing coarse snapshot was not rejected")
                    report["cases"]["missing_snapshot"] = {
                        "passed": True,
                        "log": str(missing_snapshot_log),
                    }
                    save()
                    for probe in ("index", "bounds"):
                        geometry_log = args.run_root / f"invalid-geometry-{probe}.log"
                        code, log = run_plain(
                            [
                                args.mpirun,
                                "-np",
                                "1",
                                "python3",
                                str(RANK_WRAPPER),
                                str(contract),
                                str(inputs),
                                f"test.invalid_geometry={probe}",
                            ],
                            "0",
                            geometry_log,
                            args.timeout,
                        )
                        if (
                            code == 0
                            or "Fixed 2:1 refinement requires the fine index domain"
                            not in log
                        ):
                            raise RuntimeError(
                                f"Invalid refinement {probe} geometry was not rejected"
                            )
                        report["cases"][f"invalid_geometry:{probe}"] = {
                            "passed": True,
                            "log": str(geometry_log),
                        }
                        save()
                expected_cells = 2 * cells**3
                expected_bytes = expected_cells * 19 * args.population_bytes
                for steps in steps_to_check:
                    reference: bytes | None = None
                    for ranks in (1, 2, 4):
                        key = f"{kind}:step{steps}:rank{ranks}"
                        gpu_map = (
                            "0,2"
                            if ranks == 2
                            else ",".join(str(index) for index in range(ranks))
                        )
                        command = [
                            args.mpirun,
                            "-np",
                            str(ranks),
                            "python3",
                            str(RANK_WRAPPER),
                            str(contract),
                            str(inputs),
                            f"test.uniform={int(kind == 'uniform')}",
                            f"test.steps={steps}",
                            "test.stream_field=1",
                        ]
                        log_path = args.run_root / f"{key.replace(':', '-')}.log"
                        code, log, field = run_stream(
                            command,
                            gpu_map,
                            expected_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        marker = FIELD.findall(log)
                        metrics = METRICS.findall(log)
                        mismatch = None
                        if reference is None:
                            reference = field
                            if steps == 1:
                                one_step_field = field
                            summary_line = next(
                                (
                                    line
                                    for line in log.splitlines()
                                    if line.startswith("REFINEMENT_LEVEL_CHECK ranks=")
                                ),
                                "",
                            )
                            if summary_line:
                                mass_match = re.search(
                                    r"\bcomposite_mass_final=([\d.eE+-]+)",
                                    summary_line,
                                )
                                momentum_match = re.search(
                                    r"\bcomposite_momentum_final=([\d.eE+,-]+)",
                                    summary_line,
                                )
                                if mass_match and momentum_match and metrics:
                                    contract_summaries[steps] = {
                                        "mass": float(mass_match.group(1)),
                                        "momentum": tuple(
                                            float(value)
                                            for value in momentum_match.group(1).split(
                                                ","
                                            )
                                        ),
                                        "kinetic": float(metrics[0][1]),
                                    }
                        elif field != reference:
                            mismatch = next(
                                index
                                for index, (actual, expected) in enumerate(
                                    zip(field, reference)
                                )
                                if actual != expected
                            )
                        passed = (
                            code == 0
                            and marker
                            == [(str(cells**3), str(cells**3), str(expected_bytes))]
                            and len(metrics) == 1
                            and int(metrics[0][0]) == ranks
                            and "REFINEMENT_LEVEL_PASS" in log
                            and mismatch is None
                            and "finalized" in log
                        )
                        report["cases"][key] = {
                            "passed": passed,
                            "kinetic_energy": (
                                float(metrics[0][1]) if metrics else None
                            ),
                            "mass_drift": float(metrics[0][2]) if metrics else None,
                            "momentum_drift": (
                                float(metrics[0][3]) if metrics else None
                            ),
                            "field_sha256": hashlib.sha256(field).hexdigest(),
                            "field_bytes": len(field),
                            "first_mismatch_byte": mismatch,
                            "log": str(log_path),
                        }
                        save()
                        print(f"{key}: {'passed' if passed else 'failed'}", flush=True)
                        if not passed:
                            raise RuntimeError(f"Refinement check failed: {key}")
                for steps in (0, 1, 2):
                    key = f"{kind}:step{steps}"
                    command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(solver),
                        str(inputs),
                        f"max_step={steps}",
                        "lbm3d.metrics_interval=1",
                    ]
                    log_path = args.run_root / f"production-{key.replace(':', '-')}.log"
                    code, log = run_plain(command, "0", log_path, args.timeout)
                    metrics = PRODUCTION_METRICS.findall(log)
                    done = PRODUCTION_DONE.findall(log)
                    final = (
                        tuple(float(value) for value in metrics[-1][2].split(","))
                        if metrics
                        else ()
                    )
                    expected = contract_summaries.get(steps)
                    same_moments = (
                        expected is not None
                        and metrics
                        and abs(float(metrics[-1][1]) - expected["mass"])
                        <= 1e-11 * max(1.0, abs(expected["mass"]))
                        and abs(float(metrics[-1][3]) - expected["kinetic"])
                        <= 1e-11 * max(1.0, abs(expected["kinetic"]))
                        and len(final) == 3
                        and all(
                            abs(actual - target) <= 1e-11 * max(1.0, abs(target))
                            for actual, target in zip(final, expected["momentum"])
                        )
                    )
                    passed = (
                        code == 0
                        and len(done) == 1
                        and int(done[0][0]) == steps
                        and int(done[0][2]) == 2 * steps
                        and done[0][3] == f"{steps},{2 * steps}"
                        and metrics
                        and int(metrics[-1][0]) == steps
                        and same_moments
                    )
                    report["production"][key] = {
                        "passed": bool(passed),
                        "coarse_step": int(done[0][0]) if done else None,
                        "fine_step": int(done[0][2]) if done else None,
                        "moments_match_contract": bool(same_moments),
                        "log": str(log_path),
                    }
                    save()
                    print(
                        f"production {key}: {'passed' if passed else 'failed'}",
                        flush=True,
                    )
                    if not passed:
                        raise RuntimeError(f"Production V24 smoke failed: {key}")
                if kind == "uniform":
                    full_fine_package = temporary_path / "uniform-full-fine-case"
                    full_fine_inputs = temporary_path / "uniform-full-fine.inputs"
                    full_fine_inputs.write_text(
                        input_text(
                            "uniform",
                            2 * cells,
                            full_fine_package,
                            physical_width=cells,
                            refined=False,
                        )
                    )
                    with (args.run_root / "uniform-full-fine-preprocess.log").open(
                        "w"
                    ) as output:
                        subprocess.run(
                            [str(preprocess), str(full_fine_inputs)],
                            env=preprocess_env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                            check=True,
                        )
                    baseline_package = temporary_path / "uniform-coarse-baseline-case"
                    baseline_inputs = temporary_path / "uniform-coarse-baseline.inputs"
                    baseline_inputs.write_text(
                        input_text(
                            "uniform",
                            cells,
                            baseline_package,
                            physical_width=cells,
                            refined=False,
                        )
                    )
                    with (
                        args.run_root / "uniform-coarse-baseline-preprocess.log"
                    ).open("w") as output:
                        subprocess.run(
                            [str(preprocess), str(baseline_inputs)],
                            env=preprocess_env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                            check=True,
                        )
                    for location in ("face", "edge", "corner"):
                        reference = None
                        for ranks in (1, 2, 4):
                            key = f"perturbation:{location}:rank{ranks}"
                            gpu_map = (
                                "0,2"
                                if ranks == 2
                                else ",".join(str(index) for index in range(ranks))
                            )
                            command = [
                                args.mpirun,
                                "-np",
                                str(ranks),
                                "python3",
                                str(RANK_WRAPPER),
                                str(contract),
                                str(inputs),
                                "test.uniform=0",
                                "test.steps=20",
                                f"test.perturbation={location}",
                                "test.stream_field=1",
                            ]
                            log_path = args.run_root / f"{key.replace(':', '-')}.log"
                            code, log, field = run_stream(
                                command,
                                gpu_map,
                                expected_bytes,
                                log_path,
                                args.timeout,
                                "LBM_REFINEMENT_FIELD_FIFO",
                            )
                            marker = FIELD.findall(log)
                            metrics = METRICS.findall(log)
                            if reference is None:
                                reference = field
                            passed = (
                                code == 0
                                and marker
                                == [
                                    (
                                        str(cells**3),
                                        str(cells**3),
                                        str(expected_bytes),
                                    )
                                ]
                                and len(metrics) == 1
                                and int(metrics[0][0]) == ranks
                                and "REFINEMENT_LEVEL_PASS" in log
                                and field == reference
                            )
                            report["cases"][key] = {
                                "passed": passed,
                                "mass_drift": float(metrics[0][2]) if metrics else None,
                                "momentum_drift": (
                                    float(metrics[0][3]) if metrics else None
                                ),
                                "field_sha256": hashlib.sha256(field).hexdigest(),
                                "log": str(log_path),
                            }
                            save()
                            print(
                                f"{key}: {'passed' if passed else 'failed'}", flush=True
                            )
                            if not passed:
                                raise RuntimeError(f"Perturbation check failed: {key}")
                        box_count = (cells // 32) ** 3
                        refined_bytes = 2 * (4 + 24 * box_count) + 2 * cells**3 * 4 * 8
                        refined_command = [
                            args.mpirun,
                            "-np",
                            "1",
                            "python3",
                            str(RANK_WRAPPER),
                            str(contract),
                            str(inputs),
                            "test.uniform=0",
                            "test.steps=20",
                            f"test.perturbation={location}",
                            "test.stream_macro=1",
                        ]
                        refined_code, refined_log, refined_raw = run_stream(
                            refined_command,
                            "0",
                            refined_bytes,
                            args.run_root / f"perturbation-{location}-macros.log",
                            args.timeout,
                            "LBM_REFINEMENT_MACRO_FIFO",
                        )
                        fine_width = 2 * cells
                        full_box_count = (fine_width // 32) ** 3
                        full_bytes = 4 + 24 * full_box_count + fine_width**3 * 4 * 8
                        full_command = [
                            args.mpirun,
                            "-np",
                            "1",
                            "python3",
                            str(RANK_WRAPPER),
                            str(full_fine_contract),
                            str(full_fine_inputs),
                            "test.steps=40",
                            f"test.perturbation={location}",
                        ]
                        full_code, full_log, full_raw = run_stream(
                            full_command,
                            "0",
                            full_bytes,
                            args.run_root / f"perturbation-{location}-reference.log",
                            args.timeout,
                            "LBM_REFINEMENT_MACRO_FIFO",
                        )
                        if (
                            refined_code != 0
                            or full_code != 0
                            or MACRO.findall(refined_log)
                            != [(str(cells**3), str(cells**3))]
                            or MACRO.findall(full_log) != [(str(fine_width**3), "0")]
                        ):
                            raise RuntimeError(
                                f"Perturbation {location} macro reference failed"
                            )
                        coarse_macros, fine_macros = parse_macros(
                            refined_raw, (cells, fine_width)
                        )
                        (full_macros,) = parse_macros(full_raw, (fine_width,))
                        comparison = compare_macros(
                            coarse_macros, fine_macros, full_macros, cells
                        )
                        coarse_box_count = (cells // 32) ** 3
                        coarse_bytes = 4 + 24 * coarse_box_count + cells**3 * 4 * 8
                        baseline_command = [
                            args.mpirun,
                            "-np",
                            "1",
                            "python3",
                            str(RANK_WRAPPER),
                            str(full_fine_contract),
                            str(baseline_inputs),
                            "test.steps=20",
                            f"test.perturbation={location}",
                            f"test.reference_coarse_width={cells}",
                        ]
                        baseline_code, baseline_log, baseline_raw = run_stream(
                            baseline_command,
                            "0",
                            coarse_bytes,
                            args.run_root / f"perturbation-{location}-coarse.log",
                            args.timeout,
                            "LBM_REFINEMENT_MACRO_FIFO",
                        )
                        if baseline_code != 0 or MACRO.findall(baseline_log) != [
                            (str(cells**3), "0")
                        ]:
                            raise RuntimeError(
                                f"Perturbation {location} coarse baseline failed"
                            )
                        (baseline_macros,) = parse_macros(baseline_raw, (cells,))
                        local_comparison = compare_local_regions(
                            coarse_macros,
                            fine_macros,
                            baseline_macros,
                            full_macros,
                            cells,
                        )
                        if (
                            comparison["interface_density_rms"] > 1e-5
                            or comparison["interface_velocity_relative_error"] > 0.1
                        ):
                            physical_failures.append(
                                f"{location} interface perturbation exceeds full-fine error gate"
                            )
                        if (
                            local_comparison["fine_interior"][
                                "velocity_ratio_to_coarse"
                            ]
                            >= 0.9
                        ):
                            physical_failures.append(
                                f"{location} fine-patch velocity error does not "
                                "improve over coarse baseline"
                            )
                        report["reference"][f"perturbation:{location}"] = {
                            **comparison,
                            "local_regions": local_comparison,
                        }
                        save()
                        print(
                            f"perturbation {location} reference: "
                            f"interface_velocity_relative_error="
                            f"{comparison['interface_velocity_relative_error']:.6g} "
                            f"interior_velocity_ratio_to_coarse="
                            f"{local_comparison['fine_interior']['velocity_ratio_to_coarse']:.6g}",
                            flush=True,
                        )
                if kind == "tgv":
                    assert one_step_field is not None
                    for repeat in range(2, 6):
                        key = f"tgv:step1:repeat{repeat}"
                        command = [
                            args.mpirun,
                            "-np",
                            "1",
                            "python3",
                            str(RANK_WRAPPER),
                            str(contract),
                            str(inputs),
                            "test.uniform=0",
                            "test.steps=1",
                            "test.stream_field=1",
                        ]
                        log_path = args.run_root / f"{key.replace(':', '-')}.log"
                        code, log, field = run_stream(
                            command,
                            "0",
                            expected_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        passed = (
                            code == 0
                            and field == one_step_field
                            and "REFINEMENT_LEVEL_PASS" in log
                        )
                        report["cases"][key] = {
                            "passed": passed,
                            "field_sha256": hashlib.sha256(field).hexdigest(),
                            "log": str(log_path),
                        }
                        save()
                        print(f"{key}: {'passed' if passed else 'failed'}", flush=True)
                        if not passed:
                            raise RuntimeError(
                                f"Repeated one-step result changed: {key}"
                            )
                    box_count = (cells // 32) ** 3
                    refined_macro_bytes = (
                        2 * (4 + 24 * box_count) + 2 * cells**3 * 4 * 8
                    )
                    refined_command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(contract),
                        str(inputs),
                        "test.uniform=0",
                        "test.steps=100",
                        "test.stream_macro=1",
                    ]
                    refined_code, refined_log, refined_raw = run_stream(
                        refined_command,
                        "0",
                        refined_macro_bytes,
                        args.run_root / "tgv-refined-macros.log",
                        args.timeout,
                        "LBM_REFINEMENT_MACRO_FIFO",
                    )
                    if refined_code != 0 or MACRO.findall(refined_log) != [
                        (str(cells**3), str(cells**3))
                    ]:
                        raise RuntimeError("Refined TGV macro stream failed")

                    reference_package = temporary_path / "tgv-full-fine-case"
                    reference_inputs = temporary_path / "tgv-full-fine.inputs"
                    reference_inputs.write_text(
                        input_text(
                            "tgv",
                            2 * cells,
                            reference_package,
                            physical_width=cells,
                            refined=False,
                        )
                    )
                    with (args.run_root / "tgv-full-fine-preprocess.log").open(
                        "w"
                    ) as output:
                        subprocess.run(
                            [str(preprocess), str(reference_inputs)],
                            env=preprocess_env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                            check=True,
                        )
                    fine_width = 2 * cells
                    full_box_count = (fine_width // 32) ** 3
                    full_macro_bytes = 4 + 24 * full_box_count + fine_width**3 * 4 * 8
                    reference_command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(full_fine_contract),
                        str(reference_inputs),
                        "test.steps=200",
                    ]
                    reference_code, reference_log, reference_raw = run_stream(
                        reference_command,
                        "0",
                        full_macro_bytes,
                        args.run_root / "tgv-full-fine-reference.log",
                        args.timeout,
                        "LBM_REFINEMENT_MACRO_FIFO",
                    )
                    if (
                        reference_code != 0
                        or MACRO.findall(reference_log) != [(str(fine_width**3), "0")]
                        or "FULL_FINE_REFERENCE_PASS" not in reference_log
                    ):
                        raise RuntimeError("Full-fine TGV reference failed")
                    coarse_macros, fine_macros = parse_macros(
                        refined_raw, (cells, fine_width)
                    )
                    (reference_macros,) = parse_macros(reference_raw, (fine_width,))
                    comparison = compare_macros(
                        coarse_macros, fine_macros, reference_macros, cells
                    )
                    if not all(math.isfinite(value) for value in comparison.values()):
                        raise RuntimeError("Nonfinite TGV reference comparison")
                    baseline_package = temporary_path / "tgv-coarse-baseline-case"
                    baseline_inputs = temporary_path / "tgv-coarse-baseline.inputs"
                    baseline_inputs.write_text(
                        input_text(
                            "tgv",
                            cells,
                            baseline_package,
                            physical_width=cells,
                            refined=False,
                        )
                    )
                    with (args.run_root / "tgv-coarse-baseline-preprocess.log").open(
                        "w"
                    ) as output:
                        subprocess.run(
                            [str(preprocess), str(baseline_inputs)],
                            env=preprocess_env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                            check=True,
                        )
                    coarse_macro_bytes = 4 + 24 * box_count + cells**3 * 4 * 8
                    baseline_command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(full_fine_contract),
                        str(baseline_inputs),
                        "test.steps=100",
                    ]
                    baseline_code, baseline_log, baseline_raw = run_stream(
                        baseline_command,
                        "0",
                        coarse_macro_bytes,
                        args.run_root / "tgv-coarse-baseline.log",
                        args.timeout,
                        "LBM_REFINEMENT_MACRO_FIFO",
                    )
                    if (
                        baseline_code != 0
                        or MACRO.findall(baseline_log) != [(str(cells**3), "0")]
                        or "FULL_FINE_REFERENCE_PASS" not in baseline_log
                    ):
                        raise RuntimeError("TGV coarse baseline failed")
                    (baseline_macros,) = parse_macros(baseline_raw, (cells,))
                    baseline = compare_uniform(baseline_macros, reference_macros, cells)
                    oracle = compare_macros(
                        baseline_macros, reference_macros, reference_macros, cells
                    )
                    local_comparison = compare_local_regions(
                        coarse_macros,
                        fine_macros,
                        baseline_macros,
                        reference_macros,
                        cells,
                    )
                    improvement = {
                        "density_rms_ratio_to_coarse": comparison["density_rms"]
                        / baseline["density_rms"],
                        "velocity_rms_ratio_to_coarse": comparison["velocity_rms"]
                        / baseline["velocity_rms"],
                        "kinetic_abs_error_ratio_to_coarse": abs(
                            comparison["kinetic_relative_difference"]
                        )
                        / abs(baseline["kinetic_relative_difference"]),
                    }
                    report["reference"]["tgv_density_diagnostic"] = {
                        "gating": False,
                        "density_rms": comparison["density_rms"],
                    }
                    if (
                        comparison["velocity_rms"] > 1.5e-5
                        or abs(comparison["kinetic_relative_difference"]) > 0.005
                    ):
                        physical_failures.append(
                            "TGV global velocity or kinetic energy exceeds its limit"
                        )
                    if (
                        local_comparison["fine_interior"]["velocity_ratio_to_coarse"]
                        >= 0.9
                    ):
                        physical_failures.append(
                            "TGV fine-patch velocity error does not improve over "
                            "coarse baseline"
                        )
                    report["reference"]["tgv"] = {
                        **comparison,
                        "coarse_baseline": baseline,
                        "oracle_composite": oracle,
                        "local_regions": local_comparison,
                        "improvement": improvement,
                        "refined_stream_bytes": len(refined_raw),
                        "full_fine_stream_bytes": len(reference_raw),
                    }
                    save()
                    print(
                        "TGV reference: "
                        f"density_ratio={improvement['density_rms_ratio_to_coarse']:.6g} "
                        f"velocity_ratio={improvement['velocity_rms_ratio_to_coarse']:.6g} "
                        f"kinetic_ratio={improvement['kinetic_abs_error_ratio_to_coarse']:.6g}",
                        flush=True,
                    )
                    coarser_package = temporary_path / "tgv-coarser-refined-case"
                    coarser_inputs = temporary_path / "tgv-coarser-refined.inputs"
                    coarser_width = cells // 2
                    coarser_inputs.write_text(
                        input_text(
                            "tgv",
                            coarser_width,
                            coarser_package,
                            physical_width=cells,
                        )
                    )
                    with (args.run_root / "tgv-coarser-preprocess.log").open(
                        "w"
                    ) as output:
                        subprocess.run(
                            [str(preprocess), str(coarser_inputs)],
                            env=preprocess_env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                            timeout=args.timeout,
                            check=True,
                        )
                    coarser_box_count = (coarser_width // 32) ** 3
                    coarser_macro_bytes = (
                        2 * (4 + 24 * coarser_box_count) + 2 * coarser_width**3 * 4 * 8
                    )
                    coarser_command = [
                        args.mpirun,
                        "-np",
                        "1",
                        "python3",
                        str(RANK_WRAPPER),
                        str(contract),
                        str(coarser_inputs),
                        "test.uniform=0",
                        "test.steps=50",
                        "test.stream_macro=1",
                    ]
                    coarser_code, coarser_log, coarser_raw = run_stream(
                        coarser_command,
                        "0",
                        coarser_macro_bytes,
                        args.run_root / "tgv-coarser-refined.log",
                        args.timeout,
                        "LBM_REFINEMENT_MACRO_FIFO",
                    )
                    if coarser_code != 0 or MACRO.findall(coarser_log) != [
                        (str(coarser_width**3), str(coarser_width**3))
                    ]:
                        raise RuntimeError("Coarser TGV refined run failed")
                    coarser_coarse, coarser_fine = parse_macros(
                        coarser_raw, (coarser_width, cells)
                    )
                    coarser_comparison = compare_macros(
                        coarser_coarse,
                        coarser_fine,
                        baseline_macros,
                        coarser_width,
                    )
                    resolution_trend = {
                        "density_rms_ratio_64_to_32": comparison["density_rms"]
                        / coarser_comparison["density_rms"],
                        "velocity_rms_ratio_64_to_32": comparison["velocity_rms"]
                        / coarser_comparison["velocity_rms"],
                    }
                    if any(value >= 0.75 for value in resolution_trend.values()):
                        physical_failures.append(
                            "TGV 64/128 errors do not decline from 32/64 "
                            "against their respective full-fine references"
                        )
                    report["reference"]["tgv"]["coarser_refined"] = {
                        **coarser_comparison,
                        "physical_width": cells,
                        "coarse_steps": 50,
                    }
                    report["reference"]["tgv"]["resolution_trend"] = {
                        **resolution_trend,
                        "comparison_note": (
                            "32/64 is compared with single-level 64^3; 64/128 is "
                            "compared with single-level 128^3. These are error "
                            "trends, not a formal convergence order."
                        ),
                    }
                    save()
                    print(
                        "TGV resolution trend: "
                        f"density_ratio={resolution_trend['density_rms_ratio_64_to_32']:.6g} "
                        f"velocity_ratio={resolution_trend['velocity_rms_ratio_64_to_32']:.6g}",
                        flush=True,
                    )
                    for ranks in (1, 2, 4):
                        key = f"tgv:rank{ranks}"
                        gpu_map = (
                            "0,2"
                            if ranks == 2
                            else ",".join(str(index) for index in range(ranks))
                        )
                        command = [
                            args.mpirun,
                            "-np",
                            str(ranks),
                            "python3",
                            str(RANK_WRAPPER),
                            str(contract),
                            str(inputs),
                            "test.uniform=0",
                            "test.steps=60",
                            "test.measure_timing=1",
                        ]
                        log_path = args.run_root / f"timing-rank{ranks}.log"
                        code, log = run_plain(command, gpu_map, log_path, args.timeout)
                        match = TIMING.search(log)
                        arena = ARENA.search(log)
                        passed = code == 0 and match is not None and arena is not None
                        report["timing"][key] = {
                            "passed": passed,
                            "seconds": float(match.group(1)) if match else None,
                            "seconds_per_coarse_step": (
                                float(match.group(2)) if match else None
                            ),
                            "arena_allocated_max_mb": (
                                int(arena.group(2)) if arena else None
                            ),
                            "log": str(log_path),
                        }
                        save()
                        print(f"timing {key}: {'passed' if passed else 'failed'}")
                        if not passed:
                            raise RuntimeError(f"Refinement timing failed: {key}")
                        reference_command = [
                            args.mpirun,
                            "-np",
                            str(ranks),
                            "python3",
                            str(RANK_WRAPPER),
                            str(full_fine_contract),
                            str(reference_inputs),
                            "test.steps=120",
                            "test.measure_timing=1",
                        ]
                        reference_log_path = (
                            args.run_root / f"full-fine-timing-rank{ranks}.log"
                        )
                        reference_code, reference_log = run_plain(
                            reference_command,
                            gpu_map,
                            reference_log_path,
                            args.timeout,
                        )
                        reference_timing = FULL_FINE_TIMING.search(reference_log)
                        reference_arena = ARENA.search(reference_log)
                        reference_passed = (
                            reference_code == 0
                            and reference_timing is not None
                            and reference_arena is not None
                        )
                        report["timing"][f"full_fine:rank{ranks}"] = {
                            "passed": reference_passed,
                            "seconds_per_coarse_equivalent": (
                                float(reference_timing.group(2))
                                if reference_timing
                                else None
                            ),
                            "arena_allocated_max_mb": (
                                int(reference_arena.group(2))
                                if reference_arena
                                else None
                            ),
                            "log": str(reference_log_path),
                        }
                        if reference_passed:
                            report["timing"][key]["ratio_to_full_fine_time"] = float(
                                match.group(2)
                            ) / float(reference_timing.group(2))
                            report["timing"][key]["ratio_to_full_fine_arena"] = int(
                                arena.group(2)
                            ) / int(reference_arena.group(2))
                        save()
                        print(
                            f"full-fine timing rank{ranks}: "
                            f"{'passed' if reference_passed else 'failed'}",
                            flush=True,
                        )
                        if not reference_passed:
                            raise RuntimeError(f"Full-fine timing failed: rank{ranks}")
        report["physical_failures"] = physical_failures
        if physical_failures:
            raise RuntimeError("; ".join(physical_failures))
        report["status"] = "passed"
        save()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
