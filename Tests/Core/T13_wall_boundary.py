"""Check AA wall links and bytewise 1/2/3/4-GPU state agreement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D"))
from rank_gpu import selected_devices  # noqa: E402


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"
CHECK = re.compile(
    r"^WALL_CHECK scenario=(\w+) step=(\d+) mismatches=(\d+) "
    r"relative_mass_drift=([\d.eE+-]+) physical_mass_difference=([\d.eE+-]+)$",
    re.M,
)
FIELD = re.compile(r"^WALL_FIELD_STREAM scenario=(\w+) step=(\d+)$", re.M)
FIELD_BYTES = re.compile(r"^FIELD_BITS_MPI cells=(\d+) bytes=(\d+)$", re.M)
BOUNDARY_ERROR = "CaseDefinition boundary must pair periodic, no-slip or symmetry faces"
STREAM_STEPS = (1, 2, 10, 11)
CELLS = 16**3
POPULATIONS = 19


def run(command: list[str], directory: Path, gpu_map: str) -> tuple[int, str]:
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_map
    env["CUDA_VISIBLE_DEVICES"] = gpu_map
    env.pop("LBM_FIELD_FIFO", None)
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


def run_with_fields(
    command: list[str],
    directory: Path,
    gpu_map: str,
    population_bytes: int,
    reference: dict[int, bytearray] | None,
) -> tuple[int, str, dict[int, bytearray] | None, dict[int, str], dict[int, int]]:
    expected_bytes = CELLS * POPULATIONS * population_bytes
    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_map
    captured = {} if reference is None else None
    digests = {}
    mismatches = {}
    with tempfile.TemporaryDirectory(dir=directory, prefix="field-") as temporary:
        fifo = Path(temporary) / "field.fifo"
        os.mkfifo(fifo)
        read_fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        env["LBM_FIELD_FIFO"] = str(fifo)
        log_path = directory / "run.log"
        with log_path.open("w") as output:
            process = subprocess.Popen(
                command,
                cwd=directory,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 120
            try:
                for step in STREAM_STEPS:
                    received = 0
                    digest = hashlib.sha256()
                    field = bytearray() if captured is not None else None
                    while received < expected_bytes:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise RuntimeError(
                                f"timed out reading step {step}: {log_path}"
                            )
                        ready, _, _ = select.select(
                            [read_fd], [], [], min(0.5, remaining)
                        )
                        if ready:
                            try:
                                block = os.read(
                                    read_fd, min(1024 * 1024, expected_bytes - received)
                                )
                            except BlockingIOError:
                                block = b""
                            if block:
                                digest.update(block)
                                if field is not None:
                                    field.extend(block)
                                elif step not in mismatches:
                                    baseline = reference[step][
                                        received : received + len(block)
                                    ]
                                    if block != baseline:
                                        first = next(
                                            index
                                            for index, (actual, wanted) in enumerate(
                                                zip(block, baseline)
                                            )
                                            if actual != wanted
                                        )
                                        mismatches[step] = received + first
                                received += len(block)
                        if (
                            process.poll() is not None
                            and not ready
                            and received < expected_bytes
                        ):
                            raise RuntimeError(
                                f"process exited before step {step} field completed: {log_path}"
                            )
                    digests[step] = digest.hexdigest()
                    if field is not None:
                        captured[step] = field
                exit_code = process.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(
                    f"process timed out after field stream: {log_path}"
                ) from error
            finally:
                os.close(read_fd)
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    return (
        exit_code,
        log_path.read_text(errors="replace"),
        captured,
        digests,
        mismatches,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--population-bytes", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    # The solver opens the FIFO after switching to a scenario subdirectory.
    args.run_root = args.run_root.resolve()
    devices = selected_devices(os.environ, 4, "0,1,2,3")
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "runs": {}, "negative_cases": {}}
    report_path = args.run_root / "result.json"

    scenarios = {
        "slab": "inputs_wall_slab_16",
        "channel": "inputs_wall_channel_16",
        "box": "inputs_wall_box_16",
        "symmetry_slab": "inputs_wall_slab_16",
        "symmetry_uniform": "inputs_wall_slab_16",
        "symmetry_box": "inputs_wall_box_16",
        "mixed_wall": "inputs_wall_channel_16",
    }
    for scenario, input_name in scenarios.items():
        input_path = HERE / input_name
        reference_fields = None
        for ranks in (1, 2, 3, 4):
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
            try:
                code, log, captured, digests, mismatches = run_with_fields(
                    command,
                    directory,
                    ",".join(devices[:ranks]),
                    args.population_bytes,
                    reference_fields,
                )
            except RuntimeError as error:
                report["runs"][f"{scenario}:{ranks}"] = {
                    "passed": False,
                    "error": str(error),
                    "log": str(directory / "run.log"),
                }
                report["status"] = "failed"
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                raise SystemExit(str(error)) from error
            checks = CHECK.findall(log)
            fields = [(name, int(step)) for name, step in FIELD.findall(log)]
            streamed_bytes = [
                (int(cells), int(size)) for cells, size in FIELD_BYTES.findall(log)
            ]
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
                and fields == [(scenario, step) for step in STREAM_STEPS]
                and streamed_bytes
                == [(CELLS, CELLS * POPULATIONS * args.population_bytes)]
                * len(STREAM_STEPS)
                and not mismatches
                and f"f_bytes={args.population_bytes}" in log
                and halo is not None
                and (ranks == 1 or int(halo.group(1)) > 0)
                and re.search(r"AMReX \([^)]+\) finalized", log) is not None
            )
            if reference_fields is None:
                reference_fields = captured
            report["runs"][f"{scenario}:{ranks}"] = {
                "passed": passed,
                "wall_checks": len(checks),
                "max_relative_mass_drift": max(
                    (float(row[3]) for row in checks), default=None
                ),
                "field_bytes_per_step": CELLS * POPULATIONS * args.population_bytes,
                "field_sha256": digests,
                "first_mismatch_byte": mismatches,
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
            BOUNDARY_ERROR,
        ),
        (
            "geometry_mismatch",
            "inputs_wall_box_16",
            "slab",
            "CaseDefinition periodic boundary must match geometry.is_periodic.",
        ),
    ):
        directory = args.run_root / name
        directory.mkdir()
        code, log = run(
            [str(binary), str(HERE / input_name), f"test.boundary={scenario}"],
            directory,
            devices[0],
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
