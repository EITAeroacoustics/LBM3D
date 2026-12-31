"""Compare packaged 128^3 populations across one to four MPI ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from .compare_field_summary import sha256
    from .rank_gpu import launch_prefix
else:
    from compare_field_summary import sha256
    from rank_gpu import launch_prefix


HERE = Path(__file__).resolve().parent
EXPECTED_BYTES = 128**3 * 19 * 4


@contextmanager
def field_stream(command, env, log_path: Path, *, cwd: Path | None = None):
    """Keep the FIFO open between frames and reap the writer on any failure."""
    with tempfile.TemporaryDirectory(dir=cwd, prefix="lbm3d-fifo-") as temporary:
        fifo = Path(temporary).resolve() / "field.fifo"
        os.mkfifo(fifo)
        env["LBM_FIELD_FIFO"] = str(fifo)
        with log_path.open("w") as log, fifo.open("r+b", buffering=0) as stream:
            read_fd = stream.fileno()
            os.set_blocking(read_fd, False)
            process = subprocess.Popen(
                command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                yield read_fd, process
            finally:
                if process.poll() is None:
                    stream.close()  # Release a blocked writer before termination.
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def read_field(
    read_fd: int,
    process: subprocess.Popen,
    expected_bytes: int,
    baseline: bytearray | None,
    *,
    exit_error: str,
    capture_reference: bool = True,
    deadline: float | None = None,
    timeout_error: str = "timed out reading field",
) -> tuple[int, str, bytearray | None, int | None]:
    """Consume exactly one frame from a nonblocking FIFO, even after a mismatch."""
    digest = hashlib.sha256()
    captured = bytearray() if baseline is None and capture_reference else None
    mismatch = None
    received = 0
    while received < expected_bytes:
        wait = 0.5
        if deadline is not None:
            wait = min(wait, deadline - time.monotonic())
            if wait <= 0:
                raise RuntimeError(timeout_error)
        # Poll first so an exit racing with select still gets a final drain.
        exited = process.poll() is not None
        if not exited and not select.select([read_fd], [], [], wait)[0]:
            continue
        try:
            block = os.read(read_fd, min(1024 * 1024, expected_bytes - received))
        except BlockingIOError:
            block = b""
        if not block:
            if exited:
                raise RuntimeError(exit_error)
            continue
        digest.update(block)
        if captured is not None:
            captured.extend(block)
        elif baseline is not None and mismatch is None:
            reference = memoryview(baseline)[received : received + len(block)]
            if block != reference:
                mismatch = next(
                    i
                    for i, (a, b) in enumerate(zip(block, reference), received)
                    if a != b
                )
        received += len(block)
    return received, digest.hexdigest(), captured, mismatch


def run(
    binary: Path,
    output: Path,
    steps: int,
    ranks: int,
    baseline: bytearray | None,
    package_path: Path,
    nu: float = 0.000025,
    cells_per_axis: int = 128,
    extra_options: tuple[str, ...] = (),
    expected_boxes: int | None = None,
    expected_cells: int | None = None,
    *,
    two_gpu: bool = False,
    capture_reference: bool = True,
    cpu: bool = False,
) -> tuple[dict, bytearray | None]:
    """Stream every byte through SHA-256. Only materialize a requested reference."""
    if not 1 <= ranks <= 4:
        raise ValueError("expected one to four MPI ranks")
    if two_gpu and ranks not in (1, 2):
        raise ValueError("two_gpu requires one or two MPI ranks")
    cell_count = expected_cells if expected_cells is not None else cells_per_axis**3
    expected_bytes = cell_count * 19 * 4
    if baseline is not None and len(baseline) != expected_bytes:
        raise ValueError(
            f"expected {expected_bytes} reference bytes, got {len(baseline)}"
        )
    command, env = launch_prefix(os.environ, ranks, gpu=not cpu, unbound=cpu)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("LBM_GPU_MAP", None)
        env.setdefault("OMP_NUM_THREADS", "1")
    command.append(str(binary))
    command += [
        f"physics.nu={nu:.17g}",
        f"max_step={steps}",
        "stop_time=1.e30",
        "lbm3d.progress_interval=11",
        "amrex.the_arena_init_size=0",
    ]
    command.append(f"package.path={package_path}")
    if expected_boxes is not None:
        command.append("package.mapping_detail=1")
    command.extend(extra_options)
    backend = "cpu" if cpu else "gpu"
    log_path = output / f"{ranks}{backend}_step{steps}.log"
    with field_stream(command, env, log_path) as (read_fd, process):
        received, digest, captured, mismatch = read_field(
            read_fd,
            process,
            expected_bytes,
            baseline,
            exit_error=f"{ranks} ranks exited before field completion: {log_path}",
            capture_reference=capture_reference,
        )
        exit_code = process.wait(timeout=30)
    content = log_path.read_text(errors="replace")
    marker = f"FIELD_BITS_MPI cells={cell_count} bytes={expected_bytes}"
    if (
        exit_code
        or marker not in content
        or re.search(r"^AMReX \([^)]+\) finalized$", content, re.M) is None
    ):
        raise RuntimeError(f"incomplete MPI field run: {log_path}")
    if cpu == ("Initializing CUDA..." in content) or (
        cpu and "OMP initialized with " not in content
    ):
        raise RuntimeError(f"expected {backend} solver: {log_path}")
    if mismatch is not None:
        raise ValueError(f"distribution mismatch at byte {mismatch}: {log_path}")
    result = {
        "steps": steps,
        "ranks": ranks,
        "bytes": received,
        "sha256": digest,
        "first_mismatch_byte": mismatch,
        "log": str(log_path),
        "log_sha256": sha256(log_path),
        "command": command,
    }
    if expected_boxes is not None:
        # MPI may append another rank's mapping to an existing log line.
        mapping_rows = re.findall(
            r"CASE_MAPPING rank=(\d+) boxes=(\d+) cells=(\d+)",
            content,
        )
        owned_boxes = {int(rank): int(boxes) for rank, boxes, _ in mapping_rows}
        if (
            len(mapping_rows) != ranks
            or set(owned_boxes) != set(range(ranks))
            or any(count == 0 for count in owned_boxes.values())
            or sum(owned_boxes.values()) != expected_boxes
        ):
            raise RuntimeError(f"invalid rank-to-box mapping: {log_path}")
        result["owned_boxes"] = [owned_boxes[rank] for rank in range(ranks)]
    return result, captured


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("--max-grid-size", type=int, default=32)
    parser.add_argument("--cpu", action="store_true", help="use a CPU hooks build")
    parser.add_argument("--smagorinsky-cs", type=float)
    args = parser.parse_args()
    extra_options = ()
    if args.smagorinsky_cs is not None:
        extra_options = (
            "turbulence.model=smagorinsky",
            f"turbulence.cs={args.smagorinsky_cs}",
        )
    if args.max_grid_size not in (16, 32, 64):
        parser.error("--max-grid-size must be 16, 32, or 64")
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    package_temp = tempfile.TemporaryDirectory(prefix="lbm3d-bits-")
    package = Path(package_temp.name) / "case"
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("LBM_GPU_MAP", None)
    with (args.run_root / "preprocess.log").open("w") as log:
        subprocess.run(
            [
                str(preprocess),
                str(HERE / "inputs_dns_re1600_128"),
                "case.kind=tgv",
                f"package.path={package}",
                f"amr.max_grid_size={args.max_grid_size}",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = {
        "status": "running",
        "backend": "cpu" if args.cpu else "cuda",
        "smagorinsky_cs": args.smagorinsky_cs,
        "binary_sha256": sha256(binary),
        "preprocess_sha256": sha256(preprocess),
        "input_sha256": sha256(HERE / "inputs_dns_re1600_128"),
        "max_grid_size": args.max_grid_size,
        "expected_bytes": EXPECTED_BYTES,
        "expected_boxes": (128 // args.max_grid_size) ** 3,
        "runs": [],
    }
    if report["expected_boxes"] % 3 == 0:
        raise RuntimeError("Three-rank test must divide boxes unevenly.")
    for steps in (10, 11):
        baseline = None
        for ranks in (1, 2, 3, 4):
            result, captured = run(
                binary,
                args.run_root,
                steps,
                ranks,
                baseline,
                package,
                extra_options=extra_options,
                expected_boxes=report["expected_boxes"],
                cpu=args.cpu,
            )
            report["runs"].append(result)
            if ranks == 1:
                baseline = captured
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    package_temp.cleanup()
    print(f"passed: {args.run_root / 'result.json'}")


if __name__ == "__main__":
    main()
