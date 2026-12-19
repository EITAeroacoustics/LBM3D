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
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPECTED_BYTES = 128**3 * 19 * 4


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
) -> tuple[dict, bytearray | None]:
    if two_gpu and ranks not in (1, 2):
        raise ValueError("two_gpu requires one or two MPI ranks")
    cell_count = expected_cells if expected_cells is not None else cells_per_axis**3
    expected_bytes = cell_count * 19 * 4
    with tempfile.TemporaryDirectory(prefix="lbm3d-fifo-") as temporary:
        fifo = Path(temporary) / "field.fifo"
        os.mkfifo(fifo)
        read_fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        command = (
            [str(binary)]
            if ranks == 1
            else [
                "mpirun",
                "--map-by",
                "ppr:1:numa" if ranks == 2 else "ppr:2:numa",
                "--bind-to",
                "numa",
                "-np",
                str(ranks),
                "python3",
                str(HERE / "rank_gpu.py"),
                str(binary),
            ]
        )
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
        env = os.environ.copy()
        env["LBM_FIELD_FIFO"] = str(fifo)
        if ranks == 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        else:
            env["LBM_GPU_MAP"] = {
                2: "0,1" if two_gpu else "0,2",
                3: "0,1,2",
                4: "0,1,2,3",
            }[ranks]
        log_path = output / f"{ranks}gpu_step{steps}.log"
        digest = hashlib.sha256()
        received = 0
        mismatch = None
        captured = bytearray() if baseline is None else None
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=env
            )
            try:
                while received < expected_bytes:
                    ready, _, _ = select.select([read_fd], [], [], 0.5)
                    if ready:
                        try:
                            block = os.read(
                                read_fd, min(1024 * 1024, expected_bytes - received)
                            )
                        except BlockingIOError:
                            block = b""
                        if block:
                            digest.update(block)
                            if captured is not None:
                                captured.extend(block)
                            elif mismatch is None:
                                reference = baseline[received : received + len(block)]
                                if block != reference:
                                    offset = next(
                                        i
                                        for i, (left, right) in enumerate(
                                            zip(block, reference)
                                        )
                                        if left != right
                                    )
                                    mismatch = received + offset
                            received += len(block)
                    if (
                        process.poll() is not None
                        and not ready
                        and received < expected_bytes
                    ):
                        raise RuntimeError(
                            f"{ranks} ranks exited before field completion: {log_path}"
                        )
                exit_code = process.wait(timeout=30)
            finally:
                os.close(read_fd)
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        content = log_path.read_text(errors="replace")
        marker = f"FIELD_BITS_MPI cells={cell_count} bytes={expected_bytes}"
        if (
            exit_code
            or marker not in content
            or re.search(r"^AMReX \([^)]+\) finalized$", content, re.M) is None
        ):
            raise RuntimeError(f"incomplete MPI field run: {log_path}")
        if mismatch is not None:
            raise ValueError(f"distribution mismatch at byte {mismatch}: {log_path}")
        result = {
            "steps": steps,
            "ranks": ranks,
            "bytes": received,
            "sha256": digest.hexdigest(),
            "first_mismatch_byte": mismatch,
            "log": str(log_path),
            "log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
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
        "smagorinsky_cs": args.smagorinsky_cs,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "preprocess_sha256": hashlib.sha256(preprocess.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(
            (HERE / "inputs_dns_re1600_128").read_bytes()
        ).hexdigest(),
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
