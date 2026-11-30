"""Compare every valid 128^3 stored population byte with the accepted binary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference_tgv128_bits_20261130.json"
INPUT = HERE / "inputs_dns_re1600_128"
FINAL_STEP = re.compile(r"^LBM STEP (\d+) ends\.", re.M)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(
    binary: Path, root: Path, log_name: str, gpu: int, baseline: bytearray | None
) -> tuple[int, str, int, bytearray | None, int | None]:
    read_fd, write_fd = os.pipe()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["LBM_FIELD_STREAM_FD"] = str(write_fd)
    digest = hashlib.sha256()
    byte_count = 0
    captured = bytearray() if baseline is None else None
    first_mismatch = None
    process = None
    try:
        with (root / log_name).open("w") as output:
            process = subprocess.Popen(
                [str(binary), str(INPUT)],
                cwd=root,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                pass_fds=(write_fd,),
            )
            os.close(write_fd)
            write_fd = -1
            with os.fdopen(read_fd, "rb") as stream:
                read_fd = -1
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    if captured is not None:
                        captured.extend(block)
                    elif first_mismatch is None:
                        expected = baseline[byte_count : byte_count + len(block)]
                        if block != expected:
                            offset = next(
                                (
                                    index
                                    for index, (left, right) in enumerate(
                                        zip(block, expected)
                                    )
                                    if left != right
                                ),
                                len(expected),
                            )
                            first_mismatch = byte_count + offset
                    byte_count += len(block)
            exit_code = process.wait()
    finally:
        if read_fd >= 0:
            os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        if process is not None and process.poll() is None:
            process.wait()
    if baseline is not None and first_mismatch is None and byte_count < len(baseline):
        first_mismatch = byte_count
    return exit_code, digest.hexdigest(), byte_count, captured, first_mismatch


def complete_log(path: Path, reference: dict) -> bool:
    log = path.read_text(errors="replace")
    marker = (
        f"FIELD_BITS cells={reference['cells']} "
        f"populations={reference['cells'] * reference['components']} "
        f"bytes={reference['expected_bytes']}"
    )
    final_steps = FINAL_STEP.findall(log)
    return (
        log.count("LBM_STORAGE mode=aa") == 1
        and "f_bytes=4 f_representation=rest_deviation" in log
        and log.count(marker) == 1
        and re.search(r"^AMReX \([^)]+\) finalized$", log, re.M) is not None
        and bool(final_steps)
        and int(final_steps[-1]) == reference["final_step"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--baseline-binary", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    binary = args.binary.resolve(strict=True)
    baseline_binary = args.baseline_binary.resolve(strict=True)
    reference = json.loads(REFERENCE.read_text())
    if sha256(INPUT) != reference["input_sha256"]:
        raise ValueError("128^3 input differs from the accepted baseline")
    args.run_root.mkdir(parents=True, exist_ok=False)
    report_path = args.run_root / "result.json"
    report = {
        "status": "running",
        "gate": "128^3 valid stored populations exact byte comparison",
        "binary_sha256": sha256(binary),
        "baseline_binary_sha256": sha256(baseline_binary),
        "baseline_binary_matches_original": (
            sha256(baseline_binary) == reference["baseline_binary_sha256"]
        ),
        "input_sha256": sha256(INPUT),
        "reference_sha256": sha256(REFERENCE),
        "expected_distribution_sha256": reference["sha256"],
        "expected_bytes": reference["expected_bytes"],
        "gpu": args.gpu,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        baseline_exit, baseline_digest, baseline_count, baseline, _ = run(
            baseline_binary, args.run_root, "baseline.log", args.gpu, None
        )
        report.update(
            baseline_exit_code=baseline_exit,
            baseline_distribution_sha256=baseline_digest,
            baseline_bytes_streamed=baseline_count,
        )
        if (
            baseline_exit != 0
            or baseline_count != reference["expected_bytes"]
            or baseline_digest != reference["sha256"]
            or not complete_log(args.run_root / "baseline.log", reference)
        ):
            raise ValueError("accepted baseline did not reproduce")
        exit_code, digest, byte_count, _, first_mismatch = run(
            binary, args.run_root, "run.log", args.gpu, baseline
        )
        report.update(
            exit_code=exit_code,
            distribution_sha256=digest,
            bytes_streamed=byte_count,
            first_mismatch_byte=first_mismatch,
        )
        full_fields = sorted(
            path.name
            for path in args.run_root.iterdir()
            if path.name.startswith(("plt", "chk"))
        )
        report["full_field_outputs"] = full_fields
        if (
            exit_code != 0
            or not complete_log(args.run_root / "run.log", reference)
            or byte_count != reference["expected_bytes"]
            or full_fields
        ):
            raise ValueError("incomplete 128^3 field byte stream")
        if first_mismatch is not None:
            raise ValueError(
                f"128^3 stored distribution differs at byte {first_mismatch}"
            )
        report["bitwise_equal"] = True
        report["status"] = "passed"
    except (OSError, RuntimeError, ValueError) as error:
        report["status"] = "failed"
        report["reason"] = str(error)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
