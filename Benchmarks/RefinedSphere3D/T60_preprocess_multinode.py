#!/usr/bin/env python3
"""Measure distributed CPU preprocessing by rank and host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path


RANK_RUNNER = """#!/bin/sh
set -eu
rank=${OMPI_COMM_WORLD_RANK:?Open MPI rank environment is required}
binary=$1
inputs=$2
output=$3
test -f "$inputs"
test -x "$binary"
hostname > "$output/rank_${rank}.host"
exec /usr/bin/time -f '%M %e %U %S' -o "$output/rank_${rank}.resources" \\
    "$binary" "$inputs" > "$output/rank_${rank}.log" 2>&1
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_inputs(source: Path, output: Path) -> tuple[Path, Path | None]:
    lines = source.read_text().splitlines()
    layout_copy = None
    package_seen = False
    rewritten = []
    for line in lines:
        key = line.partition("=")[0].strip()
        if key == "package.path":
            rewritten.append(f"package.path = {output / 'package'}")
            package_seen = True
        elif key == "refinement.layout_file":
            layout = Path(line.partition("=")[2].strip())
            if not layout.is_absolute():
                layout = source.parent / layout
            layout_copy = output / "refinement_layout.txt"
            layout_copy.write_bytes(layout.read_bytes())
            rewritten.append(f"refinement.layout_file = {layout_copy}")
        else:
            rewritten.append(line)
    if not package_seen:
        rewritten.append(f"package.path = {output / 'package'}")
    inputs = output / "inputs"
    inputs.write_text("\n".join(rewritten) + "\n")
    return inputs, layout_copy


def package_size(package: Path) -> tuple[int, int]:
    file_count = 0
    byte_count = 0
    for path in package.rglob("*"):
        if path.is_file():
            file_count += 1
            byte_count += path.stat().st_size
    return file_count, byte_count


def run_launcher(
    command: list[str], log_path: Path, timeout: float, environment: dict[str, str]
) -> tuple[int, bool, float]:
    started = time.perf_counter()
    timed_out = False
    with log_path.open("w") as launcher_log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=launcher_log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return_code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return_code = process.wait()
    return return_code, timed_out, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("case_input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--threads-per-rank", type=int, required=True)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpirun-args", default="")
    parser.add_argument("--min-hosts", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=14400.0)
    args = parser.parse_args()

    binary = args.preprocess.resolve(strict=True)
    case_input = args.case_input.resolve(strict=True)
    output = args.output.resolve()
    if args.ranks < 1 or args.threads_per_rank < 1 or args.min_hosts < 1:
        parser.error("ranks, threads-per-rank and min-hosts must be positive")
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    inputs, layout = make_inputs(case_input, output)
    runner = output / "rank_runner.sh"
    runner.write_text(RANK_RUNNER)
    runner.chmod(0o755)

    launcher = [
        args.mpirun,
        "-np",
        str(args.ranks),
        *shlex.split(args.mpirun_args),
    ]
    preflight_log = output / "preflight.log"
    preflight_code, preflight_timed_out, _ = run_launcher(
        [
            *launcher,
            "/bin/sh",
            "-c",
            "rank=${OMPI_COMM_WORLD_RANK:?}; "
            'test -x "$1" && test -x /usr/bin/time && '
            'test -f "$2" && test -w "$3" && '
            '([ -z "$4" ] || test -f "$4") && '
            'hostname > "$3/preflight_rank_${rank}.host"',
            "preflight",
            str(binary),
            str(inputs),
            str(output),
            str(layout or ""),
        ],
        preflight_log,
        min(120.0, args.timeout),
        os.environ.copy(),
    )
    preflight_hosts = []
    for rank in range(args.ranks):
        host_path = output / f"preflight_rank_{rank}.host"
        if host_path.exists():
            preflight_hosts.append(host_path.read_text().strip())
    if (
        preflight_code != 0
        or preflight_timed_out
        or len(preflight_hosts) != args.ranks
        or len(set(preflight_hosts)) < args.min_hosts
    ):
        if preflight_timed_out:
            reason = "Preflight exceeded the configured timeout."
        elif preflight_code != 0:
            reason = preflight_log.read_text().strip()[-2000:] or (
                f"Preflight launcher exited with status {preflight_code}."
            )
        else:
            reason = (
                f"Expected {args.ranks} ranks on at least {args.min_hosts} "
                f"hosts; got {preflight_hosts}."
            )
        result = {
            "status": "failed",
            "phase": "preflight",
            "reason": reason,
            "preflight_hosts": preflight_hosts,
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        raise SystemExit(1)

    command = [
        *launcher,
        str(runner),
        str(binary),
        str(inputs),
        str(output),
    ]
    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS=str(args.threads_per_rank),
        OMP_PROC_BIND="close",
        OMP_PLACES="cores",
        OMP_DYNAMIC="FALSE",
    )
    return_code, timed_out, elapsed = run_launcher(
        command, output / "launcher.log", args.timeout, environment
    )

    hosts = {}
    resources = {}
    invalid_resource_ranks = []
    for rank in range(args.ranks):
        host_path = output / f"rank_{rank}.host"
        resource_path = output / f"rank_{rank}.resources"
        if host_path.exists():
            hosts[str(rank)] = host_path.read_text().strip()
        if resource_path.exists():
            try:
                maxrss, elapsed_rank, user, system = (
                    resource_path.read_text().splitlines()[-1].split()
                )
                resources[str(rank)] = {
                    "maxrss_kib": int(maxrss),
                    "wall_seconds": float(elapsed_rank),
                    "user_seconds": float(user),
                    "system_seconds": float(system),
                }
            except (IndexError, ValueError):
                invalid_resource_ranks.append(rank)
    maxrss_kib = {rank: data["maxrss_kib"] for rank, data in resources.items()}
    node_rank_rss_upper_kib = {}
    for rank, host in hosts.items():
        if rank in maxrss_kib:
            node_rank_rss_upper_kib[host] = (
                node_rank_rss_upper_kib.get(host, 0) + maxrss_kib[rank]
            )
    package = output / "package"
    complete = (package / "Complete").is_file()
    file_count, byte_count = package_size(package) if package.exists() else (0, 0)
    rank_zero_log = output / "rank_0.log"
    phase_lines = (
        [
            line
            for line in rank_zero_log.read_text().splitlines()
            if line.startswith("PREPROCESS ")
        ]
        if rank_zero_log.exists()
        else []
    )
    passed = (
        return_code == 0
        and not timed_out
        and complete
        and len(hosts) == args.ranks
        and len(resources) == args.ranks
        and len(set(hosts.values())) >= args.min_hosts
    )
    failure_reason = None
    if timed_out:
        failure_reason = "Preprocessing exceeded the configured timeout."
    elif return_code != 0:
        failure_reason = f"MPI launcher exited with status {return_code}."
    elif not complete:
        failure_reason = "Case package has no Complete marker."
    elif invalid_resource_ranks:
        failure_reason = (
            f"Invalid /usr/bin/time records from ranks {invalid_resource_ranks}."
        )
    elif not passed:
        failure_reason = "A rank record is missing or the host count is too small."
    result = {
        "status": "passed" if passed else "failed",
        "reason": failure_reason,
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "wall_seconds": elapsed,
        "ranks": args.ranks,
        "threads_per_rank": args.threads_per_rank,
        "hosts_by_rank": hosts,
        "preflight_hosts": preflight_hosts,
        "maxrss_kib_by_rank": maxrss_kib,
        "rank_resources": resources,
        "invalid_resource_ranks": invalid_resource_ranks,
        "node_rank_rss_upper_kib": node_rank_rss_upper_kib,
        "min_hosts": args.min_hosts,
        "package_complete": complete,
        "package_files": file_count,
        "package_bytes": byte_count,
        "phase_lines": phase_lines,
        "binary_sha256": sha256_file(binary),
        "input_sha256": sha256_file(inputs),
        "layout_sha256": sha256_file(layout) if layout else None,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "wall_seconds",
                    "hosts_by_rank",
                    "maxrss_kib_by_rank",
                    "node_rank_rss_upper_kib",
                )
            }
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
