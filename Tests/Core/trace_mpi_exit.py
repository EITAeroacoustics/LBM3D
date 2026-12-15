"""Diagnose a four-rank T16 shutdown on one Linux/Open MPI host. Not a timing run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WRAPPER = HERE.parents[1] / "Benchmarks/TGV3D/rank_gpu.py"


def trace_command(launcher, library, program, wait_path):
    # Keep strace and the rank wrapper free of the MPI interposer.
    return [
        "strace",
        "-ttt",
        "-f",
        "--seccomp-bpf",
        "-e",
        "trace=wait4,waitid,exit_group",
        "-o",
        str(wait_path),
        launcher[0],
        "--mca",
        "state_base_verbose",
        "10",
        *launcher[1:],
        "/usr/bin/env",
        f"LD_PRELOAD={library}",
        *program,
    ]


def inspect_exit(log, waits, launcher_status, *, rank_count=4, surfel=False):
    """Require independent PMPI, child wait and Open MPI 4 ORTE evidence."""
    ranks = {}
    issues = []
    expected = {str(i) for i in range(rank_count)}
    if launcher_status != 0:
        issues.append(f"launcher exited {launcher_status}")
    completion = (
        r"^REFINED_SURFEL_PASS$" if surfel else r"^CASE PACKAGE completed step=60 "
    )
    if len(re.findall(completion, log, re.M)) != 1 or "exiting improperly" in log:
        issues.append("incomplete run or abnormal MPI termination")

    for pid, rank, time, event, rc in re.findall(
        r"^LBM_EXIT pid=([1-9]\d*) rank=(-?\d+) t=(\d+\.\d+) (\w+) rc=(-?\d+)$",
        log,
        re.M,
    ):
        row = ranks.setdefault(rank, {"pid": pid, "events": []})
        if row["pid"] != pid or rc != "0":
            issues.append(f"rank {rank} inconsistent PID or error at {event}")
        row["events"].append([event, time, int(rc)])
    if (
        not expected
        or set(ranks) != expected
        or len({r["pid"] for r in ranks.values()}) != rank_count
        or log.count("LBM_EXIT pid=") != 4 * rank_count
    ):
        issues.append(f"expected {rank_count} distinct rank processes")

    # Match one local launcher/job. IOF and waitpid may arrive in either order.
    states = {}
    launchers = set()
    for parent, job, rank, state in re.findall(
        r"^\[[^]]+:(\d+)\] \[\[(\d+),0\],0\] ACTIVATE PROC "
        r"\[\[\2,1\],(\d+)\] STATE (.+?) AT ",
        log,
        re.M,
    ):
        launchers.add((parent, job))
        states.setdefault(rank, []).append(state)
    if len(launchers) != 1 or set(states) != expected:
        issues.append("missing or inconsistent Open MPI launcher records")

    for rank, row in ranks.items():
        if [e[0] for e in row["events"]] != ["init", "enter", "return", "atexit"]:
            issues.append(f"rank {rank} incomplete MPI lifecycle")
        row["states"] = states.get(rank, [])
        if [s for s in row["states"] if s != "IOF COMPLETE"] != [
            "RUNNING",
            "SYNC REGISTERED",
            "WAITPID FIRED",
            "NORMALLY TERMINATED",
        ] or row["states"].count("IOF COMPLETE") != 1:
            issues.append(f"rank {rank} incomplete Open MPI lifecycle")
        pid = row["pid"]
        row["wait"] = [
            line
            for line in waits.splitlines()
            if "wait4(" in line and line.rstrip().endswith(f" = {pid}")
        ]
        if (
            len(row["wait"]) != 1
            or not re.search(
                r"\[\{WIFEXITED\(s\) && WEXITSTATUS\(s\) == 0\}\]", row["wait"][0]
            )
            or {p for p, _ in launchers} != {row["wait"][0].split()[0]}
        ):
            issues.append(f"rank {rank} missing or abnormal wait status")
    return {"launcher_status": launcher_status, "ranks": ranks, "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.output.resolve()
    solver = args.solver.resolve(strict=True)
    root.mkdir(parents=True)
    library = root / "exit.so"
    subprocess.run(
        [
            "mpicxx",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(HERE / "mpi_exit_trace.cpp"),
            "-o",
            str(library),
        ],
        check=True,
    )
    command = trace_command(
        [
            "mpirun",
            "--map-by",
            "ppr:2:numa",
            "--bind-to",
            "numa",
            "-np",
            "4",
            sys.executable,
            str(WRAPPER),
        ],
        library,
        [str(solver), *args.options],
        root / "wait.log",
    )
    env = dict(os.environ, LBM_GPU_MAP="0,1,2,3")
    env.pop("LBM_FIELD_FIFO", None)
    meta = {
        "cwd": str(Path.cwd()),
        "command": command,
        "solver_sha256": hashlib.sha256(solver.read_bytes()).hexdigest(),
    }
    (root / "command.json").write_text(json.dumps(meta, indent=2))
    log = root / "launcher.log"
    with log.open("w") as out:
        run = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
        )
    report = inspect_exit(
        log.read_text(errors="replace"),
        (root / "wait.log").read_text(errors="replace")
        if (root / "wait.log").exists()
        else "",
        run.returncode,
    )
    (root / "exit.json").write_text(json.dumps(report, indent=2))
    if report["issues"]:
        sys.exit("; ".join(report["issues"]))
    print("Four MPI lifecycles and process exits verified")


if __name__ == "__main__":
    main()
