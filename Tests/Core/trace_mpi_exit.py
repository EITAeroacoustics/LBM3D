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


def inspect_exit(log, waits, launcher_status):
    ranks = {}
    issues = []
    for pid, rank, time, event, rc in re.findall(
        r"LBM_EXIT pid=(\d+) rank=(-?\d+) t=([\d.]+) (\w+) rc=(-?\d+)", log
    ):
        row = ranks.setdefault(rank, {"pid": pid, "events": []})
        if row["pid"] != pid or rc != "0":
            issues.append(f"rank {rank} inconsistent PID or error at {event}")
        row["events"].append([event, time, int(rc)])
    if launcher_status:
        issues.append(f"launcher exited {launcher_status}")
    if "CASE PACKAGE completed step=60 " not in log or "exiting improperly" in log:
        issues.append("incomplete run or abnormal MPI termination")
    if set(ranks) != set("0123") or len({r["pid"] for r in ranks.values()}) != 4:
        issues.append("expected four distinct rank processes")
    for rank, row in ranks.items():
        if [e[0] for e in row["events"]] != ["init", "enter", "return", "atexit"]:
            issues.append(f"rank {rank} incomplete MPI lifecycle")
        pid = row["pid"]
        row["wait"] = [
            line
            for line in waits.splitlines()
            if "wait4(" in line and line.rstrip().endswith(f" = {pid}")
        ]
        if len(row["wait"]) != 1 or "WEXITSTATUS(s) == 0" not in row["wait"][0]:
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
    command = [
        "strace",
        "-ttt",
        "-f",
        "--seccomp-bpf",
        "-e",
        "trace=wait4,waitid,exit_group",
        "-o",
        str(root / "wait.log"),
        "mpirun",
        "--map-by",
        "ppr:2:numa",
        "--bind-to",
        "numa",
        "-np",
        "4",
        sys.executable,
        str(WRAPPER),
        "/usr/bin/env",
        f"LD_PRELOAD={library}",
        str(solver),
        *args.options,
    ]
    env = dict(os.environ, LBM_GPU_MAP="0,1,2,3", OMPI_MCA_state_base_verbose="10")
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
        (root / "wait.log").read_text(errors="replace"),
        run.returncode,
    )
    (root / "exit.json").write_text(json.dumps(report, indent=2))
    if report["issues"]:
        sys.exit("; ".join(report["issues"]))
    print("Four MPI lifecycles and process exits verified")


if __name__ == "__main__":
    main()
