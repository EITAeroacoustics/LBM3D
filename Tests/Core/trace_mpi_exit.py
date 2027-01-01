"""Diagnose MPI shutdowns on one Linux/Open MPI host. Not a timing run."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D"))
from rank_gpu import selected_devices  # noqa: E402
from compare_field_summary import sha256  # noqa: E402
from mpi_log import check_mpi_exit  # noqa: E402


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1] / "Benchmarks"
WRAPPER = BENCHMARKS / "TGV3D/rank_gpu.py"
WORKSTATION = BENCHMARKS / "SquareDuctScaling/workstation.json"


def launch_settings(case):
    # Match the actual failing jobs. T21 uses the default PML, T16 CPU has no GPU wrapper.
    if case == "t16-preprocess":
        config = json.loads(WORKSTATION.read_text())
        return (
            2,
            [
                config["mpirun"],
                *shlex.split(config["mpi_options"]),
                *shlex.split(config["rank_options"]["2"]),
                "-n",
                "2",
            ],
            None,
        )
    if case == "t21":
        return (
            1,
            ["mpirun", "-np", "1", sys.executable, str(WRAPPER)],
            selected_devices(os.environ, 1, "0")[0],
        )
    return (
        4,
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
        ",".join(selected_devices(os.environ, 4, "0,1,2,3")),
    )


def completed_case(log, case):
    if case == "t21":
        return re.findall(
            r"^SYMMETRY_MIRROR step=(\d+) mismatches=(\d+)$", log, re.M
        ) == [(step, "0") for step in ("0", "1", "2", "10")]
    if case == "t16-preprocess":
        return all(
            log.splitlines().count(line) == 1
            for line in (
                "CASE PACKAGE written=package",
                "# completed package=package",
            )
        )
    if case == "surfel":
        return log.splitlines().count("REFINED_SURFEL_PASS") == 1
    if case == "t16":
        return (
            log.count("CASE PACKAGE completed step=") == 1
            and re.search(r"^CASE PACKAGE completed step=30 ", log, re.M) is not None
        )
    raise ValueError(f"unknown case {case}")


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
        "PMIX_MCA_pmix_client_base_verbose=3",
        *program,
    ]


def wait_records(waits):
    """strace -f may split wait4 around an event from another process."""
    pending = {}
    for line in waits.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) != 3:
            continue
        pid, _, call = fields
        if call.startswith("wait4(") and call.endswith("<unfinished ...>"):
            pending[pid] = line.removesuffix("<unfinished ...>")
        elif call.startswith("<... wait4 resumed>"):
            if pid in pending:
                yield pending.pop(pid) + call.removeprefix("<... wait4 resumed>")
        elif call.startswith("wait4("):
            pending.pop(pid, None)
            yield line


def inspect_exit(
    log,
    waits,
    launcher_status,
    *,
    rank_count=4,
    surfel=False,
    case="t16",
    require_pmix=False,
):
    """Require independent PMPI, child wait and launcher state evidence."""
    ranks = {}
    issues = []
    expected = {str(i) for i in range(rank_count)}
    if launcher_status != 0:
        issues.append(f"launcher exited {launcher_status}")
    # Merged launcher diagnostics may lack a parseable rank prefix.
    try:
        check_mpi_exit(log)
    except ValueError as exc:
        issues.append(str(exc))
    if not completed_case(log, "surfel" if surfel else case):
        issues.append("incomplete run")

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
    # Retain archived ORTE logs. PRRTE includes the launcher PID in its namespace.
    for pattern in (
        r"^\[[^]]+:(\d+)\] \[\[(\d+),0\],0\] ACTIVATE PROC "
        r"\[\[\2,1\],(\d+)\] STATE (.+?) AT ",
        r"^\[[^]]+:(\d+)\] \[(prterun-[^@\s]+-\1)@0,0\] \[\d+\.\d+\] "
        r"ACTIVATE PROC \[\2@1,(\d+)\] STATE (.+?) AT ",
    ):
        for parent, job, rank, state in re.findall(pattern, log, re.M):
            launchers.add((parent, job))
            states.setdefault(rank, []).append(state)
    if len(launchers) != 1 or set(states) != expected:
        issues.append("missing or inconsistent Open MPI launcher records")

    # PMIx 4.1.2 wakes the same waiter on reply and on timeout. Its generic
    # "finalize sync received" line and MPI_Finalize status cannot distinguish them.
    replies = {}
    for pid, outcome in re.findall(
        r"^\[[^]]+:(\d+)\] pmix:client finwait(_cbfunc received| timeout fired)$",
        log,
        re.M,
    ):
        replies.setdefault(pid, []).append(
            "timeout" if "timeout" in outcome else "callback"
        )
    if require_pmix and set(replies) != {row["pid"] for row in ranks.values()}:
        issues.append("PMIx evidence does not match rank PIDs")

    completed_waits = list(wait_records(waits))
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
        row["pmix"] = replies.get(pid, [])
        if "TERMINATED WITHOUT SYNC" in row["states"]:
            issues.append(
                f"rank {rank} pid {pid} Open MPI reported TERMINATED WITHOUT SYNC"
            )
        if require_pmix and row["pmix"] != ["callback"]:
            issues.append(f"rank {rank} missing unique PMIx finalize callback")
        row["wait"] = [
            line
            for line in completed_waits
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
    parser.add_argument(
        "--case", choices=("t16", "t16-preprocess", "t21"), default="t16"
    )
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
    rank_count, launcher, gpu_map = launch_settings(args.case)
    command = trace_command(
        launcher, library, [str(solver), *args.options], root / "wait.log"
    )
    env = dict(
        os.environ,
        PMIX_MCA_pmix_server_base_verbose="3",
    )
    if gpu_map is None:
        env.pop("LBM_GPU_MAP", None)
    else:
        env["LBM_GPU_MAP"] = gpu_map
    env.pop("LBM_FIELD_FIFO", None)
    meta = {
        "case": args.case,
        "gpu_map": gpu_map,
        "cwd": str(Path.cwd()),
        "command": command,
        "solver_sha256": sha256(solver),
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
        rank_count=rank_count,
        case=args.case,
        require_pmix=True,
    )
    (root / "exit.json").write_text(json.dumps(report, indent=2))
    if report["issues"]:
        sys.exit("; ".join(report["issues"]))
    print(f"{rank_count} MPI lifecycles, PMIx callbacks and process exits verified")


if __name__ == "__main__":
    main()
