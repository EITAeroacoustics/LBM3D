"""Check compact D3Q19 Halo fill and AA reverse scatter on 1/2/3/4 ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"
GPU_MAPS = {1: "0", 2: "0,2", 3: "0,1,2", 4: "0,1,2,3"}
FORWARD = re.compile(
    r"^HALO_CONTRACT ranks=(\d+) face_links=(\d+) edge_links=(\d+) "
    r"remote_face_links=(\d+) remote_edge_links=(\d+) mismatches=(\d+)$",
    re.M,
)
VOLUME = re.compile(
    r"^LBM_HALO_EXCHANGE active=1 pattern=aa "
    r"rank0_local_values=(\d+)/(\d+) "
    r"rank0_send_values=(\d+)/(\d+) "
    r"rank0_recv_values=(\d+)/(\d+)$",
    re.M,
)
REQUIRED = re.compile(
    r"^HALO_REQUIRED rank0_local_values=(\d+) rank0_remote_values=(\d+)$",
    re.M,
)
REVERSE = re.compile(
    r"^HALO_REVERSE ranks=(\d+) expected_writes=(\d+) "
    r"actual_writes=(\d+) mismatches=(\d+)$",
    re.M,
)
DEPENDENCIES = re.compile(r"^HALO_DEPENDENCIES ranks=(\d+) mismatches=(\d+)$", re.M)
FINALIZED = re.compile(r"^AMReX \([^)]+\) finalized$", re.M)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "binary_sha256": sha256(binary),
        "mpi_options": args.mpi_options,
        "gpu_maps": GPU_MAPS,
        "runs": {},
    }
    report_path = args.run_root / "result.json"
    cases = [(ranks, "regular", None) for ranks in GPU_MAPS]
    cases.extend((4, "irregular", streams) for streams in (1, 2, 5))
    cases.append((3, "wide", None))
    # Keep one rank empty. With two ranks the other has only local exchanges.
    cases.extend((ranks, "idle", None) for ranks in (2, 4))
    for ranks, layout, streams in cases:
        gpu_map = GPU_MAPS[ranks]
        key = str(ranks) if layout == "regular" else f"{ranks}-{layout}"
        command = [str(binary), "amrex.the_arena_init_size=0", f"test.layout={layout}"]
        if streams is not None:
            command.append(f"amrex.max_gpu_streams={streams}")
            key += f"-s{streams}"
        run_dir = args.run_root / (f"{ranks}rank" if layout == "regular" else key)
        run_dir.mkdir()
        if ranks > 1:
            command = [
                args.mpirun,
                *shlex.split(args.mpi_options),
                "--map-by",
                "ppr:1:numa" if ranks == 2 else "ppr:2:numa",
                "--bind-to",
                "numa",
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                *command,
            ]
        env = os.environ.copy()
        env["LBM_GPU_MAP"] = gpu_map
        if ranks == 1:
            env["CUDA_VISIBLE_DEVICES"] = gpu_map
        log_path = run_dir / "run.log"
        with log_path.open("w") as output:
            result = subprocess.run(
                command,
                cwd=run_dir,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=False,
            )
        log = log_path.read_text(errors="replace")
        volume = VOLUME.search(log)
        required = REQUIRED.search(log)
        forward = FORWARD.search(log)
        reverse = REVERSE.search(log)
        dependencies = DEPENDENCIES.search(log)
        active = ranks - 1 if layout == "idle" else ranks
        passed = (
            result.returncode == 0
            and f"HALO_LAYOUT layout={layout} active={active} " in log
            and volume is not None
            and required is not None
            and forward is not None
            and reverse is not None
            and dependencies is not None
            and int(volume[1]) == int(required[1])
            and int(volume[3]) == int(volume[5]) == int(required[2])
            and int(volume[1]) <= int(volume[2])
            and int(volume[3]) <= int(volume[4])
            and int(volume[5]) <= int(volume[6])
            and int(forward[1]) == int(reverse[1]) == ranks
            and int(forward[2]) > 0
            and int(forward[3]) > 0
            and (
                int(forward[4]) == int(forward[5]) == 0
                if active == 1
                else int(forward[4]) > 0 and int(forward[5]) > 0
            )
            and int(forward[6]) == int(reverse[4]) == 0
            and int(reverse[2]) == int(reverse[3])
            and int(dependencies[1]) == ranks
            and int(dependencies[2]) == 0
            and FINALIZED.search(log) is not None
        )
        report["runs"][key] = {
            "ranks": ranks,
            "layout": layout,
            "streams": streams,
            "passed": passed,
            "exit_code": result.returncode,
            "volume": volume.groups() if volume else None,
            "required": required.groups() if required else None,
            "forward": forward.groups() if forward else None,
            "reverse": reverse.groups() if reverse else None,
            "dependencies": dependencies.groups() if dependencies else None,
            "log": str(log_path),
            "log_sha256": sha256(log_path),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{key} rank: {'passed' if passed else 'failed'}", flush=True)
        if not passed:
            break
    report["status"] = (
        "passed"
        if len(report["runs"]) == len(cases)
        and all(run["passed"] for run in report["runs"].values())
        else "failed"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
