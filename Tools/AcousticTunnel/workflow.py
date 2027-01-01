"""Lightweight flow and isolated FW-H replay using the installed commands."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import sys

from plan import job_config, require, run_config, save, sha
from trial import MIB, REPLAY, TrialLog, budget, observer_text, verified


def solver_setup(cpu, restart):
    if cpu:
        solver = os.environ.get("EXAFLOW_CPU_SOLVER", "")
        require(
            os.path.isabs(solver) and shutil.which(solver),
            "set EXAFLOW_CPU_SOLVER to the absolute CPU solver executable",
        )
        threads = os.environ.get("OMP_NUM_THREADS", "1")
        ranks = 2 if restart else 1
        require(
            threads.isascii()
            and threads.isdecimal()
            and 0 < int(threads) * ranks <= len(os.sched_getaffinity(0)),
            f"OMP_NUM_THREADS must fit the allocated CPUs for {ranks} rank(s)",
        )
        return solver, [], threads
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = visible.split(",")
    require(
        1 <= len(devices) <= 2
        and all(d.isascii() and d.isdecimal() and str(int(d)) == d for d in devices),
        "set CUDA_VISIBLE_DEVICES to 1 or 2 GPU indices",
    )
    devices = os.environ.get("LBM_GPU_MAP", visible).split(",")
    require(
        set(devices) <= set(visible.split(",")) and len(set(devices)) == len(devices),
        "LBM_GPU_MAP needs distinct GPUs inside CUDA_VISIBLE_DEVICES",
    )
    if restart:
        require(len(set(devices)) == 2, "restart needs two distinct allocated GPUs")
    solver = shutil.which("exaflow")
    require(solver, "exaflow not found in PATH")
    return solver, devices, "1"


class Runner:
    def __init__(self, root, action, cpu=False):
        self.root = root.resolve()
        self.sheet = verified(self.root)
        self.n = self.sheet["steps"]
        self.start = time.monotonic()
        if action not in REPLAY:
            self.solver, self.devices, self.threads = solver_setup(
                cpu, action == "restart"
            )
            self.backend = "cpu" if cpu else "cuda"

    def call(self, folder, name, *args, devices=None, threads="1"):
        cmd = list(map(str, args))
        cmd[0] = shutil.which(cmd[0]) or cmd[0]
        env = dict(
            os.environ,
            OMP_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES=devices or "",
        )
        env.pop("LBM_GPU_MAP", None)
        start = time.monotonic()
        remain = self.sheet["inputs"]["max_wall_s"] - (start - self.start)
        require(remain > 0, "wall budget exhausted")
        with (folder / (name + ".log")).open("x") as log:
            result = subprocess.run(
                cmd,
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=remain,
            )
        with (folder / "commands.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        args=cmd,
                        seconds=time.monotonic() - start,
                        returncode=result.returncode,
                        devices=devices,
                        omp_num_threads=threads,
                        sha256=sha(Path(cmd[0])),
                    )
                ),
                file=f,
            )
        require(
            result.returncode == 0, f"{folder}/{name}.log: exit {result.returncode}"
        )

    def solve(self, folder, *, check=False, bridge=False):
        command = [self.solver, "--check-config" if check else "--config", "run.inputs"]
        devices = self.devices[:1]
        if bridge:
            devices = self.devices
            if devices:
                command = [sys.executable, __file__, "rank", self.solver]
            command = ["mpirun", "--bind-to", "none", "-np", "2", *command]
        name = "check" if check else "solve"
        self.call(
            folder, name, *command, devices=",".join(devices), threads=self.threads
        )
        log = TrialLog(folder / (name + ".log"), "# exaflow")
        log.check_solver(self.backend, 2 if bridge else 1)

    def flow(self):
        root = self.root
        pre = "exaflow_preprocess"
        self.call(root, "precheck", pre, "--check-config", "preprocess.inputs")
        self.call(root, "build", pre, "--config", "preprocess.inputs")
        self.solve(root, check=True)
        save(self.root / "budget.json", budget(self.root, self.sheet, reserve=True))
        self.solve(root)

    def restart(self):
        root = self.root
        require(
            TrialLog(root / "solve.log").backend == self.backend,
            "restart backend mismatch",
        )
        n = self.n
        initial = sha(root / "fwh.h5")
        for name, stop, parent in [
            ("off", n - 3, None),
            ("bridge", n - 2, root / f"state_{n - 3}"),
            ("resume", n, root / "bridge" / f"state_{n - 2}"),
        ]:
            folder = root / name
            folder.mkdir()
            (folder / "package").symlink_to(root / "package")
            text = run_config(self.sheet, stop, sample=parent is not None)
            if parent is not None:
                text += f"restart.path = {parent}\n"
            (folder / "run.inputs").write_text(text)
            self.solve(folder, bridge=name == "bridge")

        require(sha(root / "fwh.h5") == initial, "parent changed")
        save(
            root / "restart.json",
            dict(parent_sha256=initial, solver_sha256=sha(Path(self.solver))),
        )

    def listen(self, action):
        folder = self.root / action
        folder.mkdir()
        archive = REPLAY[action]
        (folder / "job.inputs").write_text(job_config(self.sheet, archive))
        (folder / "observers.csv").write_text(observer_text(self.sheet, action))
        self.call(folder, "replay", "fwh-replay", archive)
        # The isolated replay has no GPU allocation, even for CUDA flow runs.
        fwh = ("fwh", "--numpy", "job.inputs", "pressure.csv")
        for mode in ["estimate", "check-config"]:
            self.call(folder, mode, *fwh, "--" + mode)
        text = (folder / "check-config.log").read_text()
        require("CONFIG_OK" in text, "invalid acoustic preflight")
        info = json.loads(
            next(line for line in text.splitlines() if line.startswith("{"))
        )
        require(
            info["peak_estimate_bytes"] < self.sheet["inputs"]["ram_limit_mib"] * MIB,
            "CPU memory budget",
        )
        require(
            info["disk_required_bytes"] < shutil.disk_usage(folder).free,
            "replay disk budget",
        )
        self.call(folder, "integrate", *fwh)


def main():
    if sys.argv[1:2] == ["rank"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(
            ","
        )[int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])]
        os.execv(sys.argv[2], [sys.argv[2], "--config", "run.inputs"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["flow", "restart", *REPLAY])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--cpu", action="store_true", help="use EXAFLOW_CPU_SOLVER for flow or restart"
    )
    args = parser.parse_args()
    if args.cpu and args.action in REPLAY:
        parser.error("--cpu is only for flow and restart; replay already runs on CPU")
    runner = Runner(args.folder, args.action, args.cpu)
    if args.action in REPLAY:
        runner.listen(args.action)
    elif args.action == "flow":
        runner.flow()
    else:
        runner.restart()


if __name__ == "__main__":
    main()
