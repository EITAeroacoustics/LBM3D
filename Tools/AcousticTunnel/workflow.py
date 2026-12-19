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
from trial import MIB, REPLAY, budget, observer_text, verified


class Runner:
    def __init__(self, root):
        self.root = root.resolve()
        self.sheet = verified(self.root)
        self.n = self.sheet["steps"]
        self.start = time.monotonic()

    def call(self, folder, name, *args, devices=None):
        cmd = list(map(str, args))
        cmd[0] = shutil.which(cmd[0]) or cmd[0]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES=devices or "",
        )
        start = time.monotonic()
        remain = self.sheet["inputs"]["max_wall_s"] - (start - self.start)
        require(remain > 0, "wall budget exhausted")
        with (folder / (name + ".log")).open("x") as log:
            result = subprocess.run(
                cmd,
                cwd=folder,
                env=env,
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
                        sha256=sha(Path(cmd[0])),
                    )
                ),
                file=f,
            )
        require(
            result.returncode == 0, f"{folder}/{name}.log: exit {result.returncode}"
        )

    def flow(self, gpu):
        root = self.root
        pre = "exaflow_preprocess"
        self.call(root, "precheck", pre, "--check-config", "preprocess.inputs")
        self.call(root, "build", pre, "--config", "preprocess.inputs")
        self.call(root, "check", "exaflow", "--check-config", "run.inputs", devices=gpu)
        save(self.root / "budget.json", budget(self.root, self.sheet, reserve=True))
        self.call(self.root, "solve", "exaflow", "--config", "run.inputs", devices=gpu)

    def restart(self, devices):
        require(
            len(devices) == 2 and len(set(devices)) == 2,
            "restart needs two distinct allocated GPUs",
        )
        root = self.root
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
            if name == "bridge":
                mpi = ("mpirun", "--bind-to", "none", "-np", "2")
                launch = (
                    sys.executable,
                    Path(__file__).resolve(),
                    "rank",
                    shutil.which("exaflow"),
                )
                self.call(folder, "solve", *mpi, *launch, devices=",".join(devices))
            else:
                self.call(
                    folder,
                    "solve",
                    "exaflow",
                    "--config",
                    "run.inputs",
                    devices=devices[0],
                )

        require(sha(root / "fwh.h5") == initial, "parent changed")
        save(
            root / "restart.json",
            dict(
                parent_sha256=initial, solver_sha256=sha(Path(shutil.which("exaflow")))
            ),
        )

    def listen(self, action):
        folder = self.root / action
        folder.mkdir()
        if action == "listen":
            for f in ("fwh.xdmf", "fwh.h5"):
                shutil.copy2(self.root / f, folder / f)
        archive = REPLAY[action]
        (folder / "job.inputs").write_text(job_config(self.sheet, archive))
        (folder / "observers.csv").write_text(observer_text(self.sheet, action))
        self.call(folder, "replay", "fwh-replay", archive)
        for mode in ["estimate", "check-config"]:
            self.call(folder, mode, "fwh", "--" + mode, "job.inputs", "pressure.csv")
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
        self.call(folder, "integrate", "fwh", "job.inputs", "pressure.csv")


def main():
    if sys.argv[1:2] == ["rank"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(
            ","
        )[int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])]
        os.execv(sys.argv[2], [sys.argv[2], "--config", "run.inputs"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["flow", "restart", *REPLAY])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runner = Runner(args.folder)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if args.action in ("flow", "restart"):
        require(
            1 <= len(devices) <= 2 and all(d.isdigit() for d in devices),
            "set CUDA_VISIBLE_DEVICES to 1 or 2 GPU indices",
        )
        if args.action == "flow":
            runner.flow(devices[0])
        else:
            runner.restart(devices)
    else:
        runner.listen(args.action)


if __name__ == "__main__":
    main()
