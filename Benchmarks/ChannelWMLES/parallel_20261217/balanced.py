"""Interleave 1100-step progress windows. Trace MPI separately."""

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

root = Path.cwd()
variants = {"old": "old", "same": "edge", "full": "full/exaflow", "edge": "edge"}
results = []
for loop in range(3):
    for n in (2,):
        order = list(variants)
        order = order[loop:] + order[:loop]
        for key in order:
            exe = root / variants[key]
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(
                    os.environ["CUDA_VISIBLE_DEVICES"].split(",")[:n]
                ),
            )
            config = "center.inputs" if key == "edge" else "same.inputs"
            name = f"balanced-{key}-{n}-{loop}"
            args = [
                "mpiexec",
                "-n",
                str(n),
                "stdbuf",
                "-oL",
                str(exe),
                "--config",
                "../" + config,
            ]
            times = {}
            with (
                (root / (name + ".log")).open("w") as log,
                subprocess.Popen(
                    args,
                    env=env,
                    cwd="balanced",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                ) as proc,
            ):
                for line in proc.stdout:
                    if line.startswith("LBM STEP "):
                        times[int(line.split()[2])] = time.monotonic_ns()
                    log.write(line)
            if proc.returncode or 1100 not in times:
                raise ValueError(name)
            windows = [(times[t + 100] - times[t]) / 1e8 for t in range(100, 1000, 100)]
            row = {
                "variant": key,
                "ranks": n,
                "loop": loop,
                "ms": statistics.mean(windows),
                "intervals": windows,
            }
            print(name, row["ms"], flush=True)
            results.append(row)
            Path("balanced-times.json").write_text(json.dumps(results, indent=2) + "\n")
