"""Short exact AA comparisons. Run from an isolated work directory."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import h5py

root = Path.cwd()
report = {}
devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
if len(devices) != 2:
    raise ValueError("Select two GPUs")


def digest(folder):
    if not (folder / "Complete").is_file():
        raise ValueError(folder)
    h = hashlib.sha256()
    with h5py.File(folder / "AA_0/State.h5") as f:
        # Index is globally ordered. File offsets depend on the writing rank.
        data = f["AA"]
        rows = f["Index"][:].reshape(-1, 6)
        offset = 0
        for row in sorted(rows, key=lambda r: r[2]):
            if int(row[2]) != offset:
                raise ValueError("Hole or overlap")
            offset += int(row[3])
        if offset != data.nbytes:
            raise ValueError("Incomplete archive")
        for i, row in enumerate(rows):
            pos, size = int(row[2]), int(row[3])
            if int(row[0]) != i + 1 or pos % 4 or size % 4:
                raise ValueError("Invalid block")
            h.update(row[[0, 1, 3, 4]].tobytes())
            h.update(data[pos // 4 : (pos + size) // 4].tobytes())
    return h.hexdigest()


def run(work, exe, n, key, stop, cp=False, restart=None, trace=False, wall=False):
    config = (
        root / ("center.inputs" if exe in ("edge", "audit/exaflow") else "same.inputs")
    ).read_text()
    config = config.replace("max_steps = 1100", f"max_steps = {stop}").replace(
        "interval_steps = 1100", "interval_steps = 1"
    )
    if key.startswith("remote"):
        config += "run.mapping = weighted_knapsack\n"
    if cp:
        config += f"checkpoint.prefix = {key}\ncheckpoint.hdf5_driver = mpio\n"
        if cp == "all":
            config += "checkpoint.interval = 1\n"
    if restart:
        config += f"restart.path = {restart}\n"
    if wall:
        config += "log.wall_interval_steps = 1\n"
    (work / "go.inputs").write_text(config)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices[:n]))
    args = ["mpirun", "-np", str(n)] if n > 1 else []
    if trace:
        args += ["env", "LD_PRELOAD=" + str(root / "trace.so")]
    args += [str(root / exe), "--config", "go.inputs"]
    log = root / (key + ".log")
    with log.open("w") as stream:
        proc = subprocess.run(
            args,
            check=False,
            cwd=work,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
    lines = log.read_text()
    if proc.returncode or f"# completed step={stop} " not in lines:
        raise ValueError((key, lines[-700:]))
    if cp:
        return digest(work / f"{key}_{stop}")


def test(case):
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        (work / "channel").symlink_to(root / case / "channel")
        rows = {}
        for key, exe, n in [
            ("edge1", "edge", 1),
            ("edge2", "edge", 2),
            ("full", "full/exaflow", 2),
        ]:
            prefix = case + key
            zero = run(work, exe, n, prefix + "zero", 0, True)
            run(work, exe, n, prefix, 9, "all", trace=n == 2, wall=exe == "edge")
            rows[key] = [zero] + [digest(work / f"{prefix}_{t}") for t in range(1, 10)]
            if rows[key] != rows["edge1"]:
                raise ValueError((case, key, "different AA"))
        for src, dest in [(1, 2), (2, 1)]:
            for step in (1, 2):
                k = f"from{src}at{step}"
                rows[k] = run(
                    work, "edge", dest, case + k, 9, True, f"{case}edge{src}_{step}"
                )
                if rows[k] != rows["edge1"][9]:
                    raise ValueError((case, k))
        return rows


if __name__ == "__main__":
    for case in ("odd", "thin", "slab", "remote"):
        report[case] = test(case)
        Path("matrix.json").write_text(json.dumps(report, indent=2) + "\n")
        print(case, "PASS", flush=True)
