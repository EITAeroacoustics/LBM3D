"""Check installed binaries against the frozen W2.2 C trajectories."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import h5py

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"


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


def run(work, binary, text, ranks=1, reject=False):
    config = work / "test.inputs"
    config.write_text(text)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    devices = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) < ranks and binary.name == "exaflow":
        raise ValueError("Select two GPUs for the cross-rank test")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices[:ranks])
    result = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            str(binary),
            "--config",
            config.name,
        ],
        cwd=work,
        env=env,
        text=True,
        timeout=120,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = result.stdout
    if reject:
        if not result.returncode or "excluded from the LES baseline" not in log:
            raise RuntimeError(log[-2000:])
        return
    if result.returncode:
        raise RuntimeError(log[-2000:])
    return log


def trajectory(work, exe, cfg, label, stop, ranks=1, restart=None):
    text = cfg + f"run.max_steps = {stop}\nlog.metrics_interval_steps = 1\n"
    text += f"checkpoint.prefix = {label}\ncheckpoint.hdf5_driver = mpio\n"
    if restart:
        text += f"restart.path = {restart}\n"
    wall = "wall.model = spalding" in text
    if wall:
        text += "log.wall_interval_steps = 1\nlog.planar_profile_interval_steps = 1\n"
    log = run(work, exe, text, ranks)
    if wall and (
        "reflection=shifted_centered" not in log
        or "PLANAR_WALL_ACTUAL " not in log
        or "PLANAR_PROFILE " not in log
    ):
        raise RuntimeError("Missing centered wall or profile observations")
    metrics = [s for s in log.splitlines() if s.startswith("LBM_METRICS ")]
    if not metrics or f"step={stop} " not in metrics[-1]:
        raise RuntimeError("Wrong terminal step")
    for line in metrics:
        v = dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)
        if not (
            int(v["nonfinite"]) == 0
            and float(v["min_f"]) > 0
            and float(v["min_rho"]) > 0
            and float(v["max_ma"]) < 0.3
        ):
            raise RuntimeError(line)
    return digest(work / f"{label}_{stop}")


def check(args):
    paths = args.bin.resolve()
    exe = paths / "exaflow"
    pre = paths / "exaflow_preprocess"
    cases = ["h48", "h35", "reverse", "192", "256"]
    values = {}
    for case in cases:
        wall = not case.isdigit()
        base = INPUT if wall else INPUT / "tgv" / case
        initial = (base / (case + ".inputs" if wall else "pre.inputs")).read_text()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            initializer = pre
            if args.record and args.h35_pre and case in ("h35", "reverse"):
                initializer = args.h35_pre.resolve()
            run(work, initializer, initial, 2)
            for model in ["spalding"] if wall else ["laminar", "smagorinsky"]:
                name = ("h48" if case == "h48" else "h35") + "-run" if wall else model
                raw = (base / (name + ".inputs")).read_text()
                cfg = "".join(
                    s + "\n"
                    for s in raw.splitlines()
                    if s.startswith(("package.", "fluid.", "turbulence.", "wall."))
                )
                key = case + "/" + model
                state = trajectory(work, exe, cfg, model, 4)
                values[key] = state
                print(key, state, flush=True)
                if case == "h35":
                    values["h35/odd"] = trajectory(work, exe, cfg, "odd", 3)
                    if args.cross:
                        old = args.cross.resolve() / "exaflow"
                        if trajectory(work, old, cfg, "old", 3) != values["h35/odd"]:
                            raise ValueError("Peer odd state mismatch")
                        if trajectory(work, exe, cfg, "two", 4, 2, "old_3") != state:
                            raise ValueError("Peer to baseline restart mismatch")
                        if trajectory(
                            work, old, cfg, "back", 5, 1, "two_4"
                        ) != trajectory(work, exe, cfg, "direct", 5):
                            raise ValueError("Rollback restart mismatch")
                        print("Peer/1 -> LES/2 -> Peer/1 OK", flush=True)
                    if not args.record:
                        run(
                            work,
                            exe,
                            cfg.split("wall.model")[0]
                            + "wall.model = eb_spalding\n"
                            + "run.max_steps = 1\n",
                            reject=True,
                        )
                        stl = paths.parent / "share/exaflow/NonconvexSTL"
                        for flag in ("sampling", "guard"):
                            run(
                                work,
                                pre,
                                (stl / "preprocess.inputs").read_text()
                                + f"\nsurface.eb_wall_{flag} = 1\n",
                                reject=True,
                            )
                        print("Excluded wall inputs rejected", flush=True)
    if args.record:
        with args.record.open("x") as f:
            json.dump(values, f, indent=2)
            f.write("\n")
    elif values != json.loads((HERE / "expected.json").read_text()):
        raise ValueError("AA mismatch against W2.2 C")
    else:
        print("All eight AA digests match W2.2 C")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument(
        "--cross", type=Path, help="previous release bin directory for restart checks"
    )
    parser.add_argument(
        "--record", type=Path, help="new reference file, C binaries only"
    )
    parser.add_argument("--h35-pre", type=Path, help="historical H35 initializer for C")
    check(parser.parse_args())
