"""Installed Runtime. Exercise invalid descriptors, zero frames and FP64 time resolution."""

from observer_csv import write_observers
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import BASE, check, surface
from check_sampling import WRAPPER, group


def exercise(root, work):
    spec = importlib.util.spec_from_file_location(
        "installed", root / "share/lbm3d/Tools/read_fwh.py"
    )
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    failures = []

    def run(exe, mode, config, reason=None):
        cmd = ["mpirun", "--bind-to", "none", "-np", "2"]
        if exe == "lbm3d":
            cmd += ["python3", WRAPPER]
        result = subprocess.run(
            [*cmd, root / "bin" / exe, mode, config],
            cwd=work,
            stdin=subprocess.DEVNULL,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
            env=dict(os.environ, OMP_NUM_THREADS="2"),
        )
        if reason is None:
            check(result.returncode == 0, result.stdout[-1600:])
        elif not result.returncode or reason not in result.stdout:
            failures.append(
                (config, mode, reason, result.returncode, result.stdout[:1100])
            )

    pre = BASE.replace("32 32 32", "16 16 16").replace("unused", "package")
    pre += "grid.max_block_size_cells = 8\ngrid.blocking_factors = 8 8 8\n"
    pre += surface("box", "box", lower_corner="4 4 4", upper_corner="8 8 8")
    pre += surface("ball", "sphere", center="8.1 8.2 8.3", radius=2.5)
    pre += surface(
        "tube", "cylinder", center="8.1 8.2 8", axis="z", radius=3.1, length=8
    )
    pre += surface("custom", "implicit", expression="16-(x-8.3)^2-(y-8.2)^2-(z-8.1)^2")
    (work / "pre").write_text(pre)
    run("lbm3d_preprocess", "--config", "pre")
    config = """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 24
fwh.output_directory = sound
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
    config += group(
        "normal", "box", 1, start_step=0, end_step=24, batch_frames=3, frames_per_file=4
    )
    config += group("future", "ball tube custom", 1, start_step=30)
    (work / "run").write_text(
        config + "checkpoint.prefix = state\ncheckpoint.hdf5_driver = mpio\n"
    )
    run("lbm3d", "--config", "run")
    post = "lbm3d_post"
    write_observers(work, "32 8 8")
    normal = "post.module = eitfwh\ninput.directory = sound\ninput.group = normal\nobserver.file = observers.csv\n"
    for name in ("normal", "future"):
        reader.Series(work / "sound", name).verify()
        (work / name).write_text(normal.replace("normal", name))
    run(post, "--verify", "normal")

    try:
        run(post, "--verify", "future")
    except AssertionError as exc:
        failures.append(("zero frames", str(exc)[:500]))

    # The same checkpoint has a completed group and one yet to start.
    child = config.replace("= sound", "= child").replace(
        "run.max_steps = 24", "run.max_steps = 32"
    )
    (work / "continue").write_text(
        child + "restart.path = state_24\nfwh.restart_mode = continue\n"
    )
    run("lbm3d", "--config", "continue")
    for name, expected in [("normal", 25), ("future", 3)]:
        series = reader.Series(work / "child", name)
        check(series.total == expected and len(series.segments) == 2, name)
        series.verify()
        (work / "chain").write_text(
            normal.replace("normal", name).replace("= sound", "= child")
        )
        run(post, "--verify", "chain")

    empty = work / "sound/future/geometry.h5"
    original = empty.read_bytes()
    with h5py.File(empty, "r+") as f:
        f["surfaces/ball/centroid"][0, 0] += 0.01
    try:
        reader.Series(work / "sound", "future").verify()
    except ValueError:
        pass
    else:
        failures.append("empty geometry accepted")
    run(post, "--verify", "future", "seal mismatch")
    empty.write_bytes(original)
    for name, x in (("regular", 32), ("far", "1e17"), ("frequency", 32), ("empty", 32)):
        text = normal.replace("normal", "future") if name == "empty" else normal
        write_observers(work, f"{x} 8 8")
        text += f"output.file = {name}.h5\n"
        if name == "frequency":
            text += "eitfwh.domain = frequency\neitfwh.bins = 0 1 2 3\n"
        (work / name).write_text(text)
        reason = {"far": "time resolution", "empty": "no samples"}.get(name)
        for mode in ("--check-config", "--config"):
            run(post, mode, name, reason)
        target = work / (name + ".h5")
        if reason:
            if target.exists():
                failures.append(name + " published")
            continue
        with h5py.File(target) as f:
            check(f.attrs["complete"] == 1, name)
            data = f["box/0"]
            if name == "regular":
                check(
                    len(data["time"]) > 1 and np.all(np.diff(data["time"][:]) == 1),
                    name,
                )
            for key in data:
                if key.startswith("p_total"):
                    check(abs(data[key][:]).max() < 1e-12, key)
    package = work / "package/Fwh/Geometry.h5"
    raw = package.read_bytes()
    for name, keys in [
        ("box", ["actual_upper", "requested_upper"]),
        ("box", ["requested_lower"]),
        ("tube", ["actual_caps"]),
        ("ball", ["radius"]),
        ("custom", ["expression"]),
    ]:
        out = "invalid-out-" + name + keys[0]
        (work / "invalid").write_text(config.replace("= sound", "= " + out))
        with h5py.File(package, "r+") as f:
            attrs = f["surfaces/" + name].attrs
            for key in keys:
                value = attrs[key]
                attrs.modify(
                    key, b"2" + value[1:] if key == "expression" else value + 1
                )
        run("lbm3d", "--check-config", "invalid", "surface identity " + name)
        if len(keys) == 2:
            run("lbm3d", "--config", "invalid", "surface identity " + name)
        package.write_bytes(raw)
    check(not failures and not any(work.glob("invalid-out-*")), failures)
    print("PASS installed geometry, empty archive, time and frequency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    with TemporaryDirectory() as tmp:
        exercise(args.root.resolve(), Path(tmp))
