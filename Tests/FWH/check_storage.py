"""Linux FW-H capacity boundaries and recovery without filling a filesystem."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import h5py
from check_geometry import check
from check_sampling import WRAPPER, group, nested


def exercise(root, args):
    fixture = root / "capacity.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            Path(__file__).with_name("storage_fixture.cpp"),
            "-ldl",
            "-o",
            fixture,
        ],
        check=True,
    )
    parent = root / "output"
    parent.mkdir()

    def launch(
        exe,
        text,
        *,
        preflight=False,
        limit=None,
        trigger=None,
        failure=None,
        inject=False,
    ):
        (root / "job").write_text(text)
        cmd = ["mpirun", "--bind-to", "none", "-np", str(args.ranks)]
        if exe == args.solver:
            cmd += ["python3", str(WRAPPER)]
        if inject:
            cmd += [
                "/usr/bin/env",
                f"LD_PRELOAD={fixture}",
                f"TEST_STORAGE_PARENT={parent}",
            ]
            if limit is not None:
                cmd += [f"TEST_STORAGE_BYTES={limit}"]
            if trigger:
                cmd += [f"TEST_STORAGE_TRIGGER={trigger}"]
        cmd += [
            str(exe.resolve()),
            "--check-config" if preflight else "--config",
            "job",
        ]
        result = subprocess.run(
            cmd,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        log = result.stdout
        check(
            result.returncode == 0
            if not failure
            else result.returncode != 0 and failure in log,
            log[-2300:],
        )
        return log

    pre = nested(2)[0].replace("unused", "pkg")
    launch(args.preprocess, pre)
    case = """package.directory = pkg
fluid.kinematic_viscosity = 0.01
run.max_steps = 5
fwh.output_directory = output/sound
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
    case += (
        group("g", "b0 b1", 1, start_step=0)
        .replace("batch_frames = 8", "batch_frames = 2")
        .replace("frames_per_file = 64", "frames_per_file = 3")
    )
    save = """checkpoint.prefix = output/state
checkpoint.interval = 2
checkpoint.hdf5_driver = mpio
"""

    def report(log):
        return dict(
            item.split("=", 1)
            for item in next(
                line for line in log.splitlines() if line.startswith("FWH_STORAGE ")
            ).split()[1:]
        )

    entry = report(launch(args.solver, case + save, preflight=True))
    required = int(entry["required_bytes"])
    with h5py.File(root / "pkg/Fwh/Geometry.h5") as h:
        rows = sum(len(f["level"]) for f in h["surfaces"].values())
        geometry = sum(
            109 * len(f["level"])
            + 8
            + 32 * len(f["vertices"])
            + 8 * len(f["connectivity"])
            for f in h["surfaces"].values()
        )
    check(
        int(entry["geometry_bytes"]) == geometry
        and entry["checkpoint_count"] == "3"
        and int(entry["checkpoint_bytes"])
        == 3 * ((16**3 + 24**3) * 19 * 4 + (8 + 27) * 48)
        and required
        == geometry + 6 * (rows * 32 + 16) + int(entry["checkpoint_bytes"]),
        entry,
    )
    check(
        report(
            launch(
                args.solver, case + save, preflight=True, inject=True, limit=required
            )
        )["status"]
        == "tight",
        "exact boundary",
    )
    for mode in (True, False):
        launch(
            args.solver,
            case + save,
            preflight=mode,
            inject=True,
            limit=required - 1,
            failure="deficit_bytes=1",
        )
    check(not list(parent.iterdir()), "failed preflight wrote output")
    check(
        report(launch(args.solver, case, preflight=True, inject=True))["status"]
        == "unknown",
        "unknown capacity",
    )
    shm = Path("/dev/shm")
    if (
        shm.is_dir()
        and os.access(shm, os.W_OK)
        and shm.stat().st_dev != parent.stat().st_dev
    ):
        with TemporaryDirectory(dir=shm) as other:
            log = launch(
                args.solver,
                case + save.replace("output/state", str(Path(other) / "state")),
                preflight=True,
                inject=True,
                limit=required - int(entry["checkpoint_bytes"]),
            )
            check(
                log.count("FWH_STORAGE stage=startup") == 2
                and "checkpoint_count=0" in log
                and "checkpoint_count=3" in log,
                log,
            )
            check(not list(Path(other).iterdir()), "preflight wrote checkpoint")
    unlimited = case.replace("run.max_steps = 5", "run.wall_time_limit_seconds = 1")
    check(
        "additional_frames_per_group"
        in report(launch(args.solver, unlimited, preflight=True)),
        "rate",
    )
    launch(
        args.solver,
        case + save,
        inject=True,
        limit=0,
        trigger="output/state_2/Complete",
        failure="stage=volume/g",
    )
    check(
        (parent / "state_2/Complete").exists()
        and not (parent / "sound/Complete").exists(),
        "prefix",
    )
    resume = (
        case.replace("output/sound", "output/resume")
        + "restart.path = output/state_2\nfwh.restart_mode = continue\n"
    )
    launch(args.solver, resume)
    check(
        "g.frame_count = 3" in (parent / "resume/Complete").read_text(),
        "recovered frames",
    )
    second = case.replace("output/sound", "output/alt") + save.replace(
        "output/state", "output/other"
    )
    launch(
        args.solver,
        second,
        inject=True,
        limit=0,
        trigger="output/alt/g/samples_000000.h5",
        failure="stage=checkpoint",
    )
    check(not (parent / "other_2").exists(), "partial checkpoint")
    # Three full batches already written. Only the two FP64 axes remain.
    tail = case.replace("output/sound", "output/tail").replace(
        "frames_per_file = 3", "frames_per_file = 64"
    )
    launch(
        args.solver,
        tail,
        inject=True,
        limit=6 * 16 - 1,
        trigger="output/tail/g/samples_000000.h5.partial",
        failure="stage=finish",
    )
    check(not (parent / "tail/Complete").exists(), "published failed tail")
    print("PASS storage", entry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--ranks", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as temp:
        exercise(Path(temp), args)
