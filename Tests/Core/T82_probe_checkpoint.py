"""Check FixedSTL probes against EB2 volume output and interrupted restart segments."""

import argparse
import csv
import hashlib
import io
import os
import runpy
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RANK_WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from rank_gpu import launch_prefix  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")

BASE = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 5
"""
GROUPS = """probe.groups = fast slow
probe.fast.points_file = points.csv
probe.fast.interpolation = cell
probe.fast.output_file = {name}-fast.csv
probe.fast.fields = density velocity_x
probe.fast.interval_steps = 1
probe.slow.points_file = points.csv
probe.slow.interpolation = cell
probe.slow.output_file = {name}-slow.csv
probe.slow.fields = velocity_z
probe.slow.interval_steps = 3
"""


open_archive = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "Postprocess/FWH/mpio.py")
)["archive"]


def checkpoint_snapshot(directory):
    """Compare a small test checkpoint including all files and empty directories."""
    contents = {}
    for path in directory.rglob("*"):
        name = path.relative_to(directory)
        if path.is_symlink():
            contents[name] = path.readlink()
        elif path.is_dir():
            contents[name] = None
        else:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while block := stream.read(1 << 20):
                    digest.update(block)
            contents[name] = digest.digest()
    return contents


def check_restart_paths(work, checkpoint, run, jobs):
    """Check checkpoint protection without changing the restart data."""
    # A completed restart is input, including its per-level directories.
    # Exercise aliases in both directions and protect the run record too.
    original = checkpoint_snapshot(checkpoint)
    (work / "saved").symlink_to(checkpoint.name, target_is_directory=True)
    assert (work / "saved/AA_0/State.h5").is_file()
    (work / "source-package").symlink_to("package", target_is_directory=True)
    direct = [
        "package.path=source-package",
        "physics.nu=0.02",
        "max_step=5",
        "amrex.the_arena_init_size=0",
    ]
    # The native entry can bypass the user parser. Test a fresh run because
    # this checkpoint has no surface history and rejects new outputs earlier.
    run(
        "",
        direct=[
            *direct,
            "surface_sampling.output=invalid-window",
            "surface_sampling.interval_steps=0",
            "surface_sampling.start_step=1",
            "surface_sampling.names=envelope",
        ],
        error="invalid surface_sampling window",
    )
    assert not list(work.glob("invalid-window*"))
    direct.append("restart.path=state_2")
    for directory, reason in (
        ("package", "package"),
        ("saved", "restart directory"),
    ):
        run(
            "",
            direct=[*direct, f"lbm3d.volume_path={directory}/new"],
            error=f"outside the {reason}",
        )
        assert not list((work / directory).glob("new*"))
    (work / "hard.csv").hardlink_to(checkpoint / "Header")
    (work / "dangling.csv").symlink_to("saved/new.csv")
    for path in ("hard.csv", "dangling.csv"):
        run(
            "",
            direct=[
                *direct,
                "lbm3d.sample_points_input=valid.csv",
                f"lbm3d.sample_points_output={path}",
            ],
            error="file with one link",
        )
        (work / path).unlink()
    resume = BASE + "restart.path = state_2\n"
    # A per-level directory may be on another filesystem. Both the
    # logical path in the checkpoint and the physical directory are input.
    level = checkpoint / "AA_0"
    moved = work / "moved-level"
    level.rename(moved)
    level.symlink_to(moved, target_is_directory=True)
    # The run record is published before the solver reads the checkpoint.
    # Neither real execution nor preflight may create a file in that tree.
    moved_inputs = (
        BASE.replace("= package", f"= {work / 'package'}")
        + f"restart.path = {work / 'saved'}\n"
    )
    subdirectory = moved / "nested"
    subdirectory.mkdir()
    before = checkpoint_snapshot(moved)
    for cwd in (moved, subdirectory):
        for check in (True, False):
            run(
                moved_inputs,
                2,
                check,
                "Choose a working directory outside the restart directory",
                cwd=cwd,
            )
            assert checkpoint_snapshot(moved) == before
    subdirectory.rmdir()
    run(moved_inputs, 2, check=True)
    # A shared restart can allow named lookups without directory listing.
    permissions = checkpoint.stat().st_mode & 0o7777
    try:
        checkpoint.chmod(0o111)
        run(moved_inputs, 2, check=True)
        run(
            moved_inputs,
            2,
            True,
            "Choose a working directory outside the restart directory",
            cwd=moved,
        )
    finally:
        checkpoint.chmod(permissions)
    run(
        "",
        direct=[
            *direct,
            "lbm3d.sample_points_input=valid.csv",
            "lbm3d.sample_points_output=saved/AA_0/State.h5",
        ],
        error="outside the restart directory",
    )
    for text in (
        "volume.output = moved-level/new\n",
        "checkpoint.prefix = saved/AA_0/next\n",
    ):
        run(resume + text, 2, True, "outside the restart directory")
    level.unlink()
    moved.rename(level)
    assert checkpoint_snapshot(checkpoint) == original
    for text, ranks, cwd in [
        (resume + GROUPS.format(name="saved/AA_0/new"), 2, work),
        (
            BASE + "restart.path = saved\nvolume.output = state_2/new\n",
            1,
            work,
        ),
        (resume + "checkpoint.prefix = saved/new\n", 1, work),
        (
            BASE.replace("= package", "= ../package") + "restart.path = .\n",
            1,
            checkpoint,
        ),
    ]:
        for check in (True, False):
            run(text, ranks, check, "outside the restart directory", cwd=cwd)
    after = checkpoint_snapshot(checkpoint)
    assert after == original
    for check in (True, False):
        run(
            jobs(
                "results/save_3",
                "restart.path = state_2\nrun.wall_time_limit_seconds = 1\n",
            ),
            2,
            check,
            "checkpoint.prefix conflicts with probe.fast.output_file",
        )
    run(
        jobs("results/save_2", "restart.path = state_2\ncheckpoint.interval = 2\n"),
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument(
        "--only",
        action="append",
        choices=("control", "paths", "probes", "restart", "segments", "restart-paths"),
        help="restart includes segments and restart-paths. Only segments requires the continuous probe comparison.",
    )
    parser.add_argument(
        "--two-gpu",
        action="store_true",
        help="Use two allocated GPUs and restart on one",
    )
    parser.add_argument(
        "--contract-solver",
        type=Path,
        help="Use lbm3d_solver_contract for direct AMReX fixtures only",
    )
    args = parser.parse_args()
    reader = 1 if args.two_gpu else 4
    targets = set(args.only or ("control", "paths", "probes", "restart"))
    compare_segments = bool(targets & {"restart", "segments"})
    protect_paths = bool(targets & {"restart", "restart-paths"})
    if compare_segments:
        targets.add("probes")
    if "probes" in targets:
        import numpy as np

    if args.only:
        print("Selected T82 checks", *sorted(targets), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "case"
        shutil.copytree(ROOT / "Examples/FixedSTL", work)
        subprocess.run(
            [args.preprocess.resolve(), "--config", "preprocess.inputs"],
            cwd=work,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
            check=True,
            timeout=120,
        )

        def run(
            text, ranks=1, check=False, error=None, cwd=work, direct=None, slots=None
        ):
            inputs = work / "test.inputs"
            binary = args.solver
            if direct is not None and args.contract_solver:
                binary = args.contract_solver
            if direct is None:
                if slots is not None:
                    text += "log.resource_usage = 1\n"
                inputs.write_text(text)
                direct = ["--check-config" if check else "--config", inputs.resolve()]
            prefix, env = launch_prefix(os.environ, ranks, gpu=True)
            command = [*prefix, binary.resolve(), *direct]
            result = subprocess.run(
                command,
                cwd=cwd,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=90,
            )
            if slots is not None:
                planned = [
                    dict(item.split("=", 1) for item in line.split()[1:])
                    for line in result.stdout.splitlines()
                    if line.startswith("PROBE_CAPACITY ")
                ]
                assert [(row["group"], int(row["slots"])) for row in planned] == [
                    ("fast", slots[0]),
                    ("slow", slots[1]),
                ], result.stdout
            if error:
                assert (
                    result.returncode
                    and error in result.stdout
                    and "CONFIG_OK" not in result.stdout
                ), result.stdout
            else:
                assert result.returncode == 0, result.stdout
                if check:
                    assert "CONFIG_OK" in result.stdout

        points = work / "points.csv"
        points.write_text("x,y,z\n16.0625,16.0625,16.0625\n")
        (work / "occupied_5").mkdir()
        (work / "valid.csv").write_text("x,y,z\n17.5625,16.0625,16.0625\n")
        for target, text, error in [
            (
                "paths",
                BASE + "checkpoint.prefix = occupied\n",
                "existing directories are protected",
            ),
            (
                "probes",
                BASE
                + GROUPS.format(name="bad").replace(
                    "fast.points_file = points.csv", "fast.points_file = valid.csv"
                ),
                "Probe group slow point 0",
            ),
            (
                "probes",
                BASE + GROUPS.format(name="bad"),
                "Probe group fast point 0 at (16.0625, 16.0625, 16.0625) lies in a fully solid cell",
            ),
            ("control", BASE.replace("0.02", "1e-30"), "relaxation time"),
            (
                "control",
                BASE.replace("steps = 5", "steps = 268435456"),
                "overflow the finest-level",
            ),
            (
                "paths",
                BASE + "checkpoint.prefix = missing/ck\n",
                "existing directory outside the package",
            ),
            (
                "paths",
                BASE + "checkpoint.prefix = missing/../save\n",
                "Choose checkpoint.prefix",
            ),
            (
                "paths",
                BASE + "checkpoint.prefix = package/ck\n",
                "existing directory outside the package",
            ),
        ]:
            if target not in targets:
                continue
            for check in (True, False):
                run(text, 2, check, error)
        assert not list(work.glob("bad*.csv*"))
        # A future checkpoint directory must not claim a diagnostic filename.
        (work / "results").mkdir()
        (work / "alias").symlink_to("results", target_is_directory=True)

        def jobs(output, options="", base=BASE, group="fast"):
            return (
                base
                + GROUPS.format(name="reserved")
                .replace("points.csv", "valid.csv")
                .replace(f"reserved-{group}.csv", output)
                + "checkpoint.prefix = results/save\n"
                + options
            )

        if "paths" in targets:
            assert not (work / "missing").exists()
            assert not (work / "save_5").exists()
            for group, target, options, base in [
                ("slow", "alias/save_5", "", BASE),
                ("fast", "results/save_4", "checkpoint.interval = 2\n", BASE),
                ("fast", "results/save_0", "", BASE.replace("steps = 5", "steps = 0")),
                ("fast", "results/save_1", "run.wall_time_limit_seconds = 1\n", BASE),
                ("fast", "results/save_4", "run.wall_time_limit_seconds = 1\n", BASE),
            ]:
                for check in (True, False):
                    run(
                        jobs(target, options, base, group),
                        2,
                        check,
                        f"checkpoint.prefix conflicts with probe.{group}.output_file",
                    )
                assert not list((work / "results").iterdir())
                assert not list(work.glob("reserved*"))
            for target in (
                "results/save_05",
                "results/save_2",
                "results/save_7",
                "save_5",
            ):
                run(jobs(target), check=True)
                assert not list((work / "results").iterdir())
                assert not list(work.glob("reserved*"))
                assert not list(work.glob("save_5*"))
        if "probes" in targets:
            # Derive a cut-cell center from the independently written field.
            run(BASE + "volume.output = cells\n")
            with open_archive(work / "cells.h5") as volume:
                level = next(g for g in volume.values() if g.attrs["level"] == 3)
                assert level["fluid_valid"][16, 16, 16] == 0
                index = tuple(np.argwhere(level["cell_kind"][:] == 2)[0])
                xyz = [
                    level.attrs[f"origin_{a}"] + (i + 0.5) * level.attrs[f"spacing_{a}"]
                    for a, i in enumerate(reversed(index))
                ]
                expected = (level["rho"][index], level["velocity"][index][0])
            points.write_text(
                "x,y,z\n"
                + ",".join(map(str, xyz))
                + "\n17.5625,16.0625,16.0625\n0.5,1.5,2.5\n"
            )
            # Default linear sampling must reject a cut support. Explicit cell
            # mode below still returns its independently archived fluid state.
            run(
                BASE
                + GROUPS.format(name="linear").replace(
                    "probe.fast.interpolation = cell\n", ""
                ),
                check=True,
                error="requires full fluid support for linear interpolation",
            )
            run(BASE + GROUPS.format(name="continuous"), slots=(5, 1))
            with (work / "continuous-fast.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 15 and rows[-3]["point"] == "0"
            assert (float(rows[-3]["rho"]), float(rows[-3]["ux"])) == expected
        elif protect_paths:
            # The path checks need a real probe checkpoint but no independent volume.
            points.write_bytes((work / "valid.csv").read_bytes())
        if not (compare_segments or protect_paths):
            print("T82_SELECTED_PASS", *sorted(targets))
            return
        # Inject a later write failure. A completed earlier checkpoint must
        # delimit recoverable data even when the run never reaches Finish.
        (work / "state_4").mkdir()
        run(
            BASE
            + GROUPS.format(name="first")
            + "checkpoint.prefix = state\ncheckpoint.interval = 2\n",
            2,
            error="Cannot create checkpoint",
            slots=(2, 1),
        )
        checkpoint = work / "state_2"
        assert (checkpoint / "Complete").is_file()
        if protect_paths:
            check_restart_paths(work, checkpoint, run, jobs)
        if not compare_segments:
            print("T82_SELECTED_PASS", *sorted(targets))
            return
        index = (checkpoint / "ProbeSegments").read_text().splitlines()
        assert index[0].startswith("LBM3D_PROBES_V2 ")
        run(
            BASE + GROUPS.format(name="next") + "restart.path = state_2\n",
            reader,
            slots=(3, 1),
        )
        records = [shlex.split(line) for line in index[1:]]
        assert [r[:3] for r in records] == [["fast", "1", "2"], ["slow", "3", "0"]]
        for group, _, _, end, path in records:
            assert Path(path) == work / f"first-{group}.csv"
            with Path(path + ".partial").open("rb") as stream:
                data = stream.read(int(end))
            assert len(data) == int(end) and data.endswith(b"\n")
            first = list(csv.reader(io.StringIO(data.decode())))
            with (work / f"next-{group}.csv").open() as stream:
                second = list(csv.reader(stream))
            with (work / f"continuous-{group}.csv").open() as stream:
                assert second[0] == first[0] and first + second[1:] == list(
                    csv.reader(stream)
                )
    if args.only:
        print("T82_SELECTED_PASS", *sorted(targets))
    else:
        print(f"PASS FixedSTL mask, preflight and 2-to-{reader} rank probe restart")


if __name__ == "__main__":
    main()
