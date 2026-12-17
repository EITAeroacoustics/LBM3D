"""Production FW-H restart, immutable prefixes and independent chain reads."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import check, matrix
from check_sampling import WRAPPER, group

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))
from read_fwh import Series  # noqa: E402


def frames(path, name="mix"):
    series = Series(path, name)
    with h5py.File(series.path / "geometry.h5") as file:
        rows = np.concatenate(
            [
                span.start + np.argsort(file["surfaces"][label]["surfel_id"][:])
                for label, span in series.spans.items()
            ]
        )
    return [
        (step, time, hashlib.sha256(data[rows].tobytes()).digest())
        for step, time, data in series.frames()
    ]


def exercise(args, work):
    peak = 2 if args.light else 4

    def invoke(n, binary, *options, reason=None):
        cmd = [args.mpiexec, "--bind-to", "none", "-np", str(n)]
        if binary != args.preprocess:
            cmd += ["python3", WRAPPER]
        env = dict(os.environ, OMP_NUM_THREADS="2", LBM_GPU_MAP=args.gpus)
        if binary == args.hooks:
            env["LBM_TEST_FWH_EXIT_BEFORE_COMPLETE"] = "4"
        result = subprocess.run(
            [*cmd, binary, *options],
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
        log = result.stdout
        check(
            result.returncode == 0
            if reason is None
            else result.returncode != 0 and reason in log,
            (cmd, reason, log[-2500:]),
        )
        return log

    def run(n, text, reason=None, preflight=False):
        (work / "run").write_text(text)
        return invoke(
            n,
            args.solver,
            "--check-config" if preflight else "--config",
            "run",
            reason=reason,
        )

    def prepare(text):
        (work / "pre").write_text(text)
        invoke(2, args.preprocess, "--config", "pre")

    example = ROOT / "Examples/FWH"
    prepare((example / "preprocess.inputs").read_text())
    demo = (example / "run.inputs").read_text()
    run(1, demo)
    branch = (example / "continue.inputs").read_text().replace("sound-02", "branch")
    log = run(peak, branch, preflight=True)
    for field in (
        "reference_source=checkpoint",
        "start_l0_step=25 interval=1 end_l0_step=27",
        'surfaces="near far"',
        "next=105",
    ):
        check(field in log, (field, log[-2200:]))
    run(
        peak,
        branch + "fwh.group.wake.start_l0_step = 0\n",
        "incompatible group fwh.group.wake.start_l0_step",
        True,
    )
    check(not (work / "branch").exists(), "preflight wrote a segment")
    run(peak, branch)
    check(
        frames(work / "branch", "wake") == frames(work / "sound-01", "wake"),
        "L2 prefix",
    )
    check(
        [step for step, _, _ in Series(work / "branch", "wake").frames("near")]
        == list(range(100, 109)),
        "wrong L2 clock",
    )
    print("PASS L2 100..104 + 105..108", flush=True)

    config = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 16\ngrid.blocking")
    )
    prepare(config + matrix())
    names = "sphere tube_half box oval"
    groups = group("mix", names, 1, start_step=0) + group(
        "sparse", "box_half", 5, start_step=1
    )

    def case(name, stop, previous="", save="", settings=groups, mode="continue"):
        text = f"package.directory = package\nfluid.kinematic_viscosity = 0.01\nrun.max_steps = {stop}\n"
        if save:
            text += f"checkpoint.prefix = {save}\ncheckpoint.interval = 2\ncheckpoint.hdf5_driver = mpio\n"
        if previous:
            text += f"restart.path = {previous}\n"
        if name:
            text += (
                f"fwh.output_directory = {name}\nfwh.reference_density = 1\nfwh.reference_velocity = 0 0 0\n"
                + settings
            )
            text = text.replace(
                "frames_per_file = 64",
                "frames_per_file = 1" if previous else "frames_per_file = 3",
            )
            if previous:
                text += f"fwh.restart_mode = {mode}\n"
        return text

    def inherited(name, stop, previous, save=""):
        return case(name, stop, previous, save, settings="").replace(
            "fwh.reference_density = 1\nfwh.reference_velocity = 0 0 0\n", ""
        )

    wide = group("mix", names + " sphere_half tube oval_half box_half", 1, start_step=0)
    log = run(
        1,
        case("rounds", 3, save="round", settings=wide).replace(
            "batch_frames = 8", "batch_frames = 1"
        ),
    )
    check("batch=1 " in log, "expected single-frame batch")
    run(peak, case("rebound", 3, "round_2", settings=wide))
    check(frames(work / "rounds") == frames(work / "rebound"), "single-frame prefix")
    print(f"PASS single-frame checkpoint on 1 -> {peak}", flush=True)

    baseline = {}
    for a, b in [(1, 2), (2, 1)] if args.light else [(1, 4), (2, 4), (4, 1)]:
        root = f"run{a}"
        leaf = f"leaf{b}from{a}"
        run(a, case(root, 6, save=f"aa{a}"))
        parent = work / root
        before = {
            p: hashlib.sha256(p.read_bytes()).digest()
            for p in parent.rglob("*")
            if p.is_file()
        }
        child = inherited(leaf, 6, f"aa{a}_2")
        if a == 1:
            child += (
                "fwh.group.mix.batch_frames = 2\nfwh.group.mix.frames_per_file = 1\n"
            )
        log = run(b, child)
        check(
            log.count("FWH_RESTART group=") == 2
            and "reference_source=checkpoint" in log,
            log[-2000:],
        )
        if a == 1:
            check(
                "batch=2 batch_source=input" in log and "frames_per_file=1 " in log,
                log[-2000:],
            )
        for label in ("mix", "sparse"):
            actual = frames(work / leaf, label)
            check(
                actual == frames(parent, label) == baseline.setdefault(label, actual),
                (a, b, label),
            )
        check(
            all(
                hashlib.sha256(p.read_bytes()).digest() == value
                for p, value in before.items()
            ),
            "parent modified",
        )
        check(len({r[2] for r in baseline["mix"]}) == 7, "stationary test")
        print("PASS nonuniform", a, b, flush=True)

    if args.hooks:
        (work / "run").write_text(case("stopped", 6, save="interrupt"))
        invoke(2, args.hooks, "--config", "run", reason="")
        check(
            (work / "interrupt_2/Complete").exists()
            and (work / "interrupt_4/Header").exists()
            and (work / "interrupt_4/FwhSegments").exists()
            and not (work / "interrupt_4/Complete").exists()
            and not (work / "stopped/Complete").exists()
            and (work / "stopped/mix/samples_000001.h5").exists(),
            "wrong interruption boundary",
        )
        try:
            Series(work / "stopped", "mix")
        except OSError:
            pass
        else:
            raise AssertionError("standalone interrupted segment")
        run(1, case("uncommitted", 6, "interrupt_4"), "Complete", True)
        run(peak, case("recovered", 6, "interrupt_2"))
        for label in baseline:
            check(
                frames(work / "recovered", label) == baseline[label],
                "interrupted recovery",
            )
        print(
            f"PASS process exit before checkpoint Complete and recovery 2 -> {peak}",
            flush=True,
        )

    # The second branch has no samples in the sparse group. The ancestor's
    # longer tail is deliberately unavailable, including its completion marker.
    parent = work / "run1"
    parent.rename(work / "moved")
    parent = work / "moved"
    (parent / "Complete").unlink()
    (parent / "mix/samples_000001.h5").unlink()
    relocate = "fwh.parent_directory = moved\n"
    run(2, inherited("middle", 4, "aa1_2", "mid") + relocate)
    run(peak, inherited("third", 6, "mid_4"))
    for label in baseline:
        check(frames(work / "third", label) == baseline[label], "parent chain")
    check(Series(work / "middle", "sparse").count == 0, "empty parent")
    print("PASS relocated interrupted segment and empty middle prefix", flush=True)

    def reject(text, why):
        run(2, text, why, True)
        check(not (work / "bad").exists(), "invalid restart published output")

    minimal = inherited("bad", 6, "aa1_2")
    reject(minimal, "cannot resolve parent")
    reject(
        minimal + relocate + "fwh.group.extra.batch_frames = 2\n",
        "unauthorized fwh.group.extra",
    )
    reject(
        minimal + relocate + "fwh.group.sparse.start_l0_step = 0\n",
        "incompatible group fwh.group.sparse.start_l0_step",
    )
    reject(minimal.replace("continue", "new"), "define at least one fwh.group")
    bad = case("bad", 6, "aa1_2")
    reject(bad + "fwh.parent_directory = run2\n", "invalid identity")
    reject((bad + relocate).replace("density = 1", "density = 2"), "references differ")
    reject(
        (bad + relocate).replace(names, "tube_half sphere box oval"),
        "incompatible group",
    )
    reject(
        (bad + relocate).replace("mix.interval = 1", "mix.interval = 2"),
        "incompatible group",
    )
    reject(bad.replace("fwh.restart_mode = continue", ""), "fwh.restart_mode")
    reject(bad.replace("continue", "new") + relocate, "parent_directory requires")
    record = work / "aa1_2/FwhSegments"
    original = record.read_bytes()
    record.write_bytes(original + b"corrupt")
    reject(bad + relocate, "invalid FwhSegments digest")
    record.write_bytes(original)
    first = parent / "mix/samples_000000.h5"
    backup = work / "backup"
    first.rename(backup)
    reject(bad + relocate, "samples_000000.h5")
    for key, reason in [
        ("samples", "checksum mismatch"),
        ("time", "invalid time axis"),
        ("layout_id", "invalid identity"),
    ]:
        shutil.copyfile(backup, first)
        with h5py.File(first, "r+") as file:
            if key == "samples":
                file[key][0, 0, 0] += 0.01
            elif key == "time":
                file[key][0] += 1
            else:
                file.attrs.modify(key, b"other")
        reject(case("bad", 6, "mid_4"), reason)
    backup.replace(first)
    geom = parent / "mix/geometry.h5"
    shutil.copyfile(geom, backup)
    with h5py.File(geom, "r+") as file:
        file.attrs.modify("reference_density", 1.01)
    reject(inherited("bad", 6, "mid_4"), "parent reference mismatch")
    backup.replace(geom)
    print(
        "PASS branch, references, clock, missing volume, damaged ancestor and manifest",
        flush=True,
    )

    # The standalone reader must reject loops without consulting AA state.
    with h5py.File(work / "third/mix/geometry.h5", "r+") as file:
        file.attrs.modify("parent_run_id", file.attrs["run_id"])
    try:
        Series(work / "third", "mix")
    except ValueError as error:
        check("cycle" in str(error), error)
    else:
        raise AssertionError("cyclic chain")

    # The acoustic parent is unavailable. AA-only restart and new remain legal.
    parent.rename(work / "offline")
    run(1, case("", 3, "aa1_2", "plain"))
    check(
        (work / "plain_3/Header").read_text().startswith("LBM3D_RESTART_HDF5_2 "),
        "ordinary header",
    )
    reject(case("bad", 6, "plain_3"), "requires a checkpoint with FwhSegments")
    run(2, case("new", 4, "plain_3", "fresh", mode="new"))
    run(1, inherited("extended", 6, "fresh_4"))
    for label in baseline:
        check(
            frames(work / "extended", label)
            == [v for v in baseline[label] if v[0] > 3],
            "new start",
        )
    print("PASS AA-only, ordinary checkpoint, new then continue", flush=True)
    # An expired window still records its first scheduled level step.
    for mode in ("--check-config", "--config"):
        invalid = case(
            "bad",
            6,
            "aa1_2",
            settings=group("mix", names, 2**53, start_step=1, end_step=1),
            mode="new",
        )
        run(2, invalid, "next sample step exceeds 2^53", mode == "--check-config")
        check(not (work / "bad").exists(), "overflow published a child")
    reselected = group("other", "box_half", 2, start_step=0)
    run(2, case("independent", 6, "aa1_2", settings=reselected, mode="new"))
    check(
        [step for step, _, _ in frames(work / "independent", "other")] == [4, 6],
        "new groups",
    )
    # Extend a window without changing the historical schedule.
    bounded = group("mix", names, 1, start_step=0, end_step=2)
    run(1, case("bounded", 2, save="bound", settings=bounded))
    run(peak, inherited("unchanged", 6, "bound_2"))
    check(
        frames(work / "unchanged") == baseline["mix"][:3],
        "omitted end extended the window",
    )
    run(peak, inherited("longer", 6, "bound_2") + "fwh.group.mix.end_l0_step = 6\n")
    check(frames(work / "longer") == baseline["mix"], "legal extension")
    end = group("mix", names, 1, start_step=0, end_step=6) + group(
        "sparse", "box_half", 5, start_step=1
    )
    reject(case("bad", 6, "aa2_2", settings=end), "incompatible group")
    print("PASS reselect and end-window rules", flush=True)
    early = group("mix", names, 1, start_step=0, end_step=1)
    run(1, case("early", 2, save="cut", settings=early))
    reject(
        inherited("bad", 6, "cut_2") + "fwh.group.mix.end_l0_step = 6\n",
        "missing historical frames",
    )
    late = group("mix", names, 1, start_step=4)
    run(1, case("late", 2, save="zero", settings=late))
    run(peak, case("fromzero", 6, "zero_2", settings=late))
    check(frames(work / "fromzero") == baseline["mix"][4:], "zero prefix")
    print("PASS no-hole window and zero prefix", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--hooks", type=Path)
    parser.add_argument("--light", action="store_true")
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    args.preprocess = args.preprocess.resolve(strict=True)
    args.solver = args.solver.resolve(strict=True)
    if args.hooks:
        args.hooks = args.hooks.resolve(strict=True)
    with TemporaryDirectory(prefix="fwh_restart_") as tmp:
        exercise(args, Path(tmp))
