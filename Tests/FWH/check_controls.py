"""V2 group controls on the current production geometry and acoustic readers."""

from observer_csv import write_observers
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import check, surface
from check_sampling import WRAPPER, nested, group


def exercise(folder, args):
    def launch(program, text, *, execute=False, error=None, ranks=1, limit=False):
        path = folder / "job.inputs"
        path.write_text(text)
        before = set(folder.rglob("*"))
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if limit:
            # Linux per-process file limit applies only to this MPI child.
            cmd += ["prlimit", "--core=0", "--fsize=1048576", "--"]
        if program == args.solver:
            cmd += ["python3", str(WRAPPER)]
        cmd += [
            str(program.resolve()),
            "--config" if execute else "--check-config",
            path.name,
        ]
        result = subprocess.run(
            cmd,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        log = result.stdout
        check(
            (
                result.returncode == 0 and "CONFIG_OK" in log
                if not execute
                else result.returncode == 0
            )
            if error is None
            else result.returncode != 0 and error in log,
            (cmd, error, log[-1600:]),
        )
        if not execute:
            after = set(folder.rglob("*"))
            # AMReX may emit a crash diagnostic on intentionally invalid input.
            if error:
                after -= {
                    p
                    for p in after - before
                    if p.parent == folder and p.name.startswith("Backtrace.")
                }
            check(before == after, ("preflight side effects", after - before))
        return log

    pre, groups, _ = nested(2)
    pre = pre.replace("unused", "pkg")
    launch(args.preprocess, pre)
    launch(args.preprocess, pre, execute=True)
    base = """package.directory = pkg
fluid.kinematic_viscosity = 0.01
run.max_steps = 12
fwh.output_directory = sound
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
    controls = (
        groups.replace("batch_frames = 8", "batch_frames = 3")
        .replace("frames_per_file = 64", "frames_per_file = 4")
        .replace("g1.interval = 2", "g1.interval = 3")
    )
    controls += "fwh.group.g1.end_l0_step = 11\n"
    log = launch(args.solver, base + controls)
    check("base_level=1" in log and "batch=3" in log, log)
    implicit = "".join(
        line for line in controls.splitlines(True) if "start_l0_step" not in line
    )

    def plans(text):
        return sorted(
            line for line in text.splitlines() if line.startswith("FWH_GROUP ")
        )

    check(
        len(plans(log)) == 2
        and plans(log) == plans(launch(args.solver, base + implicit)),
        "default start changed plan",
    )
    future = launch(
        args.solver,
        base + controls.replace("g0.start_l0_step = 0", "g0.start_l0_step = 14"),
    )
    check(
        "FWH_WARNING group=g0 no new frames" in future
        and "inherited_frames=0" in future,
        future,
    )

    def reference(value):
        return base.replace("velocity = 0 0 0", "velocity = " + value) + controls

    for value in ("0.4 0.4 0.4", f"{1 / np.sqrt(3)} 0 0"):
        launch(args.solver, reference(value), error="reference_velocity magnitude")
    launch(
        args.solver,
        reference("0.4 0.4 0.4"),
        execute=True,
        error="reference_velocity magnitude",
    )
    check(not (folder / "sound").exists(), "invalid reference published output")
    launch(args.solver, reference(f"{np.nextafter(1 / np.sqrt(3), 0)} 0 0"))
    for bad, reason in [
        (controls.replace("fwh.group.g0.interval = 1\n", ""), "missing required key"),
        (controls + "fwh.group.g0.interval = 1\n", "duplicate key"),
        (controls + "fwh.group.g0.unknown_option = 1\n", "unknown or inactive"),
        (controls + "fwh.surface.a.type = sphere\n", "unknown or inactive"),
        (controls + "fwh.buffer_mib = 32\n", "batch_frames"),
        (controls.replace("g1.interval = 3", "g1.interval_steps = 3"), "retired"),
        (
            controls.replace("g0.batch_frames = 3", "g0.batch_frames = 0"),
            "integer >= 1",
        ),
        (
            controls.replace("g1.start_l0_step = 0", "g1.start_l0_step = 12"),
            "before start_l0_step",
        ),
        (
            controls.replace(
                "g1.end_l0_step = 11", "g1.end_l0_step = 9223372036854775807"
            ),
            "unrepresentable",
        ),
    ]:
        launch(args.solver, base + bad, error=reason)
    launch(args.solver, base + implicit, execute=True)
    for name, expected in [("g0", list(range(13))), ("g1", list(range(0, 23, 3)))]:
        steps = []
        for volume in sorted((folder / "sound" / name).glob("samples_*.h5")):
            with h5py.File(volume) as f:
                check(len(f["level_step"]) <= 4, "volume overflow")
                steps.extend(f["level_step"][:])
        check(steps == expected, (name, steps))
    write_observers(folder, "32 16 16")
    config = """post.module = eitfwh
input.directory = sound
input.group = g1
observer.file = observers.csv
output.file = spectrum.h5
eitfwh.domain = frequency
eitfwh.bins = 0 1 4
"""
    launch(
        args.post,
        config + "eitfwh.derivative = central2\n",
        error="requires time domain",
    )
    launch(args.post, config.replace("0 1 4", "5"), error="Nyquist")
    log = launch(args.post, config, ranks=2)
    check("frames=8" in log and "EITFWH_DFT" in log, log)
    auto = config.replace("eitfwh.domain = frequency\n", "")
    launch(
        args.post,
        auto.replace("input.group = g1\n", ""),
        error="available groups: g0 g1",
    )
    launch(
        args.post, auto + "eitfwh.domain = time\n", error="requires frequency domain"
    )
    launch(
        args.post, auto + "eitfwh.derivative = central2\n", error="requires time domain"
    )
    launch(args.post, config, execute=True, ranks=2)
    report = launch(
        args.post, auto.replace("spectrum.h5", "inferred.h5"), execute=True, ranks=2
    )
    check("domain_source=bins" in report, report)
    with (
        h5py.File(folder / "spectrum.h5") as explicit,
        h5py.File(folder / "inferred.h5") as inferred,
    ):
        for name, dataset in explicit["b1/0"].items():
            check(dataset[:].tobytes() == inferred["b1/0"][name][:].tobytes(), name)
    with h5py.File(folder / "spectrum.h5") as f:
        check(
            np.allclose(f["b1/0/frequency"][:], np.array([0, 1, 4]) / 12), "frequency"
        )
    if args.empty_rank:
        simple = pre.split("refinement.mode")[0].replace("= pkg", "= small")
        launch(args.preprocess, simple.replace("= small", "= plain"), execute=True)
        ordinary = base.split("fwh.output")[0].replace("= pkg", "= plain")
        check(
            "FWH_PLAN" not in launch(args.solver, ordinary, execute=True),
            "unexpected plan",
        )
        launch(
            args.preprocess,
            simple
            + surface("small", "box", lower_corner="3 3 3", upper_corner="4 4 4"),
            execute=True,
        )
        text = base.replace("= pkg", "= small").replace("= sound", "= sparse") + group(
            "g", "small", 1, start_step=0
        )
        check(
            "FWH_PLAN"
            not in launch(
                args.solver, ordinary.replace("= plain", "= small"), execute=True
            ),
            "unselected plan",
        )
        report = launch(args.solver, text, execute=True, ranks=2)
        check(
            "rows=6 weights=12 sources=7 remote=0 empty=1" in report
            and "frame_bytes=192 " in report
            and "max_bytes=1536 " in report,
            report,
        )
        single = (
            auto.replace("input.group = g1\n", "")
            .replace("= sound", "= sparse")
            .replace("spectrum.h5", "single.h5")
        )
        launch(args.post, single.replace("0 1 4", "7"), error="Nyquist")
        report = launch(
            args.post, single.replace("0 1 4", "0 6"), execute=True, ranks=2
        )
        check(
            "group_source=manifest" in report and "domain_source=bins" in report, report
        )
        with h5py.File(folder / "single.h5") as f:
            check(
                f.attrs["group"] == b"g"
                and np.allclose(f["small/0/frequency"][:], [0, 6 / 13]),
                "odd-length spectrum",
            )
        report = launch(
            args.post, single.split("eitfwh.bins")[0].replace("single.h5", "time.h5")
        )
        check(
            "domain_source=default" in report and "derivative=central4" in report,
            report,
        )
        print("PASS disabled and empty rank, seven unique source cells")
    if args.short_write:
        text = base.replace("= sound", "= fault") + group("g", "b1", 1, start_step=0)
        launch(
            args.solver,
            text,
            ranks=2,
            execute=True,
            error="collective write",
            limit=True,
        )
        fault = folder / "fault"
        check(
            (fault / "g/geometry.h5").exists()
            and not (fault / "Complete").exists()
            and not list((fault / "g").glob("samples_*.h5")),
            "incomplete volume was published",
        )
        print("PASS two-rank short write")
    if args.clock:
        # A short physical domain keeps even the 1025-frame clock test small.
        pre = (
            pre.replace("= pkg", "= clockcase")
            .replace("3 3 3", "7 7 7")
            .replace("13 13 13", "9 9 9")
        )
        launch(args.preprocess, pre, execute=True)
        text = (
            base.replace("= pkg", "= clockcase")
            .replace("= sound", "= prefix")
            .replace("= 12", "= 512")
        )
        text += (
            group("inner", "b1", 1, start_step=0, end_step=512)
            .replace("batch_frames = 8", "batch_frames = 16")
            .replace("frames_per_file = 64", "frames_per_file = 400")
        )
        launch(
            args.solver,
            text + "checkpoint.prefix = save\ncheckpoint.interval = 256\n",
            execute=True,
        )
        child = (
            text.replace("= prefix", "= continued")
            + "restart.path = save_256\nfwh.restart_mode = continue\n"
        )
        launch(args.solver, child, execute=True)
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
        from read_fwh import Series

        series = Series(folder / "continued", "inner")
        check(
            [part.count for part in series.segments] == [513, 512], "checkpoint prefix"
        )
        check(
            [step for step, _, _ in series.frames()] == list(range(1025)),
            "absolute steps",
        )
        print("PASS 513 + 512 base steps")
    print("PASS read-only controls, two clocks, partial volumes, frequency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--short-write", action="store_true", help="Linux prlimit, two GPUs"
    )
    parser.add_argument("--empty-rank", action="store_true")
    parser.add_argument("--clock", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", "0")
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp), args)
