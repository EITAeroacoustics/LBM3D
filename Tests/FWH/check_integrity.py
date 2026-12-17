"""V3 integrity, authorized prefixes and matching reader decisions on small archives."""

from observer_csv import write_observers
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from check_geometry import check, surface
from check_sampling import group, WRAPPER
from check_restart import Series, ROOT


@contextmanager
def restored(path):
    original = path.read_bytes()
    try:
        yield
    finally:
        path.write_bytes(original)


def exercise(work, args):
    def run(exe, text, mode="--config", fail=False, ranks=2):
        (work / "input").write_text(text)
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if exe in (args.solver, args.legacy_solver):
            cmd += ["python3", str(WRAPPER)]
        result = subprocess.run(
            cmd + [str(exe.resolve()), mode, "input"],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        check((result.returncode != 0) == fail, (mode, fail, result.stdout[-2000:]))
        return result.stdout

    pre = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 16\ngrid.blocking")
    )
    pre += surface("a", "box", lower_corner="5 5 5", upper_corner="12 12 12")
    pre += surface("b", "sphere", center="16.3 16.3 16.3", radius=4)
    run(args.preprocess, pre)
    settings = """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 5
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
""" + group("g", "a b", 1, start_step=0)
    run(
        args.legacy_solver or args.solver,
        settings
        + """fwh.output_directory = parent
checkpoint.prefix = state
checkpoint.interval = 2
checkpoint.hdf5_driver = mpio
""",
        ranks=1,
    )
    run(
        args.solver,
        settings
        + """fwh.output_directory = child
restart.path = state_2
fwh.restart_mode = continue
""",
    )
    child = work / "child"
    parent = work / "parent"
    (parent / "Complete").unlink()
    (parent / "g/samples_000001.h5").unlink()
    write_observers(work, "100 24 24")
    post = """post.module = eitfwh
input.directory = child
input.group = g
observer.file = observers.csv
eitfwh.domain = frequency
eitfwh.bins = 0 1
output.file = result.h5
"""

    def both(fail=False, reason=""):
        try:
            Series(child, "g").verify()
        except (ValueError, OSError, KeyError) as error:
            check(fail and reason in str(error), error)
        else:
            check(not fail, "Python accepted a broken archive")
        log = run(args.post, post, "--verify", fail)
        check(reason in log and not (work / "result.h5").exists(), log[-1200:])

    both()
    minimal = post.split("output.file")[0]
    log = run(args.post, minimal.replace("input.group = g\n", ""), "--verify")
    check("group_source=manifest" in log and "EITFWH_MEMORY" in log, log)
    geom = child / "g/geometry.h5"
    for velocity in ([0.4] * 3, [1 / np.sqrt(3), 0, 0]):
        with restored(geom):
            with h5py.File(geom, "r+") as f:
                f.attrs.modify("reference_velocity", np.array(velocity))
            both(True, "invalid reference")

    if args.legacy_solver:
        check(
            (work / "state_2/FwhSegments")
            .read_text()
            .startswith("LBM3D_FWH_SEGMENTS_V2 "),
            "expected a V2 checkpoint",
        )
        check("mode=full coverage=legacy_missing_digest" in log, log)
        branch = Series(child, "g")
        check(
            branch.total == 6
            and [s.seal == "legacy" for s in branch.segments] == [True, False],
            "mixed coverage",
        )
        run(args.post, post)
        check((work / "result.h5").exists(), "missing mixed result")
        print(
            "PASS V2 checkpoint -> V3 child, 1 -> 2 ranks, legacy coverage and acoustic output"
        )
        return
    check("mode=full coverage=sealed" in log, log)
    # The writer and both readers must agree on 2**53, even with no
    # scheduled frames in the child. Never round a restart to another phase.
    base = settings.split("fwh.group.")[0]
    for delta in (0, 1):
        key = f"clock{delta}"
        controls = group("g", "a b", 2**53 - 1 + delta, start_step=1)
        run(
            args.solver,
            base
            + controls
            + f"fwh.output_directory = {key}\ncheckpoint.prefix = {key}_state\ncheckpoint.interval = 2\ncheckpoint.hdf5_driver = mpio\n",
            ranks=1,
        )
        for mode in ("new", "continue"):
            name = key + mode
            job = (
                (base + controls if mode == "new" else base.split("fwh.reference")[0])
                + f"restart.path = {key}_state_2\nfwh.restart_mode = {mode}\nfwh.output_directory = {name}\n"
            )
            for action in ("--check-config", "--config"):
                message = run(args.solver, job, action, bool(delta))
                if delta:
                    check(
                        "next sample step exceeds 2^53" in message
                        and not (work / name).exists(),
                        message[-1200:],
                    )
            if not delta:
                series = Series(work / name, "g")
                series.verify()
                check(series.total == int(mode == "continue"), name)
                run(
                    args.post,
                    post.replace("directory = child", "directory = " + name),
                    "--verify",
                )
    print("PASS new and continue at 2^53 and overflow", flush=True)
    sample = parent / "g/samples_000000.h5"
    with restored(sample):
        with h5py.File(sample, "r+") as h:
            h["samples"][1, 0, 1] += 0.001
        Series(child, "g").verify(structure=True)
        run(args.post, post, "--check-config")
        both(True, "samples_000000.h5")
        log = run(args.post, post, fail=True)
        check(
            "sample checksum mismatch" in log and not (work / "result.h5").exists(), log
        )
        list(Series(child, "g").frames("b"))
        selected = post.replace("result.h5", "subset.h5") + "input.surfaces = b\n"
        run(args.post, selected)
        run(args.post, selected, "--verify", True)
    with restored(sample):
        with h5py.File(sample, "r+") as h:
            rows = h["samples"][1, :2]
            check(not np.array_equal(rows[0], rows[1]), "distinct golden rows required")
            h["samples"][1, :2] = rows[::-1]
        both(True, "sample checksum mismatch")
    with restored(sample):
        with h5py.File(sample, "r+") as h:
            h["time"][1] += 0.001
        both(True, "time axis")
    with restored(sample):
        sample.unlink()
        both(True, "samples_000000.h5")
    with restored(sample):
        # A forged digest of an unselected surface must break the prefix seal.
        with h5py.File(sample, "r+") as h:
            words = h.attrs["integrity"]
            h.attrs.modify(
                "integrity", words[:-1] + (b"a" if words[-1:] != b"a" else b"b")
            )
        both(True, "seal mismatch")
        probe = post.replace("result.h5", "probe.h5") + "input.surfaces = a\n"
        log = run(args.post, probe, "--check-config", True)
        check("seal mismatch" in log, log)
        try:
            Series(child, "g").verify(structure=True)
        except ValueError as error:
            check("seal mismatch" in str(error), error)
        else:
            raise AssertionError("unbound volume digest")
    geo = child / "g/geometry.h5"
    with restored(geo):
        with h5py.File(geo, "r+") as h:
            del h.attrs["reference_density"]
        reason = run(args.post, post, "--verify", True)
        check("geometry.h5 field=reference_density" in reason, reason)
    with restored(geo):
        with h5py.File(geo, "r+") as h:
            h.attrs.modify("parent_run_id", h.attrs["run_id"])
        both(True)
    with restored(geo):
        with h5py.File(geo, "r+") as h:
            h.attrs.modify("parent_part_count", 2)
        both(True)
    with restored(geo):
        with h5py.File(geo, "r+") as h:
            h.attrs["unexpected"] = 1
        both(True, "seal mismatch")
    manifest = child / "Complete"
    with restored(manifest):
        manifest.write_text(
            "".join(
                line
                for line in manifest.read_text().splitlines(True)
                if not line.startswith("g.first_step =")
            )
        )
        reason = run(args.post, post, "--verify", True)
        check(
            "child/Complete missing g.first_step" in reason and "map::at" not in reason,
            reason,
        )
    with restored(manifest):
        manifest.write_text(
            manifest.read_text().replace("g.level = 0", "g.level = invalid")
        )
        reason = run(args.post, post, "--verify", True)
        check(
            "child/Complete:" in reason and "g.level invalid integer invalid" in reason,
            reason,
        )
    for key, value in [
        ("stop_coarse_step", 2**53 + 1),
        ("group_names", "g g"),
        ("group_names", "0bad g"),
        ("g.level", "0_0"),
        ("g.level", "0 # damaged"),
        ("g.level", " 0"),
        ("g.seal", "0" * 16),
    ]:
        with restored(manifest):
            manifest.write_text(
                "".join(
                    f"{key} = {value}\n" if line.startswith(key + " = ") else line
                    for line in manifest.read_text().splitlines(True)
                )
            )
            both(True)
    both()
    print(
        "PASS V3 full, structure, selected, broken prefix, time, finite velocity, row swap, geometry, loop, overflow and no publication"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("preprocess", "solver", "post"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--legacy-solver",
        type=Path,
        help="Run the V2 checkpoint migration case instead of V3 corruption tests",
    )
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as temp:
        exercise(Path(temp), parser.parse_args())
