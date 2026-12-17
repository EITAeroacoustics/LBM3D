"""Production U2 buffer and volume planning, one and two local GPU ranks."""

from observer_csv import write_observers
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from check_geometry import check, surface
from check_restart import ROOT, Series, frames
from check_sampling import WRAPPER

MIB = 1 << 20


def records(log, tag):
    return [
        dict(field.split("=", 1) for field in line.split()[1:])
        for line in log.splitlines()
        if line.startswith(tag + " ")
    ]


def exercise(root, args):
    def launch(text, *, exe=args.solver, mode="--check-config", ranks=2, error=""):
        (root / "input").write_text(text)
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if exe == args.solver:
            cmd += ["python3", str(WRAPPER)]
        p = subprocess.run(
            cmd + [str(exe.resolve()), mode, "input"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        check(
            bool(p.returncode) == bool(error) and error in p.stdout,
            (cmd, error, p.stdout[-2200:]),
        )
        return p.stdout

    pre = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 16\ngrid.blocking")
    )
    for name, lo, hi in [("outer", 2, 30), ("inner", 4, 26)]:
        pre += surface(
            name,
            "box",
            lower_corner=" ".join([str(lo)] * 3),
            upper_corner=" ".join([str(hi)] * 3),
        )
    launch(pre, exe=args.preprocess, mode="--config")
    base = """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 15
fwh.output_directory = automatic
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
fwh.group.a.surfaces = outer
fwh.group.a.interval = 1
fwh.group.b.surfaces = inner
fwh.group.b.interval = 1
"""
    limited = base + "fwh.max_buffer_mib_per_rank = 1\n"

    def plan(text, ranks=2):
        log = launch(text, ranks=ranks)
        groups = {g["name"]: g for g in records(log, "FWH_GROUP")}
        rows = {
            (int(item["rank"]), item["group"]): int(item["rows"])
            for item in records(log, "FWH_LOCAL")
        }
        check(len(rows) == 2 * ranks and len(groups) == 2, log)

        def peak(lengths):
            return max(
                sum(32 * rows[r, name] * lengths[name] for name in groups)
                for r in range(ranks)
            )

        sizes = {name: int(g["resident_frames"]) for name, g in groups.items()}
        report = records(log, "FWH_BUFFER")[0]
        check(int(report["max_bytes"]) == peak(sizes), log)
        for name, g in groups.items():
            check(int(g["buffer_rows"]) == int(g["peak_rows"]) * sizes[name], g)
            if g["volume_source"] == "auto":
                padded = int(g["frame_bytes"]) + int(g["chunk_padding"]) + 16
                check(
                    int(g["frames_per_file"])
                    == max(1, min(65536, (1 << 30) // padded)),
                    g,
                )
        if "max_buffer_mib_per_rank" in text:
            check(report["budget_mode"] == "limit" and peak(sizes) <= MIB, log)
            more = {
                name: n + int(groups[name]["batch_source"] == "auto")
                for name, n in sizes.items()
            }
            check(peak(more) > MIB, log)
        print("PLAN", ranks, rows, sizes, peak(sizes), flush=True)
        return groups

    one = plan(limited, 1)
    two = plan(limited)
    check(int(two["a"]["batch"]) >= int(one["a"]["batch"]), two)
    mixed = plan(
        limited + "fwh.group.a.batch_frames = 8\nfwh.group.b.frames_per_file = 64\n"
    )
    check(mixed["a"]["batch"] == "8" and mixed["b"]["frames_per_file"] == "64", mixed)
    long = plan(base.replace("steps = 15", "steps = 100000"))
    for g in long.values():
        limit = int(g["frames_per_file"])
        check(int(g["parts"]) == 100000 // limit + 1 and g["batch"] == "32", g)
    for field, error in [
        ("fwh.group.b.batch_frames = 0", "integer >= 1"),
        ("fwh.group.a.frames_per_file = 0", "integer >= 1"),
        ("fwh.max_buffer_mib_per_rank = 0", "integer >= 1"),
        ("fwh.max_buffer_mib_per_rank = 9223372036854775807", "overflow"),
    ]:
        launch(base + field + "\n", error=error)
    impossible = limited + "fwh.group.a.batch_frames = 16\n"
    for mode in ("--check-config", "--config"):
        launch(impossible, mode=mode, error="minimum_bytes=")
    check(not (root / "automatic").exists(), "preflight or rejected plan published")
    launch(limited, mode="--config")
    manual = base.replace("automatic", "manual") + "".join(
        f"fwh.group.{name}.batch_frames = 2\nfwh.group.{name}.frames_per_file = 3\n"
        for name in ("a", "b")
    )
    launch(manual, mode="--config", ranks=1)
    short = (
        base.replace("automatic", "short").replace("steps = 15", "steps = 2")
        + "fwh.group.a.batch_frames = 80\nfwh.group.a.frames_per_file = 64\nfwh.group.b.start_l0_step = 12\n"
    )
    group_plan = plan(short)
    check(
        group_plan["a"]["batch"] == "80"
        and group_plan["a"]["resident_frames"] == "3"
        and group_plan["b"]["buffer_rows"] == "0",
        group_plan,
    )
    launch(short, mode="--config")
    parent = (
        base.replace("automatic", "parent").replace("steps = 15", "steps = 5")
        + "checkpoint.prefix = state\ncheckpoint.interval = 3\ncheckpoint.hdf5_driver = mpio\n"
    )
    checkpoint = plan(parent, 1)
    check(checkpoint["a"]["resident_frames"] == "4", checkpoint)
    launch(parent, mode="--config", ranks=1)
    child = (
        base.split("fwh.reference_density")[0].replace("automatic", "child")
        + "fwh.max_buffer_mib_per_rank = 1\n"
        + "restart.path = state_3\nfwh.restart_mode = continue\nfwh.group.a.frames_per_file = 5\n"
    )
    launch(child, mode="--config")
    write_observers(root, "64 16 16")
    for name in ("a", "b"):
        reference = frames(root / "automatic", name)
        check(len(reference) == 16 and len({f[2] for f in reference}) > 1, name)
        check(
            reference == frames(root / "manual", name) == frames(root / "child", name),
            name,
        )
        check(Series(root / "manual", name).parts == 6, name)
        check(Series(root / "short", name).total == (3 if name == "a" else 0), name)
        launch(
            f"post.module = eitfwh\ninput.directory = child\nobserver.file = observers.csv\ninput.group = {name}\n",
            exe=args.post,
            mode="--verify",
        )
    print(
        "PASS automatic, manual, joint budget, short window and 1->2 restart",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as tmp:
        exercise(Path(tmp), parser.parse_args())
