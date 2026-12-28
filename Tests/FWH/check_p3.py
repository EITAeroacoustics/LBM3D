"""Exercise the fixed box against a real solver through the production archive."""

import argparse
import csv
from contextlib import contextmanager
import hashlib
import itertools
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from Tools.incremental_build import locked_build  # noqa: E402

CORE = runpy.run_path(str(ROOT / "Tests/Core/T84_step_observer.py"))
SPEC = "6.25 6.5 6.75 9.75 9.5 9.25 1"


replay = runpy.run_path(str(ROOT / "Postprocess/FWH/replay.py"))
read_frames = replay["read_frames"]
open_archive = replay["open_archive"]
storage_driver = replay["storage_driver"]


@contextmanager
def archive_fixture(path, mode="r"):
    """Use the production reader for validation and h5py for fault injection."""
    if mode == "r":
        with open_archive(path) as data:
            yield data
        return
    assert mode == "r+"
    with h5py.File(path, "r+") as data:
        yield data


def options(spec, name="envelope", prefix="fwh"):
    x = spec.split()
    assert len(x) == 7
    key = "surface_sampling." + name + "."
    control = (
        f"surface_sampling.output = {prefix}\nsurface_sampling.interval_steps = {x[6]}\n"
        if prefix
        else ""
    )
    return (
        control
        + f"""{key}type = permeable
{key}shape = box
{key}lower_corner = {" ".join(x[:3])}
{key}upper_corner = {" ".join(x[3:6])}
"""
    )


def run(binary, work, inputs, ranks=1, spec=None, check=False, reject=None):
    (work / "case.inputs").write_text(inputs + (options(spec) if spec else ""))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    devices = CORE["selected_devices"](env, ranks, "0,1")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    env["LBM_GPU_MAP"] = env["CUDA_VISIBLE_DEVICES"]
    cmd = [binary, "--check-config" if check else "--config", "case.inputs"]
    if ranks > 1:
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            sys.executable,
            CORE["RANK_WRAPPER"],
            *cmd,
        ]
    result = subprocess.run(
        cmd,
        env=env,
        cwd=work,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
    )
    log = result.stdout
    if reject:
        if spec:
            assert "envelope" in log and (
                "support" in log or "center outside selected level" in log
            ), log
        assert result.returncode and reject in log and "CONFIG_OK" not in log, log
    else:
        assert not result.returncode, log
        if check:
            assert "CONFIG_OK solve" in log, log
    return log


def trace(work):
    entry = work / "fwh.xdmf"
    if not entry.exists():
        return np.empty((0, 15))
    rows = []
    for frame in read_frames(entry):
        g = frame.surfaces["envelope"]["geometry"]
        f = frame.fields["envelope"]
        n = len(g["area"])
        rows.append(
            np.column_stack(
                [
                    np.full(n, frame.step),
                    np.full(n, frame.time),
                    g["surfel_id"],
                    g["area"],
                    g["centroid"],
                    g["normal"],
                    f["density"],
                    f["velocity"],
                    f["pressure_fluctuation"],
                ]
            )
        )
    return np.concatenate(rows)


def geometry(level):
    lo, hi = np.array([6.25, 6.5, 6.75]), np.array([9.75, 9.5, 9.25])
    h = 0.5**level
    lo = np.floor(lo / h + 0.5) * h
    hi = np.floor(hi / h + 0.5) * h
    cuts = [np.arange(low, high + h, h) for low, high in zip(lo, hi)]
    count = [len(v) - 1 for v in cuts]
    for a, side in itertools.product(range(3), (-1, 1)):
        b, c = [v for v in range(3) if v != a]
        for i, j in itertools.product(range(count[b]), range(count[c])):
            x = lo.copy()
            x[a] = hi[a] if side == 1 else lo[a]
            x[b] = cuts[b][i : i + 2].mean()
            x[c] = cuts[c][j : j + 2].mean()
            yield [
                (cuts[b][i + 1] - cuts[b][i]) * (cuts[c][j + 1] - cuts[c][j]),
                *x,
                *(np.eye(3)[a] * side),
            ]


def compare(data, work, level):
    panels = np.array(list(geometry(level)))
    np.testing.assert_allclose(panels[:, 0] @ panels[:, 4:], 0, atol=1e-13)
    np.testing.assert_allclose(panels[:, 0].sum(), [52, 53.5][level])
    with (work / "probes.csv").open() as stream:
        cells = {
            tuple(int(r[k]) for k in ("coarse_step", "i", "j", "k")): np.array(
                [float(r[k]) for k in ("rho", "ux", "uy", "uz")]
            )
            for r in csv.DictReader(stream)
        }
    assert len(panels) == [52, 214][level]
    assert data.shape == (4 * len(panels), 15)
    worst = linear = 0.0
    for n, row in enumerate(data):
        step, index = divmod(n, len(panels))
        step += 1
        np.testing.assert_allclose(
            row[:10], [step, step, index, *panels[index]], atol=1e-14, rtol=0
        )
        x = panels[index, 1:4]
        dx = 0.5**level
        base = np.floor(x / dx - 0.5).astype(int)
        result = np.zeros(4)
        affine = np.zeros(4)
        for corner in itertools.product((0, 1), repeat=3):
            iv = base + corner
            y = (iv + 0.5) * dx
            w = math.prod(1 - np.abs(x - y) / dx)
            result += w * cells[(step, *iv)]
            affine += w * np.array([1, *y])
        linear = max(linear, np.max(np.abs(affine - [1, *x])))
        worst = max(worst, np.max(np.abs(row[10:] - [*result, (result[0] - 1) / 3])))
    assert worst < 1.0e-13 and linear < 1.0e-13
    print(
        f"PASS L{level} fields={worst:.5g} reference_moments={linear:.5g}", flush=True
    )


def validate(args, root, level, prepared=None):
    root.mkdir()
    run(args.preprocess, root, CORE["TGV"] + (CORE["PATCH"] if level else ""))

    def solve(label, spec=SPEC, ranks=1, stop=4, extra="", check=False, reject=None):
        work = root / label
        work.mkdir()
        (work / "package").symlink_to(root / "package")
        if "probe.groups" in extra:
            scale = 2**level
            cells = itertools.product(range(5 * scale, 11 * scale), repeat=3)
            (work / "point.csv").write_text(
                "x,y,z\n"
                + "".join(
                    ",".join(str((i + 0.5) / scale) for i in c) + "\n" for c in cells
                )
            )
        log = run(
            args.solver,
            work,
            CORE["BASE"].format(stop=stop) + extra,
            ranks,
            spec,
            check,
            reject,
        )
        if check or not spec or not stop:
            assert not list(work.glob("fwh.*"))
        if spec and not reject:
            assert "FWH_PLAN" in log, log
        elif not spec:
            assert "FWH_PLAN" not in log
        if (
            prepared is not None
            and label in ("off", "sparse")
            and not (check or reject)
        ):
            prepared[args.solver, ranks, (work / "case.inputs").read_text()] = work
        return trace(work), log

    probes = (
        CORE["PROBES"].replace("= velocity_x", "= density velocity_x") + "probes.csv\n"
    )
    save = CORE["SAVE"].format(checkpoint=3)
    both, log = solve("both", ranks=2, extra=probes + save)
    assert "FWH_SERIES" in log
    assert any(int(v) > 0 for v in re.findall(r"remote=(\d+)", log)), log
    print(*[line for line in log.splitlines() if "FWH_PLAN" in line], sep="\n")
    compare(both, root / "both", level)
    alone, _ = solve("alone", extra=save)
    np.testing.assert_array_equal(alone, both)
    # At an envelope panel center the probe uses exactly the surface stencil.
    # Restart without advancing. The owner must bind without a surface producer.
    zero = root / "restart_zero"
    zero.mkdir()
    (zero / "package").symlink_to(root / "package")
    xyz = ",".join(map(str, alone[0, 4:7]))
    (zero / "point.csv").write_text(f"x,y,z\n{xyz}\n")
    inputs = CORE["BASE"].format(stop=3) + f"restart.path = {root}/alone/state_3\n"
    log = run(args.solver, zero, inputs + probes, 1 + level, SPEC)
    assert "FWH_WINDOW new_frames=0 prefix_frames=3" in log, log
    assert not list(zero.glob("fwh.*"))
    with (root / "both/probes.csv").open() as stream:
        assert (zero / "probes.csv").read_text() == stream.readline()
    for step in (3, 4):
        resumed, _ = solve(
            f"resume{step}",
            ranks=2,
            stop=6,
            extra=f"restart.path = {root}/alone/state_{step}\n",
        )
        if step == 3:
            full, _ = solve("full", stop=6)
        np.testing.assert_array_equal(resumed, full)
        assert [
            f.row
            for f in read_frames(root / f"resume{step}/fwh.xdmf")
            if f.segment_start
        ] == [0, step]
    reverse, _ = solve("reverse", stop=6, extra=f"restart.path = {root}/both/state_3\n")
    np.testing.assert_array_equal(reverse, full)
    solve("off", None, extra=save)
    solve("probes", None, 2, extra=probes)
    assert (root / "probes/probes.csv").read_bytes() == (
        root / "both/probes.csv"
    ).read_bytes()
    for step in (3, 4):
        for lev in range(level + 1):
            path = f"state_{step}/AA_{lev}/State.h5"
            with (
                open_archive(root / "off" / path) as a,
                open_archive(root / "alone" / path) as b,
            ):
                assert a["AA"][:].tobytes() == b["AA"][:].tobytes()
    if level:
        solve("cross", "4.1 6 6 8 9 9 1", 2, check=True, reject="invalid L1 support")
        # The snapped x=4 face reaches the fine patch. Moving the first
        # row down one cell keeps its center coarse but splits its stencil.
        solve(
            "aligned_cross",
            "2 6 6 3.9 9 9 1",
            2,
            check=True,
            reject="center outside selected level",
        )
        solve("covered", "2 3 6 3.9 9 9 1", 2, check=True, reject="invalid L0 support")
    else:
        solve("valid", check=True)
        solve("outside", "0.1 6 6 5 8 8 1", 2, check=True, reject="invalid L0 support")
        solve("zero", stop=0)
        solve("sparse", SPEC[:-1] + "2", extra=save)
        spaced, _ = solve(
            "stride", SPEC[:-1] + "2", 2, 6, f"restart.path = {root}/sparse/state_3\n"
        )
        np.testing.assert_array_equal(spaced, full[np.isin(full[:, 0], [2, 4, 6])])
    print(
        "PASS GPU restart L",
        level,
        hashlib.sha256(full.astype("<f8").tobytes()).hexdigest(),
        flush=True,
    )


def restrictions(args, root):
    uniform = (
        CORE["TGV"]
        .replace("case.type = tgv", "case.type = uniform")
        .replace(
            "initial.velocity_amplitude = 0.02",
            "initial.velocity = 0.02 0 0\ninitial.density = 1",
        )
    )
    base = CORE["BASE"].format(stop=2)
    empty = root / "empty"
    empty.mkdir()
    run(args.preprocess, empty, uniform.replace("size_cells = 8", "size_cells = 16"))
    log = run(args.solver, empty, base, 2, "2 2 2 4 4 4 1")
    assert "reads=0 " in log, log
    values = trace(empty)
    assert values.shape == (48, 15)
    error = np.max(np.abs(values[:, 10:] - [1, 0.02, 0, 0, 0]))
    assert error < 1e-8, error
    print(f"PASS constant empty owner error={error:.6g}", flush=True)
    stl = root / "sphere"
    shutil.copytree(ROOT / "Examples/RefinedSphere3D", stl)
    run(args.preprocess, stl, (stl / "preprocess.inputs").read_text())
    control = (stl / "run.inputs").read_text().split("plane.output")[0]
    for spec, reason in [
        ("2.2 4 4 5 7 7 1", ") sponge"),
        ("15.1 15.9 15.9 15.24 16.1 16.1 1", ") cut"),
        ("15.9 15.9 15.9 16.1 16.1 16.1 1", ") solid"),
    ]:
        run(args.solver, stl, control, 2, spec, True, reason)
        print("PASS rejected", reason, flush=True)
    assert not list(stl.glob("fwh.*"))


def geometry_contract(folder, build=None):
    binary = None
    if build and build.is_dir():
        with locked_build(build) as compile_targets:
            cache = build / "CMakeCache.txt"
            source = f"CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}"
            if cache.is_file() and source in cache.read_text().splitlines():
                binary = build / "lbm3d_p3_geometry"
                compile_targets([binary.name])
    if binary is None:
        # Installed or external executables do not own a local CMake tree.
        binary = folder / "geometry"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-I",
                ROOT / "Source/Sampling",
                ROOT / "Tests/FWH/P3Geometry.cpp",
                "-o",
                binary,
            ],
            check=True,
        )
    subprocess.run([binary], check=True, cwd=folder)
    print("PASS directed edge pairs, closure and invalid grid widths", flush=True)


def restart_four(args, root, level):
    """Only the continuation uses four devices. Compare both AA parities."""
    root.mkdir()
    run(args.preprocess, root, CORE["TGV"] + (CORE["PATCH"] if level else ""))

    def solve(name, ranks, stop, extra=""):
        work = root / name
        work.mkdir()
        (work / "package").symlink_to(root / "package")
        inputs = CORE["BASE"].format(stop=stop) + CORE["SAVE"].format(checkpoint=3)
        run(args.solver, work, inputs + extra, ranks, SPEC)
        return work

    reference = solve("reference", 2, 6)
    parent = solve("parent", 2, 4)

    def snapshot():
        return {
            p.name: hashlib.sha256(p.read_bytes()).digest()
            for p in parent.glob("fwh.h5*")
        }

    original = snapshot()
    for step in (3, 4):
        child = solve(f"child{step}", 4, 6, f"restart.path = {parent}/state_{step}\n")
        rows = trace(child)
        assert rows.shape == (6 * len(list(geometry(level))), 15)
        assert rows.tobytes() == trace(reference).tobytes()
        frames = list(read_frames(child / "fwh.xdmf"))
        assert [f.row for f in frames if f.segment_start] == [0, step]
        assert original == snapshot()
        for lev in range(level + 1):
            path = f"state_6/AA_{lev}/State.h5"
            with open_archive(reference / path) as a, open_archive(child / path) as b:
                assert a["AA"][:].tobytes() == b["AA"][:].tobytes()
        print(
            f"PASS L{level} 2->4 step={step} AA and surface",
            hashlib.sha256(rows.tobytes()).hexdigest(),
            flush=True,
        )


def les_restart(args, root):
    """Use the same read-only L0 TGV package for all three LES runs."""
    compare = runpy.run_path(str(ROOT / "Tests/Core/T75_checkpoint.py"))[
        "compare_checkpoints"
    ]
    base = (
        CORE["BASE"]
        .format(stop=4)
        .replace("turbulence.model = laminar", "turbulence.model = smagorinsky")
    )
    base += "turbulence.cs = 0.1\n" + CORE["SAVE"].format(checkpoint=3)

    def solve(name, spec, *, restart=None):
        folder = root / name
        folder.mkdir()
        (folder / "package").symlink_to(root / "package")
        config = base if restart is None else base + f"restart.path = {restart}\n"
        log = run(args.solver, folder, config, 1 if restart is None else 2, spec)
        if restart is not None:
            assert f"LBM_RESTART path={restart} step=3 driver=mpio" in log, log
        model = re.search(r"TURBULENCE model=smagorinsky cs=(\S+) wall=resolved", log)
        assert model and float(model[1]) == 0.1, log
        assert ("FWH_PLAN" in log) == bool(spec), log
        return folder

    full = solve("les_full", SPEC)
    off = solve("les_off", None)
    assert not list(off.glob("fwh.*"))
    for step in (3, 4):
        compare(full / f"state_{step}", off / f"state_{step}")
    child = solve("les_resume", SPEC, restart=full / "state_3")
    compare(full / "state_4", child / "state_4")
    rows = trace(full)
    expected = np.repeat([1, 2, 3, 4], len(list(geometry(0))))
    np.testing.assert_array_equal(rows[:, 0], expected)
    assert rows.tobytes() == trace(child).tobytes(), "LES restart changed FW-H rows"
    print("PASS LES FW-H on/off, 1->2 odd restart, exact AA and rows", len(rows))


def check_p3(args, root, prepared=None):
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        geometry_contract(Path(scratch), args.preprocess.parent)
        restrictions(args, Path(scratch))
    coarse = root / "0"
    validate(args, coarse, 0, prepared)
    les_restart(args, coarse)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        validate(args, Path(scratch) / "1", 1)
    if prepared is not None:
        prepared[args.preprocess, 1, (coarse / "case.inputs").read_text()] = coarse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", type=Path)
    parser.add_argument("--solver", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--restart-four",
        action="store_true",
        help="only the 2-to-4 GPU restart acceptance",
    )
    mode.add_argument("--les-restart", action="store_true", help="only L0 LES + FW-H")
    args = parser.parse_args()
    if not __debug__ or not args.preprocess or not args.solver:
        parser.error("use normal Python and provide both executables")
    args.preprocess = args.preprocess.resolve()
    args.solver = args.solver.resolve()
    with tempfile.TemporaryDirectory() as folder:
        if args.les_restart:
            run(args.preprocess, Path(folder), CORE["TGV"])
            les_restart(args, Path(folder))
            return
        if args.restart_four:
            for level in range(2):
                restart_four(args, Path(folder) / str(level), level)
            return
        check_p3(args, Path(folder))


if __name__ == "__main__":
    main()
