"""Tiny V2 production workflow. Requires one or two local GPUs."""

from observer_csv import write_observers
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from check_geometry import check, surface
from check_sampling import nested, group, WRAPPER

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from read_fwh import Series, geometry  # noqa: E402


def configuration():
    text = nested(2)[0].replace("3 3 3", "1 5 5")
    for suffix, scale in [("", "cell"), ("_half", "half_cell")]:
        text += surface(
            "ball" + suffix,
            "sphere",
            center="4.33 7.63 7.69",
            radius=3.03,
            cut_scale=scale,
        )
        text += surface(
            "tube" + suffix,
            "cylinder",
            axis="z",
            center="4.33 7.63 7.69",
            radius=3.03,
            length=5.6,
            cut_scale=scale,
        )
        text += surface(
            "oval" + suffix,
            "implicit",
            expression='"9.1809-(x-4.33)^2-(y-7.63)^2-(z-7.69)^2"',
            cut_scale=scale,
        )
    return text + surface("fine", "box", lower_corner="5 5 5", upper_corner="7 7 7")


def inspect(path):
    with h5py.File(path / "Fwh/Geometry.h5") as package:
        check(package.attrs["layout_version"] == 3, "package version")
        faces = package["surfaces"]
        check(
            np.array_equal(
                faces["tube"].attrs["actual_caps"],
                faces["tube_half"].attrs["actual_caps"],
            ),
            "caps",
        )
        result = {}
        for name, f in faces.items():
            n = geometry(f, f.attrs["level"], f.attrs["first_surfel"], 2)
            offsets = f["support_offsets"][:]
            weights = f["support_weight"][:]
            levels = f["support_level"][:]
            points = (f["support_cell"][:] + 0.5) / np.exp2(
                levels[:, None].astype(float)
            )
            check(
                len(offsets) == n + 1
                and offsets[0] == 0
                and offsets[-1] == len(weights)
                and np.all((np.diff(offsets) >= 1) & (np.diff(offsets) <= 8)),
                "offsets",
            )
            matrix = np.column_stack((np.ones(len(points)), points))
            expected = np.column_stack((np.ones(n), f["centroid"][:]))
            error = np.max(
                np.abs(
                    np.add.reduceat(matrix * weights[:, None], offsets[:-1]) - expected
                )
            )
            check(error < 2e-12, (name, error))
            mixed = f["interpolation_type"][:].astype(bool)
            check(
                np.array_equal(
                    mixed,
                    np.minimum.reduceat(levels, offsets[:-1])
                    != np.maximum.reduceat(levels, offsets[:-1]),
                ),
                name,
            )
            for row in np.flatnonzero(mixed):
                part = slice(offsets[row], offsets[row + 1])
                if part.stop - part.start != 8:
                    continue
                delta = points[part] - expected[row, 1:]
                scale = 1 / np.linalg.norm(delta, axis=1)
                design = np.column_stack((np.ones(8), delta)) * scale[:, None]
                reference = np.linalg.pinv(design)[0] * scale
                check(
                    np.max(abs(reference - weights[part])) < 2e-12, (name, row, "WLS")
                )
            if name.startswith(("ball", "oval", "tube")):
                check(mixed.any() and set(f["level"][:]) == {0, 1}, name)
            result[name] = f.attrs["surface_id"]
            print(name, n, int(mixed.sum()), error, flush=True)
        return result


def exercise(folder, args):
    def run(exe, text, ranks=1, error=None):
        (folder / "input").write_text(text)
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if exe == args.solver:
            cmd += ["python3", str(WRAPPER)]
        p = subprocess.run(
            cmd + [str(exe.resolve()), "--config", "input"],
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=100,
        )
        check(
            p.returncode == 0 if not error else p.returncode != 0 and error in p.stdout,
            p.stdout[-2200:],
        )

    for n in (1, 2):
        run(args.preprocess, configuration().replace("unused", f"pkg{n}"), n)
    check(inspect(folder / "pkg1") == inspect(folder / "pkg2"), "partition identity")
    triple = nested(3)[0].replace("unused", "triple")
    triple += surface("bridge", "box", lower_corner="1 6 6", upper_corner="7 9 9")
    run(args.preprocess, triple, 2)
    with h5py.File(folder / "triple/Fwh/Geometry.h5") as f:
        bridge = f["surfaces/bridge"]
        geometry(bridge, 0, bridge.attrs["first_surfel"], 2)
        check(
            set(bridge["level"][:]) == {0, 1, 2} and bridge["area"][:].sum() == 90,
            "three-level seam",
        )
    controls = (
        group("g", "b1 ball tube oval fine", 1, start_step=0)
        .replace("batch_frames = 8", "batch_frames = 5")
        .replace("frames_per_file = 64", "frames_per_file = 3")
    )

    def solve(out, ranks, extra=""):
        run(
            args.solver,
            f"""package.directory = pkg2
fluid.kinematic_viscosity = 0.01
run.max_steps = 32
fwh.output_directory = {out}
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
            + controls
            + extra,
            ranks,
        )

    solve("parent", 1, "checkpoint.prefix = state\ncheckpoint.interval = 16\n")
    solve("child", args.ranks, "restart.path = state_16\nfwh.restart_mode = continue\n")
    solve("fresh", args.ranks, "restart.path = state_16\nfwh.restart_mode = new\n")
    first = Series(folder / "parent", "g")
    series = Series(folder / "child", "g")
    fresh = Series(folder / "fresh", "g")
    check(
        first.total == series.total == 33 and series.level == 0 and fresh.total == 16,
        "clock or authorization",
    )
    for name in series.spans:

        def order(item):
            with h5py.File(item.path / "geometry.h5") as f:
                return np.argsort(f["surfaces"][name]["surfel_id"][:])

        left, right = order(first), order(series)
        for a, b in zip(first.frames(name), series.frames(name), strict=True):
            check(
                a[:2] == b[:2] and np.array_equal(a[2][left], b[2][right]), (name, a[0])
            )
            check(np.allclose(a[2], [1, 0, 0, 0], atol=2e-12, rtol=0), name)
    write_observers(folder, "32 8 8")
    for domain, settings in [
        ("time", "eitfwh.derivative = central2"),
        ("frequency", "eitfwh.bins = 0 1"),
    ]:
        run(
            args.post,
            f"""post.module = eitfwh
input.directory = child
input.group = g
observer.file = observers.csv
eitfwh.domain = {domain}
output.file = {domain}.h5
{settings}
""",
            2,
        )
    with h5py.File(folder / "pkg1/Fwh/Geometry.h5", "r+") as f:
        weights = f["surfaces/ball/support_weight"]
        weights[0] *= 1.1
    run(
        args.solver,
        """package.directory = pkg1
fluid.kinematic_viscosity = 0.01
run.max_steps = 1
fwh.output_directory = damaged
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
        + controls,
        error="surface identity",
    )
    check(not (folder / "damaged/Complete").exists(), "corrupt plan published")
    print("PASS mixed surfaces, weights, partition, continuation, new and post")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as temp:
        exercise(Path(temp), args)
