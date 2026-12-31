"""Build three translated versions of the same periodic Re=1600 vortex."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


def verify(path, bx, by):
    """Independently check every macro and the coverage of the eight blocks."""
    seen = set()
    error = 0.0
    with h5py.File(path) as data:
        boxes = data["Boxes"][:].reshape(8, 6)
        for bounds, entry in zip(boxes, data["Index"][:].reshape(8, 6)):
            lo, hi = bounds[:3], bounds[3:]
            assert tuple(lo) not in seen and all(v in (0, 64) for v in lo)
            assert (hi == lo + 63).all()
            seen.add(tuple(lo))
            start, size = map(int, entry[2:4])
            assert start % 8 == 0 and size == 32 * 64**3
            buf = data["Values"][start // 8 : (start + size) // 8]
            measured = buf.reshape(4, -1)
            ijk = np.indices((64, 64, 64)).reshape(3, -1, order="F")
            x, y, z = (ijk + lo[:, None] + 0.5) * (2 * np.pi / 128)
            density = 1 + 3 * 0.04**2 / 16 * (np.cos(2 * x) + np.cos(2 * y)) * (
                2 + np.cos(2 * z)
            )
            vx = bx + 0.04 * np.sin(x) * np.cos(y) * np.cos(z)
            vy = by - 0.04 * np.cos(x) * np.sin(y) * np.cos(z)
            expected = np.array([density, vx, vy, np.zeros_like(x)])
            assert np.isfinite(measured).all()
            error = max(error, float(np.max(np.abs(measured - expected))))
    assert len(seen) == 8 and error < 1e-14
    return error


def generate(tool, folder, bx, by):
    folder.mkdir()
    (folder / "pre.inputs").write_text(
        f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = 6.283185307179586 6.283185307179586 6.283185307179586
geometry.is_periodic = 1 1 1
amr.n_cell = 128 128 128
amr.blocking_factor = 8
amr.max_grid_size = 64
amr.max_level = 0
case.kind = tgv
case.boost_x = {bx}
case.boost_y = {by}
tgv.U0 = 0.04
package.path = {folder}/package
amrex.the_arena_init_size = 0
"""
    )
    with (folder / "pre.log").open("x") as log:
        subprocess.run(
            [tool, "pre.inputs"],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    assert (folder / "package/Complete").read_text().strip() == "LBM3D_CASE_V25"
    error = verify(folder / "package/InitialMacros/Blocks.h5", bx, by)
    (folder / "solve.inputs").write_text(
        f"""package.directory = {folder}/package
fluid.kinematic_viscosity = 2.5e-05
run.max_steps = 5093
run.stop_simulation_time = 250
log.metrics_interval_steps = 1
log.resource_usage = 1
checkpoint.prefix = state
checkpoint.interval = 2500
"""
    )
    record = {
        "shift": [bx, by, 0],
        "max_initial_error": error,
        "speed": 0.04,
        "steps": 5093,
        "re": 1600,
        "nu": 2.5e-5,
        "shape": [128] * 3,
    }
    (folder / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "pre.log")
    with (folder / "package.sha256").open("x") as log:
        for f in files:
            print(
                hashlib.sha256(f.read_bytes()).hexdigest(),
                f.relative_to(folder),
                sep="  ",
                file=log,
            )
    print(folder.name, error)


if __name__ == "__main__":
    writer, root = (Path(arg).resolve() for arg in sys.argv[1:])
    root.mkdir(parents=True, exist_ok=True)
    for label, a, b in [("zero", 0.0, 0.0), ("x", 0.1, 0.0), ("xy", 0.08, 0.06)]:
        generate(writer, root / ("boost-" + label), a, b)
