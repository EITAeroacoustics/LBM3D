"""Generate single periodic velocity and acoustic modes through the V25 writer."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_initial(file, shape, k, flow, delta):
    absolute = 0.0
    count = 0
    with h5py.File(file) as h:
        boxes = h["Boxes"][:].reshape(-1, 6)
        offsets = h["Index"][:].reshape(-1, 6)
        assert len(offsets) == len(boxes)
        for box, row in zip(boxes, offsets):
            lo, hi = box[:3], box[3:]
            n = int(np.prod(hi - lo + 1))
            assert int(row[3]) == n * 32 and int(row[2]) % 8 == 0
            start = int(row[2]) // 8
            f = h["Values"][start : start + 4 * n].reshape(4, n)
            xyz = np.indices(tuple(hi - lo + 1)).reshape(3, -1, order="F") + lo[:, None]
            v = flow[:, None] + delta[:, None] * np.cos(k @ xyz)
            absolute = max(absolute, np.max(abs(v - f)))
            count += n
    assert count == np.prod(shape) and absolute < 3e-14, (absolute, count)
    return absolute


def create(tool, d, shape, mode, u, nu, steps, ax, delta, stride, smag=False):
    d.mkdir()
    k = np.array(mode, dtype=float) * (2 * np.pi / np.asarray(shape))
    flow = np.array([1.0, *u])
    delta = np.array(delta, dtype=float)
    assert 0 < mode[ax] < shape[ax] / 2 and steps % stride == 0
    xyz = " ".join(map(str, shape))
    params = {
        "rho": 1,
        "ux": u[0],
        "uy": u[1],
        "uz": u[2],
        "kx": k[0],
        "ky": k[1],
        "kz": k[2],
        "dr": delta[0],
        "du": delta[1],
        "dv": delta[2],
        "dw": delta[3],
    }
    cfg = f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = {xyz}
geometry.is_periodic = 1 1 1
amr.n_cell = {xyz}
amr.max_level = 0
amr.blocking_factor = 2
amr.max_grid_size = 32
case.kind = uniform
case.boundary_x = periodic
case.boundary_y = periodic
case.boundary_z = periodic
case.outlet_rho = 1
sponge.x_max.thickness_cells = 0
sponge.x_max.maximum_strength = 0.15
package.path = {d}/package
amrex.the_arena_init_size = 0
"""
    cfg += "".join(f"case.{name} = {value:.17g}\n" for name, value in params.items())
    (d / "pre.inputs").write_text(cfg)
    with (d / "pre.log").open("x") as fp:
        subprocess.run(
            [tool, "pre.inputs"],
            cwd=d,
            stdout=fp,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    assert (d / "package/Complete").read_text().strip() == "LBM3D_CASE_V25"
    err = read_initial(d / "package/InitialMacros/Blocks.h5", shape, k, flow, delta)
    pts = np.ones((shape[ax], 3)) * 0.5
    pts[:, ax] += np.arange(shape[ax])
    np.savetxt(
        d / "points.csv", pts, header="x,y,z", comments="", fmt="%.1f", delimiter=","
    )
    extra = "turbulence.model = smagorinsky\nturbulence.cs = 0.16\n" if smag else ""
    (d / "solve.inputs").write_text(f"""package.directory = {d}/package
fluid.kinematic_viscosity = {nu}
{extra}run.max_steps = {steps}
log.metrics_interval_steps = 1
probe.groups = obs
probe.obs.points_file = {d}/points.csv
probe.obs.output_file = obs.csv
probe.obs.interpolation = cell
probe.obs.fields = density velocity_x velocity_y velocity_z
probe.obs.interval_steps = {stride}
""")
    info = {
        "name": d.name,
        "shape": shape,
        "mode": mode,
        "k": list(k),
        "u": u,
        "nu": nu,
        "steps": steps,
        "axis": ax,
        "delta": list(delta),
        "stride": stride,
        "smag": smag,
        "max_initial_error": float(err),
    }
    (d / "record.json").write_text(json.dumps(info, indent=2) + "\n")
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "pre.log")
    with (d / "package.sha256").open("x") as fp:
        for p in files:
            print(digest(p), p.relative_to(d), sep="  ", file=fp)
    print(d.name, shape, mode, "FP64", err, flush=True)


def cases():
    # Matched U, nu and density perturbation for a polynomial BGK control.
    yield (
        "poly2",
        (16, 16, 16),
        (1, 1, 5),
        [0.17, 0.0, 0.0],
        2.04e-5,
        896,
        2,
        [1.0e-5, 0, 0, 0],
        1,
    )
    # H6D counterexample in a 64-phase real lattice.
    d = np.array([1.0, 0.05, 0.18])
    yield (
        "triplet",
        (8, 32, 64),
        (1, 3, 15),
        list(0.17 * d / np.linalg.norm(d)),
        3e-6,
        65536,
        2,
        [0, 1.0e-5, 1.0e-5, -1.0e-5],
        16,
    )
    # Minimal transverse period-three instability of H6B in three-dimensional flow.
    yield (
        "phase3",
        (12, 12, 8),
        (4, 4, 0),
        list(0.17 * np.array([2, 2, 3]) / np.sqrt(17)),
        3e-6,
        131072,
        0,
        [0, 1.0e-5, 1.0e-5, 0],
        16,
    )
    for name, s, nu in [("mid", 0.1, 1.2e-5), ("edge", 0.17, 3e-6)]:
        for length in [16, 32]:
            # Propagation transverse to the mean flow, out of plane polarization.
            yield (
                name + "-yz" + str(length),
                (8, 32, 8),
                (0, 32 // length, 0),
                [s, 0.0, 0.0],
                nu,
                16384,
                1,
                [0, 0, 0, 0.0004],
                8,
            )
        yield (
            name + "-xy16",
            (32, 8, 8),
            (2, 0, 0),
            [s, 0.0, 0.0],
            nu,
            8192,
            0,
            [0, 0, 0.0004, 0],
            4,
        )
        # Resolve the forward and returning acoustic waves. Choose a moderately
        # viscous counterpart to measure decay above the mixed storage floor.
        for tag, v, amp, n in [("a", nu, 1.0e-5, 4096), ("b", 0.002, 5.0e-5, 2048)]:
            yield (
                name + "-sound" + tag,
                (32, 8, 8),
                (2, 0, 0),
                [s, 0.0, 0.0],
                v,
                n,
                0,
                [amp, amp / np.sqrt(3), 0.0, 0.0],
                1,
            )
    yield (
        "diagonal",
        (64, 32, 32),
        (2, 1, 1),
        [0.1 / np.sqrt(3)] * 3,
        1.2e-5,
        4096,
        0,
        [0, 0, 0.0002, -0.0002],
        4,
    )
    yield (
        "broadside",
        (64, 64, 32),
        (5, 4, 3),
        [0.09, -0.06, 0.045],
        1.2e-5,
        128,
        1,
        [2e-4, 7e-5, 9e-5, -1.0e-4],
        1,
        True,
    )
    # Smallest full integer lattice for this old growing mode at half speed.
    v = np.array([73 / 256, 57 / 192, 56 / 192])
    yield (
        "halfpeak",
        (256, 64, 24),
        (73, 19, 7),
        [0.05, 0, 0],
        6e-6,
        32768,
        1,
        [1.0e-5, *(1.0e-5 * v / np.linalg.norm(v) / np.sqrt(3))],
        8,
        True,
    )


if __name__ == "__main__":
    output = Path(sys.argv[2]).resolve()
    output.mkdir(exist_ok=True)
    for tag, *args in cases():
        if len(sys.argv) == 3 or tag in sys.argv[3:]:
            create(Path(sys.argv[1]).resolve(), output / tag, *args)
