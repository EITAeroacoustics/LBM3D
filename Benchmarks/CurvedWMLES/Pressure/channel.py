"""Generate one exact channel fixture in a fresh folder. Run preprocessor separately."""

import argparse
from itertools import product
from pathlib import Path

# shape, speed, transverse indices (period 96), steps, probe interval
CASES = {
    "pulse16": ((16, 8, 8), 0.1, 0, 0, 8192, 1),
    "diag": ((32, 48, 48), 0.1, 2, 4, 48, 1),
    "quiet": ((32, 48, 8), 0.1, 0, 0, 2048, 4),
    "low": ((32, 48, 8), 0.1, 2, 0, 45056, 4),
    "longlow": ((32, 48, 8), 0.1, 2, 0, 262144, 4),
    "half": ((32, 48, 8), 0.05, 2, 0, 98304, 4),
    "m32": ((192, 96, 96), 0.1, 32, 2, 4096, 1),
    "m33": ((192, 96, 96), 0.05, 33, 2, 4096, 1),
    "m04": ((192, 8, 24), 0.1, 0, 4, 220000, 11),
    "m4844": ((192, 8, 24), 0.05, 48, 44, 176000, 11),
}


def make(name, root):
    root = root.resolve()
    root.mkdir()
    shape, u, ky, kz, n, sample = CASES[name]
    nx, ny, nz = shape
    h = 2 if nx == 192 else 1
    center = {16: 13, 32: 26, 192: 181}[nx]
    if nx == 16:
        points = product((0, 1, 2, 7, 10, 13, 14, 15), [0], [0])
    elif name == "diag":
        t = (0, 1, 23, 24, 31, 32, 47)
        points = product((0, 29, 30, 31), t, t)
    elif nx == 32:
        points = product((0, 1, 15, 26, 29, 30, 31), (0, 12, 24, 36), [0])
    elif ny == 8:
        points = product((30, 96, 174, 190, 191), [0], range(nz))
    else:
        points = (
            (i, j, k)
            for i in (2, 96, 181, 186, 187, 189, 190, 191)
            for j, k in ((0, 0), (1, 0), (0, 1), (0, 12))
        )
    with (root / "points.csv").open("w") as f:
        print("x,y,z", file=f)
        for p in points:
            print(*(f"{h * (i + 0.5):g}" for i in p), sep=",", file=f)
    (root / "pre.inputs").write_text(f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = {nx * h} {ny * h} {nz * h}
geometry.is_periodic = 0 1 1
amr.n_cell = {nx} {ny} {nz}
amr.max_level = 0
amr.blocking_factor = 2
amr.max_grid_size = 32
case.kind = uniform
case.rho = 1
case.ux = {u}
case.uy = 0
case.uz = 0
case.boundary_x = inlet_outlet
case.boundary_y = periodic
case.boundary_z = periodic
case.outlet_rho = 1
case.pulse_y = {ky}
case.pulse_z = {kz}
case.pulse_center = {center}
case.pulse_width = {0.1 if nx == 16 else 2.0}
case.pulse_amplitude = {0 if name == "quiet" else 1.0e-5}
case.pulse_carrier = 0
sponge.x_max.thickness_cells = 0
sponge.x_max.maximum_strength = 0.15
package.path = {root}/package
amrex.the_arena_init_size = 0
""")
    (root / "solve.inputs").write_text(
        f"""package.directory = {root}/package
fluid.kinematic_viscosity = {u * h * 0.00006}
turbulence.model = smagorinsky
turbulence.cs = 0.16
run.max_steps = {n}
log.metrics_interval_steps = 1
log.open_mass_balance = 1
probe.groups = obs
probe.obs.points_file = {root}/points.csv
probe.obs.output_file = obs.csv
probe.obs.interpolation = cell
probe.obs.fields = density velocity_x velocity_y velocity_z
probe.obs.interval_steps = {sample}
"""
        + (
            "checkpoint.prefix = snap\ncheckpoint.interval = 47\n"
            if name == "diag"
            else ""
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    make(args.case, args.directory)
