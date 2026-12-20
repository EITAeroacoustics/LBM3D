"""Exercise LES, centered planar WMLES, XDMF and FW-H in one short run."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

from check_p3 import CORE, ROOT, open_archive, options, read_frames, run

sys.path.insert(0, str(ROOT / "Tests/Core"))
from T75_checkpoint import compare_checkpoints  # noqa: E402


CHANNEL = """case.type = channel_wmles
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = 6 2 3
grid.cell_counts = 48 16 24
grid.max_block_size_cells = 8
grid.blocking_factors = 8 8 8
initial.centerline_velocity = 0.06
initial.profile_exponent = 0.15
initial.streak_amplitude = 0.009
initial.roll_amplitude = 0.009
initial.phase_modulation = 0.45
initial.asymmetric_amplitude = 0.002
initial.box_mode_amplitude = 0.001
force.density_x = 0.000016
boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = no_slip_wall
boundary.y_max.type = no_slip_wall
boundary.z_min.type = periodic
boundary.z_max.type = periodic
"""
FLOW = """package.directory = package
fluid.kinematic_viscosity = 0.01
turbulence.model = smagorinsky
turbulence.cs = 0.1
turbulence.filter_width_ratio = 1.1
wall.model = spalding
wall.reflection = shifted_centered
wall.sample_layer = 3
wall.kappa = 0.41
wall.intercept = 5.2
run.max_steps = 5
"""
OUTPUT = """log.wall_interval_steps = 1
log.planar_profile_interval_steps = 1
plane.output = section
plane.axis = y
plane.cell_index = 3
volume.output = volume
"""


def check(preprocess, solver, root):
    run(preprocess, root, CHANNEL)
    save = CORE["SAVE"].format(checkpoint=3)
    sample = options("2.75 0.75 1.25 3.25 1.25 1.75 1")

    def job(name, cfg, *, restart=None, ranks=1, reject=None):
        folder = root / name
        folder.mkdir()
        (folder / "package").symlink_to(root / "package")
        if restart:
            cfg += f"restart.path = {root / restart}\n"
        log = run(solver, folder, cfg, ranks, check=bool(reject), reject=reject)
        if reject:
            assert not list(folder.glob("fwh.*"))
            return
        if OUTPUT in cfg:
            assert "PLANAR_WALL_ACTUAL " in log and "PLANAR_PROFILE " in log, log
            for field in ("section", "volume"):
                assert (folder / f"{field}.xdmf").stat().st_size
                with open_archive(folder / f"{field}.h5") as data:
                    assert len(data)
        return folder

    # The molecular path has the same populations at Cs=0, but its restart
    # identity must remain distinct from an explicitly selected LES.
    default = FLOW.split("turbulence.model")[0] + "run.max_steps = 5\n" + save
    zero = default + "turbulence.model = smagorinsky\nturbulence.cs = 0\n"
    laminar = job("default", default)
    disabled = job("zero", zero)
    compare_checkpoints(laminar / "state_5", disabled / "state_5")
    job(
        "zero_restart",
        default,
        restart="zero/state_3",
        reject="Incompatible or incomplete checkpoint",
    )
    default_reflection = FLOW.replace("wall.reflection = shifted_centered\n", "") + save
    implicit = job("default_reflection", default_reflection)
    explicit = job(
        "explicit", default_reflection + "wall.reflection = same_cell\n", restart="default_reflection/state_3"
    )
    compare_checkpoints(implicit / "state_5", explicit / "state_5")
    assert b"reflection=same_cell_v1" in (implicit / "state_3/Header").read_bytes()
    print(
        "PASS default vs zero Cs, distinct identity and same_cell restart", flush=True
    )

    plain = job("plain", FLOW + save)
    joint = FLOW + sample + OUTPUT + save
    full = job("full", joint)
    resume = job("resume", joint, restart="full/state_3", ranks=2)
    compare_checkpoints(plain / "state_5", full / "state_5")
    compare_checkpoints(full / "state_5", resume / "state_5")
    direct = list(read_frames(full / "fwh.xdmf"))
    replay = list(read_frames(resume / "fwh.xdmf"))
    assert [frame.step for frame in direct] == [1, 2, 3, 4, 5]
    for a, b in zip(direct, replay, strict=True):
        assert a.step == b.step
        for key, array in a.fields["envelope"].items():
            np.testing.assert_array_equal(array, b.fields["envelope"][key])

    for name, old, new in (
        ("reflection", "shifted_centered", "same_cell"),
        ("width", "ratio = 1.1", "ratio = 1"),
        ("kappa", "kappa = 0.41", "kappa = 0.4"),
        ("intercept", "intercept = 5.2", "intercept = 5.5"),
        ("layer", "layer = 3", "layer = 2"),
    ):
        job(
            name,
            joint.replace(old, new),
            restart="full/state_3",
            reject="Incompatible or incomplete checkpoint",
        )
    job("missing", FLOW, restart="full/state_3", reject="requires surface_sampling")
    job(
        "unexpected",
        joint,
        restart="plain/state_3",
        reject="missing checkpoint authorization",
    )
    print(
        "PASS planar LES: identical AA, FW-H restart 1->2, XDMF, model and extension checks"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("--solver", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        check(args.preprocess.resolve(), args.solver.resolve(), Path(tmp))
