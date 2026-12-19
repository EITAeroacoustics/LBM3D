"""Two-rank real EB2 flow, frame transformation and archive-prefix checks."""

import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from rotors import blade
from verify import close, geometry, moving_surfaces, read_frames

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_p3 import archive_fixture, run  # noqa: E402


def check(root, prep, solver, owner):
    blade(root / "body.stl", 24, thick=True)
    run(prep, root, (HERE / "region.inputs").read_text())

    def solve(label, mode, ranks=1, restart=False, reject=None):
        folder = root / label
        folder.mkdir()
        (folder / "package").symlink_to(root / "package")
        fixed = mode == "fixed"
        text = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 4
surface_sampling.output = fwh
surface_sampling.interval_steps = 1
"""
        if label == "parent":
            text += "surface_sampling.rotor_2.body = rotor_2\n"
        else:
            text += (
                "surface_sampling.bodies = " + ("solid" if fixed else "rotor_2") + "\n"
            )
        if label == "parent":
            text += "checkpoint.prefix = state\ncheckpoint.interval = 2\ncheckpoint.hdf5_driver = subfiling\n"
        if restart:
            text += f"restart.path = {root}/parent/state_2\n"
        os.environ["C3_FRAME"] = mode
        log = run(solver if fixed else owner, folder, text, ranks, reject=reject)
        if reject:
            assert not list(folder.glob("fwh*"))
            print("PASS rejected", label, flush=True)
            return
        assert "FWH_FINISH" in log
        frames = list(read_frames(folder / "fwh.xdmf"))
        assert [f.step for f in frames] == [1, 2, 3, 4]
        assert [f.step for f in frames if f.segment_start] == (
            [1, 3] if restart else [1]
        )
        print("PASS", label, flush=True)
        return frames

    parent = solve("parent", "relative")
    raw = solve("raw", "fixed")
    absolute = solve("absolute", "absolute")

    # Damage a valid, but unauthorized, old tail. A restart at step 2
    # must reconstruct the tail rather than read or inherit it.
    def disturb(row):
        with archive_fixture(root / "parent/fwh.h5", "r+") as h:
            v = h[f"Surfaces/rotor_2/Fields/{row:08d}/velocity"]
            v[0, 0] += 0.125

    disturb(3)
    child = solve("restart", "relative", 2, True)
    peak = 0.0
    for a, b, c, d in zip(parent, raw, absolute, child, strict=True):
        assert a.integrity == d.integrity == "P5_ROWS_1" and a.time == a.step * 2
        g = a.surfaces["rotor_2"]["geometry"]
        if not a.row:
            geometry(g)
        for k, value in g.items():
            for f, name in ((b, "solid"), (c, "rotor_2"), (d, "rotor_2")):
                np.testing.assert_array_equal(value, f.surfaces[name]["geometry"][k])
        for k, value in a.fields["rotor_2"].items():
            np.testing.assert_array_equal(value, d.fields["rotor_2"][k])
            np.testing.assert_array_equal(b.fields["solid"][k], c.fields["rotor_2"][k])
            if k != "velocity":
                np.testing.assert_array_equal(value, b.fields["solid"][k])
        field = a.fields["rotor_2"]
        close(field["pressure_fluctuation"], (field["density"] - 1.0) / 3.0, 0)
        theta = math.pi / 8 + 0.001 * a.time
        delta = g["centroid"] - np.array([32.0, 24.0, 24.0])
        omega = np.array([0.001, 0.0, 0.0])
        rot = np.array(
            [
                [1, 0, 0],
                [0, math.cos(theta), -math.sin(theta)],
                [0, math.sin(theta), math.cos(theta)],
            ]
        )
        expected = (b.fields["solid"]["velocity"] + np.cross(omega, delta)) @ rot.T
        live = dict(moving_surfaces(a))["rotor_2"]
        close(live.centroid, delta @ rot.T + [32.0, 24.0, 24.0])
        close(live.normal, g["normal"] @ rot.T)
        close(live.wall_velocity, np.cross(omega, delta @ rot.T))
        peak = max(peak, close(field["velocity"], expected))
    print("PASS panels", len(delta), "max velocity error", peak, flush=True)
    for mode in ("changed", "absolute"):
        solve(
            "wrong_" + mode,
            mode,
            restart=True,
            reject="incompatible checkpoint authorization",
        )
    disturb(0)
    solve("damaged_prefix", "relative", 2, restart=True, reject="checksum mismatch")
    for mode in ("unknown", "mismatch"):
        solve(mode, mode, reject="incompatible hierarchy geometry or velocity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("preprocess", "solver", "owner"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        check(
            Path(tmp),
            args.preprocess.resolve(),
            args.solver.resolve(),
            args.owner.resolve(),
        )
