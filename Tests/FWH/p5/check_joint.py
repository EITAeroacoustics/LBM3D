"""Create independent V25 blades and read current even-step joint checkpoints."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from rotors import blade
from verify import close, geometry, moving_surfaces, read_frames, same

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix, selected_devices  # noqa: E402


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_p3 import archive_fixture, run  # noqa: E402


def launch(folder, binary, tag, mode, ranks=1, *, cpu=False):
    env = os.environ.copy()
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("LBM_GPU_MAP", None)
        env.setdefault("OMP_NUM_THREADS", "1")
    else:
        selected_devices(env, ranks)
    prefix, env = launch_prefix(env, ranks, gpu=not cpu, unbound=True)
    cmd = [*prefix, binary, tag, mode]
    # This fixture initializes AMReX without the production input session.
    env.setdefault("AMREX_THE_ARENA_INIT_SIZE", "0")
    return subprocess.run(
        cmd,
        cwd=folder,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=60,
    )


def sample(folder, binary, tag, mode, ranks=1, reject=None, *, cpu=False):
    proc = launch(folder, binary, tag, mode, ranks, cpu=cpu)
    if reject:
        assert proc.returncode and reject in proc.stdout, proc.stdout
        assert not list(folder.glob(tag + "*")), list(folder.glob(tag + "*"))
        print("PASS reject", mode, reject, flush=True)
        return None
    assert not proc.returncode, proc.stdout
    for line in proc.stdout.splitlines():
        if line.startswith(("FWH_SOLID", "FWH_FINISH", "FWH_SERIES")):
            print(line, flush=True)
    result = list(read_frames(folder / (tag + ".xdmf")))
    assert [f.step for f in result] == [2, 4]
    assert [f.step for f in result if f.segment_start] == (
        [2, 4] if mode == "resume" else [2]
    )
    return result


def verify(frames, raw, ids):
    peak = 0.0
    for f, reference in zip(frames, raw, strict=True):
        assert f.time == f.step and f.integrity == "P5_ROWS_1"
        assert set(f.fields) == {"rotor_" + str(i) for i in ids}
        for name, live in moving_surfaces(f):
            rid = int(name.split("_")[1])
            speed, initial, y = {2: (0.001, 0.0625, 24.0), 7: (-0.0015, 0.125, 72.0)}[
                rid
            ]
            angle = math.tau * initial + speed * f.step
            g = f.surfaces[name]["geometry"]
            assert len(g["area"]) == 2626
            if not f.row:
                geometry(g)
            center = np.array([32.0, y, 24.0])
            d = g["centroid"] - center
            assert np.max(np.linalg.norm(d[:, 1:], axis=1)) < 18.25
            v = reference.fields[name]["velocity"].copy()
            # Independent check: apply the affine correction AFTER fitting.
            t = math.tan((speed + math.asin(speed)) / 2)
            b = t * speed - (1 - math.cos(math.asin(speed)))
            v[:, 1:] = np.linalg.solve([[1, -t], [t, 1]], (v[:, 1:] + b * d[:, 1:]).T).T
            rot = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(angle), -math.sin(angle)],
                    [0.0, math.sin(angle), math.cos(angle)],
                ]
            )
            wall = np.cross([speed, 0.0, 0.0], d @ rot.T)
            close(live.centroid, center + d @ rot.T)
            close(live.normal, g["normal"] @ rot.T)
            close(live.wall_velocity, wall)
            peak = max(peak, close(live.velocity, v @ rot.T + wall))
            field = f.fields[name]
            close(field["density"], reference.fields[name]["density"], 0)
            close(field["pressure_fluctuation"], (field["density"] - 1.0) / 3.0, 0)
            assert np.ptp(field["density"]) > 0.001
        if len(ids) == 2:
            assert (
                np.max(
                    np.abs(
                        f.fields["rotor_2"]["density"] - f.fields["rotor_7"]["density"]
                    )
                )
                > 1e-4
            )
    print("PASS physical", ids, "peak absolute velocity error", peak, flush=True)


def prepare(root, preprocess):
    """Share the same V25 blade for the single and dual declarations."""
    template = Path(__file__).with_name("region.inputs").read_text()
    for rid, y in ((2, 24), (7, 72)):
        folder = root / str(rid)
        folder.mkdir()
        blade(folder / "body.stl", y)
        text = (
            template.replace("0 -8 -8", "0 0 0")
            .replace("64 56 56", "64 96 48")
            .replace("32 32 32", "32 48 24")
            .replace("16 8 8", f"16 {y - 16} 8")
            .replace("48 40 40", f"48 {y + 16} 40")
        )
        run(preprocess, folder, text, gpu=False)
    for name, ids in (("single", (7,)), ("dual", (2, 7))):
        directory = root / name / "package"
        directory.mkdir(parents=True)
        for rid in ids:
            (directory / str(rid)).symlink_to(root / str(rid) / "package")


def check(source, binary, dual, first=1, *, cpu=False):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "package").symlink_to(source / "package")

        def read(*args):
            return sample(folder, binary, *args, cpu=cpu)

        seed = launch(folder, binary, "seed", "live-seed", first, cpu=cpu)
        assert seed.returncode == 0, seed.stdout
        parent = read("parent", "parent", first)
        if first == 1:
            raw = read("reference", "raw")
            verify(parent, raw, [2, 7] if dual else [7])
        if not dual:
            return parent
        if first == 1:
            same(parent, read("parallel", "full", 2))
            print("PASS partition 1/2 bitwise")

        def disturb(row):
            with archive_fixture(folder / "parent.h5", "r+") as h:
                v = h[f"Surfaces/rotor_7/Fields/{row:08d}/velocity"]
                v[0, 0] += 0.125

        disturb(1)
        child = read("resumed", "resume", first * 2)
        same(parent, child)
        print(
            f"PASS {first}->{first * 2} joint restart, reversed declaration and damaged old tail",
            flush=True,
        )
        if first > 1:
            return child
        for mode, msg in [
            ("manifest", "authorization mismatch"),
            ("rotor", "authorization mismatch"),
            ("support", "support leaves active region"),
            ("background", "authorization mismatch"),
            ("stale", "authorization mismatch"),
            ("broken", "authorization mismatch"),
            ("alias", "aliased"),
            ("overlap", "aliased region fields"),
            ("swap", "layout mismatch"),
            ("wrong", "field identity"),
            ("clock", "inconsistent clock"),
            ("phase", "inconsistent clock"),
            ("missing", "incomplete state"),
            ("frame", "frame or layout mismatch"),
        ]:
            read("bad", mode, 2 if mode == "phase" else 1, msg)
        disturb(0)
        read("bad", "resume", 2, "checksum mismatch")
        return parent


def exercise(root, binary, four, *, cpu=False):
    one = check(root / "single", binary, False, cpu=cpu)
    both = check(root / "dual", binary, True, cpu=cpu)
    for a, b in zip(one, both, strict=True):
        for key, value in a.fields["rotor_7"].items():
            np.testing.assert_array_equal(value, b.fields["rotor_7"][key])
    print("PASS unchanged rotor 7 in single and dual short runs")

    if four:
        same(both, check(root / "dual", binary, True, first=2, cpu=cpu))
        print("PASS 1/2/4 split and restart bitwise")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("owner", "preprocess"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--four", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepare(root, args.preprocess.resolve())
        exercise(root, args.owner.resolve(), args.four, cpu=args.cpu)
