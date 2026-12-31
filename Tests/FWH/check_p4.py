"""Single and double stationary STL checks against native centroid output."""

from pathlib import Path
import argparse
import subprocess
import sys
import tempfile
import shutil
from collections import Counter
import numpy as np
from check_p3 import archive_fixture, ROOT, CORE, run, read_frames


def native(path):
    with archive_fixture(path.with_suffix(".h5")) as h:
        points = list(map(tuple, h["points"][:].tolist()))
        conn = h["connectivity"][:].ravel().tolist()
        values = []
        i = 0
        for rho in h["rho"][:].ravel():
            kind, k = conn[i : i + 2]
            assert kind == 3
            values.append(
                (tuple(sorted(points[j] for j in conn[i + 2 : i + 2 + k])), rho)
            )
            i += k + 2
        assert i == len(conn)
        return values, len(values)


def volume(path):
    a = np.fromfile(path, offset=84, dtype="(3,)f4,(3,3)f4,u2")["f1"].astype(float)
    a -= a[0, 0].copy()
    return abs(np.linalg.det(a).sum()) / 6


def density_by_face(folder):
    rows, count = native(folder / "surface.xdmf")
    density = dict(rows)
    assert len(density) == count > 0, (folder, count, len(density))
    return density


def evaluate(w, case, rest, reference=None):
    oracle = density_by_face(w)
    if reference is not None:
        assert reference.keys() == oracle.keys(), "FW-H changed native faces"
        for face, rho in reference.items():
            assert oracle[face] == rho, (face, oracle[face], rho)
    f = list(read_frames(w / "fwh.xdmf"))[-1]
    errors = []
    assert set(f.fields) == ({"wall"} if case == "FixedSTL" else {"lower", "upper"})
    for key, s in f.surfaces.items():
        body = "body" if case == "FixedSTL" else key
        assert s["attributes"]["body_id"] == ("fixed_body" if body == "body" else body)
        g = s["geometry"]
        d = f.fields[key]
        c = g["centroid"]
        v = g["normal"] * g["area"].reshape(-1, 1)
        c = c - c.mean(axis=0)
        conn = g["connectivity"].ravel().tolist()
        points = list(map(tuple, g["coordinates"].tolist()))
        i = 0
        vectors = []
        for rho in d["density"]:
            kind, k = conn[i : i + 2]
            assert kind == 3
            loop = [points[j] for j in conn[i + 2 : i + 2 + k]]
            assert oracle.pop(tuple(sorted(loop))) == rho
            i += k + 2
            vectors.append(loop)
        assert i == len(conn)
        edges = Counter(
            (a, b) for loop in vectors for a, b in zip(loop, loop[1:] + loop[:1])
        )
        assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
        assert len({a for a, b in edges}) - len(edges) // 2 + len(vectors) == 2
        for size in set(map(len, vectors)):
            mask = np.array([len(a) == size for a in vectors])
            p = np.array([a for a in vectors if len(a) == size])
            p -= p[:, :1].copy()
            a = np.cross(p, np.roll(p, -1, axis=1)).sum(axis=1) / 2
            assert np.all((a * v[mask]).sum(axis=1) > 0)
        np.testing.assert_array_equal((d["density"] - 1) / 3, d["pressure_fluctuation"])
        if rest:
            for field in ["velocity", "pressure_fluctuation"]:
                np.testing.assert_allclose(d[field], 0, atol=1e-7)
        force = np.linalg.norm(v.sum(axis=0))
        moment = np.linalg.norm(np.cross(c, v).sum(axis=0))
        assert max(force, moment) < 1e-9
        err = np.max(abs(c.T @ v / volume(w / (body + ".stl")) - np.eye(3)))
        print(body, len(c), force, moment, err, flush=True)
        errors.append(err)
    assert not oracle
    if reference is not None:
        print("PASS native density with and without FW-H", len(reference))
    return errors[0]


def main(rest_check=None):
    ap = argparse.ArgumentParser()
    for name in ["solver", "preprocess"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--cpu", action="store_true", help="use an MPI/OpenMP solver")
    if rest_check is None:
        ap.add_argument(
            "--native-only",
            action="store_true",
            help="only compare dynamic FixedSTL with FW-H on and off",
        )
    if not __debug__:
        ap.error("enable assertions")
    args = ap.parse_args()
    exe = args.solver.resolve()
    coarse = None
    native_only = rest_check is None and args.native_only
    cases = [("FixedSTL", True), ("FixedSTL", False), ("Assembly", False)]
    if native_only:
        cases = [("FixedSTL", False)]
    for case, rest in cases:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / case
            shutil.copytree(ROOT / "Examples" / case, w)
            prep = (w / "preprocess.inputs").read_text()
            if rest:
                prep = prep.replace("subdivisions = 4", "subdivisions = 2").replace(
                    "0.02 0 0", "0 0 0"
                )
            run(args.preprocess.resolve(), w, prep, gpu=False)
            base = (w / "run.inputs").read_text()
            inp = base + "\nsurface_sampling.output = fwh\nsurface_sampling.interval_steps = 1\nsurface_sampling.wall.type = solid\n"
            if case == "Assembly":
                inp = inp.replace("surface_sampling.wall.type = solid", "surface_sampling.bodies = lower upper") + "surface.output = surface\n"
                for body, msg in [
                    ("lower", "duplicate surface_sampling body"),
                    ("missing", "unknown body"),
                ]:
                    run(
                        exe,
                        w,
                        inp.replace("lower upper", "lower " + body),
                        check=True,
                        reject=msg,
                        gpu=not args.cpu,
                    )
            if rest:
                inp = inp.replace("max_steps = 2", "max_steps = 10")
            save = CORE["SAVE"].format(checkpoint=10 if rest else 1)
            run(exe, w, inp + save, 2, gpu=not args.cpu)
            reference = None
            if case == "FixedSTL" and not rest:
                # Keep the same checkpoint schedule and MPI layout. Only FW-H changes.
                off = w / "native_only"
                off.mkdir()
                (off / "package").symlink_to(w / "package")
                log = run(exe, off, base + save, 2, gpu=not args.cpu)
                assert "FWH_PLAN" not in log and not list(off.glob("fwh.*")), log
                reference = density_by_face(off)
            error = evaluate(w, case, rest, reference)
            if native_only:
                return
            if rest:
                coarse = error
                if rest_check is not None:
                    rest_check(w)
                    print("PASS stationary wall integration")
                    return
            elif case == "FixedSTL":
                assert error < coarse
            else:
                subprocess.run(
                    [
                        sys.executable,
                        ROOT / "Postprocess/FWH/repair.py",
                        w / "state_1",
                        "--output",
                        w / "recover",
                    ],
                    check=True,
                )
                assert [f.step for f in read_frames(w / "recover.xdmf")] == [1]
                child = w / "restart"
                child.mkdir()
                (child / "package").symlink_to(w / "package")
                run(exe, child, inp + f"restart.path = {w}/state_1\n", gpu=not args.cpu)
                for a, b in zip(
                    read_frames(w / "fwh.xdmf"),
                    read_frames(child / "fwh.xdmf"),
                    strict=True,
                ):
                    assert a.step == b.step
                    for k in a.fields:
                        for field, x in a.fields[k].items():
                            np.testing.assert_array_equal(x, b.fields[k][field])
    print("PASS P4")


if __name__ == "__main__":
    main()
