"""Fixed STL, independent geometry and flow refinement, pressure vs IBM."""

import argparse
import hashlib
from itertools import product
from pathlib import Path
import shutil
import sys
import tempfile
import json
import re
import numpy as np
from check_p3 import archive_fixture, ROOT, run, read_frames
from check_p4 import volume, native

sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from sphere_test_common import parse_vector  # noqa: E402


FLOW = ((2, 8), (3, 4), (4, 2))
CUT = ((3, 2), (3, 4), (3, 8))
CASES = tuple(dict.fromkeys(FLOW + CUT))


def prepare(folder, pre, level, split):
    shutil.copytree(ROOT / "Examples/FixedSTL", folder)
    path = folder / "layout.txt"
    header, _, *blocks = path.read_text().splitlines()
    blocks = [x for x in blocks if int(x.split()[0]) <= level]
    if level == 4:
        for lo in product(range(232, 280, 16), repeat=3):
            blocks.append("4 " + " ".join(map(str, (*lo, *(i + 16 for i in lo)))))
    path.write_text("\n".join([header, f"{level + 1} {len(blocks)}", *blocks]) + "\n")
    prep = (
        (folder / "preprocess.inputs")
        .read_text()
        .replace("subdivisions = 4", f"subdivisions = {split}")
    )
    run(pre, folder, prep)


CONTROL = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 2
surface_sampling.wall.type = solid
surface_sampling.interval_steps = 1
surface_sampling.output = fwh
"""


def solve(folder, binary, real):
    w = folder / ("real" if real else "smooth")
    w.mkdir()
    (w / "package").symlink_to(folder / "package")
    extra = (
        "loads.interval_steps = 1\nsurface.output = surface\nvolume.output = volume\n"
        if real
        else ""
    )
    log = run(binary, w, CONTROL + extra, 2)
    (w / "solve.log").write_text(log)


def geometry(g, folder, density):
    """Use only the directed vertex loops to reconstruct area, normal and center."""
    from collections import Counter

    points = g["coordinates"]
    stream = g["connectivity"]
    n = len(g["area"])
    oracle = dict(native(folder / "real/surface.xdmf")[0])
    assert len(oracle) == n
    edges = Counter()
    loops = {}
    cursor = 0
    for i in range(n):
        kind, size = map(int, stream[cursor : cursor + 2])
        assert kind == 3
        loop = points[stream[cursor + 2 : cursor + 2 + size]]
        cursor += 2 + size
        vertices = list(map(tuple, loop.tolist()))
        assert oracle.pop(tuple(sorted(vertices))) == density[i]
        edges.update(zip(vertices, vertices[1:] + vertices[:1]))
        loops.setdefault(size, []).append((i, loop))
    assert not oracle and cursor == len(stream)
    assert all(v == 1 and edges[b, a] == 1 for (a, b), v in edges.items())
    assert len({a for a, b in edges}) - len(edges) // 2 + n == 2
    vectors = np.empty((n, 3))
    centers = np.empty_like(vectors)
    for rows in loops.values():
        ids, faces = zip(*rows)
        p = np.asarray(faces, dtype=np.longdouble)
        # Closed contour integral of r x dr, invariant to the choice of pole.
        local = p - p[:, :1]
        av = np.cross(local, np.roll(local, -1, axis=1)).sum(axis=1) / 2
        pole = p.mean(axis=1, keepdims=True)
        left = p - pole
        right = np.roll(left, -1, axis=1)
        w = (np.cross(left, right) * av[:, None]).sum(axis=2)
        c = pole[:, 0] + np.sum(w[:, :, None] * (left + right), axis=1) / (
            3 * w.sum(axis=1)[:, None]
        )
        vectors[list(ids)] = av
        centers[list(ids)] = c
    area = np.linalg.norm(vectors, axis=1)
    normal = vectors / area[:, None]
    assert np.all(((centers - 16) * normal).sum(axis=1) > 0)
    force = np.linalg.norm((g["normal"] * g["area"][:, None]).sum(axis=0))
    torque = np.linalg.norm(
        np.cross(g["centroid"] - 16, g["normal"] * g["area"][:, None]).sum(axis=0)
    )
    tensor = (g["centroid"] - 16).T @ (g["normal"] * g["area"][:, None])
    error = np.max(abs(tensor / volume(folder / "body.stl") - np.eye(3)))
    report = dict(
        facets=n,
        area=area.sum(),
        linear=error,
        force=force,
        torque=torque,
        normal_max=np.linalg.norm(normal - g["normal"], axis=1).max(),
        area_rel_max=np.max(abs(g["area"] / area - 1)),
        center_max=np.max(abs(centers - g["centroid"])),
    )
    return centers, normal, area, report


def fields(frame):
    f = frame.fields["wall"]
    return np.column_stack([f["density"], f["velocity"], f["pressure_fluctuation"]])


def smooth(folder, c, area, g):
    report = {}
    frames = list(read_frames(folder / "smooth/fwh.xdmf"))
    assert [x.step for x in frames] == [1, 2]
    for k in g:
        np.testing.assert_array_equal(frames[0].surfaces["wall"]["geometry"][k], g[k])
    for frame in frames:
        x, y, z = (c - 16).T
        q = (frame.step - 1) * (x**2 + 2 * y**2 + 3 * z**2)
        dp = 0.001 * (x - 2 * y + 3 * z + q)
        expected = np.column_stack(
            [
                1 + 3 * dp,
                0.02 + 0.002 * (2 * x + y - z + q),
                -0.01 + 0.001 * (x + 2 * y + z - 2 * q),
                0.005 + 0.001 * (x - y + 2 * z + 3 * q),
                dp,
            ]
        )
        diff = fields(frame) - expected
        if frame.step == 1:
            report["affine_max"] = abs(diff).max(axis=0).tolist()
        else:
            report["quadratic_rms"] = np.sqrt(
                np.average(diff**2, axis=0, weights=area)
            ).tolist()
    return report


def production_check(folder, level, frame, c, normal):
    """Independent weighted SVD on supporting planes of a convex specimen."""
    import xml.etree.ElementTree as ET

    w = folder / "real"
    times = {float(e.attrib["Value"]) for e in ET.parse(w / "volume.xdmf").iter("Time")}
    assert times == {frame.time}
    h = 2.0**-level
    cells = {}
    with archive_fixture(w / "volume.h5") as file:
        for grid in file.values():
            if int(grid.attrs["level"]) != level:
                continue
            assert grid.attrs["spacing_0"] == h
            lo = np.array([grid.attrs[f"lower_{d}"] for d in range(3)]).ravel()
            rho = grid["rho"][:]
            v = grid["velocity"][:]
            for z, y, x in np.argwhere(grid["cell_kind"][:] == 3):
                cells[tuple(lo + (x, y, z))] = (rho[z, y, x], *v[z, y, x])
    # A whole surface behind the local plane guarantees unobstructed rays
    # toward the strict outer half-space. No selection based on field errors.
    points = frame.surfaces["wall"]["geometry"]["coordinates"] - 16
    offsets = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    expected = []
    chosen = []
    for i in np.linspace(0, len(c) - 1, min(len(c), 1024), dtype=int):
        pos = c[i] / h
        if min(abs(pos - pos.round())) < 1e-9:
            continue
        n = normal[i]
        if (points @ n).max() - (c[i] - 16) @ n > 1e-12:
            continue
        indices = np.floor(pos).astype(int) + offsets
        delta = indices + 0.5 - pos
        projection = delta @ n
        if np.any(abs(projection - 1e-10) < 1e-11):
            continue
        keep = np.array([tuple(k) in cells for k in indices]) & (projection > 1e-10)
        dr = delta[keep]
        rhs = np.array([cells[tuple(k)] for k in indices[keep]])
        scale = (1 + (dr * dr).sum(axis=1)) ** -0.5
        matrix = np.column_stack((np.ones(len(dr)), dr))
        fit, _, rank, _ = np.linalg.lstsq(
            matrix * scale[:, None], rhs * scale[:, None], rcond=None
        )
        assert rank == 4
        chosen.append(i)
        expected.append([*fit[0], (fit[0, 0] - 1) / 3])
        if len(chosen) == 96:
            break
    assert len(chosen) >= 32, (level, len(chosen))
    values = fields(frame)[chosen]
    assert np.all(np.ptp(values, axis=0) > 1e-8)
    return dict(
        count=len(chosen),
        max_abs=np.max(abs(values - expected), axis=0).tolist(),
        velocity_max=np.max(abs(values[:, 1:4]), axis=0).tolist(),
    )


def loads(folder, frames):
    text = (folder / "real/solve.log").read_text()
    m = re.search(r"LBM_IBM_MOMENT_CENTER x=(\S+) y=(\S+) z=(\S+)", text)
    center = np.asarray(m.groups(), float)
    ibm = re.findall(r"LBM_IBM_LOAD step=(\d+) force=(\S+) torque=(\S+)", text)
    rows = []
    for frame, (step, force, torque) in zip(frames, ibm, strict=True):
        assert int(step) == frame.step == frame.time
        g = frame.surfaces["wall"]["geometry"]
        p = frame.fields["wall"]["pressure_fluctuation"]
        traction = -g["normal"] * (p * g["area"])[:, None]
        f = traction.sum(axis=0)
        t = np.cross(g["centroid"] - center, traction).sum(axis=0)
        other = np.asarray(parse_vector(force) + parse_vector(torque))
        assert (
            other.shape == (6,)
            and np.isfinite(other).all()
            and f[0] > 0
            and other[0] > 0
        )
        rows.append(dict(step=frame.step, pressure=[*f, *t], ibm=other.tolist()))
    return dict(center=center.tolist(), samples=rows)


def evaluate(folder, level, split):
    frames = list(read_frames(folder / "real/fwh.xdmf"))
    assert [x.step for x in frames] == [1, 2]
    frame = frames[-1]
    g = frame.surfaces["wall"]["geometry"]
    c, n, a, geo = geometry(g, folder, frame.fields["wall"]["density"])
    result = dict(level=level, split=split, geometry=geo, loads=loads(folder, frames))
    result["real"] = production_check(folder, level, frame, c, n)
    if (level, split) in FLOW:
        order = g["subcell_id"].argsort()
        digest = hashlib.sha256()
        for key in ("subcell_id", "centroid", "normal", "area"):
            digest.update(g[key][order].tobytes())
        result["geometry_digest"] = digest.hexdigest()
        result["manufactured"] = smooth(folder, c, a, g)
    return result


def acceptance(records):
    for case in CASES:
        r = records[case]
        a = r["geometry"]
        assert (
            max(a["normal_max"], a["area_rel_max"]) < 1e-8 and a["center_max"] < 1e-11
        ), (case, a)
        assert max(a["force"], a["torque"]) < 1e-9, (case, a)
        assert r["real"]["count"] >= 32 and max(r["real"]["max_abs"]) < 1e-10, (
            case,
            r["real"],
        )
        if case in FLOW:
            assert max(r["manufactured"]["affine_max"]) < 1e-12, case
    assert len({records[k]["geometry_digest"] for k in FLOW}) == 1
    linear = np.array([records[k]["geometry"]["linear"] for k in CUT])
    assert linear[0] > linear[1] > linear[2] > 0 and linear[-1] < 5e-4, linear
    rms = np.array([records[k]["manufactured"]["quadratic_rms"] for k in FLOW])
    assert np.all(rms[:-1] > rms[1:]) and np.all(rms > 0)
    orders = np.log2(rms[:-1] / rms[1:])
    assert np.all(orders[-1] >= 1.5), orders
    return dict(
        stl_sha256=hashlib.sha256(
            (ROOT / "Examples/FixedSTL/body.stl").read_bytes()
        ).hexdigest(),
        columns=["rho", "ux", "uy", "uz", "p_prime"],
        quadratic_orders=orders.tolist(),
        linear_orders=np.log2(linear[:-1] / linear[1:]).tolist(),
        cases=[records[k] for k in CASES],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "fixture"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("enable assertions")
    pre, solver, fixture = (
        p.resolve(strict=True) for p in (args.preprocess, args.solver, args.fixture)
    )
    if fixture.name != "exaflow_p4_r4_test" or solver.samefile(fixture):
        ap.error("provide separate production and isolated R4 executables")
    records = {}
    for level, split in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "case"
            prepare(folder, pre, level, split)
            solve(folder, solver, True)
            if (level, split) in FLOW:
                solve(folder, fixture, False)
            records[level, split] = evaluate(folder, level, split)
    print(json.dumps(acceptance(records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
