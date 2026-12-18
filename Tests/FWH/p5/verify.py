"""Independent geometry and motion checks for archived FW-H samples."""

import math
import hashlib
from collections import Counter
from pathlib import Path
import sys
import re
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "Postprocess/FWH"))
from replay import read_frames  # noqa: E402
from motion import moving_surfaces  # noqa: E402


def close(x, y, tol=2e-12):
    e = np.max(np.abs(x - y))
    assert np.isfinite(e) and e <= tol, (e, tol)
    return e


def geometry(g):
    points = g["coordinates"]
    stream = g["connectivity"]
    edges = Counter()
    loops = {}
    cursor = 0
    for i in range(len(g["area"])):
        code, n = map(int, stream[cursor : cursor + 2])
        assert code == 3 and n >= 3
        loop = points[stream[cursor + 2 : cursor + 2 + n]]
        cursor += 2 + n
        vertices = list(map(tuple, loop.tolist()))
        edges.update(zip(vertices, vertices[1:] + vertices[:1]))
        loops.setdefault(n, []).append((i, loop))
    assert cursor == len(stream)
    assert all(v == 1 and edges[b, a] == 1 for (a, b), v in edges.items())
    assert len({a for a, b in edges}) - len(edges) // 2 + len(g["area"]) == 2
    for items in loops.values():
        rows, faces = zip(*items)
        p = np.array(faces, dtype=np.longdouble)
        o = p.mean(axis=1, keepdims=True)
        a = p - o
        b = np.roll(a, -1, axis=1)
        area = np.cross(a, b).sum(axis=1) / 2
        w = np.sum(np.cross(a, b) * area[:, None], axis=2)
        c = o[:, 0] + np.sum(w[:, :, None] * (a + b), axis=1) / (
            3 * w.sum(axis=1)[:, None]
        )
        k = list(rows)
        close(g["centroid"][k], c)
        close(g["normal"][k] * g["area"][k, None], area)
    av = g["normal"] * g["area"][:, None]
    close(av.sum(axis=0), 0, 1e-10)
    assert (av * g["centroid"]).sum() > 0


def run(folder, tag):
    pair = folder.name.startswith("dual")
    steps = [2, 4, 6] if pair else [1, 2, 3, 4]
    frames = list(read_frames(folder / (tag + ".xdmf")))
    assert [f.step for f in frames] == steps
    raw = list(read_frames(Path("dual" if pair else folder.name) / "raw.xdmf"))
    log = (folder / (tag + ".log")).read_text()
    poses = {
        (int(i), int(j)): float(p)
        for i, j, p in re.findall(r"FWH_POSE step=(\d+) region=(\d+) phase=(\S+)", log)
    }
    peak = err = 0.0
    for frame, ref in zip(frames, raw, strict=True):
        assert frame.time == frame.step and frame.integrity == "P5_ROWS_1"
        assert len(frame.surfaces) == 1 + pair
        for name, live in moving_surfaces(frame):
            s = frame.surfaces[name]
            g = s["geometry"]
            body = s["attributes"]["body_id"]
            rid = int(body.split("_")[1])
            assert rid in ([2, 7] if pair else [7])
            if frame.row == 0:
                geometry(g)
            for key, array in g.items():
                assert np.array_equal(array, ref.surfaces[body]["geometry"][key])
            t = frame.time
            angle, speed = (
                (math.pi / 8, 0.001)
                if rid == 2
                else (0.0, 0.0)
                if folder.name == "stand"
                else (math.pi / 4, 0.0015 if folder.name == "plus" else -0.0015)
            )
            if folder.name == "wrap":
                angle, speed = math.tau * 0.9996, 0.0015
            theta = angle + speed * t
            if tag != "continued" or frame.step > 3:
                close(math.remainder(poses[frame.step, rid] - theta, math.tau), 0.0)
            center = np.array([32.0, 24.0 if rid == 2 else 72.0, 24.0])

            def rotate(x):
                z = (x[:, 1] + 1j * x[:, 2]) * np.exp(1j * theta)
                return np.column_stack((x[:, 0], z.real, z.imag))

            d = g["centroid"] - center
            dx = rotate(d)
            wall = np.column_stack(
                (np.zeros(len(d)), -speed * dx[:, 2], speed * dx[:, 1])
            )
            peak = max(
                peak,
                close(live.centroid, center + dx),
                close(live.normal, rotate(g["normal"])),
                close(live.wall_velocity, wall),
                close(live.coordinates, center + rotate(g["coordinates"] - center)),
            )
            if speed:
                assert abs(live.normal_velocity).max() > 0.0001
            f = frame.fields[name]
            p4 = ref.fields[body]
            for k in ["density", "pressure_fluctuation"]:
                close(f[k], p4[k], 0)
            close(f["pressure_fluctuation"], (f["density"] - 1.0) / 3.0, 0)
            # Reconstruct raw P4 velocity first. The rigid correction is affine in
            # position, so it commutes with the affine-exact centroid weights.
            v = p4["velocity"].copy()
            u = math.tan((speed + math.asin(speed)) / 2)
            b = u * speed - (1 - math.cos(math.asin(speed)))
            v[:, 1:] = np.linalg.solve([[1, -u], [u, 1]], (v[:, 1:] + b * d[:, 1:]).T).T
            err = max(
                err, close(live.velocity, rotate(v) + wall, 0 if not speed else 2e-12)
            )
    print("PASS", folder, tag, len(frames), peak, err, flush=True)
    return frames


def same(a, b):
    assert a and b
    for x, y in zip(a, b, strict=True):
        assert x.step == y.step and x.time == y.time
        assert x.fields.keys() == y.fields.keys() and x.fields
        for name in x.fields:
            assert x.fields[name].keys() == y.fields[name].keys() and x.fields[name]
            for key, value in x.fields[name].items():
                other = y.fields[name][key]
                assert value.shape == other.shape and value.dtype == other.dtype
                assert value.tobytes() == other.tobytes(), (x.step, name, key)


def check_pv(frames, series, indices=(2, 0, 1, 2)):
    assert [row for row, _ in series] == list(indices)
    for row, grids in series:
        assert set(grids) == {"fore", "aft"}
        frame = frames[row]
        for name, values in grids.items():
            assert set(values) == {
                "density",
                "velocity",
                "pressure_fluctuation",
                "centroid",
                "normal",
                "area",
            }
            arrays = {**frame.fields[name], **frame.surfaces[name]["geometry"]}
            for key, digest in values.items():
                assert hashlib.sha256(arrays[key].tobytes()).hexdigest() == digest, (
                    row,
                    name,
                    key,
                )
