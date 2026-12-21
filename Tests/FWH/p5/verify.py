"""Independent geometry and motion checks for archived FW-H samples."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "Postprocess/FWH"))
from replay import read_frames as read_frames  # noqa: E402
from motion import moving_surfaces as moving_surfaces  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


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
