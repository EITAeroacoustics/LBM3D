"""Read only the four-shape, single-block F0 geometry fixture."""

from collections import Counter
from pathlib import Path
import sys

import h5py
import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    with h5py.File(path, "r") as f:
        check(
            f.attrs["format"] == b"LBM3D_FWH_PACKAGE"
            and f.attrs["layout_version"] == 3,
            "bad file identity",
        )
        total = 0
        for name in f.attrs["surface_names"].decode().split():
            g = f["surfaces"][name]
            a = g.attrs
            n = len(g["area"])
            v = g["vertices"][:]
            check(
                a["type"] == name.encode()
                and a["first_surfel"] == total
                and a["surfel_count"] == n,
                "wrong surface range",
            )
            check(
                np.array_equal(g["block_id"][:], [0])
                and np.array_equal(g["block_surfel_offsets"][:], [0, n])
                and np.array_equal(g["block_vertex_offsets"][:], [0, len(v)]),
                "bad sparse index",
            )
            offsets = g["offsets"][:]
            conn = g["connectivity"][:]
            check(
                len(offsets) == n + 1
                and offsets[0] == 0
                and offsets[-1] == len(conn)
                and (np.diff(offsets) >= 3).all(),
                "bad offsets",
            )
            check(conn.min() >= 0 and conn.max() < len(v), "bad vertex index")
            edges = Counter()
            vectors = []
            for start, end in zip(offsets[:-1], offsets[1:]):
                ring = conn[start:end]
                edges.update(zip(ring, np.roll(ring, -1)))
                p = v[ring] - v[ring[0]]
                vectors.append(np.cross(p, np.roll(p, -1, axis=0)).sum(0) * 0.5)
            check(
                all(count == 1 and edges[j, i] == 1 for (i, j), count in edges.items()),
                "open edge",
            )
            area = g["area"][:]
            check(
                np.allclose(
                    np.linalg.norm(vectors, axis=1), area, atol=1.0e-14, rtol=1.0e-11
                ),
                "area mismatch",
            )
            check(
                np.linalg.norm(np.sum(vectors, axis=0)) < 1.0e-12 * area.sum(),
                "net area vector",
            )
            check(
                np.sum(np.array(vectors) * (g["centroid"][:] - 16), axis=1).min() > 0,
                "inward normal",
            )
            check(
                np.all(np.abs(g["centroid"][:] - g["cell"][:] - 0.5) <= 0.5 + 1.0e-12),
                "bad centroid",
            )
            total += n
            print(name, n, len(v))
        check(total == f.attrs["surfel_count"] == 10377, "wrong total")
        print("PASS", total, "surfels")


if __name__ == "__main__":
    verify(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).parent / "Fwh" / "Geometry.h5"
    )
