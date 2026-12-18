"""Generate a closed, pitched three-blade rotor for FW-H sampling checks."""

import math
import struct

import numpy as np


def blade(path, y, *, thick=False):
    # Keep the original rotor for archived tests. The coarser V23 mesh needs
    # a thicker profile without disconnected fluid pockets in a cut cell.
    hub, span, thickness, twist = (
        (5.15, 4.6, 3.472, 0.0002) if thick else (4.15, 5.6, 1.972, 0.0017)
    )
    vertices = []
    rings = 30
    count = 180
    for k in range(rings + 1):
        for j in range(count):
            phi = math.tau * j / count
            q = math.pi * k / rings
            r = math.sin(q) * (hub + span * ((1 + math.cos(3 * phi)) * 0.5) ** 3)
            vertices.append(
                [
                    32.037 + thickness * math.cos(q) + twist * r**3 * math.sin(3 * phi),
                    y + 0.07 + r * math.cos(phi),
                    24.045 + r * math.sin(phi),
                ]
            )
    tri = []
    for k in range(rings):
        for j in range(count):
            a = k * count + j
            b = k * count + (j + 1) % count
            if k:
                tri.append([a, a + count, b])
            if k < rings - 1:
                tri.append([b, a + count, b + count])
    t = np.asarray(vertices)[tri]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    with path.open("wb") as f:
        f.write(struct.pack("<80sI", b"P5", len(t)))
        for normal, face in zip(n, t):
            f.write(struct.pack("<12fH", *normal, *face.ravel(), 0))
