"""Independent closed-form P2-A oracle. No fixture, solver or reader imports."""

from math import cos, pi, sin, sqrt


def analytic_faces(hub):
    # Plane centers and areas follow directly from the rectangle dimensions.
    for name, number, center, half in (
        ("envelope", 1, (4, 3, 4), (6, 4, 4)),
        ("wall", 2, (-0.5, 3, 4), (0.5, 1, 1)),
    ):
        for i in range(6):
            axis = i // 2
            n = [0, 0, 0]
            n[axis] = 1 if i % 2 else -1
            c = list(center)
            c[axis] += half[axis] * n[axis]
            area = 4 * half[(axis + 1) % 3] * half[(axis + 2) % 3]
            yield name, number, i, c, n, area

    # Three coordinate planes and x/a+y/b+z/c=1 in each local tetrahedron.
    parts = [
        ("front_blades", 3, 0, 2, 0.5, 1, 0.75),
        ("rear_blades", 4, 0, 6, 0.5, 1, 0.75),
        ("rear_blades", 4, 4, 7, 0.25, 0.5, 0.375),
    ]
    if hub:
        parts.append(("hub", 5, 0, 1.25, 0.25, 0.125, 0.25))
    for name, number, offset, x, a, b, c in parts:
        length = sqrt((b * c) ** 2 + (a * c) ** 2 + (a * b) ** 2)
        for i, (center, normal, area) in enumerate(
            (
                ((x, 3 + b / 3, 4 + c / 3), (-1, 0, 0), b * c / 2),
                ((x + a / 3, 3, 4 + c / 3), (0, -1, 0), a * c / 2),
                ((x + a / 3, 3 + b / 3, 4), (0, 0, -1), a * b / 2),
                (
                    (x + a / 3, 3 + b / 3, 4 + c / 3),
                    (b * c / length, a * c / length, a * b / length),
                    length / 2,
                ),
            )
        ):
            yield name, number, offset + i, center, normal, area


def pose(surface, elapsed, point, normal):
    if surface == "rear_blades":
        angle, omega = pi * (0.5 - elapsed), -pi
    elif surface in ("front_blades", "hub"):
        angle, omega = pi * elapsed / 2, pi / 2
    else:
        return tuple(point), tuple(normal), (0, 0, 0)
    cosine, sine = cos(angle), sin(angle)
    x, y, z = point
    dy = (y - 3) * cosine - (z - 4) * sine
    dz = (z - 4) * cosine + (y - 3) * sine
    nx, ny, nz = normal
    return (
        (x, 3 + dy, 4 + dz),
        (nx, ny * cosine - nz * sine, ny * sine + nz * cosine),
        (0, -omega * dz, omega * dy),
    )


def expected(hub=False):
    for step in (2, 4, 6, 8):
        for name, number, index, center, normal, area in analytic_faces(hub):
            point, direction, wall = pose(name, step / 4, center, normal)
            code = 10000 * number + 100 * step + index
            delta = code / 16777216
            yield dict(
                surface=name,
                surfel_id=index,
                step=step,
                time=step / 4,
                centroid=point,
                normal=direction,
                area=area,
                wall_velocity=wall,
                fields=(1 + delta, delta, -delta / 2, (code + 1) / 67108864, delta / 3),
            )
