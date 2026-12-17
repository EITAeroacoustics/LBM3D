"""Small in-memory input for P2. This is not the production archive format."""

from itertools import product
from math import pi, sin, cos


def box(lower, upper):
    # x,y,z correspond to bits 2,1,0. Each loop is outward.
    vertices = list(product(*zip(lower, upper)))
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    return vertices, faces


def tetrahedra(parts):
    vertices, faces = [], []
    for origin, legs in parts:
        base = len(vertices)
        vertices.append(origin)
        for axis, length in enumerate(legs):
            point = list(origin)
            point[axis] += length
            vertices.append(tuple(point))
        for loop in ((0, 3, 2), (0, 1, 3), (0, 2, 1), (1, 2, 3)):
            faces.append(tuple(base + i for i in loop))
    return vertices, faces


def fixture(hub=False, shift=0.0):
    def motion(x, angle, omega):
        return dict(
            origin=(x, 3, 4),
            axis=(1, 0, 0),
            angle=angle,
            omega=omega,
            reference_time=shift,
        )

    regions = {
        "fixed": motion(0, 0, 0),
        "front": motion(2, 0, pi / 2),
        "rear": motion(6, pi / 2, -pi),
    }
    surfaces = {}

    def add(name, body, region, mesh):
        vertices, faces = mesh
        surfaces[name] = dict(
            body=body,
            region=region,
            vertices=vertices,
            elements=[dict(surfel_id=i, vertices=f) for i, f in enumerate(faces)],
        )

    add("envelope", "", "fixed", box((-2, -1, 0), (10, 7, 8)))
    add("wall", "block", "fixed", box((-1, 2, 3), (0, 4, 5)))
    add(
        "front_blades", "prop_front", "front", tetrahedra([((2, 3, 4), (0.5, 1, 0.75))])
    )
    add(
        "rear_blades",
        "prop_rear",
        "rear",
        tetrahedra([((6, 3, 4), (0.5, 1, 0.75)), ((7, 3, 4), (0.25, 0.5, 0.375))]),
    )
    if hub:
        add(
            "hub",
            "front_hub",
            "front",
            tetrahedra([((1.25, 3, 4), (0.25, 0.125, 0.25))]),
        )
    return dict(
        regions=regions,
        surfaces=surfaces,
        frames=[
            dict(
                step=k,
                time=shift + 0.25 * k,
                fields={
                    name: [fields(name, i, k) for i in range(len(mesh["elements"]))]
                    for name, mesh in surfaces.items()
                },
            )
            for k in range(2, 9, 2)
        ],
    )


def fields(surface, element, step):
    number = ("envelope", "wall", "front_blades", "rear_blades", "hub").index(
        surface
    ) + 1
    q = number * 10000 + step * 100 + element
    rho = 1 + q / (2**24)
    return (rho, q / (2**24), -q / (2**25), (q + 1) / (2**26), (rho - 1) / 3)


def relative_input(point, motion, time, flow):
    # Inverse kinematics in local coordinates. The analytic oracle does not use this.
    omega = motion["omega"]
    angle = motion["angle"] + omega * (time - motion["reference_time"])
    dy = point[1] - motion["origin"][1]
    dz = point[2] - motion["origin"][2]
    ux, uy, uz = flow
    return (
        ux,
        cos(angle) * uy + sin(angle) * uz + omega * dz,
        -sin(angle) * uy + cos(angle) * uz - omega * dy,
    )
