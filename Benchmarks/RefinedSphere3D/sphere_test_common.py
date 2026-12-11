"""Shared parsing helpers for supported refined sphere packages."""

from __future__ import annotations

import math
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import (  # noqa: E402
    RANK_WRAPPER as RANK_WRAPPER,
    sha256_file as sha256_file,
)

METRICS = re.compile(
    r"^LBM_COMPOSITE_METRICS step=(\d+) levels=(\d+) mass=([^ ]+) "
    r"momentum=([^ ]+) kinetic=([^\n]+)$",
    re.M,
)
IBM_LOAD = re.compile(r"^LBM_IBM_LOAD step=(\d+) force=([^ ]+) torque=([^\n]+)$", re.M)
FLUID_MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^\n]+)$",
    re.M,
)
FLUID_MASS_SAMPLE = re.compile(
    r"^LBM_IBM_FLUID_MASS step=(\d+) fluid_volume=([^ ]+) "
    r"fluid_mass=([^\n]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([^ ]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
RUN = re.compile(
    r"^LBM_RUN_REFINED package=.+ version=(\S+) units=(\S+) "
    r"ranks=(\d+) levels=(\d+) level_cells=([\d,]+) ratio=2 nu=([^ \n]+)(?: [^\n]*)?$",
    re.M,
)
ARENA = re.compile(
    r"\[The\s+Arena\] max space \(MB\) (used|allocated)\s+"
    r"spread across MPI: \[(\d+) \.\.\. (\d+)\]"
)
REFINED_CHECK = re.compile(
    r"^REFINED_SURFEL_CHECK ranks=(\d+) surfels=(\d+) "
    r"level_steps=([\d,]+) time=([\d.eE+-]+) "
    r"coarse_dt=([\d.eE+-]+) fluid_volume=([\d.eE+-]+) "
    r"fluid_mass=([\d.eE+-]+)$",
    re.M,
)
REFINED_LOAD = re.compile(
    r"^REFINED_SURFEL_LOAD step=(\d+) force=([\d.eE+,-]+) "
    r"torque=([\d.eE+,-]+)$",
    re.M,
)


def format_real(value: float) -> str:
    return f"{value:.17g}"


def _refine_sphere_faces(
    faces: list[tuple[tuple[float, float, float], ...]], subdivisions: int
) -> list[tuple[tuple[float, float, float], ...]]:
    def midpoint(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
        point = tuple(0.5 * (x + y) for x, y in zip(a, b))
        inverse_length = 1.0 / math.sqrt(sum(x * x for x in point))
        return tuple(x * inverse_length for x in point)

    for _ in range(subdivisions):
        refined = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        faces = refined
    return faces


def sphere_max_edge_length(radius: float, subdivisions: int) -> float:
    """Measure one octant; all eight octants have identical edge lengths."""
    faces = _refine_sphere_faces(
        [((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))], subdivisions
    )
    return radius * max(
        math.dist(start, end)
        for a, b, c in faces
        for start, end in ((a, b), (b, c), (c, a))
    )


def write_sphere_stl(
    path: Path,
    center: tuple[float, float, float],
    radius: float,
    subdivisions: int,
    *,
    binary: bool = False,
) -> float:
    """Write the benchmark sphere mesh; return its stored maximum edge length."""
    faces = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                face = [
                    (float(sx), 0.0, 0.0),
                    (0.0, float(sy), 0.0),
                    (0.0, 0.0, float(sz)),
                ]
                if sx * sy * sz < 0:
                    face[1], face[2] = face[2], face[1]
                faces.append(tuple(face))

    faces = _refine_sphere_faces(faces, subdivisions)

    maximum_edge = 0.0
    with path.open("wb" if binary else "w") as output:
        if binary:
            output.write(b"LBM3D sphere".ljust(80, b" "))
            output.write(struct.pack("<I", len(faces)))
        else:
            output.write("solid sphere\n")
        for face in faces:
            points = [
                tuple(center[d] + radius * vertex[d] for d in range(3))
                for vertex in face
            ]
            if binary:
                record = struct.pack(
                    "<12fH",
                    0.0,
                    0.0,
                    0.0,
                    *(coordinate for point in points for coordinate in point),
                    0,
                )
                coordinates = struct.unpack("<12fH", record)[3:12]
                points = [coordinates[start : start + 3] for start in (0, 3, 6)]
                output.write(record)
            else:
                output.write("  facet normal 0 0 0\n    outer loop\n")
                for point in points:
                    output.write(
                        "      vertex " + " ".join(map(format_real, point)) + "\n"
                    )
                output.write("    endloop\n  endfacet\n")
            maximum_edge = max(
                maximum_edge,
                math.dist(points[0], points[1]),
                math.dist(points[1], points[2]),
                math.dist(points[2], points[0]),
            )
        if not binary:
            output.write("endsolid sphere\n")
    return maximum_edge


def parse_vector(text: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in text.split(","))
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Invalid three-component vector: {text}")
    return values


def parse_loads(
    log: str, pattern: re.Pattern[str], steps: int
) -> list[tuple[float, ...]]:
    matches = pattern.findall(log)
    if [int(step) for step, _, _ in matches] != list(range(1, steps + 1)):
        raise ValueError(f"Expected one load for each coarse step 1..{steps}")
    loads = []
    for _, force_text, torque_text in matches:
        values = tuple(
            float(value) for value in (*force_text.split(","), *torque_text.split(","))
        )
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("Surfel load has a non-finite or missing component")
        loads.append(values)
    return loads


def same_loads(
    actual: list[tuple[float, ...]], reference: list[tuple[float, ...]]
) -> bool:
    return len(actual) == len(reference) and all(
        abs(value - expected) <= 1.0e-10
        for row, baseline in zip(actual, reference)
        for value, expected in zip(row, baseline)
    )
