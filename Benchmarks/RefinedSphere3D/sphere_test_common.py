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
    with path.open("wb") as output:
        output.write(b"LBM3D sphere".ljust(80, b" "))
        output.write(struct.pack("<I", len(faces)))
        for face in faces:
            points = [
                tuple(center[d] + radius * vertex[d] for d in range(3))
                for vertex in face
            ]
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
            maximum_edge = max(
                maximum_edge,
                math.dist(points[0], points[1]),
                math.dist(points[1], points[2]),
                math.dist(points[2], points[0]),
            )
    return maximum_edge


def binary_stl_solid_volume(path: Path) -> float:
    """Integrate the oriented volume of the coordinates stored in a binary STL."""
    records_per_chunk = 81920  # Four MiB of 50-byte facet records.

    def signed_volume(record: tuple[float, ...], origin: tuple[float, ...]) -> float:
        vertices = [
            tuple(record[3 + 3 * vertex + axis] - origin[axis] for axis in range(3))
            for vertex in range(3)
        ]
        a, b, c = vertices
        return (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        ) / 6.0

    with path.open("rb") as stream:
        header = stream.read(84)
        if len(header) != 84:
            raise ValueError(f"Truncated binary STL: {path}")
        face_count = struct.unpack_from("<I", header, 80)[0]
        if face_count == 0 or path.stat().st_size != 84 + 50 * face_count:
            raise ValueError(f"Invalid binary STL facet records: {path}")
        first_record = stream.read(50)
        origin = struct.unpack_from("<3f", first_record, 12)
        stream.seek(84)

        def terms():
            remaining = face_count
            while remaining:
                count = min(remaining, records_per_chunk)
                records = stream.read(50 * count)
                if len(records) != 50 * count:
                    raise ValueError(f"Truncated binary STL: {path}")
                yield from (
                    signed_volume(record, origin)
                    for record in struct.iter_unpack("<12fH", records)
                )
                remaining -= count

        volume = math.fsum(terms())
    if not math.isfinite(volume) or volume <= 0.0:
        raise ValueError(f"Binary STL must enclose a positive oriented volume: {path}")
    return volume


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


def eb_bounds_index(header: list[str]) -> int:
    """Locate domain bounds after the V20 geometry and optional sponge records."""
    if len(header) < 8 or header[:2] != ["LBM3D_CASE_V20", "dimensionless"]:
        raise ValueError("Expected a complete dimensionless V20 Header")
    metadata = header[6].split()
    if (
        len(metadata) != 6
        or metadata[:2] != ["AMReX_EB2", "D3Q19_SUBSTEP_V1"]
        or metadata[2] not in ("2", "4", "8")
        or float(metadata[3]) != 1.0e-12
        or metadata[4] != "0"
        or metadata[5] not in ("0", "1")
    ):
        raise ValueError("Invalid V20 EB2 substep metadata")
    if metadata[5] == "0":
        return 7
    sponge = header[7].split()
    if len(sponge) != 2 or sponge[0] != "1" or not 1 <= int(sponge[1]) <= 6:
        raise ValueError("Invalid V20 sphere sponge metadata")
    bounds = 8 + int(sponge[1])
    if bounds >= len(header):
        raise ValueError("Truncated V20 sponge records")
    return bounds


def eb_sponge_faces(header: list[str], text: str) -> dict[str, dict]:
    """Match the actual V20 L0 sponge boxes to the declared case inputs."""
    bounds = eb_bounds_index(header)

    def setting(name, cast, default=None):
        values = re.findall(rf"^{re.escape(name)}[ \t]*=[ \t]*([^#\n]+)", text, re.M)
        if not values and default is not None:
            return default
        if len(values) != 1:
            raise ValueError(f"Expected one {name} setting")
        return cast(values[0].strip())

    cells = setting("amr.n_cell", lambda value: tuple(map(int, value.split())))
    if len(cells) != 3 or min(cells) <= 0:
        raise ValueError("Invalid L0 dimensions for V20 sponge")
    requested = {}
    for axis in "xyz":
        for side in ("min", "max"):
            face = f"{axis}_{side}"
            thickness = setting(f"sponge.{face}.thickness_cells", int, 0)
            if thickness:
                strength = setting(f"sponge.{face}.maximum_strength", float, 0.15)
                requested[face] = {
                    "thickness_cells": thickness,
                    "maximum_strength": strength,
                }
    actual = {}
    for line in header[8:bounds]:
        box, axis, side, strength = line.rsplit(maxsplit=3)
        limits = tuple(map(int, re.findall(r"-?\d+", box)))
        if axis not in ("0", "1", "2") or side not in ("0", "1") or len(limits) != 9:
            raise ValueError("Invalid V20 sponge face")
        d = int(axis)
        face = "xyz"[d] + ("_min" if side == "0" else "_max")
        width = limits[d + 3] - limits[d] + 1
        lo = [0, 0, 0]
        hi = [n - 1 for n in cells]
        if side == "0":
            hi[d] = width - 1
        else:
            lo[d] = cells[d] - width
        if face in actual or not 0 < width < cells[d] or limits != (*lo, *hi, 0, 0, 0):
            raise ValueError(f"Invalid V20 sponge box for {face}")
        actual[face] = {"thickness_cells": width, "maximum_strength": float(strength)}
    if actual != requested:
        raise ValueError("V20 sponge settings differ from the package. Regenerate it.")
    return actual


def eb_solid_volume(package: Path, layout: Path, base_volume: float) -> float:
    """Independently integrate the effective V20 fluid records for a small regression."""
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V20":
        raise ValueError("Regenerate the fixed surface as a V20 EB2 package")
    lines = layout.read_text().splitlines()
    levels, count = map(int, lines[1].split())
    blocks = [0] * levels
    for line in lines[2:]:
        if line.strip():
            blocks[int(line.split()[0])] += 1
    if sum(blocks) != count or not all(blocks):
        raise ValueError("Incomplete V20 layout")

    from block_archive import blocks as archive_blocks

    def missing():
        for level, box_count in enumerate(blocks):
            volume = base_volume / (8**level)
            records_by_box = archive_blocks(package / f"Level{level}" / "Surfels")
            if len(records_by_box) != box_count:
                raise ValueError("Wrong block count")
            for index, path in enumerate(records_by_box):
                with path.open() as stream:
                    version, box, records, directions = stream.readline().split()
                    if (
                        version != "LBM3D_EB2_FLUID_V20"
                        or int(box) != index
                        or int(directions) != 0
                    ):
                        raise ValueError(f"Invalid V20 fluid block {path}")
                    for _ in range(int(records)):
                        value = float(next(stream).split()[3])
                        if (
                            not 0.0
                            <= value
                            <= volume * (1 + 64 * sys.float_info.epsilon)
                        ):
                            raise ValueError(f"Invalid V20 fluid volume in {path}")
                        yield volume - value
                    if stream.read().strip():
                        raise ValueError(f"Extra V20 data in {path}")

    total = math.fsum(missing())
    if total <= 0.0:
        raise ValueError("No EB2 solid volume")
    return total
