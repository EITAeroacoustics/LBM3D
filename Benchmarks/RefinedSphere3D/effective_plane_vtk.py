"""Restore effective 2:1 quad cells from a composite x-z VTK plane.

The solver's composite plane samples every level on the finest uniform grid.
This helper writes one non-overlapping quad per effective LBM cell so ParaView
can display the actual cell widths. It uses only the Python standard library.
"""

from __future__ import annotations

import argparse
from array import array
import json
import math
from pathlib import Path


def _line(stream, description: str) -> str:
    value = stream.readline()
    if not value:
        raise ValueError(f"Missing {description} in composite VTK")
    return value.strip()


def _triplet(line: str, label: str, conversion) -> tuple:
    parts = line.split()
    if len(parts) != 4 or parts[0] != label:
        raise ValueError(f"Invalid {label} record in composite VTK")
    return tuple(conversion(value) for value in parts[1:])


def _read_composite(path: Path) -> tuple:
    with path.open() as stream:
        if _line(stream, "version") != "# vtk DataFile Version 3.0":
            raise ValueError("Composite plane must use legacy VTK version 3.0")
        _line(stream, "title")
        if (
            _line(stream, "encoding") != "ASCII"
            or _line(stream, "dataset") != "DATASET STRUCTURED_POINTS"
        ):
            raise ValueError("Composite plane must be ASCII STRUCTURED_POINTS")
        nx, ny, nz = _triplet(_line(stream, "dimensions"), "DIMENSIONS", int)
        origin = _triplet(_line(stream, "origin"), "ORIGIN", float)
        spacing = _triplet(_line(stream, "spacing"), "SPACING", float)
        if (
            nx <= 0
            or ny != 1
            or nz <= 0
            or not all(math.isfinite(value) for value in (*origin, *spacing))
            or spacing[0] <= 0.0
            or spacing[2] != spacing[0]
        ):
            raise ValueError("Expected a finite, uniformly spaced x-z plane")
        point_count = nx * nz
        if _line(stream, "point count") != f"POINT_DATA {point_count}":
            raise ValueError("Composite VTK point count differs from dimensions")
        if (
            _line(stream, "density header") != "SCALARS rho double 1"
            or _line(stream, "density lookup") != "LOOKUP_TABLE default"
        ):
            raise ValueError("Composite VTK is missing rho")
        rho = array("d")
        for _ in range(point_count):
            value = float(_line(stream, "density value"))
            if not math.isfinite(value):
                raise ValueError("Composite density contains a non-finite value")
            rho.append(value)
        if _line(stream, "velocity header") != "VECTORS velocity double":
            raise ValueError("Composite VTK is missing velocity")
        velocity = array("d")
        for _ in range(point_count):
            values = _line(stream, "velocity value").split()
            if len(values) != 3:
                raise ValueError("Composite velocity must have three components")
            components = tuple(float(value) for value in values)
            if not all(math.isfinite(value) for value in components):
                raise ValueError("Composite velocity contains a non-finite value")
            velocity.extend(components)
        if (
            _line(stream, "level header") != "SCALARS refinement_level int 1"
            or _line(stream, "level lookup") != "LOOKUP_TABLE default"
        ):
            raise ValueError("Composite VTK is missing refinement_level")
        levels = array("B")
        for _ in range(point_count):
            level = int(_line(stream, "refinement level"))
            if level < 0 or level > 16:
                raise ValueError("Refinement level must be between 0 and 16")
            levels.append(level)
        if stream.read().strip():
            raise ValueError("Composite VTK has unexpected trailing data")
    return nx, nz, origin, spacing, rho, velocity, levels


def _effective_cells(nx: int, nz: int, rho: array, velocity: array, levels: array):
    present_levels = sorted(set(levels))
    if present_levels != list(range(present_levels[-1] + 1)):
        raise ValueError("Refinement levels must start at zero without gaps")
    finest = present_levels[-1]
    cells = []
    counts = {}
    covered_pixels = 0
    for level in present_levels:
        width = 1 << (finest - level)
        if nx % width or nz % width:
            raise ValueError("Composite dimensions are not 2:1 aligned")
        count = 0
        for iz in range(0, nz, width):
            for ix in range(0, nx, width):
                first = iz * nx + ix
                if levels[first] != level:
                    continue
                density = rho[first]
                components = tuple(velocity[3 * first + axis] for axis in range(3))
                for offset_z in range(width):
                    row = (iz + offset_z) * nx + ix
                    for offset_x in range(width):
                        pixel = row + offset_x
                        if levels[pixel] != level:
                            raise ValueError("Refinement boundary splits a parent cell")
                        if rho[pixel] != density or any(
                            velocity[3 * pixel + axis] != components[axis]
                            for axis in range(3)
                        ):
                            raise ValueError("Coarse cell was not replicated uniformly")
                cells.append((ix, iz, width, level, density, *components))
                count += 1
        counts[level] = count
        covered_pixels += count * width * width
    if covered_pixels != nx * nz:
        raise ValueError("Effective cells do not cover the plane exactly once")
    return cells, counts


def _write_effective_mesh(
    path: Path, origin: tuple, spacing: tuple, cells: list
) -> int:
    point_ids = {}
    points = []
    quads = []
    for ix, iz, width, *_ in cells:
        corners = (
            (ix, iz),
            (ix, iz + width),
            (ix + width, iz + width),
            (ix + width, iz),
        )
        quad = []
        for corner in corners:
            if corner not in point_ids:
                point_ids[corner] = len(points)
                points.append(corner)
            quad.append(point_ids[corner])
        quads.append(quad)
    x_corner = origin[0] - 0.5 * spacing[0]
    z_corner = origin[2] - 0.5 * spacing[2]
    with path.open("w") as stream:
        stream.write(
            "# vtk DataFile Version 3.0\n"
            "LBM3D effective multilevel x-z plane\n"
            "ASCII\nDATASET UNSTRUCTURED_GRID\n"
            f"POINTS {len(points)} double\n"
        )
        for ix, iz in points:
            stream.write(
                f"{x_corner + ix * spacing[0]:.17g} {origin[1]:.17g} "
                f"{z_corner + iz * spacing[2]:.17g}\n"
            )
        stream.write(f"CELLS {len(cells)} {5 * len(cells)}\n")
        for quad in quads:
            stream.write("4 " + " ".join(str(index) for index in quad) + "\n")
        stream.write(f"CELL_TYPES {len(cells)}\n")
        for _ in cells:
            stream.write("9\n")  # VTK_QUAD
        stream.write(
            f"CELL_DATA {len(cells)}\nSCALARS rho double 1\nLOOKUP_TABLE default\n"
        )
        for cell in cells:
            stream.write(f"{cell[4]:.17g}\n")
        stream.write("VECTORS velocity double\n")
        for cell in cells:
            stream.write(" ".join(f"{value:.17g}" for value in cell[5:8]) + "\n")
        stream.write("SCALARS refinement_level int 1\nLOOKUP_TABLE default\n")
        for cell in cells:
            stream.write(f"{cell[3]}\n")
        stream.write("SCALARS cell_width double 1\nLOOKUP_TABLE default\n")
        for cell in cells:
            stream.write(f"{cell[2] * spacing[0]:.17g}\n")
    return len(points)


def convert_composite_plane(source: Path, destination: Path) -> dict:
    nx, nz, origin, spacing, rho, velocity, levels = _read_composite(source)
    cells, counts = _effective_cells(nx, nz, rho, velocity, levels)
    mesh_points = _write_effective_mesh(destination, origin, spacing, cells)
    return {
        "cells": len(cells),
        "cells_per_level": counts,
        "sample_points": nx * nz,
        "mesh_points": mesh_points,
        "bytes": destination.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert_composite_plane(args.source, args.destination)))
