"""Run with pvpython on T80 outputs. Reuse each reader and seek through time."""

import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from paraview import servermanager
from paraview.simple import Delete, GetParaViewVersion, Xdmf3ReaderT
from vtkmodules.util.numpy_support import vtk_to_numpy

from T79_volume_layout import leaves
from read_xdmf_paraview import (
    expected_shells,
    open_archive,
    read_mesh,
    read_volumes,
    validate_xdmf,
)

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def volume(mesh):
    digest = hashlib.sha256()
    count = 0
    signature = []
    for grid in sorted(leaves(mesh), key=lambda g: (g.GetSpacing(), g.GetOrigin())):
        digest.update(repr((grid.GetBounds(), grid.GetDimensions())).encode())

        def field(name):
            return vtk_to_numpy(grid.GetCellData().GetArray(name))

        valid = field("fluid_valid").astype(bool)
        assert np.array_equal(valid, field("cell_kind") >= 2)
        count += valid.sum()
        for name in (
            "cell_kind",
            "fluid_valid",
            "fluid_fraction",
            "refinement_level",
            "cell_width",
            "rho",
            "velocity",
        ):
            data = field(name)
            assert len(data) == grid.GetNumberOfCells()
            if name in ("rho", "velocity"):
                assert np.isfinite(data[valid]).all() and np.isnan(data[~valid]).all()
            digest.update(data.tobytes())
        signature.append(field("rho")[valid].sum())
    assert count
    return digest.hexdigest(), count, min(signature)


def frames(path, times, *, series=True):
    validate_xdmf(path, series=series)
    reader = Xdmf3ReaderT(FileName=[str(path)])
    reader.UpdatePipelineInformation()
    actual = np.atleast_1d(reader.TimestepValues).tolist()
    assert actual == times, (path, actual, times)
    values = {}
    for time in [*times, times[0]]:
        reader.UpdatePipeline(time=float(time))
        mesh = servermanager.Fetch(reader)
        if path.stem == "volume":
            signature, count, metric = volume(mesh)
        else:
            data = mesh.GetCellData()
            rho = vtk_to_numpy(data.GetArray("rho"))
            assert np.isfinite(rho).all() and rho.min() > 0
            assert len(rho) == mesh.GetNumberOfCells()
            digest = hashlib.sha256(rho.tobytes())
            if path.stem != "surface":
                digest.update(vtk_to_numpy(data.GetArray("velocity")).tobytes())
            count = len(rho)
            metric = rho.max()
            signature = digest.hexdigest()
        assert values.setdefault(time, signature) == signature
        print(
            path.parent.name, path.name, time, count, metric, signature[:16], flush=True
        )
    Delete(reader)
    return values


def visible_rays(p, rays, facet, fans):
    """Intersect segments with the other polygon fans using plane and edge tests."""
    owners, triangles, lower, upper = fans
    endpoints = p + rays
    near = (
        (owners != facet)
        & np.all(upper >= np.minimum(p, endpoints.min(axis=0)), axis=1)
        & np.all(lower <= np.maximum(p, endpoints.max(axis=0)), axis=1)
    )
    tri = triangles[near]
    origin = tri[:, 0]
    normal = np.cross(tri[:, 1] - origin, tri[:, 2] - origin)
    denom = rays @ normal.T
    t = np.divide(
        np.sum((origin - p) * normal, axis=1),
        denom,
        out=np.full_like(denom, np.inf),
        where=denom != 0,
    )
    row, col = np.nonzero((t > 1e-10) & (t <= 1 + 1e-10))
    hit = p + t[row, col, None] * rays[row]
    vertices = tri[col]
    sides = np.cross(np.roll(vertices, -1, axis=1) - vertices, hit[:, None] - vertices)
    sign = (sides * normal[col, None]).sum(axis=2)
    inside = (sign >= -1e-10 * np.sum(normal[col] ** 2, axis=1)[:, None]).all(axis=1)
    keep = np.ones(len(rays), dtype=bool)
    keep[row[inside]] = False
    return keep


def check_centroids(snapshot, package):
    """Recompute individual T67 facet samples from the matching T80 volume."""
    from block_archive import blocks

    # The T67 fixture has a zero origin and a compact finest-level patch.
    cells = {}
    with open_archive(snapshot / "volume.h5") as volume_file:
        level = max(int(g.attrs["level"]) for g in volume_file.values())
        for grid in volume_file.values():
            if int(grid.attrs["level"]) != level:
                continue
            h = float(grid.attrs["spacing_0"])
            lower = np.array([grid.attrs[f"lower_{d}"] for d in range(3)]).ravel()
            rho = grid["rho"][:]
            for z, y, x in np.argwhere(grid["cell_kind"][:] == 3):
                cells[tuple(lower + (x, y, z))] = rho[z, y, x]

    normals = {}
    owners = []
    triangles = []
    for block in blocks(package / f"Level{level}" / "SurfelFacets"):
        with block.open() as stream:
            next(stream)
            for line in stream:
                fields = line.split()
                vertices = np.array(
                    [next(stream).split() for _ in range(int(fields[7]))], dtype=float
                )
                identity = int(fields[0])
                normals[tuple(sorted(map(tuple, vertices)))] = (
                    identity,
                    np.array(fields[4:7], dtype=float),
                )
                owners.extend([identity] * len(vertices))
                a = vertices.mean(axis=0)
                triangles.extend(
                    (a, v, u) for v, u in zip(vertices, np.roll(vertices, -1, axis=0))
                )
    triangles = np.asarray(triangles) / h
    fans = (np.asarray(owners), triangles, triangles.min(axis=1), triangles.max(axis=1))
    with open_archive(snapshot / "surface.h5") as surface:
        points = surface["points"][:]
        topology = surface["connectivity"][:].ravel()
        values = surface["rho"][:].ravel()
    offsets = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    cursor = 0
    errors = []
    keys = set(Path(__file__).with_name("centroid_samples.sha256").read_text().split())
    assert len(keys) == 109
    for value in values:
        kind, count = topology[cursor : cursor + 2]
        assert kind == 3
        polygon = points[topology[cursor + 2 : cursor + 2 + count]]
        cursor += 2 + count
        vertices = tuple(sorted(map(tuple, polygon)))
        key = hashlib.sha256(np.asarray(vertices, dtype="<f8").tobytes()).hexdigest()
        if key not in keys:
            continue
        keys.remove(key)
        identity, normal = normals[vertices]
        anchor = polygon.mean(axis=0)
        other = np.roll(polygon, 1, axis=0)
        weights = np.cross(polygon - anchor, other - anchor) @ normal
        center = np.average((polygon + other + anchor) / 3, axis=0, weights=weights)
        position = center / h
        if np.min(abs(position - np.rint(position))) < 1e-10:
            continue
        donors = [
            tuple(i)
            for i in np.floor(position).astype(int) + offsets
            if tuple(i) in cells and (i + 0.5 - position) @ normal > 1e-10
        ]
        delta = np.asarray(donors) + 0.5 - position
        keep = visible_rays(position, delta, identity, fans)
        donors = [key for key, ok in zip(donors, keep) if ok]
        delta = delta[keep]
        scale = 1 / np.sqrt(1 + np.sum(delta**2, axis=1))
        matrix = np.column_stack((np.ones(len(delta)), delta))
        rhs = np.array([cells[i] for i in donors])
        fit, _, rank, _ = np.linalg.lstsq(
            matrix * scale[:, None], rhs * scale, rcond=None
        )
        assert rank == 4
        errors.append(abs(fit[0] - value))
    assert cursor == len(topology) and not keys and len(errors) == 109
    assert max(errors) < 1e-11, max(errors)
    print("Independent centroid fits", len(errors), max(errors))


def check_static_mesh(path, times):

    with open_archive(path.with_suffix(".h5")) as archive:
        for key in ("points", "connectivity"):
            location = f"/Step_{times[0]}/{key}"
            assert location in archive
            assert all(f"/Step_{step}/{key}" not in archive for step in times[1:])
            refs = [
                node.text.strip()
                for node in ET.parse(path).findall(".//DataItem")
                if node.text.strip().endswith("/" + key)
            ]
            assert refs == [path.stem + ".h5:" + location] * len(times)


def verify(root, package, *, two_gpu=False):
    shells = expected_shells(package)
    volumes = read_volumes(package)
    for step in (0, 1, 2):
        check_centroids(root / f"snapshot{step}", package)
    fields = ("volume", "center_y", "center_z", "surface")
    reference = {}
    for step in range(6):
        for field in fields:
            path = root / f"snapshot{step}" / f"{field}.xdmf"
            if field == "volume":
                reference[step, field] = frames(path, [step], series=False)[step]
            else:
                reference[step, field] = read_mesh(
                    path, field == "surface", volumes, shells=shells
                )
    for name, times in (
        ("r2", [0, 2, 4, 5]),
        ("restart", [3, 4, 5]),
        ("r1", list(range(6))),
        ("r2_even" if two_gpu else "r4", [0, 2, 4]),
        ("zero", [0]),
    ):
        for field in fields:
            path = root / name / f"{field}.xdmf"
            if field != "volume":
                check_static_mesh(path, times)
            current = frames(path, times)
            if len(times) > 1:
                assert len(set(current.values())) == len(times)
            for time in times:
                value = (
                    current[time]
                    if field == "volume"
                    else read_mesh(
                        path,
                        field == "surface",
                        volumes,
                        time=float(time),
                        shells=shells,
                    )
                )
                assert value == reference[time, field], (path, time)


if __name__ == "__main__":
    print("ParaView", GetParaViewVersion())
    root = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        verify(root, Path(sys.argv[2]).resolve(), two_gpu="--two-gpu" in sys.argv)
    else:
        for path in root.glob("*.xdmf"):
            times = [
                float(grid.find("Time").attrib["Value"])
                for grid in ET.parse(path).findall("Domain/Grid/Grid")
            ]
            assert times and len(set(frames(path, times).values())) == len(times)
    print("PASS")
