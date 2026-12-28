"""Run with pvpython on T78 output. Compare complete polygons independent of partition."""

import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from paraview import servermanager
from paraview.simple import Delete, Xdmf3ReaderT, GetParaViewVersion
from vtkmodules.util.numpy_support import vtk_to_numpy

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "Benchmarks/RefinedSphere3D")
)
from block_archive import blocks, open_archive  # noqa: E402


def validate_xdmf(path, *, series=False):
    # Check the archive actually referenced by the XML, including for
    # optional reference snapshots. A one-frame series is still a series.
    data = path.with_suffix(".h5")
    links = [
        item.text.strip()
        for item in ET.parse(path).iter("DataItem")
        if item.get("Format", "").upper() == "HDF"
    ]
    assert links and all(link.startswith(data.name + ":/") for link in links), path
    with open_archive(data) as file:
        version = file.attrs.get("layout_version")
        assert np.ndim(version) == 0 and version == (5 if series else 4), (
            path,
            version,
        )


def read_volumes(package):

    volumes = {}
    for directory in package.glob("Level*/Surfels"):
        level = int(directory.parent.name[5:])
        for block in blocks(directory):
            with block.open() as stream:
                header = next(stream).split()
                assert header[0] == "LBM3D_EB2_FLUID_V25"
                for _ in range(int(header[2])):
                    i, j, k, value, *_ = next(stream).split()
                    volumes[level, int(i), int(j), int(k)] = float(value)
    assert volumes
    return volumes


def expected_shells(package):
    header = package / "Header"
    if header.exists():
        with header.open() as stream:
            for line in stream:
                if line.startswith("AMReX_EB2 D3Q19_SUBSTEP_BODIES_V1 "):
                    count = int(next(stream))
                    assert count > 0
                    return count
    return 1


def check_shells(points, offsets, ids, end, paired, expected):
    # Edges have already been checked for opposite winding and unique pairing.
    assert len(paired) * 2 == len(ids)
    parent = list(range(points))

    def root(vertex):
        while vertex != parent[vertex]:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for left, right in zip(ids[paired], end[paired], strict=True):
        x, y = root(int(left)), root(int(right))
        parent[max(x, y)] = min(x, y)
    labels, component = np.unique([root(i) for i in range(points)], return_inverse=True)
    assert len(labels) == expected, (len(labels), expected)
    vertices = np.bincount(component)
    edges = np.bincount(component[ids[paired]])
    faces = np.bincount(component[ids[offsets[:-1]]])
    assert np.all(vertices - edges + faces == 2), (vertices, edges, faces)


def read_mesh(path, surface, volumes=None, time=None, *, shells=1):
    validate_xdmf(path, series=time is not None)
    reader = Xdmf3ReaderT(FileName=[str(path)])
    if time is None:
        reader.UpdatePipeline()
    else:
        reader.UpdatePipeline(time=time)
    mesh = servermanager.Fetch(reader)
    Delete(reader)
    cells, points = mesh.GetNumberOfCells(), mesh.GetNumberOfPoints()
    assert cells and points
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    assert np.isfinite(xyz).all()
    data = mesh.GetCellData()
    rho = vtk_to_numpy(data.GetArray("rho"))
    assert len(rho) == cells
    assert np.isfinite(rho).all() and rho.min() > 0
    topology = mesh.GetCells()
    offsets = vtk_to_numpy(topology.GetOffsetsArray())
    ids = vtk_to_numpy(topology.GetConnectivityArray())
    assert len(offsets) == cells + 1 and np.all(np.diff(offsets) >= 3)
    assert ids.min() == 0 and ids.max() == points - 1
    assert np.all(np.bincount(ids) > 0)
    assert len(ids) > points
    assert len(np.unique(xyz, axis=0)) == points
    end = np.roll(ids, -1)
    end[offsets[1:] - 1] = ids[offsets[:-1]]
    assert np.all(ids != end)
    # Opposite directed edges must be paired. Open edges are allowed
    # only for a plane (external domain or a solid hole).
    key = np.minimum(ids, end).astype(np.int64) * points + np.maximum(ids, end)
    order = np.argsort(key)
    pairs = np.flatnonzero(np.diff(key[order]) == 0)
    assert np.all(np.diff(pairs) > 1)
    a, b = order[pairs], order[pairs + 1]
    assert np.all(ids[a] == end[b]) and np.all(ids[b] == end[a])
    if surface:
        check_shells(points, offsets, ids, end, a, shells)

    if surface:
        vertices = xyz[ids]
        records = (
            vertices[a:b].tobytes() + value.tobytes()
            for a, b, value in zip(offsets[:-1], offsets[1:], rho, strict=True)
        )
    else:
        assert np.all((np.diff(offsets) >= 4) & (np.diff(offsets) <= 8))
        velocity, level, width = [
            vtk_to_numpy(data.GetArray(name))
            for name in ("velocity", "refinement_level", "cell_width")
        ]
        assert velocity.shape == (cells, 3) and np.isfinite(velocity).all()
        assert np.all(level >= 0) and np.all(width > 0)
        lower = np.minimum.reduceat(xyz[ids], offsets[:-1], axis=0)
        upper = np.maximum.reduceat(xyz[ids], offsets[:-1], axis=0)
        assert np.all(
            np.sort(upper - lower, axis=1)
            == np.column_stack((np.zeros(cells), width, width))
        )
        # T78 uses isotropic cells, zero origin and a dyadic grid.
        indices = np.floor(lower / width[:, None]).astype(int)
        keys = list(map(tuple, np.column_stack((level, indices))))
        assert len(set(keys)) == cells
        fractions = np.ones(cells)
        kinds = np.full(cells, 3)
        if volumes is not None:
            for idx, key_cell in enumerate(keys):
                if key_cell in volumes:
                    fractions[idx] = min(1.0, volumes[key_cell] / width[idx] ** 3)
                    kinds[idx] = 2 if fractions[idx] > 0 else 1
        assert np.all(kinds > 1)
        segments = xyz[end] - xyz[ids]
        assert np.all(np.count_nonzero(segments, axis=1) == 1)
        perimeter = np.add.reduceat(np.abs(segments).sum(axis=1), offsets[:-1])
        assert np.array_equal(perimeter, 4 * width)
        for name, expected in (
            ("cell_kind", kinds),
            ("fluid_fraction", fractions),
            ("fluid_valid", np.ones(cells)),
        ):
            actual = vtk_to_numpy(data.GetArray(name))
            assert np.array_equal(actual, expected), name
        # An unsplit coarse edge bordering fine children is a crack.
        vertices_set = set(map(tuple, xyz))
        unmatched = np.ones(len(ids), dtype=bool)
        unmatched[a] = unmatched[b] = False
        mid = (xyz[ids[unmatched]] + xyz[end[unmatched]]) / 2
        assert not any(tuple(x) in vertices_set for x in mid)
        print(
            "plane cut",
            sum(kinds == 2),
            "extra corner references",
            len(ids) - 4 * cells,
        )
        rows = np.column_stack(
            (lower, upper, rho, velocity, level, width, kinds, fractions)
        )[kinds > 1]
        records = (row.tobytes() for row in rows)
    digest = hashlib.sha256()
    for record in sorted(records):
        digest.update(len(record).to_bytes(8, "little"))
        digest.update(record)
    print(
        path.parent.name,
        path.name,
        cells,
        points,
        rho.min(),
        rho.max(),
        mesh.GetBounds(),
        digest.hexdigest(),
        flush=True,
    )
    return digest.digest()


def main(root, package):
    shells = expected_shells(package)
    volumes = read_volumes(package)
    print("ParaView", GetParaViewVersion())
    directories = sorted(root.glob("s*-r*"))
    assert directories
    reference = {}
    times = {}
    for directory in directories:
        step = directory.name.split("-")[0]
        for name in ("center_y", "center_z", "surface"):
            surface = name == "surface"
            path = directory / (name + ".xdmf")
            grid = ET.parse(path).find("Domain/Grid")
            time = float(grid.find("Time").attrib["Value"])
            assert time == times.setdefault(step, time)
            value = read_mesh(path, surface, volumes, shells=shells)
            assert reference.setdefault((step, name), value) == value, path
    if "--t67-reference" in sys.argv:
        golden = Path(__file__).resolve().parents[1] / "IBM/centroid_reference.sha256"
        for line in golden.read_text().splitlines():
            case, expected = line.split()
            assert reference[case.split("-")[0], "surface"].hex() == expected, case
    print("PASS", times)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
