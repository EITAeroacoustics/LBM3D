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
from read_xdmf_paraview import expected_shells, read_mesh, read_volumes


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


def frames(path, times):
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
            data = mesh.GetPointData() if path.stem == "surface" else mesh.GetCellData()
            rho = vtk_to_numpy(data.GetArray("rho"))
            assert np.isfinite(rho).all() and rho.min() > 0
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


def verify(root, package):
    shells = expected_shells(package)
    volumes = read_volumes(package)
    fields = ("volume", "center_y", "center_z", "surface")
    reference = {}
    for step in range(6):
        for field in fields:
            path = root / f"snapshot{step}" / f"{field}.xdmf"
            if field == "volume":
                reference[step, field] = frames(path, [step])[step]
            else:
                reference[step, field] = read_mesh(
                    path, field == "surface", volumes, shells=shells
                )
    for name, times in (
        ("r2", [0, 2, 4, 5]),
        ("restart", [3, 4, 5]),
        ("r1", list(range(6))),
        ("r4", [0, 2, 4]),
        ("zero", [0]),
    ):
        for field in fields:
            path = root / name / f"{field}.xdmf"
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
        verify(root, Path(sys.argv[2]).resolve())
    else:
        for path in root.glob("*.xdmf"):
            times = [
                float(grid.find("Time").attrib["Value"])
                for grid in ET.parse(path).findall("Domain/Grid/Grid")
            ]
            assert times and len(set(frames(path, times).values())) == len(times)
    print("PASS")
