"""Actual ParaView regression for the P2-B pair. Run with pvpython, not h5py."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from paraview import servermanager
from paraview.simple import (
    Delete,
    ExtractBlock,
    GetParaViewVersion,
    XDMFReader,
    Xdmf3ReaderT,
)
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkDataObject

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from p2a_reference import analytic_faces  # noqa: E402

ORDER = (4, 1, 3, 2, 4)


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def surface_id(name):
    # The reader suffixes repeated XML grid names by occurrence, e.g. wall[3].
    return re.sub(r"\[\d+\]$", "", name)


def blocks(proxy, time):
    proxy.UpdatePipeline(time=time)
    result = servermanager.Fetch(proxy)
    require(result.IsA("vtkMultiBlockDataSet"), result.GetClassName())
    info = result.GetInformation()
    key = vtkDataObject.DATA_TIME_STEP()
    if info.Has(key):
        require(info.Get(key) == time, ("unexpected VTK time", time, info.Get(key)))
    grids = {}
    for i in range(result.GetNumberOfBlocks()):
        block = result.GetBlock(i)
        if block is None or not block.GetNumberOfCells():
            continue
        name = surface_id(result.GetMetaData(i).Get(result.NAME()))
        require(name not in grids, ("duplicate", name))
        grids[name] = (i + 1, block)
    return grids


def check_grid(grid, mesh, rows, geometry):
    n = len(rows)
    require(grid.GetNumberOfCells() == n, ("cell count", n))
    np.testing.assert_array_equal(
        vtk_to_numpy(grid.GetPoints().GetData()), mesh["vertices"]
    )
    for i, face in enumerate(mesh["elements"]):
        ids = grid.GetCell(i).GetPointIds()
        require(
            grid.GetCellType(i) == 7
            and [ids.GetId(j) for j in range(ids.GetNumberOfIds())] == face["vertices"],
            ("topology", i),
        )
    fields = np.array([r["fields"] for r in rows])
    expected = {
        "surfel_id": np.arange(n),
        "centroid": [g[0] for g in geometry],
        "normal": [g[1] for g in geometry],
        "area": [g[2] for g in geometry],
        "density": fields[:, 0],
        "velocity": fields[:, 1:4],
        "pressure_fluctuation": fields[:, 4],
    }
    cell = grid.GetCellData()
    maximum = 0.0
    for name, reference in expected.items():
        array = cell.GetArray(name)
        require(array is not None, ("missing cell array", name))
        values = vtk_to_numpy(array)
        require(
            array.GetNumberOfTuples() == n and values.shape == np.shape(reference),
            (name, values.shape),
        )
        require(
            values.dtype.itemsize == 8
            and values.dtype.kind in ("iu" if name == "surfel_id" else "f"),
            (name, values.dtype),
        )
        if name in ("normal", "centroid", "area"):
            error = np.max(
                np.abs(values - reference) / np.maximum(1, np.abs(reference))
            )
            maximum = max(maximum, error)
            require(error <= 1e-12, (name, error))
        else:
            np.testing.assert_array_equal(values, reference)
    return float(cell.GetArray("density").GetTuple1(0)), float(maximum)


def snapshot(grid):
    # Small P2-G fixture only. Report actual VTK arrays for cross-reader checks.
    stream = []
    for i in range(grid.GetNumberOfCells()):
        ids = grid.GetCell(i).GetPointIds()
        stream.extend(
            [
                3,
                ids.GetNumberOfIds(),
                *(ids.GetId(j) for j in range(ids.GetNumberOfIds())),
            ]
        )
    values = {
        "connectivity": stream,
        "coordinates": vtk_to_numpy(grid.GetPoints().GetData()).tolist(),
    }
    for name in (
        "surfel_id",
        "area",
        "centroid",
        "normal",
        "density",
        "velocity",
        "pressure_fluctuation",
    ):
        values[name] = vtk_to_numpy(grid.GetCellData().GetArray(name)).tolist()
    return values


def verify(path, mode, records=None):
    snapshots = []
    reference = HERE / "reference"
    source = json.loads((reference / "dual_rotor.json").read_text())
    surfaces = source["surfaces"]
    oracle = [
        json.loads(row)
        for row in (reference / "analytic.jsonl").read_text().splitlines()
    ]
    samples = {(r["surface"], r["step"], r["surfel_id"]): r for r in oracle}
    geometry = {(name, i): (c, n, a) for name, _, i, c, n, a in analytic_faces(False)}
    reader = (
        Xdmf3ReaderT(FileName=[str(path)])
        if mode == "xdmf3"
        else XDMFReader(FileNames=[str(path)])
    )
    reader.UpdatePipelineInformation()
    times = list(reader.TimestepValues)
    require(times == [0.5, 1.0, 1.5, 2.0], times)
    selector = None
    if mode == "xdmf2":
        choices = list(reader.GridStatus.Available)
        require({surface_id(s) for s in choices} == set(surfaces), choices)
    else:
        selector = ExtractBlock(Input=reader)
    for frame in ORDER:
        time = times[frame - 1]
        if mode == "xdmf2":
            reader.GridStatus = choices
        complete = blocks(reader, time)
        require(set(complete) == set(surfaces), (time, list(complete)))
        for name, mesh in surfaces.items():
            cid, grid = complete[name]
            ids = range(len(mesh["elements"]))
            rows = [samples[name, frame * 2, i] for i in ids]
            metrics = [geometry[name, i] for i in ids]
            first, error = check_grid(grid, mesh, rows, metrics)
            if records is not None:
                full = snapshot(grid)
            if mode == "xdmf2":
                reader.GridStatus = [s for s in choices if surface_id(s) == name]
                chosen = blocks(reader, time)
            else:
                selector.Selectors = [f"//*[@cid='{cid}']"]
                chosen = blocks(selector, time)
            require(list(chosen) == [name], (frame, name, list(chosen)))
            single, other = check_grid(chosen[name][1], mesh, rows, metrics)
            require(first == single, (name, frame))
            if records is not None:
                require(
                    full == snapshot(chosen[name][1]),
                    ("selection mismatch", name, frame),
                )
                snapshots.append(dict(frame=frame, time=time, name=name, arrays=full))
            print(
                mode,
                frame,
                time,
                name,
                len(rows),
                "full+selected PASS",
                first,
                max(error, other),
                flush=True,
            )
    if selector is not None:
        Delete(selector)
    Delete(reader)
    if records is not None:
        with records.open("x") as output:
            json.dump(snapshots, output, allow_nan=False)
    print("PASS", mode, "ParaView", GetParaViewVersion(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--reader", choices=("xdmf3", "xdmf2"), default="xdmf3")
    parser.add_argument("--records", type=Path)
    args = parser.parse_args()
    verify(args.entry.resolve(strict=True), args.reader, args.records)
