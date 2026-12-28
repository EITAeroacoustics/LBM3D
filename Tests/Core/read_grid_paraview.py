"""pvpython read_grid_paraview.py volume.h5 volume.plt [volume.cgns]"""

import argparse
from pathlib import Path

import numpy as np
from paraview import servermanager, simple
from vtkmodules.util.numpy_support import vtk_to_numpy

from check_grid_formats import (
    attr,
    open_archive,
    overlap,
    reference,
    vector,
    volume_manifest,
)
from T79_volume_layout import leaves


def grids(path, plot, levels, time):
    factory = simple.AMReXBoxLibGridReader if plot else simple.CGNSSeriesReader
    reader = factory(FileNames=[str(path.resolve())])
    try:
        if plot:
            reader.Level = levels - 1
        else:
            reader.Bases = reader.Bases.Available
            reader.DoublePrecisionMesh = 1
        assert list(reader.TimestepValues) == [time], (path, reader.TimestepValues)
        reader.CellArrayStatus = reader.CellArrayStatus.Available
        reader.UpdatePipeline()
        # Fetch can flatten overlapping AMR. Retain the reader while visiting it.
        mesh = (
            reader.GetClientSideObject().GetOutputDataObject(0)
            if plot
            else servermanager.Fetch(reader)
        )
        yield from leaves(mesh)
    finally:
        simple.Delete(reader)


def compare(grid, regions, seen):
    cells = grid.GetCellData()

    def field(name):
        array = cells.GetArray(name)
        assert array is not None, (name, grid.GetBounds())
        return vtk_to_numpy(array)

    velocity = (
        field("Velocity").T
        if cells.HasArray("Velocity")
        else [field("u" + axis) for axis in "xyz"]
    )
    level = field("refinement_level")
    values = np.stack(
        [
            field("rho" if cells.HasArray("rho") else "Density"),
            *velocity,
            field("fluid_fraction"),
            field("cell_kind"),
            field("fluid_valid"),
            level,
            field("cell_width"),
        ]
    )
    extent = np.array(grid.GetExtent()).reshape(3, 2)
    size = extent[:, 1] - extent[:, 0]
    values = values.reshape(9, *size[::-1])
    origin = np.array(grid.GetBounds())[::2]
    matched = 0
    for group, lo, width, expected in regions[int(level[0])]:
        # Map the physical lower corner into this reference region's index space.
        offset = (origin - vector(group, "origin")) / vector(group, "spacing")
        start = np.rint(offset).astype(np.int64)
        hit = overlap(lo + start, size, lo, width)
        if not hit:
            continue
        np.testing.assert_allclose(offset, start, rtol=0, atol=1e-9)
        here, there = hit
        assert not seen[group.name][there].any(), (group.name, "duplicate cells")
        seen[group.name][there] = True
        want = expected[(slice(None), *there)]
        np.testing.assert_array_equal(values[(slice(None), *here)], want)
        matched += want[0].size
    assert matched == grid.GetNumberOfCells(), grid.GetBounds()
    return matched


def check(root, step, time, regions):
    fmt, rows = volume_manifest(root)
    plot = fmt == "plotfile"
    (row,) = [line for line in rows if line.split()[0] == str(step)]
    _, physical, levels, writers = row.split()
    assert (
        float(physical) == time and int(levels) == len(regions) and int(writers) > 0
    ), root
    frame = root / f"Step_{step}"
    inputs = [frame] if plot else sorted(frame.glob("rank_*.cgns"))
    seen = {
        g.name: np.zeros(data.shape[1:], dtype=bool)
        for groups in regions.values()
        for g, _, _, data in groups
    }
    total = 0
    for path in inputs:
        count = sum(
            compare(grid, regions, seen)
            for grid in grids(path, plot, len(regions), time)
        )
        assert count, path
        total += count
    assert all(mask.all() for mask in seen.values()), "Missing volume cells"
    print(f"PASS ParaView {root} step={step} levels={len(regions)} cells={total}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args()
    with open_archive(args.snapshot) as source:
        assert attr(source, "layout_version") == 4, "Expected a snapshot"
        regions = reference(source, source)
        for output in args.outputs:
            check(output, attr(source, "coarse_step"), attr(source, "time"), regions)
