"""pvpython read_volume_paraview.py OUTPUT SOLVER_LOG [--package V25] [--reference OUTPUT]."""

import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
from paraview import servermanager
from paraview.simple import Xdmf3ReaderT, Threshold, Delete
from vtkmodules.util.numpy_support import vtk_to_numpy

from T79_volume_layout import leaves
from read_xdmf_paraview import read_volumes, validate_xdmf

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def array(grid, name):
    return vtk_to_numpy(grid.GetCellData().GetArray(name)).copy()


def read_slice(path):
    validate_xdmf(path)
    reader = Xdmf3ReaderT(FileName=[str(path)])
    reader.UpdatePipeline()
    mesh = servermanager.Fetch(reader)
    Delete(reader)
    ids = vtk_to_numpy(mesh.GetCells().GetConnectivityArray())
    offsets = vtk_to_numpy(mesh.GetCells().GetOffsetsArray())
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    lower = np.minimum.reduceat(xyz[ids], offsets[:-1], axis=0)
    return (
        lower,
        array(mesh, "refinement_level"),
        array(mesh, "rho"),
        array(mesh, "velocity"),
    )


def read(root, volumes):
    validate_xdmf(root / "volume.xdmf")
    reader = Xdmf3ReaderT(FileName=[str(root / "volume.xdmf")])
    reader.UpdatePipeline()
    mesh = servermanager.Fetch(reader)
    snapshot = np.atleast_1d(reader.TimestepValues)
    assert len(snapshot) == 1
    digest = hashlib.sha256()
    grids = sorted(leaves(mesh), key=lambda g: (g.GetSpacing(), g.GetOrigin()))
    boxes = []
    for grid in grids:
        dx, dy, dz = grid.GetSpacing()
        assert dx == dy == dz
        start = np.rint(np.array(grid.GetOrigin()) / dx).astype(int)
        size = np.array(grid.GetDimensions()) - 1
        level = int(array(grid, "refinement_level")[0])
        boxes.append((level, start, start + size))
    slices = [
        read_slice(path)
        for path in sorted(root.glob("*.xdmf"))
        if path.stem in ("center_y", "center_z", "duct")
    ]
    matched = [0] * len(slices)
    total = mass = 0.0
    counts = np.zeros(4, dtype=np.int64)
    for grid, (level, lo, hi) in zip(grids, boxes, strict=True):
        width = grid.GetSpacing()[0]
        rho, vel, kind, valid, frac = [
            array(grid, k)
            for k in ("rho", "velocity", "cell_kind", "fluid_valid", "fluid_fraction")
        ]
        assert np.all(array(grid, "refinement_level") == level)
        assert np.all(array(grid, "cell_width") == width)
        assert len(rho) == np.prod(hi - lo)
        expected = np.full(tuple((hi - lo)[::-1]), 3, dtype=np.uint8)
        fraction = np.ones_like(expected, dtype=float)
        for child, start, end in boxes:
            if child != level + 1:
                continue
            a, b = np.maximum(start // 2, lo) - lo, np.minimum(end // 2, hi) - lo
            if np.all(b > a):
                region = tuple(
                    slice(x, y) for x, y in zip(a[::-1], b[::-1], strict=True)
                )
                expected[region] = 0
                fraction[region] = np.nan
        for (lev, i, j, k), value in volumes.items():
            if (
                lev == level
                and lo[0] <= i < hi[0]
                and lo[1] <= j < hi[1]
                and lo[2] <= k < hi[2]
            ):
                idx = (k - lo[2], j - lo[1], i - lo[0])
                assert expected[idx] == 3
                expected[idx] = 2 if value else 1
                fraction[idx] = min(1.0, value / width**3)
        assert np.array_equal(kind, expected.ravel())
        assert np.array_equal(frac, fraction.ravel(), equal_nan=True)
        keep = kind >= 2
        assert np.array_equal(valid, keep)
        assert np.isfinite(rho[keep]).all() and np.all(rho[keep] > 0)
        assert np.isfinite(vel[keep]).all()
        assert np.isnan(rho[~keep]).all() and np.isnan(vel[~keep]).all()
        counts += np.bincount(kind, minlength=4)
        total += np.sum(frac[keep]) * width**3
        mass += np.sum(frac[keep] * rho[keep]) * width**3
        for n, (xyz, lev, density, velocity) in enumerate(slices):
            ijk = np.floor(xyz / width).astype(int)
            use = (lev == level) & np.all((ijk >= lo) & (ijk < hi), axis=1)
            flat = np.ravel_multi_index(tuple((ijk[use] - lo).T[::-1]), expected.shape)
            assert np.array_equal(rho[flat], density[use])
            assert np.array_equal(vel[flat], velocity[use])
            matched[n] += len(flat)
        for values in (lo, hi, kind, valid, frac, rho, vel):
            digest.update(values.tobytes())
    assert matched and matched == [len(s[0]) for s in slices], (
        matched,
        [len(s[0]) for s in slices],
        boxes,
    )
    filt = Threshold(
        Input=reader,
        Scalars=["CELLS", "fluid_valid"],
        LowerThreshold=1,
        UpperThreshold=1,
    )
    filt.UpdatePipeline()
    actual = sum(g.GetNumberOfCells() for g in leaves(servermanager.Fetch(filt)))
    assert actual == counts[2] + counts[3]
    Delete(filt)
    Delete(reader)
    print(
        root.name,
        "time",
        snapshot,
        "regions",
        len(grids),
        "kinds",
        counts,
        "valid",
        actual,
        "plane counts",
        matched,
        "volume",
        total,
        "mass",
        mass,
        digest.hexdigest(),
    )
    return total, mass, digest.hexdigest(), snapshot.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    volumes = read_volumes(args.package) if args.package else {}
    root = args.output.resolve()
    cases = sorted(root.glob("s*-r*")) or [root]
    log = args.log.read_text()
    references = {}
    for directory in cases:
        result = read(directory, volumes)
        if directory != root:
            step = int(directory.name.split("-")[0][1:])
            assert references.setdefault(step, result) == result
            pattern = f"step={step}"
        else:
            pattern = r"step=\d+"
        if volumes:
            values = re.findall(
                rf"LBM_IBM_MASS {pattern} fluid_volume=(\S+) fluid_mass=(\S+)", log
            )
            assert values, directory
            np.testing.assert_allclose(
                result[:2], list(map(float, values[-1])), rtol=1e-12, atol=0
            )
        if args.reference:
            assert result == read(args.reference.resolve(), volumes)
    print("PASS")


if __name__ == "__main__":
    main()
