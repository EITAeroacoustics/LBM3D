"""Generate non-cubic XDMF grids with h5py, then verify with pvpython --read."""

from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")

BLOCKS = [(2, 3, 4), (2, 3, 4), (3, 2, 5)]


def dims(shape):
    return " ".join(map(str, shape))


def generate(root):
    import h5py

    root.mkdir(parents=True)
    with (
        h5py.File(root / "trial.h5", "x") as h5,
        (root / "trial.xdmf").open("x") as xml,
    ):
        print(
            '<Xdmf Version="3.0"><Domain><Grid Name="Snapshot" GridType="Collection" CollectionType="Temporal"><Grid Name="Volume" GridType="Collection" CollectionType="Spatial"><Time Value="4"/>',
            file=xml,
        )
        for block, shape in enumerate(BLOCKS):
            origin = (2 + block * 16, 3, 5)
            print(
                f'<Grid Name="Block{block}" GridType="Uniform"><Time Value="4"/><Topology TopologyType="3DCoRectMesh" Dimensions="{dims(n + 1 for n in shape)}"/><Geometry GeometryType="ORIGIN_DXDYDZ"><DataItem Dimensions="3" Format="XML" Precision="8">{dims(origin[::-1])}</DataItem><DataItem Dimensions="3" Format="XML" Precision="8">2 1 0.5</DataItem></Geometry>',
                file=xml,
            )
            rho = np.arange(np.prod(shape), dtype=float).reshape(shape) + 100 * (
                1 + block
            )
            valid = np.ones(shape, dtype=np.uint8)
            valid.flat[0] = 0
            rho.flat[0] = np.nan
            for name, array in (
                ("rho", rho),
                ("fluid_valid", valid),
                ("velocity", np.stack([rho, -rho, 2 * rho], axis=-1)),
            ):
                key = f"region{block}/{name}"
                h5[key] = array
                kind = "Vector" if array.ndim == 4 else "Scalar"
                number = "UInt" if array.dtype == np.uint8 else "Float"
                print(
                    f'<Attribute Name="{name}" Center="Cell" AttributeType="{kind}"><DataItem Dimensions="{dims(array.shape)}" NumberType="{number}" Precision="{array.itemsize}" Format="HDF">trial.h5:/{key}</DataItem></Attribute>',
                    file=xml,
                )
            print("</Grid>", file=xml)
        print("</Grid></Grid></Domain></Xdmf>", file=xml)


def leaves(mesh):
    if mesh.IsA("vtkCompositeDataSet"):
        iterator = mesh.NewIterator()
        iterator.InitTraversal()
        while not iterator.IsDoneWithTraversal():
            yield iterator.GetCurrentDataObject()
            iterator.GoToNextItem()
    else:
        yield mesh


def read(root):
    from paraview.simple import Xdmf3ReaderT, Threshold
    from paraview import servermanager
    from vtkmodules.util.numpy_support import vtk_to_numpy

    reader = Xdmf3ReaderT(FileName=[str(root / "trial.xdmf")])
    reader.UpdatePipeline()
    mesh = servermanager.Fetch(reader)
    print(mesh.GetClassName(), reader.TimestepValues)
    assert np.atleast_1d(reader.TimestepValues).tolist() == [4.0]
    grids = sorted(leaves(mesh), key=lambda g: g.GetBounds()[0])
    assert len(grids) == len(BLOCKS)
    for block, (shape, grid) in enumerate(zip(BLOCKS, grids, strict=True)):
        print(block, grid.GetBounds(), grid.GetNumberOfCells(), flush=True)
        z, y, x = shape
        start = 2 + block * 16
        assert grid.GetBounds() == (start, start + x * 0.5, 3, 3 + y, 5, 5 + 2 * z)
        rho, valid, velocity = [
            vtk_to_numpy(grid.GetCellData().GetArray(name))
            for name in ("rho", "fluid_valid", "velocity")
        ]
        expected = np.arange(np.prod(shape)) + 100 * (1 + block)
        assert valid[0] == 0 and np.all(valid[1:] == 1)
        assert np.isnan(rho[0]) and np.array_equal(rho[1:], expected[1:])
        assert np.array_equal(velocity[1:], np.column_stack((rho, -rho, 2 * rho))[1:])
    threshold = Threshold(
        Input=reader,
        Scalars=["CELLS", "fluid_valid"],
        LowerThreshold=1,
        UpperThreshold=1,
    )
    threshold.UpdatePipeline()
    count = sum(g.GetNumberOfCells() for g in leaves(servermanager.Fetch(threshold)))
    assert count == sum(np.prod(shape) - 1 for shape in BLOCKS)
    print("PASS", count)


if __name__ == "__main__":
    (read if "--read" in sys.argv else generate)(Path(sys.argv[1]).resolve())
