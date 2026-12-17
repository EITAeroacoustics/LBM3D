"""Run with pvpython. Verify actual polygon and point data after XDMF import."""

from pathlib import Path
import sys
from xml.etree import ElementTree

from paraview import servermanager
from paraview.simple import XDMFReader


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify(file):
    grids = ElementTree.parse(file).findall("./Domain/Grid")
    reader = XDMFReader(FileNames=[str(file)])
    reader.UpdatePipeline()
    output = servermanager.Fetch(reader)
    check(output.GetNumberOfBlocks() == len(grids), "missing grids")
    for i in range(0, len(grids), 2):
        title = grids[i].attrib["Name"]
        faces = output.GetBlock(i)
        dots = output.GetBlock(i + 1)
        n = int(grids[i].find("Topology").attrib["NumberOfElements"])
        check(n == faces.GetNumberOfCells() == dots.GetNumberOfPoints(), title)
        for field in ("surfel_id", "level", "patch_id", "area", "normal"):
            a = faces.GetCellData().GetArray(field)
            b = dots.GetPointData().GetArray(field)
            check(
                a and b and a.GetNumberOfTuples() == b.GetNumberOfTuples() == n, field
            )
            for j in range(n):
                check(a.GetTuple(j) == b.GetTuple(j), (title, field, j))
        for j in range(n):
            check(faces.GetCell(j).GetNumberOfPoints() >= 3, title)
        print("PASS", title, n)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
