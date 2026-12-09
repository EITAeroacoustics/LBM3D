"""Check that the composite plane converter preserves each physical plane."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from effective_plane_vtk import convert_composite_plane


class EffectivePlaneVtkTests(unittest.TestCase):
    def test_xy_and_xz_planes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for normal_axis in (1, 2):
                with self.subTest(normal_axis=normal_axis):
                    dimensions = (4, 1, 4) if normal_axis == 1 else (4, 4, 1)
                    source = folder / f"source_{normal_axis}.vtk"
                    target = folder / f"effective_{normal_axis}.vtk"
                    levels = [
                        0 if row < 2 and col < 2 else 1
                        for row in range(4)
                        for col in range(4)
                    ]
                    densities = [
                        1.0 if level == 0 else 1.0 + index / 100
                        for index, level in enumerate(levels)
                    ]
                    source.write_text(
                        "# vtk DataFile Version 3.0\n"
                        "composite plane\n"
                        "ASCII\nDATASET STRUCTURED_POINTS\n"
                        f"DIMENSIONS {dimensions[0]} {dimensions[1]} {dimensions[2]}\n"
                        "ORIGIN 0.5 0.5 0.5\n"
                        "SPACING 1 1 1\n"
                        "POINT_DATA 16\n"
                        "SCALARS rho double 1\nLOOKUP_TABLE default\n"
                        + "\n".join(map(str, densities))
                        + "\nVECTORS velocity double\n"
                        + "1 2 3\n" * 16
                        + "SCALARS refinement_level int 1\nLOOKUP_TABLE default\n"
                        + "\n".join(map(str, levels))
                        + "\n"
                    )
                    result = convert_composite_plane(source, target)
                    self.assertEqual(result["cells"], 13)
                    self.assertEqual(result["cells_per_level"], {0: 1, 1: 12})
                    lines = target.read_text().splitlines()
                    point_count = int(lines[4].split()[1])
                    points = [
                        tuple(map(float, line.split()))
                        for line in lines[5 : 5 + point_count]
                    ]
                    self.assertTrue(all(point[normal_axis] == 0.5 for point in points))
                    self.assertEqual(max(point[0] for point in points), 4.0)


if __name__ == "__main__":
    unittest.main()
