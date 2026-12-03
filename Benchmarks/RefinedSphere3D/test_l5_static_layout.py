"""Small geometry checks for the static L5 sphere-shell generator."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from T42_l5_surface_shell import (  # noqa: E402
    CENTER,
    RADIUS,
    shell_blocks,
    sphere_triangles,
    triangle_intersects_cell,
)


class L5StaticLayoutTest(unittest.TestCase):
    def test_mesh_matches_sphere_resolution(self) -> None:
        triangles = sphere_triangles()
        self.assertEqual(len(triangles), 8192)
        for triangle in triangles:
            for point in triangle:
                self.assertAlmostEqual(math.dist(point, CENTER), RADIUS)

    def test_voxel_intersection_and_five_cell_support(self) -> None:
        triangle = ((96.01, 96.01, 96.01), (96.04, 96.01, 96.01), (96.01, 96.04, 96.01))
        source = (1536, 1536, 1536)
        self.assertTrue(triangle_intersects_cell(triangle, source))
        self.assertFalse(triangle_intersects_cell(triangle, (1540, 1536, 1536)))
        blocks, cells, _ = shell_blocks([triangle], block_edge=4)
        self.assertIn(source, cells)
        for delta in (-5, 5):
            target = tuple(value + delta for value in source)
            self.assertIn(tuple(value // 4 for value in target), blocks)


if __name__ == "__main__":
    unittest.main()
