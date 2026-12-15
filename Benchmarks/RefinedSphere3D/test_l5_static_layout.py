"""Small geometry checks for the static L5 sphere-shell generator."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parent))
from T42_l5_surface_shell import (  # noqa: E402
    CENTER,
    RADIUS,
    shell_blocks,
    sphere_solid_volume,
    sphere_triangles,
    triangle_intersects_cell,
)


REFERENCE_GEOMETRY = (
    Path(__file__).resolve().parent / "re250_d48_sub5_geometry_20261203.json"
)


class L5StaticLayoutTest(unittest.TestCase):
    def test_mesh_volume_tracks_subdivisions(self) -> None:
        reference = json.loads(REFERENCE_GEOMETRY.read_text())["solid_volume"]
        sub5 = sphere_solid_volume(5)
        sub6 = sphere_solid_volume(6)
        self.assertAlmostEqual(sub5, reference, delta=1.0e-8)
        self.assertGreater(sub6, sub5)
        self.assertLess(sub6, 4.0 * math.pi * RADIUS**3 / 3.0)
        self.assertEqual(len(sphere_triangles(6)), 32768)

    def test_mesh_matches_sphere_resolution(self) -> None:
        triangles = sphere_triangles()
        self.assertEqual(len(triangles), 8192)
        for triangle in triangles:
            for point in triangle:
                self.assertAlmostEqual(math.dist(point, CENTER), RADIUS)

    @patch("T42_l5_surface_shell.CELL_WIDTH", 2 * RADIUS / 96)
    def test_voxel_intersection_and_five_cell_support(self) -> None:
        triangle = ((96.01, 96.01, 96.01), (96.04, 96.01, 96.01), (96.01, 96.04, 96.01))
        source = (768, 768, 768)
        self.assertTrue(triangle_intersects_cell(triangle, source))
        self.assertFalse(triangle_intersects_cell(triangle, (772, 768, 768)))
        blocks, cells, _ = shell_blocks([triangle], block_edge=4)
        self.assertIn(source, cells)
        for delta in (-5, 5):
            target = tuple(value + delta for value in source)
            self.assertIn(tuple(value // 4 for value in target), blocks)


if __name__ == "__main__":
    unittest.main()
