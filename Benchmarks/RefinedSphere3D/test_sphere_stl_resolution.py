"""Check that the D192 sphere mesh resolves each triangle edge within one cell."""

import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_test_common import (  # noqa: E402
    binary_stl_solid_volume,
    sphere_max_edge_length,
    write_sphere_stl,
)


class SphereStlResolutionTest(unittest.TestCase):
    def test_d192_edge_limit(self) -> None:
        finest_cell_width = 1.0 / 16.0
        self.assertGreater(sphere_max_edge_length(6.0, 7), finest_cell_width)
        self.assertLessEqual(sphere_max_edge_length(6.0, 8), finest_cell_width)

    def test_binary_stl_records_and_stored_edge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.stl"
            maximum_edge = write_sphere_stl(path, (96.0, 96.0, 96.0), 6.0, 2)
            data = path.read_bytes()
            face_count = struct.unpack_from("<I", data, 80)[0]
            self.assertEqual(face_count, 8 * 4**2)
            self.assertEqual(len(data), 84 + 50 * face_count)
            stored_maximum_edge = 0.0
            for face in range(face_count):
                coordinates = struct.unpack_from("<12fH", data, 84 + 50 * face)
                points = [coordinates[start : start + 3] for start in (3, 6, 9)]
                stored_maximum_edge = max(
                    stored_maximum_edge,
                    *(
                        math.dist(points[a], points[b])
                        for a, b in ((0, 1), (1, 2), (2, 0))
                    ),
                )
            self.assertEqual(maximum_edge, stored_maximum_edge)

    def test_binary_stl_signed_volume(self) -> None:
        vertices = (
            ((0, 0, 0), (0, 1, 0), (1, 0, 0)),
            ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
            ((0, 0, 0), (0, 0, 1), (0, 1, 0)),
            ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tetrahedron.stl"
            with path.open("wb") as output:
                output.write(b"tetrahedron".ljust(80, b" "))
                output.write(struct.pack("<I", len(vertices)))
                for face in vertices:
                    output.write(
                        struct.pack(
                            "<12fH",
                            0.0,
                            0.0,
                            0.0,
                            *(coordinate for vertex in face for coordinate in vertex),
                            0,
                        )
                    )
            self.assertEqual(binary_stl_solid_volume(path), 1.0 / 6.0)


if __name__ == "__main__":
    unittest.main()
