"""Check the installed research utility against explicit, small cell sets."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_layout_reference import (  # noqa: E402
    check_layout,
    cover_region,
    extend_region,
    fill_parent_guard,
    merge_blocks,
    tiles,
)


def cells(boxes):
    return {
        (i, j, k)
        for x, y, z, x1, y1, z1 in boxes
        for i in range(x, x1)
        for j in range(y, y1)
        for k in range(z, z1)
    }


class LayoutAdapterTest(unittest.TestCase):
    def test_tiling_and_difference_preserve_a_hole(self):
        region = (0, 0, 0, 18, 8, 6)
        existing = [(4, 2, 2, 12, 6, 4)]
        parts = tiles(region, 8)
        self.assertEqual(cells(parts), cells([region]))
        self.assertTrue(all(b[d + 3] - b[d] <= 8 for d in range(3) for b in parts))
        self.assertEqual(
            cells(extend_region(region, existing)), cells(parts) - cells(existing)
        )
        self.assertEqual(extend_region(region, parts), [])

    def test_overlapping_guards_only_add_missing_blocks(self):
        parents = [(0, 0, 0, 4, 8, 8), (8, 0, 0, 12, 8, 8)]
        children = [(4, 4, 4, 12, 12, 12), (12, 4, 4, 20, 12, 12)]
        levels = [parents.copy(), children]
        self.assertEqual(fill_parent_guard(levels, 1), 4 * 8 * 8)
        self.assertEqual(levels[0][:2], parents)
        self.assertEqual(cells(levels[0]), cells([(0, 0, 0, 12, 8, 8)]))
        check_layout(levels)
        self.assertEqual(fill_parent_guard(levels, 1), 0)

    def test_merging_does_not_fill_concavity(self):
        expected = [(0, 0, 0, 4, 2, 2), (0, 2, 0, 2, 4, 2)]
        blocks = {(0, 0, 0), (1, 0, 0), (0, 1, 0)}
        self.assertEqual(cells(merge_blocks(blocks, 2, 8)), cells(expected))
        self.assertEqual(
            cells(cover_region(expected + [expected[0]], 2)), cells(expected)
        )

    def test_missing_utility_does_not_fall_back(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"LBM3D_LAYOUT": str(Path(directory) / "missing")}),
        ):
            with self.assertRaisesRegex(RuntimeError, "lbm3d_layout"):
                tiles((0, 0, 0, 8, 8, 8), 4)
