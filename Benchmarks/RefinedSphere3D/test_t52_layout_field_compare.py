"""Check canonical AA hashes across different FAB shapes and box orders."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T52_layout_field_compare import NCOMP, canonical_hashes, main  # noqa: E402


def packed(boxes: list[tuple[int, ...]]) -> bytes:
    return b"".join(
        struct.pack("<f", float(1000 * q + 100 * k + 10 * j + i))
        for x0, y0, z0, x1, y1, z1 in boxes
        for q in range(NCOMP)
        for k in range(z0, z1)
        for j in range(y0, y1)
        for i in range(x0, x1)
    )


class CanonicalFieldTest(unittest.TestCase):
    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,3", LBM_GPU_MAP="0")
    def test_invalid_device_creates_no_report(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "result"
            args = ["T52", __file__, root, root, str(out)]
            with (
                patch.object(sys, "argv", args),
                self.assertRaisesRegex(SystemExit, "outside CUDA_VISIBLE_DEVICES"),
            ):
                main()
            self.assertFalse(out.exists())

    def test_retiling_and_box_order_preserve_physical_hash(self) -> None:
        whole = [(0, 0, 0, 4, 2, 2)]
        split = [
            (2, 1, 0, 4, 2, 2),
            (0, 0, 0, 2, 1, 2),
            (0, 1, 0, 2, 2, 2),
            (2, 0, 0, 4, 1, 2),
        ]
        self.assertEqual(
            canonical_hashes(packed(whole), [whole]),
            canonical_hashes(packed(split), [split]),
        )

    def test_one_changed_population_is_detected(self) -> None:
        boxes = [(0, 0, 0, 2, 2, 2)]
        original = packed(boxes)
        altered = bytearray(original)
        altered[4 * 13] ^= 1
        before = canonical_hashes(original, [boxes])
        after = canonical_hashes(bytes(altered), [boxes])
        self.assertEqual(
            before["coverage_sha256_by_level"], after["coverage_sha256_by_level"]
        )
        self.assertNotEqual(
            before["field_sha256_by_level"], after["field_sha256_by_level"]
        )


if __name__ == "__main__":
    unittest.main()
