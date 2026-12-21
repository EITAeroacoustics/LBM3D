"""Check paired field replay and C-order hashing without requiring HDF5 or a GPU."""

import hashlib
import unittest
from unittest.mock import MagicMock

from Tests.Core.field_io_benchmark import update_digest


class FieldDigestTest(unittest.TestCase):
    def test_complete_rows_and_short_tail(self):
        for rows, width in ((0, 8), (1, 8), (9, 256 * 1024), (2, (1 << 20) + 1)):
            with self.subTest(rows=rows, width=width):
                data = [bytes([i]) * width for i in range(rows)]
                field = MagicMock(size=rows * width, nbytes=rows * width)
                field.__len__.return_value = rows

                def read(key):
                    batch = data if key is Ellipsis else data[key]
                    self.assertLessEqual(len(batch) * width, max(width, 1 << 20))
                    return memoryview(b"".join(batch))

                field.__getitem__.side_effect = read
                actual = hashlib.sha256(b"field")
                update_digest(actual, field)
                expected = hashlib.sha256(b"field" + b"".join(data))
                self.assertEqual(actual.digest(), expected.digest())
                if not rows:
                    field.__getitem__.assert_not_called()
