"""Focused regression checks for the closure and handoff of SI measurements."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from .qualification import trace
from .restart import _slots, _compare, _history, _schedule


class Restart(unittest.TestCase):
    def test_phase_cut(self):
        self.assertEqual(_schedule(0.002, False), (31, 65))
        for rate in [-0.001, 0.001]:
            first, last = _schedule(rate, True)
            self.assertEqual(first % 2, 1)
            self.assertLess(first * abs(rate), 2 * np.pi)
            self.assertGreater((first + 1) * abs(rate), 2 * np.pi)
            self.assertGreater(last * abs(rate), 4 * np.pi)
        with self.assertRaises(ValueError):
            _schedule(0.0008, True)

    def test_global_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history"
            path.write_text("SI_PRESSURE 31 1 2\nSI_PRESSURE 32 3 4\n")
            np.testing.assert_array_equal(
                trace(path, 32, 2, first=31), [[1, 2], [3, 4]]
            )
            for start in (0, 30, 32, 33):
                with self.assertRaises(ValueError):
                    trace(path, 32, 2, first=start)
            path.write_text("SI_PRESSURE 0 1 2\nSI_PRESSURE 1 3 4\n")
            with self.assertRaises(ValueError):
                trace(path, 32, 2, first=31)

    def test_raw_slot_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for lo in (0, 24):
                path = folder / f"slots-31-{lo}.txt"
                path.write_text(
                    "".join(f"{x} {x} {x + 1}\n" for x in range(lo, lo + 24))
                )
            self.assertEqual(len(_slots(folder, 2, [31])), 48)
            text = path.read_text()
            for row in ("", "24 1 2\n", "47 1\n", "47 1 -2\n"):
                path.write_text(text.replace("47 47 48\n", row))
                with self.assertRaises(ValueError):
                    _slots(folder, 2, [31])

            path.write_text("".join(f"{i} 1 2\n" for i in range(48)))
            one = folder / "slots-31-0.txt"
            one.write_text(path.read_text())
            with self.assertRaisesRegex(ValueError, "Degenerate"):
                _slots(folder, 1, [31])

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            line = "31 " + " ".join(map(str, range(20)))
            (root / "Complete").write_text(line + "\n")
            item = "SI_RESTORED " + line + "\n"
            _history(item * 2, root, 31, 2)
            for value in (item, item + item.replace("19\n", "20\n"), item * 3):
                with self.assertRaises(ValueError):
                    _history(value, root, 31, 2)

    def test_independent_evidence(self):
        full = np.arange(24.0).reshape(4, 6)
        loads = np.array([[1, 0, 1], [2, 1, 2], [3, 0, 3.0]])
        ref = ({"a": "x", "b": "y"}, {"a": [1, 2], "b": [3, 4]}, full, loads, [1, 2])
        resumed = [{"b": "y"}, {"b": [3, 4]}, full[1:], loads[1:], [1, 2]]
        _compare(ref, resumed, 1, 3)
        for i, wrong in enumerate(
            [{"b": "z"}, {"b": [4, 3]}, full[:3], loads[:2], [1, 2.001]]
        ):
            with self.subTest(component=i), self.assertRaises(ValueError):
                _compare(ref, resumed[:i] + [wrong] + resumed[i + 1 :], 1, 3)
