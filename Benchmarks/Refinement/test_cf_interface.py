import tempfile
import unittest
from pathlib import Path

from CF01_05_interface import MODES, acoustic, gpu_map_for_ranks, line_data


class InterfaceDiagnostics(unittest.TestCase):
    def test_active_gpu_mapping(self):
        self.assertEqual(gpu_map_for_ranks("0, 2, 0", 2), "0,2")
        for mapping in ("0,0,1,2", "0, ,2", "0", "1, 1"):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                gpu_map_for_ranks(mapping, 2)

    def test_identical_signals(self):
        for direction in (-1, 1):
            data = {
                (2, direction, 0, mode, t, i): (1 + 2**-14, direction * 2**-15, 0, 0)
                for t in range(35)
                for i in (35, 44)
                for mode in MODES.values()
            }
            metrics = acoustic(data, direction)
            self.assertEqual(metrics["reflection_peak"], 0)
            self.assertEqual(metrics["transmission_peak"], 1)
            self.assertAlmostEqual(metrics["fine"]["phase_degrees"], 0)
            upstream = 35 if direction > 0 else 44
            data[2, direction, 0, "coupled", 20, upstream] = (
                1 + 2**-13,
                direction * 2**-15,
                0,
                0,
            )
            self.assertAlmostEqual(
                acoustic(data, direction)["reflection_peak"],
                2**-15 / metrics["incident"],
            )

    def test_incomplete_or_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "line.log"
            row = "CF_LINE 1 0 0 96 1 0 32 1 0 0 0\n"
            for content, reason in [
                (row, "Incomplete"),
                (row * 2, "Invalid"),
                (row.replace("32 1", "32 nan"), "Malformed"),
            ]:
                log.write_text(content)
                with self.assertRaisesRegex(ValueError, reason):
                    line_data(log)
