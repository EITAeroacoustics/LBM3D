import os
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

from CF01_05_interface import MODES, acoustic, line_data, run_studies


class InterfaceDiagnostics(unittest.TestCase):
    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,0", clear=True)
    def test_active_gpu_mapping(self):
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as launch:
            root = Path(tmp) / "case"
            for mapping in ("0,0,1,2", "0, ,2", "0", "1, 1", "0,3"):
                with (
                    self.subTest(mapping=mapping),
                    patch.dict(os.environ, LBM_GPU_MAP=mapping),
                    self.assertRaises(SystemExit),
                ):
                    run_studies(root, Path(__file__), [1, 2], [])
            self.assertFalse(root.exists())
            launch.assert_not_called()
            with patch.dict(os.environ, LBM_GPU_MAP="0, 2, 0"):
                run_studies(
                    root,
                    Path(__file__),
                    [1, 2],
                    [("line", 1, ["test.study=line"]), ("stress", 2, [])],
                )
            one, two = launch.call_args_list
            self.assertIn("test.study=line", one.args[0])
            self.assertEqual(one.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(two.kwargs["env"]["LBM_GPU_MAP"], "0,2")
            self.assertNotIn("test.study=line", two.args[0])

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
