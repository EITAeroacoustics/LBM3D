"""Check the four-level sphere sensitivity generators without running a solver."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_domain_sensitivity_cases as domain  # noqa: E402
import generate_grid_sensitivity_cases as grid  # noqa: E402
from sphere_layout_reference import read_layout, write_layout  # noqa: E402
from sphere_test_common import sha256_file  # noqa: E402
from T41_l5_package_support import input_settings  # noqa: E402


class SensitivityTest(unittest.TestCase):
    def test_base_grid_mismatch_precedes_output(self):
        with tempfile.TemporaryDirectory() as directory:
            layout = Path(directory) / "wrong"
            output = Path(directory) / "out"
            write_layout(layout, [[(0, 0, 0, 8, 8, 8)]] * 4)
            for module in (domain, grid):
                with (
                    self.subTest(module=module.__name__),
                    patch.object(
                        sys, "argv", ["test", str(output), "--base-layout", str(layout)]
                    ),
                    redirect_stderr(StringIO()) as errors,
                ):
                    with self.assertRaises(SystemExit) as failure:
                        module.main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn("four-level sphere layout", errors.getvalue())
                    self.assertFalse(output.exists())

    def test_lateral_case_writes_one_shifted_sphere(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "T33_sparse_sphere.write_sphere_stl",
                side_effect=AssertionError("default sphere"),
            ),
            patch.object(
                domain, "write_sphere_stl", wraps=domain.write_sphere_stl
            ) as write,
        ):
            output = Path(directory) / "lateral"
            domain.write_case(
                output,
                read_layout(domain.DEFAULT_LAYOUT),
                (0, 0, 0),
                (384, 256, 256),
                (96, 128, 128),
                (0, 16, 16),
                sha256_file(domain.DEFAULT_LAYOUT),
            )
            stl = output / "sphere.stl"
            write.assert_called_once_with(stl, (96, 128, 128), 6.0, 5)
            settings = input_settings((output / "inputs").read_text())
            self.assertEqual(settings["surface.stl_file"], str(stl))
            self.assertEqual(settings["sphere.center_y"], "128")
            self.assertEqual(settings["sphere.center_z"], "128")
            self.assertTrue(stl.is_file())


if __name__ == "__main__":
    unittest.main()
