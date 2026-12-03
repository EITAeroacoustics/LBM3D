"""Check compact shell support before running the expensive V13 preprocess."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from T38_l4_surface_shell import support_cells  # noqa: E402
from T41_l5_package_support import required_blocks  # noqa: E402
from T44_compact_support_shell import (  # noqa: E402
    rewritten_inputs,
    source_case,
    support_blocks,
)
from test_l5_package_support import write_package  # noqa: E402


class CompactSupportShellTest(unittest.TestCase):
    def test_actual_v13_records_include_direct_and_even_aa_slots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, _ = write_package(Path(directory))
            transport = package / "ReflectedTransport" / "Level_5" / "Box_0"
            transport.write_text(
                transport.read_text()
                .replace("T 512 512 512 2", "T 512 512 512 1")
                .replace("N 511 512 512", "N 510 512 512")
            )
            valid, guards, cuts, records = support_cells(
                package, finest_level=5, fine_width=0.03125
            )
            # S q=1 produces direct +x; T q=1 produces the even AA -x slot.
            self.assertIn((513, 512, 512), valid)
            self.assertIn((511, 512, 512), valid)
            self.assertIn((512, 512, 512), cuts)
            self.assertEqual(records["gradients"], 1)
            self.assertEqual(
                support_blocks(valid, guards), required_blocks(valid, guards, 4)
            )

    def test_buffer_crosses_four_cell_block_boundaries(self) -> None:
        required = support_blocks({(4, 8, 12)}, set())
        self.assertEqual(required, required_blocks({(4, 8, 12)}, set(), 4))
        self.assertEqual(len(required), 8)
        self.assertIn((0, 1, 2), required)
        self.assertIn((1, 2, 3), required)

    def test_incomplete_package_is_rejected_before_record_read(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            package, _ = write_package(Path(directory))
            (package / "Complete").unlink()
            with self.assertRaises(FileNotFoundError):
                source_case(package)

    def test_input_rewrite_changes_only_package_and_layout(self) -> None:
        source = (
            "case.kind = sphere_static\n"
            "package.path = /old/package\n"
            "refinement.layout_file = /old/layout\n"
            "amr.max_grid_size = 32\n"
        )
        rewritten = rewritten_inputs(source, Path("/new/package"), Path("/new/layout"))
        self.assertIn("package.path = /new/package\n", rewritten)
        self.assertIn("refinement.layout_file = /new/layout\n", rewritten)
        self.assertIn("amr.max_grid_size = 32\n", rewritten)
        with self.assertRaisesRegex(ValueError, "one package and one layout"):
            rewritten_inputs(
                source + "package.path = /duplicate\n", Path("/p"), Path("/l")
            )


if __name__ == "__main__":
    unittest.main()
