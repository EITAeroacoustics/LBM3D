"""Verify T14 checks measured completion before sampling the duct planes."""

from pathlib import Path
import unittest

from Benchmarks.SquareDuct.T14_square_duct import check_run_log


class DuctLogTest(unittest.TestCase):
    run_line = "LBM_RUN package=case version=LBM3D_CASE_V24 units=dimensionless ranks=4 boxes=4 cells=32,8,32 nu=0.03"
    completed = "CASE PACKAGE completed step=8000 time=4000"
    finalized = "AMReX (26.11) finalized"

    def check(self, *lines):
        return check_run_log(Path("run.log"), "\n".join(lines), 32, 4, 8000, 4000)

    def test_complete_run(self):
        self.assertEqual(
            self.check(
                self.run_line, "LBM STEP 8000 ends.", self.completed, self.finalized
            ),
            (8000, 4000),
        )

    def test_reject_wrong_case_or_clock(self):
        for before, after in (
            ("ranks=4", "ranks=1"),
            ("32,8,32", "32,8,64"),
            ("step=8000", "step=80001"),
            ("time=4000", "time=3999.5"),
            ("time=4000", "time=nan"),
            ("time=4000", "time=bad"),
        ):
            with self.subTest(after=after), self.assertRaises(RuntimeError):
                self.check(
                    self.run_line.replace(before, after),
                    self.completed.replace(before, after),
                    self.finalized,
                )

    def test_missing_duplicate_or_reordered_markers(self):
        for lines in (
            (self.run_line, self.completed),
            (self.run_line, self.finalized),
            (self.run_line, self.completed, self.completed, self.finalized),
            (self.completed, self.run_line, self.finalized),
        ):
            with self.assertRaises(RuntimeError):
                self.check(*lines)
