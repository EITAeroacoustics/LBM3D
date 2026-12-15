"""Check T08 log identity, sample clocks and completion without a GPU."""

from pathlib import Path
import tempfile
import unittest

from T08_gpu_smoke import parse_metrics


def smoke_log(ranks, steps):
    rows = [
        f"MPI initialized with {ranks} MPI processes",
        f"LBM_RUN_CONTROL max_step={steps}",
        f"LBM_RUN package=case ranks={ranks} boxes=8 cells=64,64,64 dt=1",
        "LBM_STORAGE mode=aa f_ncomp=19 f_ngrow=1 f_bytes=4 "
        "f_representation=rest_deviation macro_ncomp=0 macro_ngrow=0",
    ]
    rows.extend(
        f"LBM_METRICS step={step} time={step} cells=262144 mean_rho=1 "
        "mean_kinetic=0.00005 nonfinite=0 min_rho=0.99 min_f=0.02"
        for step in range(1 if steps else 0, steps + 1)
    )
    rows.extend(
        [
            "LBM_PRECISION real_bytes=8",
            f"CASE PACKAGE completed step={steps} time={steps}",
            "AMReX (26.11) finalized",
        ]
    )
    return "\n".join(rows) + "\n"


class SmokeMetrics(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "run.log"

    def parse(self, log, steps=10, ranks=4):
        self.path.write_text(log)
        return parse_metrics(self.path, steps, ranks)

    def test_zero_even_odd(self):
        for ranks, steps in ((1, 0), (2, 10), (4, 11)):
            result = self.parse(smoke_log(ranks, steps), steps, ranks)
            self.assertEqual(result["samples"], max(1, steps))
            self.assertEqual(result["initial"]["step"], 1 if steps else 0)
            self.assertEqual(result["final"]["time"], steps)

    def test_wrong_rank_count(self):
        with self.assertRaisesRegex(ValueError, "4 ranks"):
            self.parse(smoke_log(2, 10))

    def test_launcher_and_profile_tail(self):
        log = smoke_log(4, 10)
        self.assertEqual(self.parse(log + "Profiler elapsed: 0.1 s\n"), self.parse(log))
        with self.assertRaisesRegex(ValueError, "abnormal MPI termination"):
            self.parse(log + "node localhost exiting improperly.\n")

    def test_bad_metadata_or_sample(self):
        log = smoke_log(4, 10)
        for original, replacement in (
            ("4 MPI processes", "2 MPI processes"),
            ("ranks=4", "ranks=2"),
            ("ranks=4", "ranks=2 ranks=4"),
            ("64,64,64", "32,64,128"),
            ("dt=1", "dt=0.5"),
            ("dt=1", ""),
            ("step=1 time=1 ", "step=1.9 time=1 "),
            ("step=2 time=2 ", "step=1 time=1 "),
            ("time=3 ", "time=3.5 "),
            ("cells=262144", "cells=262143"),
            ("min_f=0.02", "min_f=nan"),
            ("min_f=0.02", "min_f=-1 min_f=0.02"),
            ("min_rho=0.99", ""),
            ("completed step=10", "completed step=9"),
            ("completed step=10 time=10", "completed step=10 time=11"),
        ):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.parse(log.replace(original, replacement, 1))

    def test_missing_repeated_or_reordered_records(self):
        rows = smoke_log(4, 10).splitlines(keepends=True)
        for index in range(2, len(rows)):
            for count in (0, 2):
                changed = rows.copy()
                changed[index] *= count
                with (
                    self.subTest(index=index, count=count),
                    self.assertRaises(ValueError),
                ):
                    self.parse("".join(changed))
        for first, second in ((2, 4), (4, 5), (-4, -2), (-2, -1)):
            changed = rows.copy()
            changed[first], changed[second] = changed[second], changed[first]
            with (
                self.subTest(first=first, second=second),
                self.assertRaises(ValueError),
            ):
                self.parse("".join(changed))


if __name__ == "__main__":
    unittest.main()
