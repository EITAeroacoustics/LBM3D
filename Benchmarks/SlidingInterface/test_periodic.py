"""Production input and output contracts for the no-interface reference."""

import math
import tempfile
import unittest
from pathlib import Path

from .periodic import read_metrics, write_inputs

VELOCITY = (0.03125, -0.0625, 0.015625)
RUN = (
    "LBM_RUN package=package version=LBM3D_CASE_V23 units=dimensionless ranks=1 boxes=1 "
    "cells=8,8,8 blocking_factor=8,8,8 max_grid_size=32,32,32 prob_lo=0,0,0 "
    "prob_hi=8,8,8 boundary=0,0,0,0,0,0 force=0,0,0 nu=0.06 dt=1 tau=0.68 "
    "sponge_mode=none metrics_interval=3 field_summary=0 timing=0\n"
)
LOG = (
    RUN + "LBM_METRICS step=1 time=1 cells=512 mean_rho=1 mean_kinetic=0.002 "
    "nonfinite=0 min_rho=1 min_f=0.024\n"
    "LBM_METRICS step=3 time=3 cells=512 mean_rho=1.015625 mean_kinetic=0.003 "
    "nonfinite=0 min_rho=0.98 min_f=0.021\n"
    "CASE PACKAGE completed step=3 time=3\n"
)
HEADER = "coarse_step,time,point,x,y,z,level,level_step,i,j,k,rho,ux,uy,uz\n"


def probes(steps: int, velocity: tuple[float, float, float]) -> str:
    rows = [HEADER]
    for step in range(1, steps + 1):
        for point, index in enumerate((0, 4, 7)):
            position = index + 0.5
            row = (step, step, point, position, position, position, 0, step)
            row += (index, index, index, 1, *velocity)
            rows.append(",".join(map(str, row)) + "\n")
    return "".join(rows)


class PeriodicReference(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.log = self.directory / "solver.log"
        self.series = self.directory / "probes.csv"

    def test_inputs(self):
        write_inputs(self.directory, 20, VELOCITY, 3, 0.06)
        preprocess = (self.directory / "preprocess.inputs").read_text()
        run = (self.directory / "run.inputs").read_text()
        self.assertIn("case.type = uniform\n", preprocess)
        self.assertIn("domain.upper_corner = 20 20 20\n", preprocess)
        self.assertIn("grid.cell_counts = 20 20 20\n", preprocess)
        self.assertIn("grid.blocking_factors = 4 4 4\n", preprocess)
        self.assertIn("initial.velocity = 0.03125 -0.0625 0.015625\n", preprocess)
        for axis in "xyz":
            for side in ("min", "max"):
                self.assertIn(f"boundary.{axis}_{side}.type = periodic\n", preprocess)
        self.assertNotRegex(preprocess + run, r"(sponge|force|surface|refinement)\.")
        self.assertIn("turbulence.model = laminar\n", run)
        self.assertIn("wall.model = resolved\n", run)
        self.assertIn("run.max_steps = 3\n", run)
        self.assertIn("probe.reference.interval_steps = 1\n", run)
        self.assertEqual(
            (self.directory / "points.csv").read_text(),
            "x,y,z\n0.5,0.5,0.5\n10.5,10.5,10.5\n19.5,19.5,19.5\n",
        )
        with self.assertRaises(FileExistsError):
            write_inputs(self.directory, 20, VELOCITY, 3, 0.06)

    def test_invalid_configuration(self):
        for args in (
            (2, VELOCITY, 3, 0.06),
            (8, (math.nan, 0, 0), 3, 0.06),
            (8, (0.15, 0.15, 0), 3, 0.06),
            (8, VELOCITY, 0, 0.06),
            (8, VELOCITY, 3, 0.0),
            (8, VELOCITY, 3, math.inf),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                write_inputs(self.directory, *args)
        self.assertFalse(list(self.directory.iterdir()))

    def test_pointwise_errors_and_global_reductions(self):
        self.log.write_text(LOG)
        self.series.write_text(
            probes(3, VELOCITY).replace(
                ",1,0.03125,-0.0625,0.015625\n", ",1.125,0.0,-0.125,0.0\n", 1
            )
        )
        result = read_metrics(self.directory, VELOCITY, 3)
        self.assertEqual(result["cells_per_axis"], 8)
        self.assertEqual(result["probe_rows"], 9)
        self.assertEqual(
            result["probe_max_abs_error"],
            {"rho": 0.125, "ux": 0.03125, "uy": 0.0625, "uz": 0.015625},
        )
        first, last = result["global_reductions"]
        self.assertEqual(first["relative_mass_error"], 0)
        self.assertEqual(last["relative_mass_error"], 0.015625)
        self.assertEqual(last["min_f"], 0.021)

    def test_one_step_at_rest(self):
        self.log.write_text(
            RUN.replace("metrics_interval=3", "metrics_interval=1")
            + "LBM_METRICS step=1 time=1 cells=512 mean_rho=1 mean_kinetic=0 "
            "nonfinite=0 min_rho=1 min_f=0.027\n"
            "CASE PACKAGE completed step=1 time=1\n"
        )
        rest = (0.0, 0.0, 0.0)
        self.series.write_text(probes(1, rest))
        result = read_metrics(self.directory, rest, 1)
        self.assertEqual(len(result["global_reductions"]), 1)
        self.assertEqual(max(result["probe_max_abs_error"].values()), 0.0)

    def test_invalid_or_incomplete_run(self):
        self.series.write_text(probes(3, VELOCITY))
        for before, after in (
            ("boundary=0", "boundary=1"),
            ("sponge_mode=none", "sponge_mode=precomputed"),
            ("force=0,0,0", "force=0,0,0.01"),
            ("dt=1", "dt=0.5"),
            ("cells=512", "cells=511"),
            ("nonfinite=0", "nonfinite=1"),
            ("min_f=0.021", "min_f=0"),
            ("min_f=0.021", ""),
            ("mean_kinetic=0.002", "mean_kinetic=nan"),
            ("step=3 time=3", "step=1 time=1"),
            ("LBM_METRICS step=1", "missing step=1"),
            ("CASE PACKAGE completed", "aborted"),
        ):
            self.log.write_text(LOG.replace(before, after, 1))
            with self.subTest(change=(before, after)), self.assertRaises(ValueError):
                read_metrics(self.directory, VELOCITY, 3)

    def test_unpublished_truncated_or_invalid_probes(self):
        self.log.write_text(LOG)
        data = probes(3, VELOCITY)
        for broken in (
            data[:-2],
            data.rsplit("\n", 2)[0] + "\n",
            data + data.splitlines()[-1] + "\n",
            data.replace("coarse_step", "reference_step"),
            data.replace("2,2,1,4.5", "2,2,0,4.5"),
            data.replace("1,1,0,0.5", "1,1,0,1.5"),
            data.replace("0.03125", "nan"),
            data.replace(",1,0.03125", ",0,0.03125"),
        ):
            self.series.write_text(broken)
            with self.subTest(data=broken), self.assertRaises(ValueError):
                read_metrics(self.directory, VELOCITY, 3)
        self.series.write_text(data)
        (self.directory / "probes.csv.partial").touch()
        with self.assertRaises(ValueError):
            read_metrics(self.directory, VELOCITY, 3)
