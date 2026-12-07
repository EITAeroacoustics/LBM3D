"""Check that sparse-sphere trial logs use the requested Reynolds number."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from T35_re250_sparse import parse_run  # noqa: E402


def solver_log(viscosity: float) -> str:
    return (
        "LBM_RUN_REFINED package=x version=LBM3D_CASE_V13 units=dimensionless "
        f"ranks=1 levels=4 level_cells=8,64,512,4096 ratio=2 nu={viscosity}\n"
        "LBM_COMPOSITE_METRICS step=1 levels=4 mass=1 momentum=0,0,0 kinetic=0\n"
        "LBM_COMPOSITE_METRICS step=2 levels=4 mass=1 momentum=0,0,0 kinetic=0\n"
        "LBM_IBM_FLUID_MASS step=1 fluid_volume=1 fluid_mass=1\n"
        "LBM_IBM_FLUID_MASS step=2 fluid_volume=1 fluid_mass=1\n"
        "LBM_IBM_LOAD step=1 force=0.1,0,0 torque=0,0,0\n"
        "LBM_IBM_LOAD step=2 force=0.1,0,0 torque=0,0,0\n"
        "LBM_IBM_MASS step=2 fluid_volume=1 fluid_mass=1\n"
        "CASE PACKAGE completed step=2 time=4 fine_step=16 level_steps=2,4,8,16\n"
        "[The Arena] max space (MB) used spread across MPI: [1 ... 1]\n"
    )


class T35ReynoldsTest(unittest.TestCase):
    def test_requested_reynolds_controls_viscosity_check(self) -> None:
        settings = {
            "version": "LBM3D_CASE_V13",
            "package": Path("x").resolve(),
            "speed": 0.1,
            "diameter": 12.0,
            "level_cells": [8, 64, 512, 4096],
            "coarse_dt": 2.0,
        }
        for reynolds in (100, 250, 300):
            with self.subTest(reynolds=reynolds):
                viscosity = 1.2 / reynolds
                summary, loads = parse_run(
                    solver_log(viscosity),
                    settings,
                    2,
                    1,
                    1,
                    1,
                    0.0,
                    1.0,
                    reynolds,
                )
                self.assertEqual(summary["completed_coarse_steps"], 2)
                self.assertEqual(len(loads), 2)
                with self.assertRaisesRegex(ValueError, "package differs"):
                    parse_run(
                        solver_log(viscosity).replace("fine_step=16", "fine_step=4"),
                        settings,
                        2,
                        1,
                        1,
                        1,
                        0.0,
                        1.0,
                        reynolds,
                    )
                with self.assertRaisesRegex(ValueError, "package differs"):
                    parse_run(
                        solver_log(viscosity),
                        {**settings, "package": Path("other-package").resolve()},
                        2,
                        1,
                        1,
                        1,
                        0.0,
                        1.0,
                        reynolds,
                    )
                with self.assertRaisesRegex(ValueError, "requested Re"):
                    parse_run(
                        solver_log(viscosity),
                        settings,
                        2,
                        1,
                        1,
                        1,
                        0.0,
                        1.0,
                        250 if reynolds != 250 else 300,
                    )


if __name__ == "__main__":
    unittest.main()
