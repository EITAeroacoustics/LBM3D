"""Check that sparse-sphere trial logs use the requested Reynolds number."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from sphere_test_common import eb_bounds_index, eb_sponge_faces  # noqa: E402
from T33_sparse_sphere import input_text  # noqa: E402
from T35_re250_sparse import diagnostic_window_end, parse_run, parse_timing  # noqa: E402


def solver_log(viscosity: float) -> str:
    return (
        "LBM_RUN_REFINED package=x version=LBM3D_CASE_V24 units=dimensionless "
        f"ranks=1 levels=4 level_cells=8,64,512,4096 ratio=2 nu={viscosity} sponge_mode=none\n"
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
    def test_eb_bounds_after_optional_sponge(self) -> None:
        header = [
            "LBM3D_CASE_V24",
            "dimensionless",
            "2 3 4 4 4 4",
            "0 0 0",
            "0 1 1",
            "1 0.1 0 0",
        ]
        bounds = "0 384 0 192 0 192"
        geometry = "AMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0"
        self.assertEqual(eb_bounds_index([*header, geometry, "0", bounds]), 8)
        sponge = [
            *header,
            geometry,
            "2",
            "((0,0,0) (3,95,95) (0,0,0)) 0 0 0.15",
            "((0,0,0) (191,3,95) (0,0,0)) 1 0 0.20",
            bounds,
        ]
        self.assertEqual(eb_bounds_index(sponge), 10)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            eb_bounds_index(sponge[:-1])
        with self.assertRaisesRegex(ValueError, "metadata"):
            eb_bounds_index([*header, geometry, "7", bounds])

    def test_x_sponge_must_match_declared_faces(self) -> None:
        def source(widths=None):
            return input_text(
                Path("package"),
                Path("layout"),
                5,
                stl_file=Path("sphere.stl"),
                x_sponge_cells=widths,
            )

        prefix = [
            "LBM3D_CASE_V24",
            "dimensionless",
            "2 3 0 0 0 0",
            "0 0 0",
            "0 1 1",
            "1 0.1 0 0",
        ]
        geometry = "AMReX_EB2 D3Q19_SUBSTEP_V1 4 1e-12 0"
        bounds = "0 384 0 192 0 192"
        plain = [*prefix, geometry, "0", bounds]
        self.assertNotIn("sponge.", source())
        self.assertEqual(eb_sponge_faces(plain, source()), {})
        self.assertEqual(eb_sponge_faces(plain, source((0, 0))), {})
        header = [
            *prefix,
            geometry,
            "2",
            "((0,0,0) (11,95,95) (0,0,0)) 0 0 0.14999999999999999",
            "((180,0,0) (191,95,95) (0,0,0)) 0 1 0.15",
            bounds,
        ]
        text = source((12, 12))
        self.assertEqual(
            eb_sponge_faces(header, text),
            {
                face: {"thickness_cells": 12, "maximum_strength": 0.15}
                for face in ("x_min", "x_max")
            },
        )
        for wrong in (
            source(),
            source((0, 12)),
            source((11, 12)),
            text + "sponge.x_min.maximum_strength = 0.12\n",
        ):
            with self.assertRaisesRegex(ValueError, "differ from the package"):
                eb_sponge_faces(header, wrong)
        header[8] = header[8].replace("11,95", "11,94")
        with self.assertRaisesRegex(ValueError, "box for x_min"):
            eb_sponge_faces(header, text)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            source((-1, 12))

    def test_timing_summary_matches_the_measured_window(self) -> None:
        summary = parse_timing(
            "LBM_TIMING_START step=10\n"
            "LBM_REFINED_TIMING steps=20 elapsed_max_s=0.690836217 "
            "sec_per_step=0.03454181085\n"
        )
        self.assertEqual(summary["warmup_coarse_steps"], 10)
        self.assertEqual(summary["measured_coarse_steps"], 20)
        self.assertEqual(summary["elapsed_max_seconds"], 0.690836217)
        self.assertEqual(summary["seconds_per_coarse_step"], 0.03454181085)
        self.assertFalse(summary["collects_body_loads"])

    def test_historical_timing_window_is_not_current(self) -> None:
        with self.assertRaisesRegex(ValueError, r"10\+20 step marker"):
            parse_timing(
                "LBM_TIMING_START step=10\n"
                "LBM_REFINED_TIMING steps=50 elapsed_max_s=1 sec_per_step=0.02\n"
            )

    def test_preflight_uses_the_load_clock_at_window_edges(self) -> None:
        settings = {"speed": 0.1, "diameter": 12.0, "coarse_dt": 2.0}
        # The sixth coarse step is the second sample in the closed window.
        self.assertEqual(diagnostic_window_end(settings, 10, 2, 0.06, 0.1), 0.1)
        with self.assertRaisesRegex(ValueError, "at least two load samples"):
            diagnostic_window_end(settings, 10, 2, math.nextafter(0.1, math.inf), 0.14)
        # The default endpoint must include the final load even if multiplying
        # the step by dt before scaling would round one float lower.
        self.assertEqual(diagnostic_window_end(settings, 81, 1, 0.0, None), 1.35)

    def test_requested_reynolds_controls_viscosity_check(self) -> None:
        settings = {
            "version": "LBM3D_CASE_V24",
            "package": Path("x").resolve(),
            "speed": 0.1,
            "diameter": 12.0,
            "level_cells": [8, 64, 512, 4096],
            "coarse_dt": 2.0,
            "sponge_faces": {},
            "domain_cells": (2, 2, 2),
        }
        overlap = {
            **settings,
            "sponge_faces": {
                "x_min": {"thickness_cells": 1},
                "y_max": {"thickness_cells": 1},
            },
        }
        log = solver_log(0.0048).replace(
            "sponge_mode=none",
            "sponge_mode=precomputed sparse_cells=6 sponge_overlap=rss_local_max_cap",
        )
        parse_run(log, overlap, 2, 1, 1, 1, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "sponge coverage"):
            parse_run(
                log.replace("cells=6 ", "cells=8 "), overlap, 2, 1, 1, 1, 0.0, 1.0
            )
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
