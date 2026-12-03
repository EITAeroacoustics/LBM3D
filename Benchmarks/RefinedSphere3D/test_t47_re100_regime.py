"""Check that Re=100 wake diagnostics exclude cut/solid artefacts."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from T47_re100_regime import (  # noqa: E402
    FORNBERG_REAR_DIAMETER,
    analyze,
    fluid_fractions,
    interpolate_axis,
    prepare,
    reattachment,
    ring_metrics,
    surfel_snapshot_sha256,
)


class Re100RegimeTest(unittest.TestCase):
    def test_prepared_centreline_extends_beyond_finest_shell(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            package.mkdir()
            (package / "Complete").write_text("LBM3D_CASE_V13\n")
            (package / "Header").write_text(
                "LBM3D_CASE_V13\ndimensionless\n2 3 0 0 0 0\n0 0 0\n"
                "1 0.1 0 0 1\n2\n0 32 0 32 0 32\n"
            )
            layout = root / "layout.txt"
            layout.write_text(
                "LBM3D_REFINEMENT_LAYOUT_V1\n4 4\n"
                "0 0 0 0 32 32 32\n1 0 0 0 8 8 8\n"
                "2 0 0 0 8 8 8\n3 0 0 0 8 8 8\n"
            )
            for level in range(4):
                surfels = package / f"Level{level}" / "Surfels"
                surfels.mkdir(parents=True)
                (surfels / "Box_0").write_text("LBM3D_SURFELS_V2 0 0 0\n")
            inputs = root / "inputs"
            inputs.write_text(
                "case.kind = sphere_static\n"
                "sphere.inlet_outlet = 1\n"
                "geometry.is_periodic = 0 1 1\n"
                "refinement.n_levels = 4\n"
                f"package.path = {package}\n"
                "package.reflected_transport = 1\n"
                f"refinement.layout_file = {layout}\n"
                "sphere.radius = 1\nsphere.ux = 0.1\n"
                "sphere.center_x = 4\nsphere.center_y = 16\n"
                "sphere.center_z = 16\n"
                "sphere.wake_perturbation_amplitude = 0.01\n"
                "sphere.subdivisions = 2\n"
                "amr.n_cell = 32 32 32\n"
                "geometry.prob_lo = 0 0 0\ngeometry.prob_hi = 32 32 32\n"
            )
            report = prepare(inputs, root / "points.csv", root / "metadata.json")
            self.assertGreater(report["centerline_range_from_rear_d"][1], 1.5)
            self.assertEqual(
                report["centerline_count"], 4 * report["centerline_station_count"]
            )
            self.assertEqual(report["sample_count"], report["centerline_count"] + 96)
            evidence_names = (
                "input_sha256",
                "package_header_sha256",
                "layout_sha256",
                "sample_points_input_sha256",
            )
            trial = {
                "status": "trial_complete",
                "case": {"reynolds": 100},
                "evidence": {name: report[name] for name in evidence_names},
                "summary": {
                    "completed_tstar": 10.0,
                    "window": {"start_tstar": 0.0, "end_tstar": 10.0},
                },
            }
            with self.assertRaisesRegex(ValueError, "final-tail"):
                analyze(report, trial, [])

    def test_symmetric_cell_values_interpolate_to_the_wake_axis(self) -> None:
        rows = []
        for y in (-0.5, 0.5):
            for z in (-0.5, 0.5):
                rows.append(
                    {
                        "level": 1,
                        "cell": (4, int(y > 0), int(z > 0)),
                        "cell_x": 4.5,
                        "cell_y": y,
                        "cell_z": z,
                        "ux": -0.2 + 0.1 * y + 0.2 * z + 0.05 * y * z,
                        "fluid_fraction": 1.0,
                    }
                )
        axis, report = interpolate_axis(rows, (0.0, 0.0, 0.0))
        self.assertEqual(report["fully_fluid_interpolated_stations"], 1)
        self.assertAlmostEqual(axis[0]["ux"], -0.2)

    def test_fornberg_centre_radius_value_is_converted_from_sphere_rear(self) -> None:
        self.assertAlmostEqual(FORNBERG_REAR_DIAMETER, 0.8735)

    def test_cut_cell_sign_change_does_not_define_reattachment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            surfels = root / "Level0" / "Surfels"
            surfels.mkdir(parents=True)
            # The near-surface positive value is a cut cell. The full-fluid
            # recovery is bracketed by x=3.5 and x=4.5 instead.
            (surfels / "Box_0").write_text("LBM3D_SURFELS_V2 0 0 0\n")
            cut_box = surfels / "Box_1"
            cut_box.write_text("LBM3D_SURFELS_V2 1 1 0\n2 0 0 0.2 0 0 0\n")
            rows = [
                {"level": 0, "cell": (1, 0, 0), "cell_x": 1.5, "ux": -0.3},
                {"level": 0, "cell": (2, 0, 0), "cell_x": 2.5, "ux": 0.1},
                {"level": 0, "cell": (3, 0, 0), "cell_x": 3.5, "ux": -0.1},
                {"level": 0, "cell": (4, 0, 0), "cell_x": 4.5, "ux": 0.1},
                {"level": 0, "cell": (5, 0, 0), "cell_x": 5.5, "ux": 0.1},
                {"level": 0, "cell": (6, 0, 0), "cell_x": 6.5, "ux": 0.1},
            ]
            fluid_fractions(rows, root, 1.0, 1)
            wake = reattachment(rows, rear=1.0, diameter=2.0, coarse_width=1.0)
            zero = wake["first_recovery_zero"]
            self.assertEqual(rows[1]["fluid_fraction"], 0.2)
            self.assertAlmostEqual(zero["x"], 4.0)
            self.assertAlmostEqual(zero["from_rear_in_diameter"], 1.5)
            self.assertEqual(
                [cell["fluid_fraction"] for cell in zero["bracketing_cells"]],
                [1.0, 1.0],
            )
            self.assertGreaterEqual(
                zero["downstream_positive_support"]["verified_distance_from_rear_d"],
                1.5,
            )
            original_snapshot = surfel_snapshot_sha256(root, 1)
            cut_box.write_text(cut_box.read_text().replace("0.2", "0.3"))
            self.assertNotEqual(original_snapshot, surfel_snapshot_sha256(root, 1))

    def test_positive_spike_or_axis_gap_does_not_end_the_wake(self) -> None:
        velocities = (-0.2, 0.01, -0.1, 0.1, 0.1, 0.1)
        rows = [
            {
                "level": 0,
                "cell": (index, 0, 0),
                "cell_x": index + 0.5,
                "ux": ux,
                "fluid_fraction": 1.0,
            }
            for index, ux in enumerate(velocities, start=1)
        ]
        wake = reattachment(rows, rear=1.0, diameter=2.0, coarse_width=1.0)
        self.assertEqual(wake["rejected_short_or_interrupted_crossings"], 1)
        self.assertAlmostEqual(wake["first_recovery_zero"]["x"], 4.0)
        interrupted = rows[:4]
        self.assertIsNone(
            reattachment(interrupted, 1.0, 2.0, 1.0)["first_recovery_zero"]
        )
        missing_middle_cell = [rows[0], rows[1], rows[3], rows[4], rows[5]]
        self.assertIsNone(
            reattachment(missing_middle_cell, 1.0, 2.0, 1.0)["first_recovery_zero"]
        )

    def test_axisymmetric_ring_has_no_spurious_swirl(self) -> None:
        rows = []
        for index in range(16):
            angle = 2.0 * math.pi * index / 16
            rows.append(
                {
                    "level": 0,
                    "cell": (0, index, 0),
                    "cell_x": 1.5,
                    "cell_y": math.cos(angle),
                    "cell_z": math.sin(angle),
                    "ux": 0.08,
                    "uy": 0.02 * math.cos(angle),
                    "uz": 0.02 * math.sin(angle),
                    "fluid_fraction": 1.0,
                }
            )
        group = [
            {"first_point": 0, "point_count": 16, "downstream_d": 1.0, "radius_d": 0.5}
        ]
        report = ring_metrics(rows, group, (0.0, 0.0, 0.0), speed=0.1)[0]
        self.assertLess(report["axial_peak_to_peak_over_u"], 1.0e-12)
        self.assertLess(report["radial_peak_to_peak_over_u"], 1.0e-12)
        self.assertLess(report["maximum_absolute_swirl_over_u"], 1.0e-12)

    def test_radial_gradient_does_not_mimic_angular_asymmetry(self) -> None:
        rows = []
        for index in range(16):
            angle = 2.0 * math.pi * index / 16
            radius = 1.0 if index % 2 == 0 else 1.5
            radial_speed = 0.02 + 0.01 * radius
            rows.append(
                {
                    "level": 0,
                    "cell": (0, index, 0),
                    "cell_x": 1.5,
                    "cell_y": radius * math.cos(angle),
                    "cell_z": radius * math.sin(angle),
                    "ux": 0.05 + 0.02 * radius,
                    "uy": radial_speed * math.cos(angle),
                    "uz": radial_speed * math.sin(angle),
                    "fluid_fraction": 1.0,
                }
            )
        group = [
            {"first_point": 0, "point_count": 16, "downstream_d": 1.0, "radius_d": 0.5}
        ]
        report = ring_metrics(rows, group, (0.0, 0.0, 0.0), speed=0.1)[0]
        self.assertEqual(report["status"], "assessed")
        self.assertEqual(len(report["matched_radius_groups"]), 2)
        self.assertLess(report["axial_peak_to_peak_over_u"], 1.0e-12)
        self.assertLess(report["radial_peak_to_peak_over_u"], 1.0e-12)
        rows[0]["ux"] += 0.01
        perturbed = ring_metrics(rows, group, (0.0, 0.0, 0.0), speed=0.1)[0]
        self.assertGreater(perturbed["axial_peak_to_peak_over_u"], 0.09)

    def test_one_quadrant_cannot_claim_ring_axisymmetry(self) -> None:
        rows = []
        for index in range(4):
            angle = math.pi * (index + 1) / 10.0
            rows.append(
                {
                    "level": 0,
                    "cell": (0, index, 0),
                    "cell_x": 1.5,
                    "cell_y": math.cos(angle),
                    "cell_z": math.sin(angle),
                    "ux": 0.08,
                    "uy": 0.0,
                    "uz": 0.0,
                    "fluid_fraction": 1.0,
                }
            )
        report = ring_metrics(
            rows,
            [
                {
                    "first_point": 0,
                    "point_count": 4,
                    "downstream_d": 1.0,
                    "radius_d": 0.5,
                }
            ],
            (0.0, 0.0, 0.0),
            speed=0.1,
        )[0]
        self.assertEqual(report["status"], "not_evaluable")
        self.assertIsNone(report["axial_peak_to_peak_over_u"])


if __name__ == "__main__":
    unittest.main()
