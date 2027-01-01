"""Check the four-level reference reductions with small in-memory fields."""

import hashlib
from itertools import product
from pathlib import Path
import unittest
from unittest.mock import patch

import T28_four_level as hierarchy
import T29_four_level_resolution as resolution
import T30_four_level_physics as physics


class FourLevelComparison(unittest.TestCase):
    def test_refined_production_progress(self):
        def sample(step):
            return (
                f"LBM_COMPOSITE_METRICS step={step} levels=4 mass=262144 "
                "momentum=0,0,0 kinetic=0.5\n"
                f"LBM_COMPOSITE_EXTREMA step={step} min_rho=0.99 min_f=2e-2 max_ma=0.04\n"
            )

        initial = sample(0) + (
            "CASE PACKAGE completed step=0 time=0 fine_step=0 level_steps=0,0,0,0"
        )
        self.assertTrue(physics.refined_progress_matches(initial, 0))
        self.assertFalse(physics.refined_progress_matches(initial, 1))
        log = (
            sample(1)
            + sample(2)
            + ("CASE PACKAGE completed step=2 time=2 fine_step=16 level_steps=2,4,8,16")
        )
        self.assertTrue(physics.refined_progress_matches(log, 2))
        for before, after in (
            ("completed step=2", "completed step=1"),
            ("time=2", "time=1"),
            ("fine_step=16", "fine_step=15"),
            ("2,4,8,16", "2,4,7,16"),
            ("EXTREMA step=1", "EXTREMA step=2"),
            ("METRICS step=1", "METRICS step=2"),
            ("0,0,0", "0,0"),
            ("2e-2", "-0.1"),
            ("2e-2", "1e999"),
        ):
            with self.subTest(before=before, after=after):
                self.assertFalse(
                    physics.refined_progress_matches(log.replace(before, after, 1), 2)
                )

    def test_bitwise_criteria(self):
        reference = hierarchy.FieldReference()
        check = (
            "HIERARCHY_LEVEL_CHECK ranks=2 levels=4 step=10 time=10 mass_initial=1 "
            "mass_final=1 momentum_initial=0,0,0 momentum_final=0,0,0 kinetic_final=0 "
            "max_mass_drift=0 max_momentum_drift=0"
        )
        log = (
            "HIERARCHY_FIELD_BITS levels=4 cells=4096,512,512,8 bytes=3\n"
            f"{check}\nHIERARCHY_LEVEL_PASS"
        )

        def passed(text, pattern=hierarchy.THIN_FIELD, code=0, raw=b"abc"):
            return reference.bitwise_result(
                (code, text, raw), Path("run.log"), pattern, 3, 2, 10
            )["passed"]

        large = log.replace("4096,512,512,8", "262144,262144,262144,262144")
        self.assertTrue(passed(large, physics.HIERARCHY_FIELD))
        self.assertFalse(passed(large))
        self.assertTrue(passed(log))
        self.assertFalse(passed(log, code=17))
        self.assertFalse(passed(log, raw=b"abd"))
        self.assertFalse(passed(log + "\n" + check))
        for old, new in (
            ("ranks=2", "ranks=4"),
            ("step=10", "step=1"),
            ("bytes=3", "bytes=2"),
            ("HIERARCHY_LEVEL_PASS", ""),
            ("mass_drift=0", "mass_drift=1e-8"),
            ("momentum_drift=0", "momentum_drift=1e-8"),
        ):
            with self.subTest(old=old):
                self.assertFalse(passed(log.replace(old, new)))

    def test_reference_reuses_hash_only_for_equal_bytes(self):
        digest = hashlib.sha256(b"abc").hexdigest()
        other = hashlib.sha256(b"abd").hexdigest()
        reference = hierarchy.FieldReference()
        with patch.object(hashlib, "sha256", wraps=hashlib.sha256) as compute:
            self.assertEqual(reference.compare(b"abc"), (True, digest))
            self.assertEqual(reference.compare(bytes([97, 98, 99])), (True, digest))
            compute.assert_called_once()
            self.assertEqual(reference.compare(b"abd"), (False, other))
            self.assertEqual(reference.compare(b"abc"), (True, digest))
            self.assertEqual(compute.call_count, 2)

    def test_interface_boundaries(self):
        for width, regions in (
            (128, hierarchy.REGIONS["center"]),
            (128, hierarchy.REGIONS["near_parent"]),
            (256, resolution.REGIONS_32),
        ):
            band = width // 32
            axis, zones = hierarchy.comparison_zones(width, regions, band)
            bounds = [
                (lo * factor, (hi + 1) * factor - 1)
                for (lo, hi), factor in zip(regions, (8, 4, 2))
            ]
            # Exercise both sides of faces, edges and corners at exact cutoffs.
            for level, (lo, hi) in enumerate(bounds, 1):
                coords = [
                    edge + offset
                    for edge in (lo, hi)
                    for offset in (-band - 1, -band, -1, 0, 1, band, band + 1)
                    if 0 <= edge + offset < width
                ]
                for x, y, z in product(coords, repeat=3):
                    active, interfaces, core = zones[axis[z]][axis[y]][axis[x]]
                    low, high = min(x, y, z), max(x, y, z)
                    self.assertEqual(
                        active, sum(a <= low and high <= b for a, b in bounds)
                    )
                    inside = lo + band <= low and high <= hi - band
                    expanded = lo - band <= low and high <= hi + band
                    self.assertEqual(level in core, inside)
                    self.assertEqual(level in interfaces, expanded and not inside)

    def test_density_matches_full_comparison(self):
        def fields(width, value):
            return [
                [value + (index % 13) / 1024 for index in range(width**3)]
                for _ in range(4)
            ]

        regions = ((1, 2), (3, 4), (7, 8))
        levels = [fields(4 << level, level + 1) for level in range(4)]
        coarse = fields(4, 0.5)
        full = fields(32, 6)
        with (
            patch.object(hierarchy, "COARSE_CELLS", 4),
            patch.object(resolution, "COARSE_CELLS", 4),
            patch.object(resolution, "FULL_FINE_CELLS", 32),
            patch.object(resolution, "REGIONS_32", regions),
        ):
            comparison = hierarchy.compare_hierarchy(levels, coarse, full, regions)
            density = resolution.compare_density(
                [values[:1] for values in levels], coarse[:1], full[:1]
            )
            perturbation = hierarchy.compare_hierarchy(levels, coarse, full, regions, 1)
        self.assertEqual(comparison["global"], perturbation["global"])
        self.assertEqual(perturbation["child_interior"]["cells"], 14**3)
        self.assertEqual(perturbation["interface"]["cells"], 18**3 - 14**3)
        for name, values in density.items():
            self.assertEqual(values["cells"], comparison[name]["cells"])
            self.assertEqual(values["density_rms"], comparison[name]["density_rms"])
            self.assertEqual(
                values["coarse_density_rms"], comparison[name]["baseline_density_rms"]
            )


if __name__ == "__main__":
    unittest.main()
