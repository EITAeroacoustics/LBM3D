"""Check the four-level reference reductions with small in-memory fields."""

import hashlib
from itertools import product
import unittest
from unittest.mock import patch

import T28_four_level as hierarchy
import T29_four_level_resolution as resolution


class FourLevelComparison(unittest.TestCase):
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
