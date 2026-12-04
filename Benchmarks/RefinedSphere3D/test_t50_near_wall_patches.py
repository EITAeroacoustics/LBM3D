"""Check that strong reverse-flow patches use cut-cell connectivity and volume."""

import unittest

from T50_near_wall_patches import analyze_patches


class NearWallPatchTests(unittest.TestCase):
    def test_diagonal_cells_connect_and_thin_cell_is_excluded(self) -> None:
        cells = ((0, 0, 0), (1, 1, 0), (5, 5, 5), (2, 2, 2), (3, 3, 3))
        fractions = (0.5, 0.25, 0.5, 0.005, 0.5)
        speeds = (-0.02, -0.03, -0.04, -0.05, -0.01)
        metadata = {
            "cell_width": 1.0,
            "radius": 5.0,
            "center": (0.0, 0.0, 0.0),
            "prob_lo": (0.0, 0.0, 0.0),
            "finest_level": 5,
            "speed": 1.0,
            "records": [
                {
                    "cell": cell,
                    "fluid_fraction": fraction,
                    "streamwise_tangent": (1.0, 0.0, 0.0),
                    "cut_point": index,
                }
                for index, (cell, fraction) in enumerate(zip(cells, fractions))
            ],
        }
        samples = {
            index: {"level": 5, "cell": cell, "velocity": (speed, 0.0, 0.0)}
            for index, (cell, speed) in enumerate(zip(cells, speeds))
        }

        result = analyze_patches(metadata, samples)

        self.assertEqual(result["selected_cut_cell_count"], 4)
        self.assertEqual(result["strong_reverse_cut_cell_count"], 3)
        self.assertEqual(result["connected_patch_count"], 1)
        self.assertEqual(result["isolated_cut_cell_count"], 1)
        patch = result["components"][0]
        self.assertEqual(patch["cell_count"], 2)
        self.assertAlmostEqual(patch["fluid_volume_over_d3"], 0.75 / 1000)
        self.assertAlmostEqual(patch["centroid_over_d"][0], (5 / 6) / 10)
        self.assertEqual(patch["bounds_over_d"][0], [0.05, 0.15])

    def test_rejects_sample_from_wrong_level(self) -> None:
        metadata = {
            "cell_width": 1.0,
            "radius": 1.0,
            "center": (0.0, 0.0, 0.0),
            "prob_lo": (0.0, 0.0, 0.0),
            "finest_level": 5,
            "speed": 1.0,
            "records": [
                {
                    "cell": (0, 0, 0),
                    "fluid_fraction": 0.5,
                    "streamwise_tangent": (1.0, 0.0, 0.0),
                    "cut_point": 0,
                }
            ],
        }
        samples = {0: {"level": 4, "cell": (0, 0, 0), "velocity": (-0.02, 0, 0)}}

        with self.assertRaisesRegex(ValueError, "Cut-cell sample differs"):
            analyze_patches(metadata, samples)


if __name__ == "__main__":
    unittest.main()
