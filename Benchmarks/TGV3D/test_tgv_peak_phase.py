import unittest

if __package__:
    from .tgv_peak_phase import peaks
else:
    from tgv_peak_phase import peaks


class PhaseTests(unittest.TestCase):
    def test_cubic(self):
        times = [i / 10 for i in range(1, 201)]
        energy = [(t - 10) ** 3 / 3 - t for t in times]
        for radius in (1, 5, 25):
            result = peaks(times, energy, radius, 5)
            self.assertEqual([r["step"] for r in result], [100, 101, 102, 98, 99])
            for i, row in enumerate(result):
                self.assertEqual(row["step"] % 5, i)
                self.assertAlmostEqual(
                    row["peak"], 1 - (row["time"] - 10) ** 2 - (radius / 10) ** 2 / 3
                )

    def test_incomplete_stencil(self):
        with self.assertRaises(ValueError):
            peaks(range(6), range(6), 2, 3)
