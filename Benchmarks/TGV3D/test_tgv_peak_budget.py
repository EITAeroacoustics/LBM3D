import unittest

if __package__:
    from . import tgv_peak_budget as peak
else:
    import tgv_peak_budget as peak


class PeakBudgetTests(unittest.TestCase):
    def test_interpolation_and_compensation(self):
        actual = [(0, 12), (4, 7), (8, 3), (10, 2)]
        ref = [(0, 12), (10, 2)]
        result = peak.budget(actual, ref, 9)
        self.assertEqual([r["excess"] for r in result["intervals"]], [1, -0.5, -0.5])
        self.assertEqual(result["end_energy_error"], 0)

    def test_invalid_series(self):
        ref = [(0, 12), (10, 2)]
        for data in (
            [(0, 12), (9, 3)],
            [(0, 12), (0, 11), (10, 2)],
            [(0, 12), (10, float("nan"))],
            [(0, 13), (10, 2)],
        ):
            with self.assertRaises(ValueError):
                peak.budget(data, ref, 9)
