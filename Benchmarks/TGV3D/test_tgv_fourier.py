import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import tgv_fourier as fourier
else:
    import tgv_fourier as fourier


DATA = Path(__file__).resolve().parents[1] / "ChannelWMLES/v2_fourier_20261216"


class FourierTests(unittest.TestCase):
    def test_independent_full_cube(self):
        small = fourier.parse(DATA / "small.txt", 32, 50, 1)
        x = fourier.full_cube(32, 50, 50)
        self.assertLess(sum(abs(a - b) for a, b in zip(x, small["shells"][1])), 1.0e-12)

    def test_clipped_shells(self):
        self.assertEqual(fourier.relative([99, 2, 0, 99], [0, 1, 1, 0], 2), 1.0)
        with self.assertRaises(ValueError):
            fourier.relative([0, 1], [0, 1], 2)
        with self.assertRaises(ValueError):
            fourier.relative([0, 1], [0, 0], 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            fourier.resolution({"n": 384}, {"n": 512}, 128)

    def test_no_mass_or_nyquist(self):
        report = json.loads((DATA.parent / "v2_20261216/tgv128.json").read_text())
        ref = fourier.parse(DATA / "n384f200.txt", 384, 200)
        before = fourier.compare(report, ref)
        for shells in ref["shells"].values():
            shells[0] = 1.0
            shells[64] = 1.0
        self.assertEqual(before, fourier.compare(report, ref))
        self.assertEqual(before["smagorinsky"][10]["last_shell"], 63)
        self.assertNotIn("64-127", before["laminar"][9]["bands"])

    def test_incomplete_or_invalid(self):
        lines = (DATA / "small.txt").read_text().splitlines()
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "bad.txt"
            for bad in ([], lines[:-1], lines + [lines[-1]], lines[::-1]):
                file.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    fourier.parse(file, 32, 50, 1)
            for index, value in ((2, "nan"), (3, "0.5"), (4, "10"), (6, "1e-6")):
                row = lines[1].split()
                row[index] = value
                file.write_text("\n".join([lines[0], " ".join(row), *lines[2:]]))
                with self.assertRaises(ValueError):
                    fourier.parse(file, 32, 50, 1)

    def test_wrong_shell_sum(self):
        lines = (DATA / "small.txt").read_text().splitlines()
        row = lines[-1].split()
        row[4] = "0.125"
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "bad.txt"
            file.write_text("\n".join([*lines[:-1], " ".join(row)]))
            with self.assertRaisesRegex(ValueError, "shell"):
                fourier.parse(file, 32, 50, 1)

    def test_correct_sum_but_wrong_wavenumber(self):
        lines = (DATA / "small.txt").read_text().splitlines()
        row = lines[-1].split()
        row[4], row[14] = row[14], row[4]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "bad.txt"
            file.write_text("\n".join([*lines[:-1], " ".join(row)]))
            with self.assertRaisesRegex(ValueError, "enstrophy"):
                fourier.parse(file, 32, 50, 1)

    def test_archived_comparison(self):
        saved = json.loads((DATA / "comparison.json").read_text())
        fine = fourier.parse(DATA / "n512f200.txt", 512, 200)
        coarse = fourier.parse(DATA / "n384f200.txt", 384, 200)
        self.assertEqual(saved["runs"]["n512f200"]["sha256"], fine["sha256"])
        for t, error in fourier.resolution(coarse, fine, 127).items():
            self.assertAlmostEqual(error, saved["spatial"][str(t)])
        for n in (128, 256):
            report = json.loads((DATA.parent / f"v2_20261216/tgv{n}.json").read_text())
            check = fourier.compare(report, fine)
            for model, values in check.items():
                for t, result in values.items():
                    old = saved["comparisons"][str(n)][model][str(t)]
                    self.assertAlmostEqual(result["l1"], old["l1"])
                    self.assertEqual(result["last_shell"], n // 2 - 1)
                    self.assertEqual(old["below_suggested_limit"], result["l1"] <= 0.15)
