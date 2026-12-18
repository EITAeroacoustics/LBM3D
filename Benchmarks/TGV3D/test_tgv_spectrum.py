import unittest
import numpy as np

if __package__:
    from .tgv_spectrum import shell_energy, read_velocity, mach_summary
else:
    from tgv_spectrum import shell_energy, read_velocity, mach_summary


class ShellTests(unittest.TestCase):
    def test_mach_clock(self):
        rows = [
            f"LBM_METRICS step={i} max_ma={ma}"
            for i, ma in enumerate((0.03, 0.15, 0.09, 0.08), 1)
        ]
        self.assertEqual(
            mach_summary(rows, 4, 1),
            dict(samples=4, interval=1, peak_step=2, max_ma=0.15),
        )
        sparse = [rows[0], *rows[2:]]
        self.assertEqual(mach_summary(sparse, 4, 3)["peak_step"], 3)
        for bad in (sparse, rows + rows[-1:], rows[::-1]):
            with self.assertRaises(ValueError):
                mach_summary(bad, 4, 1)
        for token in ("", "max_ma=nan", "max_ma=0.3", "max_ma=0.01 max_ma=0.02"):
            with self.assertRaises(ValueError):
                mach_summary([f"LBM_METRICS step=1 {token}"], 1, 1)

    def test_constant_and_single_waves(self):
        for n in (7, 8):
            v = np.ones((n, n, n, 3))
            self.assertEqual(shell_energy(v)["physical"], 0)
            v[..., 0] += np.cos(2 * np.pi * np.arange(n) / n)
            v[..., 1] += np.sin(4 * np.pi * np.arange(n)[:, None, None] / n)
            e = shell_energy(v)
            self.assertAlmostEqual(e["shells"][1], 0.25)
            self.assertAlmostEqual(e["shells"][2], 0.25)
            self.assertAlmostEqual(e["physical"], 0.5)

    def test_nyquist_and_corner(self):
        n = 8
        v = np.zeros((n, n, n, 3))
        v[..., 0] = (-1.0) ** np.arange(n)
        v[..., 2] = (-1.0) ** np.indices((n, n, n)).sum(axis=0)
        spec = shell_energy(v)
        self.assertAlmostEqual(spec["shells"][4], 0.5)
        self.assertAlmostEqual(spec["shells"][7], 0.5)

    def test_partition(self):
        n = 8
        expected = np.arange(n**3 * 3, dtype=float).reshape(n, n, n, 3)

        def region(lower):
            attrs = {"level": 0}
            for i, start in enumerate((lower, 0, 0)):
                attrs.update(
                    {
                        f"lower_{i}": start,
                        f"spacing_{i}": 2 * np.pi / n,
                        f"origin_{i}": 2 * np.pi / n * start,
                    }
                )

            class Region(dict):
                pass

            r = Region(velocity=expected[:, :, lower : lower + 4])
            r.attrs = attrs
            return r

        pair = {0: region(4), 1: region(0)}
        np.testing.assert_equal(read_velocity(pair, n), expected)
        with self.assertRaisesRegex(ValueError, "Missing"):
            read_velocity({0: region(0)}, n)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            read_velocity({0: region(0), 1: region(3)}, n)

    def test_full_complex_reference(self):
        n = 9
        v = np.random.default_rng(321).normal(size=(n, n, n, 3))
        f = np.fft.fftn(v - v.mean(axis=(0, 1, 2)), axes=(0, 1, 2), norm="forward")
        k = np.fft.fftfreq(n) * n
        radius = np.linalg.norm(np.stack(np.meshgrid(k, k, k, indexing="ij")), axis=0)
        expected = np.bincount(
            np.rint(radius).astype(int).ravel(), 0.5 * (abs(f) ** 2).sum(axis=3).ravel()
        )
        np.testing.assert_allclose(shell_energy(v)["shells"], expected, atol=1e-15)


class ComparisonTests(unittest.TestCase):
    def test_archived_pair(self):
        import json
        from pathlib import Path

        if __package__:
            from .tgv_spectrum_compare import compare
        else:
            from tgv_spectrum_compare import compare

        folder = Path(__file__).resolve().parents[1] / "ChannelWMLES/v2_20261216"
        a, b = [json.loads((folder / f"tgv{n}.json").read_text()) for n in (128, 256)]
        result = compare(a, b)
        self.assertEqual(result, json.loads((folder / "grid.json").read_text()))
        p = a["runs"]["laminar"]["spectra"]["9"]
        q = b["runs"]["laminar"]["spectra"]["9"]
        x, y = (np.array(s["shells"][1:64]) for s in (p, q))
        self.assertAlmostEqual(
            result["laminar"]["9"]["relative_l1"], abs(x - y).sum() / y.sum()
        )
        with self.assertRaises(ValueError):
            compare(a, dict(b, solver="different"))
        for key, value in (
            ("t", 9.5),
            ("parseval", float("nan")),
            ("shells", [-1] * len(p["shells"])),
        ):
            original = p[key]
            p[key] = value
            with self.assertRaises(ValueError):
                compare(a, b)
            p[key] = original
