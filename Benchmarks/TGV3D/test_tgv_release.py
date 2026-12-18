from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import tgv_release as release
else:
    import tgv_release as release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.original = Path(temp.name) / "reference"
        self.current = Path(temp.name) / "production"
        self.header = "LBM_STORAGE " + release.dns.STORAGE + "\n"
        self.ledger = "LBM_STORAGE rank=0 level=0 aa_bytes=80 halo_device_bytes=0\n"
        rows = [
            f"LBM_METRICS step={i} time={t} cells=64 mean_rho=1 mean_kinetic=0.1 nonfinite=0 min_rho=1 min_f=0.02"
            for i, t in enumerate([0.1, *range(1, 251)], 1)
        ]
        end = "\nLBM STEP 251 ends.\nAMReX (26.11) finalized\n"
        self.original.write_text(self.header + "\n".join(rows) + end)
        self.payload = "\n".join(r + " max_ma=0.07" for r in rows) + end

    def test_ledger_and_legacy(self):
        self.current.write_text(self.header + self.ledger + self.payload)
        self.assertEqual(release.compare_series(self.original, self.current, 4), 0.07)

    def test_bad_storage(self):
        for header in (
            self.ledger,
            self.header * 2,
            self.header.replace("bytes=4", "bytes=8"),
            self.header + self.ledger.rstrip() + " f_bytes=8\n",
        ):
            self.current.write_text(header + self.payload)
            with self.assertRaisesRegex(ValueError, "mixed precision"):
                release.compare_series(self.original, self.current, 4)

    def test_changed_intermediate_or_mach(self):
        for key, value in (
            ("mean_kinetic=0.1", "mean_kinetic=0.11"),
            ("max_ma=0.07", "max_ma=0.3"),
        ):
            self.current.write_text(self.header + self.payload.replace(key, value, 1))
            with self.assertRaises(ValueError):
                release.compare_series(self.original, self.current, 4)
