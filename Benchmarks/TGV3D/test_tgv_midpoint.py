import copy
import math
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import tgv_midpoint as mid, tgv_spectrum as spectrum
else:
    import tgv_midpoint as mid
    import tgv_spectrum as spectrum


class MidpointTests(unittest.TestCase):
    def setUp(self):
        self.folder = mid.DATA / "v2_midpoint_20261216"
        self.report = json.loads((self.folder / "tgv192.json").read_text())

    def test_grid_and_common_shells(self):
        saved = json.loads((self.folder / "comparison.json").read_text())
        check = mid.compare(self.report)
        for grid, results in check["grids"].items():
            for model, row in results.items():
                for time, x in row["spectra"].items():
                    self.assertEqual(x["last_shell"], grid // 2 - 1)
                    archived = saved["grids"][str(grid)][model]["spectra"][str(time)]
                    self.assertAlmostEqual(x["l1"], archived["l1"])
                    self.assertAlmostEqual(
                        x["l1_through_63"], archived["l1_through_63"]
                    )
                    if grid == 192:
                        self.assertIn("64-95", x["bands"])
                        self.assertNotIn("64-127", x["bands"])

    def test_changed_fixture(self):
        for key in ("preprocess", "solver", "input", "reference"):
            with self.assertRaises(ValueError):
                mid.compare(dict(self.report, **{key: "changed"}))

    def test_reject_verdict_or_count(self):
        for k, v in (("passed", None), ("samples", 205)):
            changed = copy.deepcopy(self.report)
            changed["runs"]["smagorinsky"]["scalars"][k] = v
            with self.assertRaises(ValueError):
                mid.compare(changed)

    def test_dense_sampling(self):
        n = 192
        with tempfile.TemporaryDirectory() as directory:
            dense = Path(directory) / "dense.log"
            sparse = Path(directory) / "sample.log"
            lines = ["LBM_STORAGE " + mid.dns.STORAGE]
            for i in range(1, 7641):
                lines.append(
                    f"LBM_METRICS step={i} time={i * 2 * math.pi / n} cells={n**3} mean_rho=1 mean_kinetic=0.1 nonfinite=0 min_rho=1 min_f=0.02"
                )
            lines.extend(["LBM STEP 7640 ends.", "AMReX (26.11) finalized"])
            dense.write_text("\n".join(lines))
            spectrum.select_samples(dense, sparse, n)
            rows = mid.dns.parse_log(sparse, n)
            self.assertEqual([r["step"] for r in rows], [1, *range(37, 7640, 37), 7640])
            del lines[432]
            dense.write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "all TGV steps"):
                spectrum.select_samples(dense, sparse, n)
