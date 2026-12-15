"""Small, GPU-free checks for paired D48 profiles and all-fine limiter bins."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).parents[1] / "Preprocess"), *sys.path]
):
    import wall_d48 as d48


class D48Test(unittest.TestCase):
    def test_signed_components(self):
        p = d48.Probe("rear", "cut", (0, 0, 0), (0.6, 0.8, 0), 0.2)
        tangent, radial = p.velocity((0.1, 0, 0))
        self.assertAlmostEqual(tangent, 0.8)
        self.assertAlmostEqual(radial, 0.6)
        self.assertAlmostEqual(p.velocity((-0.08, 0.06, 0))[0], -1)

    def test_point_and_clock_contract(self):
        p = d48.Probe("side", 1.0, (0, 1, 2), (0, -1, 0), 1.0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "profile.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(
                    "reference_step,time,point,x,y,z,level,level_step,i,j,k,rho,ux,uy,uz".split(
                        ","
                    )
                )
                for j in range(1, 11):
                    writer.writerow(
                        [j, 2 * j, 0, *p.position, 3, 8 * j, *p.cell, 1, 0.1, 0, 0]
                    )
            self.assertEqual(d48.samples(path, [p]), [[(1.0, 0.0)]] * 10)
            raw = path.read_text()
            for bad in (
                raw.replace("3,80,0,1,2", "3,79,0,1,2"),
                raw.replace("3,80,0,1,2", "3,80,1,1,2"),
                raw.replace("0.1,0,0", "nan,0,0"),
                raw + raw,
            ):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    d48.samples(path, [p])

    def test_bands_use_owner_counts_and_preserve_overlap(self):
        rows = [
            dict(
                bin=i,
                fine=19,
                groups=10,
                limited=0,
                incident=0,
                receiver=0,
                both=0,
                small=1,
                tiny=0,
                area=2.0,
                clipped_area=0.0,
                requested=1.0,
                withheld=0.0,
                minimum=1.0,
            )
            for i in range(20)
        ]
        rows[3].update(
            limited=3,
            incident=2,
            receiver=2,
            both=1,
            clipped_area=0.25,
            minimum=0.5,
            withheld=0.2,
        )
        totals = d48.combine_bins(rows)
        self.assertEqual(
            (totals["first"], totals["groups"], totals["limited"], totals["both"]),
            (19, 200, 3, 1),
        )
        self.assertEqual(totals["minimum"], 0.5)
        for bad in (
            rows[:-1],
            rows[:-1] + [rows[0]],
            rows[:-1] + [dict(rows[-1], fine=20)],
        ):
            with self.assertRaises(ValueError):
                d48.combine_bins(bad)

    def test_equal_means_do_not_hide_paired_changes(self):
        points = [
            d48.Probe("side", "cut", (i, 1, 2), (0, 1, 0), 0.25) for i in range(2)
        ]
        with patch.multiple(
            d48, REGIONS={"side": (-0.2, 0.2)}, LAYERS=("cut",), POLAR=1, AZIMUTH=2
        ):
            (row,) = d48.profiles(
                points, [[(1.0, 0.0), (2.0, 0.0)]], [[(2.0, 0.0), (1.0, 0.0)]]
            )
            self.assertEqual(row["tangent_delta"], 0)
            self.assertEqual(row["tangent_rms_delta"], 1)

    def test_failed_mach_target_cannot_pass_as_diagnostic(self):
        rows = {"base": dict(mach_target_met=True)}
        d48.check_mach(rows)
        with self.assertRaisesRegex(SystemExit, "far"):
            d48.check_mach(dict(rows, far=dict(mach_target_met=False)))
