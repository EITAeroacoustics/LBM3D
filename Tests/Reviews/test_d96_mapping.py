"""Accounting for fixed-hierarchy work in the D96 mapping benchmark."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Core"))
from T76_d96_mapping import rank_totals  # noqa: E402


def level_row(rank, steps, cells):
    row = dict.fromkeys(
        (
            "sponge_patch_cells",
            "shell_updates",
            "sources",
            "routes",
            "send_bytes",
            "interface_send_bytes",
            "parent_send_bytes",
            "sample_send_bytes",
            "route_send_bytes",
            "wait_recv_s",
            "peak_fab_bytes",
            "peak_rss_kib",
            "device_used_end_bytes",
        ),
        0,
    )
    return dict(row, rank=rank, steps=steps, cells=cells)


class RankTotalsTest(unittest.TestCase):
    def test_subcycles_and_peak(self):
        parent = level_row(0, 50, 8)
        child = level_row(0, 100, 12)
        parent.update(shell_updates=150, sponge_patch_cells=2, peak_fab_bytes=200)
        child.update(sources=75, send_bytes=3200, peak_fab_bytes=200)
        rows = rank_totals(
            [
                {"rows": [parent, level_row(1, 50, 1)]},
                {"rows": [child, level_row(1, 100, 0)]},
            ]
        )
        self.assertEqual(rows[0]["cell_updates"], 1600)
        self.assertEqual(rows[0]["sponge_updates"], 100)
        self.assertEqual(rows[0]["shell_updates"], 150)
        self.assertEqual(rows[0]["sources"], 75)
        self.assertEqual(rows[0]["send_bytes"], 3200)
        self.assertEqual(rows[0]["peak_fab_bytes"], 200)
        self.assertEqual(rows[1]["cell_updates"], 50)

    def test_mixed_rank_rows(self):
        with self.assertRaisesRegex(ValueError, "rank order"):
            rank_totals([{"rows": [level_row(1, 50, 8)]}])
