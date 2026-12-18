"""Check that the monitor never combines disjoint momentum and impulse endpoints."""

import unittest
from watch import audit


def frame(step):
    return [f"PLANAR_PROFILE step={step} j={i} rho_u=0 rho_w=0\n" for i in range(70)]


def wall(a, b, shear=1.6e-5):
    return f"PLANAR_WALL_ACTUAL begin={a} end={b} low_x={shear} high_x={shear} low_z=0 high_z=0\n"


class TestAlignment(unittest.TestCase):
    def test_pair(self):
        lines = (
            frame(250)
            + frame(375)
            + [wall(250, 375)]
            + frame(500)
            + [wall(375, 500), "# completed step=500\n"]
        )
        self.assertLess(audit(lines, 35), 1e-14)

    def test_mismatch(self):
        for entry in (wall(0, 375), wall(250, 500), wall(250, 375, 2e-5), ""):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                audit(frame(250) + frame(375) + [entry, "# completed step=375\n"], 35)


if __name__ == "__main__":
    unittest.main()
