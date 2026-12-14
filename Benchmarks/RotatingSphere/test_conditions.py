import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import lattice_case  # noqa: E402


class TestSphereConditions(unittest.TestCase):
    def test_stokes(self):
        for sign in (-1, 0, 1):
            case = lattice_case(32, 0.08, sign * 3.125e-5)
            self.assertAlmostEqual(case["wall_speed"], sign * 0.0005)
            self.assertAlmostEqual(case["rotation_reynolds"], abs(sign) * 0.1)
            self.assertIsNone(case["spin_ratio"])
            self.assertEqual(case["steps_per_turn"] is None, sign == 0)
            self.assertLessEqual(sign * case["stokes_torque_unit_density"], 0)

    def test_axial(self):
        case = lattice_case(100, 0.04, -0.0004, 0.04)
        self.assertAlmostEqual(case["reynolds"], 100)
        self.assertAlmostEqual(case["spin_ratio"], -0.5)
        self.assertIsNone(case["stokes_torque_unit_density"])

    def test_reject(self):
        for args in [(0, 0.1, 0), (32, 0, 0), (32, 0.1, float("nan")), (32, 0.1, 0.02)]:
            with self.assertRaises(ValueError):
                lattice_case(*args)
