"""Two-sided manufactured cut-link replay. No solver or time integration."""

import json
import unittest

import numpy as np

from .ledger import C, OPPOSITE, W, audit, correct


def cylinder(phase=0.37, omega=0.007):
    """One periodic x layer, offset axis, both native Cartesian masks."""
    yz = np.indices((16, 16)).reshape(2, -1).T - (7.23, 7.61)
    r = np.column_stack((np.zeros(len(yz)), yz))
    inside = np.linalg.norm(yz, axis=1) < 4.25
    neighbours = np.linalg.norm(yz[:, None, :] + C[:, 1:], axis=2) < 4.25
    a, q = np.nonzero(inside[:, None] != neighbours)
    cells, cell = np.unique(a, return_inverse=True)
    moving = inside[cells]
    # Distinct missing populations and outgoing packets exercise all five
    # defects. Ordinary channels are retained during the mass correction.
    predicted = np.tile(W, (len(cells), 1))
    predicted[cell, OPPOSITE[q]] *= 1 + 0.002 * np.sin(a + q) + 0.001 * C[q, 0]
    sent = W[q] * (1.003 + 0.001 * np.cos(a - 2 * q))
    return r[cells], phase * moving, omega * moving, cell, q, sent, predicted


class LedgerTests(unittest.TestCase):
    def test_all_components_and_storage(self):
        for angle, spin in ((0.37, 0.007), (-0.29, -0.007), (0.37, 0), (0, 0.007)):
            with self.subTest(angle=angle, spin=spin):
                metrics = audit(*cylinder(angle, spin))
                self.assertGreater(min(map(abs, metrics["raw"])), 1e-10)
                self.assertLessEqual(max(map(abs, metrics["corrected"])), 1e-12)
                self.assertLess(max(map(abs, metrics["stored"])), 1e-7)
                self.assertGreater(metrics["max_storage_error"], 0)
                self.assertGreater(metrics["stored_min"], 0)

    def test_zero_spin_stationary_rest(self):
        r, phase, omega, cell, q, sent, f = cylinder(0, 0)
        f[:] = W
        result = correct(r, phase, omega, cell, q, W[q], f)
        np.testing.assert_allclose(result, f, rtol=0, atol=1e-15)

    def test_axial_separation_does_not_supply_torque(self):
        r = np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        q = np.array([3, 5])
        with self.assertRaisesRegex(ValueError, "moment arm"):
            correct(
                r, np.zeros(2), np.zeros(2), np.arange(2), q, W[q], np.tile(W, (2, 1))
            )

    def test_reject_bad_corrections(self):
        r, phase, omega, cell, q, sent, f = cylinder()
        f[cell[0], OPPOSITE[q[0]]] = 1e3
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            correct(r, phase, omega, cell, q, sent, f)
        # The mass-balanced incoming channels stay positive. A large impulse
        # would make an ordinary channel negative, so the whole replay fails.
        r = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
        f = np.tile(W, (2, 1))
        f[:, 4] = 1
        with self.assertRaisesRegex(ValueError, "nonpositive"):
            correct(
                r,
                np.zeros(2),
                np.zeros(2),
                np.arange(2),
                np.array([3, 3]),
                np.ones(2),
                f,
            )


if __name__ == "__main__":
    print(json.dumps(audit(*cylinder()), indent=2, allow_nan=False))
