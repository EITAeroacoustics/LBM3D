"""Independent identities and synthetic signals for SI04 reference analysis."""

import math
from pathlib import Path
import tempfile
import unittest

from .acoustics import LAST_STEP

from .pulse_reference import _plane_wave, _rotor_probe, _transfer, _phase, analyze
from .test_acoustics import _log


class PulseReference(unittest.TestCase):
    def test_conservation_and_propagation_direction(self):
        states = list(_plane_wave())
        self.assertEqual(len(states), LAST_STEP + 1)
        rho, u = states[0]
        mass = math.fsum(rho)
        momentum = math.fsum(r * v for r, v in zip(rho, u))
        self.assertGreater(momentum, 0)
        for r, v in states[1:]:
            self.assertAlmostEqual(math.fsum(r), mass, delta=5e-12)
            self.assertAlmostEqual(
                math.fsum(x * y for x, y in zip(r, v)), momentum, delta=5e-13
            )
        # Travel towards +y by approximately 14 lattice cells.
        row = states[24][0]
        self.assertLess(abs(row.index(max(row)) + 0.5 - 50), 2)

    def test_fixed_inertial_location(self):
        for angle in (0, 0.071, -0.12):
            for n in (2, 4):
                field = [j + 0.5 for j in range(192)]
                self.assertAlmostEqual(_rotor_probe(field, angle, n, 8), 78, places=11)
            quadratic = [(j + 0.5 - 78) ** 2 for j in range(192)]
            self.assertAlmostEqual(_rotor_probe(quadratic, angle, 4, 10), 0, places=11)

    def test_transfer_uses_both_probes_and_absolute_times(self):
        def impulse(step):
            return [float(i == step) for i in range(LAST_STEP + 1)]

        a, b = impulse(24), impulse(73)
        self.assertAlmostEqual(_phase(_transfer(a, b, a, b)), -15)
        self.assertAlmostEqual(_phase(_transfer(impulse(26), impulse(75), a, b)), -15)
        self.assertIsNone(_transfer(a, impulse(100), a, b))

    def test_probe_specific_reference_and_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for case, delay, extra in (
                ("ref", 0, 1),
                ("static", 0, 0),
                ("linear", 27, 0),
                ("rotating", 2, 2),
            ):
                for quiet in (True, False):
                    name = case + ("0.log" if quiet else ".log")
                    (path / name).write_text(
                        _log(case, delay=delay, probe4_delay=extra, quiet=quiet)
                    )
            probes = analyze(path)["probes"]
            for name, expected in (("SI_PROBE", -30), ("SI_PROBE4", -45)):
                cases = probes[name]["cases"]
                self.assertAlmostEqual(
                    cases["rotating"]["relative_to_ref_deg"], expected
                )
                self.assertIsNone(cases["linear"])
