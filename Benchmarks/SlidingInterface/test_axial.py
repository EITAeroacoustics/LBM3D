"""SI04 end-cap reference, signed histories, clipping and provenance."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import axial


class AxialPulse(unittest.TestCase):
    def test_closed_surface_controls(self):
        for shape in range(1, 5):
            for name in ("ref", "pair", "normal", "spatial"):
                cfg = axial._options(name, shape)
                self.assertEqual(
                    (cfg["shape"], cfg["coupled"], cfg["case"]),
                    (shape, int(name != "ref"), 4),
                )
        for shape in (5, 1):
            with self.assertRaises(ValueError):
                axial.analyze(None, shape=shape)

    def test_reference_arrivals_and_characteristics(self):
        positive = axial._d1q3(0.001)
        negative = axial._d1q3(-0.001)
        a, _, b, c = axial._signals(positive, negative)
        for values, distance in zip((a, b, c), (14, 42, 78)):
            self.assertLess(abs(np.argmax(values) - distance * math.sqrt(3)), 6)
        with self.assertRaises(ValueError):
            axial._signals(negative, positive)

    def test_signed_scattering_and_two_transmissions(self):
        time = np.arange(241)

        def triangle(center):
            return 0.001 * np.maximum(0, 1 - np.abs(time - center) / 6)

        def pair(echo, delay):
            a = triangle(24)
            backward = echo * triangle(73)
            b, c = triangle(73), triangle(135 + delay)
            perturbation = np.column_stack(
                (
                    a + backward,
                    (a - backward) / math.sqrt(3),
                    b,
                    b / math.sqrt(3),
                    c,
                    c / math.sqrt(3),
                )
            )
            rest = np.array([1, 0, 1, 0, 1, 0])
            return axial._signals(rest + perturbation, rest - perturbation)

        ref = pair(0, 0)
        signals = dict(ref=ref, rotating=pair(-0.12, 2), clipped=pair(0, 39))
        result = axial._compare(signals, np.array(ref))["cases"]
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result["rotating"]["main"]["reflection_l2"], 0.12)
        self.assertAlmostEqual(result["rotating"]["B"]["transmission_l2"], 1)
        phases = result["rotating"]["C"]["phase_degrees"]
        self.assertAlmostEqual(phases["24"], -30)
        self.assertAlmostEqual(phases["48"], -15)
        self.assertIsNone(result["clipped"]["C"]["phase_degrees"]["48"])

    def test_complete_paired_probe_records(self):
        rows = ["SI_DISK 40 20048", "SI_QUADRANT 0 0 0", "SI_PULSE 0.001", "SI_WIDE 0"]
        rows += [f"SI_AXIAL {t}" + " 1 0" * 6 for t in range(241)]
        rows.append("SI_COMPLETE 4 240 0.001 1 1 0")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("\n".join(rows))
            self.assertEqual(axial._read(log, 0.001, 40).shape, (241, 2, 6))
            with self.assertRaises(ValueError):
                axial._read(log, 0.001, 20)
            for wrong in (
                rows[:-1],
                rows[:-2] + rows[-1:],
                rows[:4] + rows[3:],
                rows[:4] + ["SI_AXIAL 0" + " 1 nan" * 6] + rows[5:],
            ):
                log.write_text("\n".join(wrong))
                with self.assertRaises(ValueError):
                    axial._read(log, 0.001, 40)
