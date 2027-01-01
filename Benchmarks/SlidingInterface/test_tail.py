"""Synthetic signed SI04 histories. No solver or GPU is needed."""

from pathlib import Path
import tempfile
import unittest

from . import tail
from .test_acoustics import _log


class WidePulse(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for label, amplitude in tail._pulses(tail.AMPLITUDE).items():
            (self.root / label).mkdir()
            for case, when in (
                ("ref", None),
                ("static", 100),
                ("linear", 768),
                ("rotating", 73),
            ):
                data = _log(
                    case,
                    steps=tail.STEPS,
                    wide=True,
                    amplitude=amplitude,
                    echo=0 if when is None else -0.2,
                    echo_step=when or 73,
                    delay=0 if when is None else 2,
                    offset=2e-5 if when else 0,
                )
                (self.root / label / f"{case}.log").write_text(data)

    def test_paired_side_support(self):
        for label in tail._pulses(tail.AMPLITUDE):
            for case in ("ref", "linear"):
                path = self.root / label / f"{case}.log"
                original = path.read_text()
                path.write_text("SI_SIDE 40 0 0 0\n" + original)
            (path.parent / "unified.log").write_text(
                "SI_SIDE 20 102 1632 400000\n" + original
            )
        result = tail.analyze(self.root, paired=True)
        self.assertIn("unified", result["probes"]["SI_PROBE"])
        (path.parent / "unified.log").write_text(path.read_text())
        with self.assertRaises(ValueError):
            tail.analyze(self.root, paired=True)

    def test_require_matching_amplitude(self):
        self.assertEqual(tail._pulses(0.00025)["negative"], -0.00025)
        for amplitude in (0, -0.001, 0.002, float("nan"), 0.0005):
            with self.subTest(amplitude=amplitude), self.assertRaises(ValueError):
                tail.analyze(self.root, amplitude)

    def test_odd_response_and_independent_windows(self):
        result = tail.analyze(self.root)
        self.assertEqual(
            result["windows"],
            {
                "main": [44, 100],
                "extended": [32, 130],
                "tail": [32, 240],
                "wide": [32, 768],
            },
        )
        for probe in result["probes"].values():
            rotating = probe["rotating"]
            self.assertAlmostEqual(rotating["transmission_phase_degrees"], -30)
            for window in rotating["returns"].values():
                self.assertAlmostEqual(window["reflection_l2"], 0.2)
                self.assertAlmostEqual(window["phase_degrees"], 165)
            self.assertFalse(probe["static"]["returns"]["main"]["resolved"])
            self.assertTrue(probe["static"]["returns"]["extended"]["resolved"])
            self.assertIsNone(probe["linear"]["returns"]["wide"]["phase_degrees"])
            self.assertEqual(probe["linear"]["last_48_over_peak"], 1)
            self.assertIsNone(probe["ref"]["last_48_over_peak"])
            self.assertIsNone(probe["ref"]["last_48_energy_fraction"])
            self.assertAlmostEqual(probe["linear"]["last_48_energy_fraction"], 1)
            self.assertAlmostEqual(probe["linear"]["reflection_l2_through_720"], 0)
            self.assertAlmostEqual(rotating["last_48_energy_fraction"], 0)
            self.assertAlmostEqual(rotating["reflection_l2_through_720"], 0.2)

    def test_reject_misidentified_or_truncated_wide_history(self):
        path = self.root / "negative" / "ref.log"
        data = path.read_text()
        for broken in (
            data.replace("SI_WIDE 1", "SI_WIDE 0"),
            data.replace("SI_PULSE -0.001", "SI_PULSE 0.001"),
            data.replace("SI_PROBE4 768 ", "SI_PROBE4 769 "),
            data.replace("SI_COMPLETE 4 768 ", "SI_COMPLETE 4 240 "),
            (self.root / "positive" / "ref.log")
            .read_text()
            .replace("SI_PULSE 0.001", "SI_PULSE -0.001"),
        ):
            path.write_text(broken)
            with self.assertRaises(ValueError):
                tail.analyze(self.root)
