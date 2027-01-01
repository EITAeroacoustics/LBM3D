"""Synthetic probe histories check the diagnostic, not interface physics."""

import math
from pathlib import Path
import tempfile
import unittest

from .acoustics import LAST_STEP, analyze


def _log(
    case,
    offset=0,
    echo=0,
    delay=0,
    gain=1,
    quiet=False,
    echo_step=73,
    probe4_delay=0,
    incident_gain=1,
    steps=LAST_STEP,
    wide=False,
    amplitude=1e-4,
):
    # Compact pulses fit either integration window exactly. A baseline
    # return is present even with no interface, unlike the quiet background.
    def pulse(step, center):
        return 0.0 if quiet else amplitude * max(0, 1 - abs(step - center) / 6)

    spin = 0 if case == "static" else 0.001
    coupled = int(case != "ref")
    cubic = int(case != "linear")
    rows = [
        "solver header",
        f"SI_CONFIG 4 {steps} {spin} {coupled} {cubic} {int(not quiet)} 0 32 0 0",
        f"SI_ARCS {cubic}",
        f"SI_WIDE {int(wide)}",
        f"SI_PULSE {amplitude}",
    ]
    for t in range(steps + 1):
        noise = offset * math.sin(t / 8)
        incident = incident_gain * pulse(t, 24)
        backward = 0.05 * pulse(t, 73) + echo * pulse(t, echo_step)
        rho_a = 1 + noise + incident + backward
        uy_a = -noise + (incident - backward) / math.sqrt(3)
        for tag, shift in (("SI_PROBE", 0), ("SI_PROBE4", probe4_delay)):
            transmitted = 0.9 * gain * pulse(t, 73 + delay + shift)
            rho_b = 1 - noise + transmitted
            uy_b = noise + transmitted / math.sqrt(3)
            rows.append(f"{tag} {t} {rho_a} {uy_a} {rho_b} {uy_b}")
    rows.append(f"SI_COMPLETE 4 {steps} {spin} {204 * coupled} {8000 * coupled} 0")
    return "\n".join(rows) + "\n"


class PulseAnalysis(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        for case in ("ref", "static", "linear", "rotating"):
            self.write(case)

    def write(self, case, **options):
        for suffix in ("", "0"):
            (self.path / f"{case}{suffix}.log").write_text(
                _log(case, quiet=bool(suffix), **options)
            )

    def test_local_amplitude_phase_and_background(self):
        self.write("ref", probe4_delay=1)
        self.write(
            "rotating", offset=2e-5, echo=-0.12, delay=2, gain=0.8, probe4_delay=2
        )
        cases = analyze(self.path)["cases"]
        self.assertEqual(cases["static"]["reflection_peak"], 0)
        self.assertEqual(cases["static"]["transmission_l2"], 1)
        signal = cases["rotating"]
        self.assertGreater(signal["no_pulse"]["A"]["max_abs_uy"], 1.9e-5)
        self.assertTrue(signal["return_excess"]["resolved"])
        for metric in ("peak", "l2"):
            self.assertAlmostEqual(signal[f"reflection_{metric}"], 0.12)
            self.assertAlmostEqual(signal[f"transmission_{metric}"], 0.8)
        self.assertAlmostEqual(signal["centroid_delay_steps"], 2)
        self.assertAlmostEqual(signal["phase_degrees"], -30)
        self.assertAlmostEqual(signal["probe4"]["phase_degrees"], -45)
        self.assertAlmostEqual(signal["probe4_minus_probe_phase_deg"], -15)

    def test_extended_echo_does_not_override_clipped_window(self):
        self.write("linear", echo=0.2, echo_step=98)
        signal = analyze(self.path)["cases"]["linear"]
        short = signal["return_excess"]
        self.assertFalse(short["resolved"])
        self.assertAlmostEqual(short["last_fraction"], 2 / 3)
        self.assertAlmostEqual(short["first_fraction"], 0)
        self.assertAlmostEqual(short["last_four"][1], 2e-5)
        extended = signal["extended_return"]
        self.assertTrue(extended["return_excess"]["resolved"])
        self.assertAlmostEqual(extended["reflection_l2"], 0.2)
        self.assertGreater(extended["reflection_l2"], signal["reflection_l2"])

    def test_clipped_or_absent_transmission_has_no_phase(self):
        for settings in (dict(delay=27), dict(gain=0)):
            self.write("linear", **settings)
            result = analyze(self.path)["cases"]["linear"]
            self.assertFalse(result["transmission"]["resolved"])
            self.assertIsNone(result["phase_degrees"])
            self.assertIsNone(result["centroid_delay_steps"])
            self.assertIsNone(result["probe4_minus_probe_phase_deg"])

    def test_no_reference_or_incident(self):
        self.write("ref", delay=27)
        with self.assertRaisesRegex(ValueError, "reference pulse"):
            analyze(self.path)
        self.write("ref")
        self.write("static", incident_gain=0)
        with self.assertRaisesRegex(ValueError, "incident pulse"):
            analyze(self.path)

    def test_incomplete_duplicate_nonfinite_or_invalid_quiet_probe(self):
        rows = _log("rotating", quiet=True).splitlines()
        for broken in (
            rows[:-1],
            rows[:-2] + rows[-1:],
            rows[:6] + rows[5:],
            [*rows[:5], "SI_PROBE 0 1 nan 1 0", *rows[6:]],
            [*rows[:6], "SI_PROBE4 0 1 0 0 0", *rows[7:]],
        ):
            (self.path / "rotating0.log").write_text("\n".join(broken))
            with self.assertRaisesRegex(ValueError, "rotating0.log"):
                analyze(self.path)

    def test_reject_wrong_configuration_and_completion(self):
        correct = _log("linear")
        for broken in (
            _log("rotating"),
            _log("linear", quiet=True),
            correct.replace("SI_CONFIG", "missing"),
            correct.replace("SI_PULSE 0.0001", "SI_PULSE 0.001"),
            correct.replace("SI_ARCS 0", "SI_ARCS 1"),
            correct.replace("SI_WIDE 0", "SI_WIDE 1"),
            correct.replace("SI_WIDE 0", ""),
            correct.replace("SI_ARCS 0", "SI_ARCS 0\nSI_ARCS 0"),
            correct.replace(f"SI_COMPLETE 4 {LAST_STEP}", "SI_COMPLETE 4 129"),
            correct.replace("204 8000", "0 0"),
            correct + correct,
        ):
            (self.path / "linear.log").write_text(broken)
            with self.assertRaisesRegex(ValueError, "linear.log"):
                analyze(self.path)
