"""CPU-only unit, frequency and geometry contract tests."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

from plan import HERE, design, flow_keys, geometry, prepare, run_config
from workflow import verified


class TunnelDesign(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE / "trial.json").read_text())
        self.examples = HERE.parents[1] / "Examples"
        self.body = self.examples / "NonconvexSTL/body.stl"

    def test_dimensions(self):
        p = design(self.spec)
        self.assertAlmostEqual(p["ma"], self.spec["velocity_m_s"] / 340)
        self.assertAlmostEqual(p["pressure_unit_pa"], 416160)
        self.assertAlmostEqual(p["re"], self.spec["velocity_m_s"] * 0.001 / 1.5e-5)
        self.assertAlmostEqual(p["frequencies_hz"][1], 340 * 3**0.5 * 1000 / 16)
        self.assertEqual(p["box_panels"], 1664)
        self.assertEqual(p["bins"], [1, 2])
        for i, t in enumerate(p["tau"]):
            dx = 0.001 / 2**i
            dt = p["time_unit_s"] / 2**i
            self.assertAlmostEqual((t - 0.5) * dx**2 / (3 * dt), 1.5e-5, places=15)

    def test_si_stl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.stl"
            data = bytearray(self.body.read_bytes())
            for k in range(96, len(data), 50):
                pts = struct.unpack_from("<9f", data, k)
                struct.pack_into("<9f", data, k, *(v * 0.001 for v in pts))
            path.write_bytes(data)
            normalized, bounds = geometry(path, dict(self.spec, stl_unit="m"))
            original, expected = geometry(self.body, self.spec)
            for k in range(96, len(data), 50):
                for x, y in zip(
                    struct.unpack_from("<9f", normalized, k),
                    struct.unpack_from("<9f", original, k),
                ):
                    self.assertLessEqual(abs(x - y), 2e-6)
            for x, y in zip(bounds, expected):
                self.assertTrue(all(abs(i - j) < 2e-6 for i, j in zip(x, y)))
            with self.assertRaisesRegex(ValueError, "STL units"):
                geometry(path, self.spec)

    def test_bad_plans(self):
        for change, text in [
            (dict(band_hz=[1, 300000]), "Nyquist"),
            (dict(velocity_m_s=102), "Ma"),
            (dict(max_spacing_hz=100), "resolution"),
            (dict(receiver_radius_m=1.0), "reception window"),
            (dict(receiver_radius_m=0.001), "inside enclosure"),
            (dict(sound_m_s=0), "sound_m_s"),
            (dict(band_hz=[500, 2000]), "no direct bin"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, text):
                design(dict(self.spec, **change))

    def test_template_keys(self):
        pre = (self.examples / "FixedSTL/external.inputs").read_text()
        altered = pre.replace(
            "velocity = 0.02 0 0", "velocity=0.03  0 0  # velocity = 0.02 0 0"
        )
        result = flow_keys(altered, 0.025, generate=True)
        flow_keys(result, 0.025)
        self.assertEqual(result.count("# velocity = 0.02 0 0"), 6)
        for text in (
            result + "initial.velocity = 0 0 0",
            result.replace("initial.velocity", "#initial.velocity"),
            result.replace("velocity_inlet", "periodic"),
            result.replace("0.025", "0.002", 1),
        ):
            with self.subTest(key=text[:12]), self.assertRaises(ValueError):
                flow_keys(text, 0.025)

    def test_restart_schedule(self):
        sheet = design(self.spec)
        n = sheet["steps"]
        for stop in (n - 3, n - 2, n):
            cfg = run_config(sheet, stop, sample=stop != n - 3)
            self.assertIn(f"run.max_steps = {stop}\n", cfg)
            self.assertIn(f"checkpoint.interval = {n - 3}\n", cfg)
            self.assertEqual("surface_sampling." in cfg, stop != n - 3)

    def test_edited_mean_flow(self):
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory) / "trial"
            prepare(HERE / "trial.json", self.examples, case)
            verified(case)
            job = case / "job.inputs"
            job.write_text(job.read_text().replace("0.02 0 0", "0 0 0"))
            with self.assertRaisesRegex(ValueError, "modified job"):
                verified(case)


if __name__ == "__main__":
    unittest.main()
