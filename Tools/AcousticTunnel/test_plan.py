"""CPU-only unit, frequency and geometry contract tests."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from plan import HERE, design, flow_keys, geometry, prepare, receivers, run_config, sha
from trial import TrialLog, budget, verified
from view import layout
from workflow import solver_setup


class TunnelDesign(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((HERE / "trial.json").read_text())
        self.examples = HERE.parents[1] / "Examples"
        self.body = self.examples / "NonconvexSTL/body.stl"

    def test_single_archive_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "case.h5"
            stub.write_bytes(bytes(512) + b"\x89HDF\r\n\x1a\n")
            before = sha(stub)
            stub.write_bytes(stub.read_bytes() + b"append")
            self.assertNotEqual(before, sha(stub))
            stub.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                sha(stub)

    def test_log_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "check.log"
            path.write_text(
                "# model_level level=0\n# model_level level=1\n"
                "FWH_BOX_EXTRA panels=9\nFWH_BOX panels=4 tag=a=b\n"
                "# CONFIG_OK preprocess\n# FWH_BOX panels=8\nmodel_level level=9\n"
            )
            log = TrialLog(path, "# model_level", "FWH_BOX", "# CONFIG_OK")
            self.assertEqual(
                log.records["# model_level"], [{"level": "0"}, {"level": "1"}]
            )
            self.assertEqual(log.single("FWH_BOX"), {"panels": "4", "tag": "a=b"})
            for name in ("# model_level", "# CONFIG_OK"):
                with (
                    self.subTest(key=name),
                    self.assertRaisesRegex(ValueError, "expected one"),
                ):
                    log.single(name)

    def test_solver_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "solve.log"
            for backend in ("cpu", "cuda"):
                path.write_text(f"# solver_backend={backend}\n")
                self.assertEqual(TrialLog(path).backend, backend)
            arena = "# gpu_arena initial_bytes=0\n"
            for header in ("", "# solver_backend=cuda\n"):
                path.write_text(header + arena)
                self.assertEqual(TrialLog(path).backend, "cuda")
            for header in (
                "",
                "# solver_backend=cpu\n" + arena,
                "# solver_backend=cuda\n" * 2,
            ):
                path.write_text(header)
                with self.assertRaisesRegex(ValueError, "solver backend"):
                    TrialLog(path).backend
            path.write_text(arena + "# exaflow stage=solve ranks=2\n")
            bridge = TrialLog(path, "# exaflow")
            bridge.check_solver("cuda", 2)
            with self.assertRaisesRegex(ValueError, "rank count"):
                bridge.check_solver("cuda", 1)
            with self.assertRaisesRegex(ValueError, "expected cpu"):
                bridge.check_solver("cpu", 2)

    @patch("shutil.which", return_value="/bin/exaflow")
    def test_cuda_allocation(self, which):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}, clear=True):
            os.environ["LBM_GPU_MAP"] = "3,2"
            self.assertEqual(solver_setup(False, True)[1], ["3", "2"])
            for value in ("3", "2,0", "2,2"):
                os.environ["LBM_GPU_MAP"] = value
                with self.assertRaises(ValueError):
                    solver_setup(False, True)
            del os.environ["LBM_GPU_MAP"]
            for value in ("0,00", "1,２"):
                os.environ["CUDA_VISIBLE_DEVICES"] = value
                with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                    solver_setup(False, True)

    @patch("os.sched_getaffinity", return_value={8, 9, 10, 11})
    def test_cpu_uses_only_allocated_threads(self, affinity):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=True):
            with self.assertRaisesRegex(ValueError, "EXAFLOW_CPU_SOLVER"):
                solver_setup(True, False)
            os.environ["EXAFLOW_CPU_SOLVER"] = sys.executable
            self.assertEqual(solver_setup(True, False), (sys.executable, [], "1"))
            os.environ["OMP_NUM_THREADS"] = "2"
            self.assertEqual(solver_setup(True, True), (sys.executable, [], "2"))
            for value in ("0", "-1", "2,2", "3"):
                os.environ["OMP_NUM_THREADS"] = value
                with self.assertRaisesRegex(ValueError, "OMP_NUM_THREADS"):
                    solver_setup(True, True)
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                solver_setup(False, False)
            os.environ["CUDA_VISIBLE_DEVICES"] = "2,2"
            with self.assertRaisesRegex(ValueError, "distinct"):
                solver_setup(False, True)

    def test_observers_and_wake(self):
        self.assertEqual(
            receivers(10.0),
            "id,x,y,z\ndownstream,26.0,16,16\nside,16,26.0,16\nupstream,6.0,16,16\n",
        )
        sheet = design(self.spec)
        for x, pixel in [(17.5625, 431.25), (17.25, 400)]:
            image = layout(
                self.body.parent, sheet, x * sheet["inputs"]["length_unit_m"]
            )
            self.assertIn(f"M{pixel} 40V390", image)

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
            (dict(density_kg_m3=1e308), "pressure unit"),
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
            result.replace("initial.density = 1", "initial.density = 2"),
            result.replace(
                "boundary.y_min.density = 1", "boundary.y_min.density = nan"
            ),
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

    def test_preflight_rejects_false_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "precheck.log").write_text("# NOT_CONFIG_OK preprocess levels=4\n")
            (root / "check.log").write_text("# CONFIG_OK solve\n")
            with self.assertRaisesRegex(ValueError, "preflight incomplete"):
                budget(root, design(self.spec))

    def test_stl_budget_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "tiny.json"
            spec.write_text(json.dumps(dict(self.spec, ram_limit_mib=0.0001)))
            with self.assertRaisesRegex(ValueError, "STL exceeds host budget"):
                prepare(spec, self.examples, root / "case")
            self.assertFalse((root / "case").exists())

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
