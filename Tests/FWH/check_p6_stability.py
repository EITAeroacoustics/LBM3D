"""Lightweight P6 job identity, publication and clock gates."""

import csv
import hashlib
import json
from types import SimpleNamespace
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import contextmanager
import h5py
import numpy as np
from check_p6 import box, write_h5, xdmf
from Postprocess.FWH import acoustic, job, repair, replay


def limit():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (512, 512))


class Stability(unittest.TestCase):
    def test_eb_repair_identity(self):
        # Isolate the model gate. Reseal every malformed header so a bad
        # completion marker cannot mask an incorrectly accepted wall model.
        def authorize(model, levels=2):
            rows = "11\n" * levels + "".join(f"{i} {2**i}\n" for i in range(levels))
            header = (
                f"LBM3D_RESTART_HDF5_3 2 {levels} mpio storage=2\n{rows}"
                f"D3Q19 BGK EQ3 AA dimensionless nu=1e-05 {model} static=33\n"
                f'FWH_BOX 1 44 2 1 55 "{self.h}"\n'
            ).encode()
            (self.root / "Header").write_bytes(header)
            (self.root / "Complete").write_bytes(
                b"LBM3D_RESTART_HDF5_3 %d\n" % replay.digest(header, 0)
            )
            return repair.authorization(self.root)

        base = (
            "smagorinsky=v1 cs=0.1 closure=v1 filter_width_ratio=1"
            " wall=eb_wmles=v1 geometry=eb2_v25 reconstruction=j_v1"
            " sample=connected_v1 height=1 law=spalding inner_kappa=0.4 inner_B=-1"
        )
        seam = " coarse_fine=chen2006_v1"
        pge = (
            base.replace("spalding", "pge")
            + " pge_kappa=0.41 pge_B=5 yplus=5,35 type_ii_tau=positive_molecular_v1"
        )
        boundary = pge.replace("height=1", "height=2").replace(
            "inner_B=-1", "inner_B=0"
        )
        for valid, levels in ((base, 2), (pge, 4), (boundary, 17)):
            self.assertEqual(authorize(valid + seam, levels), (self.h, 2, 44, 2, 1, 55))
        for levels in (1, 18):
            with self.assertRaisesRegex(ValueError, "model identity"):
                authorize(pge + seam, levels)
        for old, new in (
            ("eb2_v25", "eb2_v24"),
            ("cs=0.1", "cs=1e+200"),
            ("cs=0.1", "cs=1e-200"),
            ("j_v1", "j_v2"),
            ("connected_v1", "unknown"),
            ("height=1", "height=3"),
            ("inner_B=-1", "inner_B=nan"),
            ("inner_B=-1", "inner_B=2000"),
            ("inner_B=-1", "inner_B=-2000"),
            ("inner_kappa=0.4", "inner_kappa=1e-308"),
            ("pge_kappa=0.41", "pge_kappa=1e+308"),
            ("law=pge", "law=spalding"),
            (" pge_kappa=0.41 pge_B=5 yplus=5,35", ""),
            (" pge_B=5", ""),
            ("5,35", "5,30"),
            ("positive_molecular_v1", "unknown"),
            (seam, ""),
            (seam, " wall=resolved" + seam),
        ):
            with (
                self.subTest(old=old),
                self.assertRaisesRegex(ValueError, "model identity"),
            ):
                authorize((pge + seam).replace(old, new))

    def test_signals(self):
        for sig, status in ((signal.SIGTERM, 143), (signal.SIGKILL, -9)):
            with self.subTest(signal=sig):
                code = f"""import hashlib
import json
from types import SimpleNamespace
import os,runpy
os.fsync=lambda fd:os.kill(os.getpid(),{int(sig)})
runpy.run_module('Postprocess.FWH.acoustic',run_name='__main__')
"""
                run = subprocess.run(
                    [sys.executable, "-B", "-c", code, str(self.job), str(self.out)],
                    timeout=20,
                )
                self.assertEqual(run.returncode, status)
                self.assertFalse(self.out.exists())
                self.assertEqual(
                    len(list(self.root.glob(".fwh-*"))), int(sig == signal.SIGKILL)
                )
        acoustic.publish(self.job, self.out)
        self.assertGreater(self.out.stat().st_size, 512)

    def test_tail_and_check(self):
        check = self.cmd[:-1] + ["--check-config"]
        self.assertIn(b"CONFIG_OK", subprocess.check_output(check, timeout=20))
        self.assertFalse(self.out.exists())
        with h5py.File(self.h, "r+") as h:
            h["Surfaces/wall/Fields/00000127/pressure_fluctuation"][0] = np.nan
        estimate = json.loads(self.run_cli("--estimate"))
        self.assertEqual(estimate["status"], "estimate-only")
        self.assertNotIn("integrity", estimate)
        self.assertIn(b"CONFIG_OK", subprocess.check_output(check, timeout=20))
        for cmd in (self.cmd,):
            run = subprocess.run(cmd, capture_output=True, timeout=20)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"127", run.stderr)
            self.assertNotIn(b"Traceback", run.stderr)
            self.assertFalse(self.out.exists())

    def test_publish_faults(self):
        original = Path.open

        def fail(*args):
            raise OSError("injected")

        @contextmanager
        def stage(path, *args, **kwargs):
            with original(path, *args, **kwargs) as handle:
                if action == "flush":
                    with patch.object(handle, "flush", side_effect=fail):
                        yield handle
                else:
                    yield handle
            if action == "close":
                fail()
            if action == "changed":
                self.xml.touch()

        def opened(path, *args, **kwargs):
            if path.name == "result.csv":
                return stage(path, *args, **kwargs)
            return original(path, *args, **kwargs)

        for action in ("flush", "close", "changed", "fsync", "link", "interrupt"):
            with self.subTest(action=action):
                if action in ("fsync", "link"):
                    injection = patch.object(os, action, side_effect=fail)
                elif action == "interrupt":
                    injection = patch.object(os, "fsync", side_effect=KeyboardInterrupt)
                else:
                    injection = patch.object(Path, "open", opened)
                error, pattern = {
                    "changed": (ValueError, "input changed"),
                    "interrupt": (KeyboardInterrupt, ""),
                }.get(action, (OSError, "injected"))
                with injection, self.assertRaisesRegex(error, pattern):
                    acoustic.publish(self.job, self.out)
                self.assertFalse(self.out.exists())
                self.assertEqual(list(self.root.glob(".fwh-*")), [])
        acoustic.publish(self.job, self.out)
        self.assertGreater(self.out.stat().st_size, 512)

    def test_concurrent(self):
        acoustic.publish(self.job, self.out)
        expected = self.out.read_bytes()
        self.out.unlink()
        self.out.with_suffix(".csv.json").unlink()
        with (
            subprocess.Popen(self.cmd, stderr=subprocess.PIPE) as a,
            subprocess.Popen(self.cmd, stderr=subprocess.PIPE) as b,
        ):
            for proc in (a, b):
                self.assertNotIn(b"Traceback", proc.communicate(timeout=20)[1])
            self.assertEqual(sorted([a.returncode, b.returncode]), [0, 2])
        self.assertEqual(self.out.read_bytes(), expected)
        self.assertEqual(list(self.root.glob(".fwh-*")), [])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "job"
        self.h = self.root / "fwh.h5"
        self.xml = self.root / "fwh.xdmf"
        self.out = self.root / "out.csv"
        self.report = job.report_path(self.out)
        self.mic = mic = self.root / "mic.csv"
        mic.write_text("id,x,y,z\nA,5,0,0\n")
        self.base = f"reference.velocity = 0 0 0\ninput.file = {self.xml}\nobserver.file = {mic}\nestimate.a.surfaces = wall\nfrequency.bins = 4\n"
        self.job.write_text(self.base)
        self.cmd = [
            sys.executable,
            "-B",
            "-m",
            "Postprocess.FWH.acoustic",
            str(self.job),
            str(self.out),
        ]
        self.fixture()

    def fixture(self, start=1, rotor=False, error=None):
        mesh, _ = box(1)
        mesh["body"] = "a"
        regions = dict(fixed={})
        if rotor:
            mesh["region"] = "rotor"
            regions["rotor"] = dict(
                origin=[0.0, 0.0, 0.0],
                axis=[1.0, 0.0, 0.0],
                omega=0.01,
                angle=0.23,
                reference_time=0.0,
            )
        frames = []
        for i in range(128):
            step = i + start
            t = step * 0.1
            if i == 64:
                if error == "time":
                    t += 1e-5
                if error == "step":
                    step += 1
                if error == "repeat":
                    t = (step - 1) * 0.1
                if error == "reverse":
                    t = (step - 2) * 0.1
            a = np.zeros((6, 5))
            a[:, 0] = 1.0
            a[1, 4] = 1e-5 * np.cos(2 * np.pi * 4 * i / 128)
            a[1, 0] += 3 * a[1, 4]
            frames.append(dict(step=step, time=t, fields={"wall": a}))
        with h5py.File(self.h, "w") as h:
            write_h5(h, dict(frames=frames, regions=regions, surfaces=dict(wall=mesh)))
            h["Metadata"].attrs.update(
                start_step=start, end_step=start + 127, interval_steps=1
            )
            h["Time/segment_start"].resize((2,))
            h["Time/segment_start"][1] = 64
            xdmf(h).write(self.xml)

    def test_identity(self):
        self.job.write_text(self.base + "estimate.b.surfaces = wall\n")
        for path in [self.h, self.xml]:
            with self.subTest(path=path.name):
                other = self.root / "other"
                shutil.copy(path, other)
                if path == self.h:
                    with h5py.File(other, "r+") as h:
                        for g in h["Surfaces/wall/Fields"].values():
                            g["density"][:] = 1.0
                            g["pressure_fluctuation"][:] = 0.0
                        xdmf(h)
                stream = acoustic.solve(self.job)
                try:
                    next(stream)
                    os.replace(other, path)
                    with self.assertRaisesRegex(ValueError, "input changed"):
                        next(stream)
                finally:
                    stream.close()

    def test_publish(self):
        bad = subprocess.run(
            self.cmd, preexec_fn=limit, capture_output=True, timeout=20
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertFalse(self.out.exists(), "partial CSV published")
        self.assertNotIn(b"Traceback", bad.stderr)
        subprocess.run(self.cmd, check=True, timeout=20)
        data = self.out.read_bytes()
        self.assertGreater(len(data), 512)
        self.assertNotEqual(
            subprocess.run(self.cmd, capture_output=True, timeout=20).returncode, 0
        )
        self.assertEqual(data, self.out.read_bytes())

    def test_clock(self):
        # The second window's rounded final time divided by its step
        # falls one float below the original tick.
        for start, rotor in ((10000003, False), (100000999, False), (10000003, True)):
            with self.subTest(start=start, rotor=rotor):
                self.fixture(start, rotor)
                if rotor:
                    for flag in ("--estimate", "--check-config", "--workers=1"):
                        self.assertIn("time-domain only", self.run_cli(flag, code=2))
                    self.job.write_text(self.base.replace("frequency.bins = 4\n", ""))
                t, y, f, z = list(acoustic.solve(self.job))[0][2]
                self.assertGreater(t.min(), 1e6)
                if rotor:
                    self.assertEqual(len(f), 0)
                else:
                    self.assertAlmostEqual(f[0], 4 / 12.8, places=10)
                self.assertGreater(abs(y).max(), 0.0)
                self.assertTrue(np.isfinite(z).all())
                if not rotor:
                    # One active panel at x=1, observer x=5. Retain absolute phase.
                    w = 2 * np.pi * 4 / 12.8
                    delay = 4 * np.sqrt(3)
                    ref = (
                        1e-5
                        * 4
                        / (4 * np.pi * 16)
                        * (1 + 1j * w * delay)
                        * np.exp(-1j * w * (delay + start * 0.1))
                    )
                    self.assertLess(abs(z[0, 0] / ref - 1), 1e-8)

    def test_profile_interval(self):
        pair = acoustic.InputPair()
        pair.base_step = 0.025
        first = unittest.mock.Mock(time=1e6, metadata={"interval_steps": 4})
        second = unittest.mock.Mock(time=1e6 + 0.1)
        self.assertEqual(pair.interval(first, second), 0.1)

    def test_corrupt(self):
        for error in ("time", "step", "repeat", "reverse"):
            with self.subTest(error=error):
                self.fixture(10000000, error=error)
                self.run_cli("--check-config", code=2)
                with self.assertRaises(ValueError):
                    list(acoustic.solve(self.job))

    def test_truncated(self):
        self.job.write_text(self.base + "estimate.b.surfaces = missing\n")
        self.assertIn("unknown surface", self.run_cli(code=2))
        self.job.write_text(self.base)
        self.xml.write_bytes(self.xml.read_bytes()[:-12])
        self.run_cli(code=2)
        self.empty()

    def run_cli(self, *args, code=0):
        result = subprocess.run(
            [*self.cmd[:4], *args, *self.cmd[4:]],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(code, result.returncode, result.stderr)
        return result.stderr if code else result.stdout

    def plan(self, limit=1 << 30, block=None):
        pair = acoustic.InputPair()
        job.plan(self.job, pair, limit, self.out, block_frames=block)
        return pair.record

    def empty(self):
        self.assertFalse(self.out.exists())
        self.assertFalse(self.report.exists())
        self.assertFalse(list(self.out.parent.glob(".fwh-*")))

    def test_memory(self):
        auto = self.plan()
        peak = auto["peak_estimate_bytes"]
        self.assertEqual(self.plan(peak)["block_frames"], 4)
        self.assertEqual(self.plan(peak - 1)["block_frames"], 3)
        self.assertEqual(
            json.loads(self.run_cli("--estimate", "--block-frames", "1"))[
                "block_frames"
            ],
            1,
        )
        minimum = self.plan(block=1)["peak_estimate_bytes"]
        self.assertEqual(self.plan(minimum)["block_frames"], 1)
        with (
            patch.object(acoustic, "read_frames", side_effect=AssertionError),
            self.assertRaisesRegex(job.BudgetError, "largest="),
        ):
            acoustic.publish(self.job, self.out, limit=minimum - 1)
        self.assertIn("memory", self.run_cli("--memory-mib", "1", code=3))
        self.empty()

    def test_shape_guard(self):
        with h5py.File(self.h) as h:
            required = replay.check_replay(h, 128)
        with patch.object(replay, "available", return_value=required):
            self.assertEqual(replay.summarize(self.xml)["samples"], 128 * 6)
        with (
            patch.object(replay, "available", return_value=required - 1),
            patch.object(replay, "read_array", side_effect=AssertionError),
            self.assertRaisesRegex(job.BudgetError, "validation"),
        ):
            replay.summarize(self.xml)
        with h5py.File(self.h, "r+") as h:
            g = h["Surfaces/wall/Geometry"]
            del g["coordinates"]
            g.create_dataset(
                "coordinates", shape=(10**8, 3), dtype="<f8", chunks=(16, 3)
            )
        with (
            patch.object(acoustic, "read_frames", side_effect=AssertionError),
            self.assertRaisesRegex(job.BudgetError, "geometry"),
        ):
            acoustic.publish(self.job, self.out, limit=256 * job.MIB)
        with (
            patch.object(replay, "available", return_value=256 * job.MIB),
            patch.object(replay, "read_array", side_effect=AssertionError),
            self.assertRaisesRegex(job.BudgetError, "geometry"),
        ):
            replay.summarize(self.xml)
        self.empty()

    def test_ordered_geometry_budget(self):
        # Unit circumradius, positive winding. Each 12-gon has area 3 and
        # centroid (0, 0, face_id). Exercise both sides of the batch boundary.
        angles = np.arange(12) * (np.pi / 6)
        polygon = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(12)))
        scratch = []
        for n in (8191, 8192, 8193):
            with self.subTest(n=n), h5py.File(self.root / "ordered.h5", "w") as h:
                h.create_group("Metadata").attrs["integrity"] = replay.ORDERED_PROFILE
                h.create_group("Regions/fixed")
                g = h.create_group("Surfaces/solid/Geometry")
                ids = np.arange(n, dtype="<u8")
                g["surfel_id"] = g["subcell_id"] = ids
                cells = np.zeros((n, 3), dtype="<i8")
                cells[:, 2] = ids
                g["surfel_cell"] = cells
                g["centroid"] = cells.astype("<f8")
                g["normal"] = np.tile([0.0, 0.0, 1.0], (n, 1))
                g["area"] = np.full(n, 3.0)
                points = np.tile(polygon, (n, 1))
                points[:, 2] = np.repeat(ids, 12)
                g["coordinates"] = points
                g["connectivity"] = np.column_stack(
                    (np.tile([3, 12], (n, 1)), np.arange(n * 12).reshape(n, 12))
                ).ravel()
                required = replay.check_replay(h, 0)
                retained = sum(dataset.nbytes for dataset in g.values())
                scratch.append(required - retained - replay.BASE - 2 * 65536)
                # At least two triangle vectors and their cross product.
                self.assertGreaterEqual(scratch[-1], min(n, 8192) * 12 * 9 * 8)
                with (
                    patch.object(replay, "available", return_value=required - 1),
                    self.assertRaisesRegex(replay.BudgetError, "validation"),
                ):
                    replay.check_replay(h, 128)
                with patch.object(replay, "available", return_value=required):
                    self.assertEqual(replay.check_replay(h, 128), required)
                    replay.geometry(g, ordered=True)
        self.assertGreater(scratch[1] - scratch[0], scratch[2] - scratch[1])
        # Beyond the batch only counts, offsets and indices grow.
        self.assertEqual(scratch[2] - scratch[1], 3 * 8)

    def test_disk(self):
        required = self.plan()["disk_required_bytes"]
        with patch.object(
            job.shutil, "disk_usage", return_value=SimpleNamespace(free=required)
        ) as usage:
            self.assertEqual(self.plan()["disk_available_bytes"], required)
            usage.return_value.free -= 1
            with (
                patch.object(acoustic, "read_frames", side_effect=AssertionError),
                self.assertRaisesRegex(job.BudgetError, "disk"),
            ):
                acoustic.publish(self.job, self.out)
        self.empty()

    def test_output_protection(self):
        self.report.write_text("keep")
        self.assertIn("already exists", self.run_cli("--estimate", code=2))
        self.assertEqual(self.report.read_text(), "keep")
        self.report.unlink()
        link = os.link

        def fail(src, dest):
            if dest == self.out:
                raise OSError("CSV commit failure")
            link(src, dest)

        with (
            patch.object(os, "link", side_effect=fail),
            self.assertRaisesRegex(OSError, "commit failure"),
        ):
            acoustic.publish(self.job, self.out)
        self.empty()
        self.run_cli()

    def test_single_names(self):
        short = self.base.replace("estimate.a.", "estimate.")
        self.job.write_text(short)
        self.run_cli()
        report = json.loads(self.report.read_text())
        self.assertEqual(report["estimates"], {"wall": ["wall"]})
        self.assertEqual(report["estimate_keys"], {"wall": "estimate.surfaces"})
        old = self.out.read_bytes()
        self.out.unlink()
        self.report.unlink()
        self.job.write_text(short.replace("estimate.", "estimate.wall."))
        self.run_cli()
        self.assertEqual(old, self.out.read_bytes())
        self.out.unlink()
        self.report.unlink()
        explicit = "estimate.wall.surfaces = wall\n"
        for text, reason in [
            (short + explicit, "result name conflict"),
            (explicit + short, "result name conflict"),
            (short.replace("= wall", "= wall wall"), "only once"),
            (short.replace("= wall", "= missing"), "unknown surface"),
        ]:
            self.job.write_text(text)
            self.assertIn(reason, self.run_cli("--estimate", code=2))
            self.empty()

    def test_record(self):
        self.mic.write_text('id,x,y,z\n"测点,""甲""",5,0,0\n')
        self.job.write_text(self.base + "estimate.独立.surfaces = wall\ntime.order=4\n")
        check = json.loads(self.run_cli("--check-config").splitlines()[0])
        self.empty()
        self.run_cli()
        report = json.loads(self.report.read_text())
        self.assertEqual(report["windows"], check["windows"])
        self.assertEqual(report["time_order"], 4)
        self.assertEqual(report["reference_velocity"], [0.0, 0.0, 0.0])
        self.assertEqual(report["integrity"], "PORTABLE_ROWS_1")
        self.assertEqual(report["block_frames"], 4)
        self.assertEqual(list(report["windows"]), ["a", "独立"])
        for path, key in [
            (self.out, "csv"),
            (self.mic, "observer"),
            (self.job, "config"),
        ]:
            self.assertEqual(
                report[key + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
            )
        self.assertLessEqual(self.out.stat().st_size, report["csv_bound_bytes"])
        self.assertLessEqual(self.report.stat().st_size, report["report_bound_bytes"])

    def test_reference(self):
        for v, reason in [
            ("", "missing reference.velocity"),
            ("reference.velocity = nan 0 0", "nonfinite"),
            ("reference.velocity = 1 0 0", "subsonic"),
        ]:
            self.job.write_text(self.base.replace("reference.velocity = 0 0 0", v))
            self.assertIn(reason, self.run_cli("--estimate", code=2))
        self.job.write_text(self.base)
        with (
            patch.object(acoustic, "integrate", side_effect=AssertionError),
            patch.object(acoustic, "read_frames", side_effect=AssertionError),
        ):
            pair = acoustic.InputPair()
            acoustic.check_config(job.plan(self.job, pair, 1 << 30), pair)
            self.assertFalse(pair.record["field_payload_checked"])

    def test_errors(self):
        for text, match in [
            ("time.order=6", "time.order"),
            ("block.frames=65", "block.frames"),
            ("observer.positions=1", "unknown"),
            ("flow.velocity=0 0 0", "renamed to reference.velocity"),
            ("estimate.a/b.surfaces=wall", "a/b"),
        ]:
            self.job.write_text(self.base + text + "\n")
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, match):
                self.plan()
        for value in ("0", "-1", "4 4", "64", "9" * 5000):
            self.job.write_text(self.base.replace("bins = 4", "bins = " + value))
            with self.assertRaisesRegex(ValueError, "frequency.bins"):
                self.plan()
        self.job.write_text(self.base)
        for row, match in [
            ("A,5,bad,0", ":2:y"),
            ("A,5,0,0\nA,6,0,0", ":3:"),
            ("甲" * 342 + ",5,0,0", "1024"),
            ("X" * 100000, "line exceeds"),
            ('"open,1,2,3', ":2:"),
        ]:
            self.mic.write_text("id,x,y,z\n" + row + "\n")
            with self.assertRaisesRegex(ValueError, match):
                self.plan()
        self.mic.write_text("id,x,y,z\ninner,0,0,0\n")
        self.assertRegex(
            self.run_cli(code=2), "estimate a.*surface wall.*observer inner"
        )
        self.mic.write_text("id,x,y,z\nnear,5,0,0\nfar,50,0,0\n")
        self.assertRegex(self.run_cli(code=2), "near, far.*missing")
        self.empty()

    def test_paths(self):
        folder = self.job.parent / "another directory"
        folder.mkdir()
        self.job.write_text(self.base.replace(str(self.job.parent) + "/", ""))
        cfg = self.job.rename(folder / "job")
        self.cmd[4] = str(cfg)
        self.cmd[5] = str(folder / "out.csv")

        def run():
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    (str(Path.cwd()), os.getenv("PYTHONPATH", ""))
                ),
            )
            return subprocess.run(
                self.cmd,
                cwd=self.job.parent,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )

        missing = run()
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("job directory", missing.stderr)
        for f in (self.h, self.xml, self.mic):
            shutil.copy(f, folder / f.name)
        self.mic.write_text("id,x,y,z\nWRONG,0,0,0\n")
        folder.chmod(0o555)
        try:
            denied = run()
            self.assertEqual(denied.returncode, 4, denied.stderr)
        finally:
            folder.chmod(0o755)
        success = run()
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertIn("ignoring same-named file", success.stderr)
        report = json.loads((folder / "out.csv.json").read_text())
        self.assertEqual(report["job_directory"], str(folder))
        self.assertEqual(list(report["observers"]), ["A"])
        self.cmd[5] = "cwd.csv"
        result = run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "cwd.csv").exists())
        self.assertFalse((folder / "cwd.csv").exists())

    def test_diagnostics(self):
        self.mic.write_text("id,x,y,z\nA,5,0,0\nB,5,0,0\nC,4,2,2\n")
        rough = json.loads(self.run_cli("--estimate").splitlines()[0])
        self.assertEqual(rough["frequency_grid"]["source"], "endpoints")
        check = json.loads(self.run_cli("--check-config").splitlines()[0])
        self.run_cli()
        report = json.loads(self.report.read_text())
        for key in ("observers", "frequency_grid", "observer_windows", "window_groups"):
            self.assertEqual(check[key], report[key])
        self.assertEqual(report["duplicate_positions"], 1)
        obs = report["observers"]
        self.assertEqual(obs["B"]["duplicate_of_line"], 2)
        self.assertEqual(obs["A"]["first_frame_distance"], 4)
        self.assertEqual(obs["C"]["nearest_surface"], "wall")
        self.assertAlmostEqual(obs["C"]["first_frame_distance"], 11**0.5)
        grid = report["frequency_grid"]
        with self.out.open(newline="") as f:
            actual = [
                float(r["time_or_frequency"])
                for r in csv.DictReader(f)
                if r["domain"] == "frequency"
            ]
        self.assertEqual(actual, report["frequency_values"] * 3)
        self.assertEqual(grid["source"], "verified_timeline")
        self.assertEqual(grid["mapping"][0]["bin"], 4)
        self.assertAlmostEqual(grid["mapping"][0]["frequency"], 4 / grid["period"])
        windows = report["observer_windows"][report["window_groups"]["a"]]
        for key, op in (("first", max), ("last", min)):
            self.assertAlmostEqual(
                op(w[key] for w in windows.values()), report["windows"]["a"][key]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
