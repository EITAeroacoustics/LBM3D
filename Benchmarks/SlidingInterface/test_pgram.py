"""Pgram driver checks using synthetic traces only."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import pgram


def trace(scale=1, paired=1, fail_late=False):
    lines = [
        f"PG_CASE {scale} 1 2 2 {paired} {0.001 / scale**2}",
        "PG_INPUT 0 1 0",
        "PG_PROJECTION pair5",
        f"PG_GRID {36 * scale} {48 * scale} {48 * scale} {12 * scale} {80 * scale}",
        "PG_CLOSURE 1e-11 5e-14 1e-9" if paired else "PG_CLOSURE 0 0 0",
        "PG_DIRECT 1.99 1e-12" if paired else "PG_DIRECT 0 0",
        "PG_TRANSIT 16 2.5" if paired else "PG_TRANSIT 0 0",
    ]
    volume = 36 * 48**2 * scale**3
    lines.append("PG_TANGENT 1.8e-14")
    lines.append(
        f"PG_LAYOUT {volume + 100} 500 600 700 1e-8 1e-11 2"
        if paired
        else f"PG_LAYOUT {volume} 0 0 0 1 0 0.01"
    )
    for window in range(3):
        step = window * 96 * scale**2
        # Four unequal partial volumes. Only the late polar error loses order.
        weights = [0.1, 0.2, 0.3, 0.4]
        k = math.hypot(math.tau / 36, math.tau / 48) / scale
        rms = 0.02 / scale * math.exp(-(k**2) * step / 6) / math.sqrt(2)
        errors = [rms * window / scale**2] * 4
        if fail_late and window == 2 and scale == 3:
            errors[1] *= 1.1
        norm = math.sqrt(sum(w * e**2 for w, e in zip(weights, errors)))
        if paired:
            lines.append(f"PG_BAND {step} 100 {norm} {norm} 0")
        lines.append(f"PG_ERROR {step} 0 {volume} {norm} {2 * max(errors)}")
        for i, (w, e) in enumerate(zip(weights, errors), 1):
            lines.append(f"PG_ERROR {step} {i} {volume * w} {e} {2 * e}")
        if window:
            lines.append(f"PG_READBACK {step} 4e-14 -0.1 -0.1000000000001 -1e-13")
            lines.append(f"PG_AUDIT {step} 1e-14 2e-13 3e-13 -1e-13")
        else:
            lines.extend(["PG_READBACK 0 0 0 0 0", "PG_AUDIT 0 0 0 0 0"])
    lines.append(f"PG_COMPLETE {192 * scale**2}")
    return "\n".join(lines) + "\n"


def uniform_trace(case, velocity=0, density=0):
    lines = [
        f"PG_CASE 1 1 2 2 1 {0.001 if case == 1 else -0.001}",
        f"PG_INPUT {case} 1 0",
        "PG_PROJECTION pair5",
        "PG_GRID 48 96 96 18 120",
        "PG_CLOSURE 0 0 0",
        "PG_DIRECT 0 0",
        "PG_TRANSIT 4 1",
        "PG_LAYOUT 443000 70 10 41 1e-5 0 0.4",
        "PG_TANGENT 1.8e-14",
    ]
    for t in range(62833):
        if t % 512 > 1 and t not in (96, 62832):
            continue
        du = velocity if t == 513 else 0
        drho = density if t == 62832 else 0
        speed = du if case == 1 else math.hypot(0.01, 0.026, -0.013)
        lines.append(f"PG_UNIFORM {t} {du} {drho} {speed}")
        lines.append(f"PG_BAND {t} 500 {du} {du} {drho}")
        if t == 0 and case == 2:
            for side in (0, 1):
                lines.append(f"PG_CROSS {side} 10 10 10 1e-8 1e-14")
        for z in range(5):
            lines.append(f"PG_ERROR {t} {z} {110592 if z else 442368} {du} {du}")
        lines.append(f"PG_READBACK {t} 0 0 0 0")
        lines.append(f"PG_AUDIT {t} 0 0 0 0")
    lines.append("PG_COMPLETE 62832")
    return "\n".join(lines) + "\n"


class PgramTests(unittest.TestCase):
    def test_coupling_by_meridian(self):
        for shape, pole in ((1, 2), (2, 1), (3, 1), (4, 2), (5, 3)):
            rate = 0.025 if shape in (1, 4) else 0.1
            ok = ["PG_COUPLING", str(pole), "0.03", str(rate)]
            self.assertEqual(pgram._variant(ok, True, 0, 1, shape, 0.500144), -1)
            with self.assertRaises(ValueError):
                pgram._variant([*ok[:-1], "0"], True, 0, 1, shape, 0.500144)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    def test_phase_defaults_are_explicit_in_commands_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lbm3d_pgram_flow").touch()
            for flag, phase, expected in (
                (False, None, 2),
                (True, None, 1),
                (True, 0, 0),
                (True, 1, 1),
                (True, 2, 2),
            ):
                out = root / f"p{flag}-{phase}"
                with patch.object(
                    pgram.subprocess, "run", side_effect=OSError("stop at launch")
                ) as launch:
                    with self.assertRaisesRegex(OSError, "stop at launch"):
                        pgram.run(
                            root,
                            out,
                            phase=phase,
                            tau=0.500144,
                            cs=0.16,
                            bgk=True,
                            incident=flag,
                        )
                args = launch.call_args.args[0]
                self.assertIn(f"pg.phase={expected}", args)
                self.assertEqual("pg.incident=1" in args, flag)
                report = json.loads((out / "summary.json").read_text())
                self.assertEqual(report["phase"], expected)
                self.assertEqual("research" in report, flag)
            with self.assertRaises(ValueError):
                pgram.run(
                    root,
                    root / "invalid",
                    phase=3,
                    tau=0.500144,
                    bgk=True,
                    incident=True,
                )

    def test_incident_identity(self):
        marker = "PG_STUDY surfel_incident_volume"
        case = (
            trace()
            .replace("PG_CASE 1 1 2 2", "PG_CASE 1 1 2 0")
            .replace(
                "PG_PROJECTION",
                f"{marker}\nPG_COUPLING 2 0 0\nPG_BGK {19 * 8 * (36 * 48**2 + 100)}\nPG_RELAX .500144 .16 128\nPG_KINETIC 1e-15\nPG_TAU .500144 .5002\nPG_PROJECTION",
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.log"

            def read(data, incident=True):
                path.write_text(data)
                return pgram.measure(
                    path,
                    1,
                    1,
                    2,
                    0,
                    1,
                    tau=0.500144,
                    cs=0.16,
                    bgk=True,
                    incident=incident,
                )

            read(case)
            with self.assertRaises(ValueError):
                read(case, False)
            for bad in (
                case.replace(marker, ""),
                case.replace(marker, marker + "\n" + marker),
                case.replace(marker, "PG_STUDY plain_BGK"),
                case.replace("PG_COUPLING 2 0 0", "PG_COUPLING 2 .03 .025"),
                case.replace("PG_BGK", "PG_DISTURB 1\nPG_BGK"),
                case.replace("PG_BGK", "PG_CE_DIAG 1\nPG_BGK"),
                case.replace("PG_BGK", "PG_MODE_STUDY arc_constant_K\nPG_BGK"),
                case + "\nPG_FORK 0",
                case + "\nPG_DECOMP 0 0 0 0 0",
            ):
                with self.assertRaises(ValueError):
                    read(bad)

    def test_aa_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.log"

            def read(line, bgk=True):
                path.write_text(trace().replace("PG_INPUT", line + "\nPG_INPUT"))
                return pgram.measure(path, 1, 1, 2, 2, 1, bgk=bgk)

            ok = f"PG_COUPLING 2 0 0\nPG_BGK {19 * 8 * (36 * 48**2 + 100)}"
            read(ok)
            for bad in (
                "",
                "PG_BGK 32",
                ok.replace("2 0 0", "1 0 0"),
                ok.replace("2 0 0", "2 .03 .025"),
                ok + "\n" + ok,
                ok + "\nPG_DISTURB 1",
                ok + "\nPG_POP_NORM2 0 1e-12",
                ok + "\nPG_STUDY 1 1 1",
                ok + "\nPG_RIM 3",
                ok + "\nPG_TEST_PITCH 40",
                ok + "\nPG_FILTER .95 12",
            ):
                with self.assertRaises(ValueError):
                    read(bad)
            with self.assertRaises(ValueError):
                read(ok, False)

    def test_tensor(self):
        data = (
            trace().split("PG_BAND")[0].replace("PG_INPUT 0 1 0", "PG_INPUT 0 1 1.731")
        )
        data += "PG_RELAX .500144 .16 128\nPG_KINETIC 1e-15\nPG_TENSOR 0 700 .002 1e-5\nPG_TENSOR 1 700 .001 2e-5\nPG_PACKET 0 .003 1e-16 1e-16\nPG_PACKET 1 .003 1e-16 1e-16\nPG_TENSOR_COMPLETE 1\n"
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"

            def read():
                return pgram.measure(
                    log, 1, 1, 2, 2, 1, tau=0.500144, cs=0.16, tensor=True
                )

            log.write_text(data)
            self.assertEqual(read()["zones"]["1"]["count"], 700)
            for before, after in [
                ("1.731", "0"),
                ("1 700", "0 700"),
                ("0 700", "0 699"),
                (".002", "nan"),
                ("PG_TENSOR_COMPLETE", "MISS"),
                ("PG_PACKET 1", "PG_PACKET 0"),
                (".003 1e-16", ".003 1e-12"),
                ("PG_KINETIC", "MISS"),
                ("PG_TENSOR_COMPLETE 1", "PG_COMPLETE 192"),
            ]:
                with self.subTest(before=before), self.assertRaises(ValueError):
                    log.write_text(data.replace(before, after))
                    read()

    def test_relaxation_identity(self):
        case = trace().replace(
            "PG_PROJECTION",
            "PG_RELAX .500144 .16 128\nPG_KINETIC 1e-15\nPG_TAU .500144 .5002\nPG_PROJECTION",
        )
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            log.write_text(case)
            with self.assertRaises(ValueError):
                pgram.measure(log, 1, 1, 2, 2, 1)
            args = dict(tau=0.500144, cs=0.16)
            row = pgram.measure(log, 1, 1, 2, 2, 1, **args)[1]["zones"]["all"]
            self.assertAlmostEqual(
                row["relative_rms"],
                row["absolute_rms"]
                / pgram.shear._wave_rms(1, False, 1, 0.500144, 0.16),
            )
            for old, new in (
                ("PG_KINETIC", "MISSING"),
                ("PG_TAU", "MISSING"),
                (".5002", ".500144"),
                ("1e-15", "nan"),
                (".500144", ".501"),
                ("128", "0"),
                ("PG_RELAX", "PG_PULSE"),
            ):
                log.write_text(case.replace(old, new))
                with self.assertRaises(ValueError):
                    pgram.measure(log, 1, 1, 2, 2, 1, **args)

    def test_invalid_trace(self):
        data = trace()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            for old, new in (
                ("PG_CASE 1 1 2 2 1", "PG_CASE 1 1 2 2 0"),
                ("PG_PROJECTION pair5", "PG_PROJECTION 14"),
                ("PG_PROJECTION pair5", "MISSING"),
                ("PG_BAND 96", "MISSING"),
                ("PG_TANGENT 1.8e-14", "PG_TANGENT 1e-12"),
                ("PG_LAYOUT 83044", "PG_LAYOUT 82944"),
                ("0.001\n", "0.002\n"),
                ("PG_GRID 36 48 48 12 80", "PG_GRID 48 96 96 18 120"),
                ("PG_ERROR 0 0", "PG_UNIFORM 0 0 0 0\nPG_ERROR 0 0"),
                ("PG_ERROR 96 1", "PG_ERROR 192 1"),
                ("PG_ERROR 192 2", "PG_ERROR 192 3"),
                ("PG_ERROR 0 3", "MISSING"),
                ("PG_ERROR 96 0 82944", "PG_ERROR 96 0 82945"),
                ("PG_ERROR 96 1 8294.4", "PG_ERROR 96 1 0"),
                ("PG_ERROR 96 2 16588.8", "PG_ERROR 96 2 nan"),
                ("PG_AUDIT 96", "MISSING"),
                ("PG_AUDIT 192", "PG_AUDIT 96"),
                ("PG_READBACK 96", "MISSING"),
                ("PG_READBACK 192", "PG_READBACK 96"),
                ("PG_READBACK 0", "PG_READBACK 1"),
                ("4e-14", "1e-12"),
                ("4e-14", "-1e-14"),
                ("-0.1000000000001", "-0.1"),
                ("3e-13 -1e-13", "3e-13 1e-13"),
                ("1e-14", "1.1e-12"),
                ("2e-13", "2e-11"),
                ("3e-13", "3e-11"),
                ("-0.1", "inf"),
                ("PG_COMPLETE 192", "PG_COMPLETE 96"),
                ("PG_COMPLETE 192", "MISSING"),
            ):
                with self.subTest(old=old, new=new):
                    self.assertIn(old, data)
                    log.write_text(data.replace(old, new, 1))
                    with self.assertRaises(ValueError):
                        pgram.measure(log, 1, 1, 2, 2, 1)

    def test_consistent_but_inadmissible(self):
        # Neither a self-consistent nonzero initial field error nor an
        # over-limit signed torque shared by the two audits may pass.
        data = trace()
        initial = data.replace(" 0.0 0.0\n", " 1e-15 1e-15\n")
        axial = data.replace("-0.1 -0.1000000000001", "0 -1e-11").replace(
            "-1e-13\n", "-1e-11\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            for bad in (initial, axial):
                self.assertNotEqual(data, bad)
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    pgram.measure(log, 1, 1, 2, 2, 1)

    def test_geometry_and_input_identity(self):
        data = trace()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            for tag in ("PG_INPUT", "PG_GRID", "PG_CLOSURE", "PG_DIRECT", "PG_TRANSIT"):
                line = next(s for s in data.splitlines() if s.startswith(tag))
                for count in (0, 2):
                    with self.subTest(tag=tag, count=count):
                        log.write_text(data.replace(line + "\n", (line + "\n") * count))
                        with self.assertRaises(ValueError):
                            pgram.measure(log, 1, 1, 2, 2, 1)
            for paired, tag, fields in (
                (1, "PG_INPUT", ("1 1 0", "0 0 0", "0 1 1e-14")),
                (
                    1,
                    "PG_CLOSURE",
                    ("2e-11 0 0", "0 -1 0", "0 2e-11 0", "0 0 nan", "0 0 1e-8"),
                ),
                (1, "PG_DIRECT", ("-1 0", "0 1e-8", "0 nan", "inf 0")),
                (0, "PG_DIRECT", ("0.1 0", "0 1e-12")),
                (1, "PG_TRANSIT", ("0 1", "1 0", "1 inf")),
                (0, "PG_CLOSURE", ("1e-15 0 0", "0 0 1")),
                (0, "PG_TRANSIT", ("1 0", "0 1")),
            ):
                lines = trace(paired=paired).splitlines()
                for replacement in fields:
                    with self.subTest(paired=paired, tag=tag, replacement=replacement):
                        log.write_text(
                            "\n".join(
                                f"{tag} {replacement}" if s.startswith(tag) else s
                                for s in lines
                            )
                        )
                        with self.assertRaises(ValueError):
                            pgram.measure(log, 1, 1, 2, 2, paired)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    def test_two_windows(self):
        def launch(args, *, stdout, **kwargs):
            params = dict(arg.split("=") for arg in args[1:])
            scale = int(params["pg.scale"])
            paired = int(params["pg.paired"])
            stdout.write(trace(scale, paired, fail_late=bool(paired)))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lbm3d_pgram_flow").touch()
            with patch.object(pgram.subprocess, "run", side_effect=launch) as calls:
                pgram.run(root, root / "ref", reference=True)
                with self.assertRaises(SystemExit):
                    pgram.run(root, root / "pair")
                with self.assertRaises(FileExistsError):
                    pgram.run(root, root / "pair")
                self.assertEqual(calls.call_count, 6)
            ref = json.loads((root / "ref" / "summary.json").read_text())
            pair = json.loads((root / "pair" / "summary.json").read_text())
            self.assertTrue(ref["passed"])
            self.assertEqual(ref["initial"][0]["transit"]["count"], 0)
            self.assertEqual(pair["initial"][1]["closure"]["scaled_error"], 1e-9)
            self.assertEqual(pair["initial"][1]["direct"]["raw_scaled"], 1.99)
            self.assertFalse(pair["passed"])
            self.assertTrue(pair["windows"]["1"]["passed"])
            late = pair["windows"]["2"]
            self.assertFalse(late["passed"])
            self.assertLess(late["orders"]["poles"][1], 1.8)
            self.assertGreater(late["orders"]["all"][1], 1.8)
            self.assertAlmostEqual(late["orders"]["bulk"][1], 2)
            self.assertEqual(late["runs"][-1]["step"], 1728)
            self.assertEqual(late["runs"][-1]["readback"]["periodic"], -0.1)
            self.assertEqual(late["runs"][-1]["audit"]["axial"], -1e-13)

    def test_switch_effects_require_identical_prefix(self):
        import numpy as np
        from .pgram_remap import _effects, ENDS

        t, end = ENDS[1:]
        times = np.array([0, t, t + 128, end])

        def series(rate):
            loads = np.column_stack((times, np.maximum(times - t, 0) * rate))
            return loads, np.zeros((end + 1, 1)), loads, {}, loads

        cases = {
            k: series(r) for k, r in zip(("A", "BB", "BF", "FB", "FF"), (1, 1, 3, 5, 9))
        }
        terms = _effects(cases)["effects"]
        self.assertEqual(terms["history"]["mean"], 5)
        self.assertEqual(terms["current"]["mean"], 3)
        self.assertEqual(terms["interaction"]["mean"], 2)
        cases["BF"][1][t + 1, 0] = 1
        _effects(cases)
        cases["BF"][1][t, 0] = 1
        with self.assertRaisesRegex(ValueError, "Unmatched first"):
            _effects(cases)

    def test_sweep_trace_identity(self):
        from .pgram_remap import _trace, _geometry
        from .run import _sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "run.log"
            command = root / "command"
            command.write_text("1 program")
            log.write_text("PG_SWEEP_VOLUME 1 oblique .5\n")
            (root / "SHA256").write_text(
                f"{_sha256(command)} command\n{_sha256(log)} run.log\ncurrent program\n"
            )
            self.assertEqual(_trace(root, "current"), "1")
            with self.assertRaises(ValueError):
                _trace(root, "obsolete")
            with self.assertRaises(ValueError):
                _geometry(log)
            log.write_text("truncated")
            with self.assertRaises(ValueError):
                _trace(root, "current")

    def test_all_volume_geometry(self):
        from .pgram_remap import _all_geometry
        from .run import _sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "evidence" / "all_geometry"
            case.mkdir(parents=True)
            exe = "lbm3d_pgram_revolution"
            digest = "ab" * 32
            (case.parent / "all.bin").write_text(f"{digest} {exe}\n")
            command = case / "command"
            command.write_text(f"cpu {exe} pg.all_check=1")
            log = case / "run.log"
            rows = [
                f"PG_ALL {a} volume {v} capacity 0 adjoint 0 error 0 side_cap {w} cap_side {w}"
                for a, v, w in (
                    (0, 32760.0708128921, 0),
                    (math.pi / 2, 32760.0708128921, 0),
                    (1e-9, 32760.07078773, 0),
                    (-0.731, 24402.9164940965, 53),
                    (math.pi / 120, 32168.2500508668, 1),
                    (1.731, 29720.0186542892, 1),
                    (math.pi / 60, 31700.1918302397, 1),
                    (-0.001, 32735.0146161552, 1),
                    (0.345, 27006.2269486014, 1),
                )
            ]
            rows.append("PG_ALL_COMPLETE 267056 100 200")

            def save(text):
                log.write_text(text)
                (case / "SHA256").write_text(
                    f"{_sha256(command)} command\n{_sha256(log)} run.log\n{digest} {exe}\n"
                )

            data = "\n".join(rows)
            save(data)
            self.assertEqual(len(_all_geometry(root)["phases"]), 9)
            case = root / "evidence" / "ring_geometry"
            case.mkdir()
            command = case / "command"
            command.write_text(f"cpu {exe} pg.all_check=1 pg.ring_sampling=1")
            log = case / "run.log"
            ring_log = "PG_RINGS 4 20 20 60 60 60 60 120 120\n" + data.replace(
                "267056", "239600"
            )
            save(ring_log)
            self.assertEqual(len(_all_geometry(root, rings=True)["phases"]), 9)
            for bad in (
                ring_log.replace("239600", "267056"),
                ring_log.replace("4 20", "8 20"),
            ):
                save(bad)
                with self.assertRaises(ValueError):
                    _all_geometry(root, rings=True)
            case = root / "evidence" / "all_geometry"
            command = case / "command"
            log = case / "run.log"
            for bad in (
                data.replace("27006.2269486014", "27006"),
                data.replace("side_cap 53", "side_cap 0"),
                data.replace("capacity 0", "capacity 1e-12"),
            ):
                save(bad)
                with self.assertRaises(ValueError):
                    _all_geometry(root)
            log.write_text(data)
            with self.assertRaisesRegex(ValueError, "Wrong build"):
                _all_geometry(root)

    def test_concentric_rings(self):
        from .pgram_remap import noise

        with self.assertRaisesRegex(ValueError, "Matched rings"):
            noise(Path("example"), "sr_")
        tag = "PG_RINGS 4 20 20 60 60 60 60 120 120"
        audit = pgram.VolumeAudit(3)
        self.assertTrue(audit.consume(tag.split()))
        with self.assertRaises(ValueError):
            audit.consume(tag.split())
        audit.consume(
            "PG_STUDY all_volume 239600 16670400 6660 14237 5988040 0.1".split()
        )
        audit.consume("PG_REMAP 1e-17 1e-6".split())
        self.assertEqual(audit.result()["fragments"], 239600)
        with self.assertRaises(ValueError):
            audit.result(267056)
        with self.assertRaises(ValueError):
            pgram.VolumeAudit(2).consume(tag.split())
        with self.assertRaises(ValueError):
            pgram.VolumeAudit(3, swept_rings=True)
        for rings in (False, True):
            side = pgram.VolumeAudit(2, swept_rings=True)
            if rings:
                side.consume(tag.split())
            side.consume("PG_STUDY swept_volume 122688 6522944".split())
            side.consume("PG_REMAP 1e-17 1e-6".split())
            if rings:
                self.assertEqual(side.result()["rings"], pgram.R18_RINGS)
                with self.assertRaises(ValueError):
                    side.result(122688)
            else:
                with self.assertRaisesRegex(ValueError, "Missing matched"):
                    side.result()
        with self.assertRaises(ValueError):
            pgram.VolumeAudit(3).consume("PG_RINGS 4 20 32 120".split())
        with self.assertRaises(ValueError):
            pgram.ring_fragments((4, 20, 60, 120))

    def test_all_volume_identity(self):
        audit = pgram.VolumeAudit(3)
        for label in ("swept_volume", "fragment_volume"):
            self.assertFalse(audit.consume(["PG_STUDY", label, "20", "1100"]))
        record = "PG_STUDY all_volume 20 1500 2 3 700 0.123"
        self.assertTrue(audit.consume(record.split()))
        self.assertTrue(audit.consume("PG_REMAP 1e-15 1e-7".split()))
        self.assertEqual(audit.result(20)["bytes"], 1500)
        self.assertEqual(audit.result(20)["geometry_bytes"], 700)
        with self.assertRaises(ValueError):
            audit.result(21)
        with self.assertRaises(ValueError):
            audit.result()
        with self.assertRaises(ValueError):
            pgram.VolumeAudit(3).consume(record.replace("1500", "879").split())
        with self.assertRaises(ValueError):
            pgram.VolumeAudit(3).consume(record.replace("0.123", "nan").split())

    def test_shared_basis_storage(self):
        from .pgram_remap import _version

        # Native tickets, one offset per beam and three doubles per basis row.
        header = "PG_STUDY all_volume 20 652 2 3 192 0.123"
        record = header + " shared_basis 5 5 20 120 320"
        audit = pgram.VolumeAudit(3)
        audit.consume(record.split())
        audit.consume("PG_REMAP 1e-15 1e-7".split())
        result = audit.result(20)
        _version(result, "a_")
        self.assertEqual(result["shared_basis"]["rows"], 5)
        with self.assertRaises(ValueError):
            _version(dict(result, bytes=651), "a_")
        for bad in (
            header,
            record.replace("shared_basis", "dense"),
            record.replace("652", "651"),
            header + " shared_basis 6 5 20 120 320",
            header + " shared_basis 5 6 20 120 320",
            header + " shared_basis 5 5 24 120 316",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pgram.VolumeAudit(3).consume(bad.split())

    def test_inbox_storage(self):
        from .pgram_remap import _version

        # Odd fragment count. A partial last state is still a whole allocation.
        header = "PG_STUDY all_volume 21 332 2 3 192 0.123 shared_basis 5 5 20 120"
        record = header + " 0 state_inbox 11 25 4 24 64"
        fallback = header.replace("332", "684") + " 352 state_inbox 11 10 24 0 96"
        for valid in (record, fallback):
            audit = pgram.VolumeAudit(3)
            audit.consume(valid.split())
            audit.consume("PG_REMAP 1e-15 1e-7".split())
            result = audit.result(21, nodes=25 if valid == record else 10)
            with self.assertRaises(ValueError):
                audit.result(21, nodes=26)
            _version(result, "a_")
            self.assertEqual(result["state_inbox"]["states"], 11)
            with self.assertRaises(ValueError):
                _version(
                    dict(result, state_inbox=dict(result["state_inbox"], states=10)),
                    "a_",
                )
        for bad in (
            header + " 0",
            record.replace("state_inbox", "inbox"),
            record.replace("11 25", "10 25"),
            record.replace("11 25", "11 10"),
            record.replace("24 64", "20 64"),
            record.replace("24 64", "24 63"),
            record.replace("24 64", "24 193"),
            record.replace("332", "333"),
            fallback.replace("24 0", "20 0"),
            fallback.replace("684", "683").replace("352", "351"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pgram.VolumeAudit(3).consume(bad.split())

    def test_seeded_disturbance(self):
        trace = """PG_CASE 1 2 2 1 1 0
PG_INPUT 1 1 0
PG_GRID 48 96 96 18 120
PG_STUDY surfel_incident_volume
PG_DISTURB 1
PG_COUPLING 1 0 0
PG_BGK 68006144
PG_RELAX .500144 .16 10806624
PG_BAND 0 4 1e-9 1e-9 0
PG_POP_NORM2 0 1e-12
PG_BAND 1 4 1e-9 1e-9 0
PG_POP_NORM2 1 8e-13
PG_MODE 1 7 0 1.5 2.5 3.5 1 1e-9 2e-9 0 1
PG_BAND 96 4 .001 .002 .01
PG_POP_NORM2 96 1e-4
PG_MODE 96 7 0 1.5 2.5 3.5 1 .00201 .00201 .9 1
PG_COMPLETE 96
"""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text(trace)
            report = pgram.disturbance(log, "aligned", 96)
            self.assertNotIn("passed", report)
            self.assertEqual(report["max_l2_step"], 96)
            self.assertEqual(report["min_q_step"], 1)
            self.assertEqual(report["final_l2"], 0.00201)
            trial = trace.replace(
                "PG_RELAX", "PG_STUDY fragment_volume 20 400\nPG_RELAX"
            ).replace("PG_COMPLETE", "PG_REMAP 1e-15 1e-7\nPG_COMPLETE")
            log.write_text(trial)
            with self.assertRaises(ValueError):
                pgram.disturbance(log, "aligned", 96)
            self.assertEqual(
                pgram.disturbance(log, "aligned", 96, remap=True)["remap"]["fragments"],
                20,
            )
            with self.assertRaises(ValueError):
                pgram.disturbance(log, "aligned", 96, remap=2)
            swept = trial.replace("fragment_volume 20 400", "swept_volume 10 900")
            log.write_text(swept)
            self.assertEqual(
                pgram.disturbance(log, "aligned", 96, remap=2)["remap"]["bytes"], 900
            )
            with self.assertRaises(ValueError):
                pgram.disturbance(log, "aligned", 96, remap=True)
            for bad in (
                trace,
                trial.replace("1e-15 1e-7", "1e-12 1e-7"),
                trial.replace("20 400", "20 399"),
                trial.replace("PG_REMAP", "PG_REMAP 0 0\nPG_REMAP"),
            ):
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    pgram.disturbance(log, "aligned", 96, remap=True)
            log.write_text(trace)
            with self.assertRaises(ValueError):
                pgram.disturbance(log, "half", 96)
            with self.assertRaises(ValueError):
                pgram.disturbance(log, "aligned")
            for bad in (
                trace.replace("PG_DISTURB 1", ""),
                trace.replace("PG_POP_NORM2 1 ", "IGNORED 1 "),
                trace.replace("PG_MODE 96", "PG_MODE 1"),
                trace.replace(".00201 .00201", ".00201 .004"),
                trace.replace("PG_BGK", "PG_MODE_STUDY other\nPG_BGK"),
            ):
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    pgram.disturbance(log, "aligned", 96)

    def test_stability_identity_and_cadence(self):
        data = uniform_trace(1)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            for old, new in (
                ("0.001\n", "-0.001\n"),
                ("PG_GRID 48 96 96 18 120", "PG_GRID 48 96 96 18 80"),
                ("PG_UNIFORM 0", "MISSING"),
                ("PG_UNIFORM 1 ", "PG_UNIFORM 96 "),
                ("PG_UNIFORM 96", "MISSING"),
                ("PG_ERROR 512 4", "MISSING"),
                ("PG_AUDIT 513", "MISSING"),
                ("PG_READBACK 62832", "MISSING"),
                ("PG_UNIFORM 62832", "MISSING"),
                ("PG_UNIFORM 512 0 0 0", "PG_UNIFORM 512 0 nan 0"),
                ("PG_UNIFORM 513 0 0 0", "PG_UNIFORM 513 0 0 0.01"),
                ("PG_UNIFORM 1 0 0 0", "PG_UNIFORM 1 1e-8 0 1e-8"),
            ):
                with self.subTest(old=old, new=new):
                    self.assertIn(old, data)
                    log.write_text(data.replace(old, new, 1))
                    with self.assertRaises(ValueError):
                        pgram.measure(log, 1, 1, 2, 2, 1, uniform=1)
            # Relabelling rest as the reverse run must not pass on zero errors.
            log.write_text(
                data.replace("0.001", "-0.001").replace("INPUT 1", "INPUT 2")
            )
            with self.assertRaises(ValueError):
                pgram.measure(log, 1, 1, 2, 2, 1, uniform=2)

    def test_signed_crossing(self):
        data = uniform_trace(2)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            for old, new in (
                ("PG_CROSS 0", "PG_CROSS 1"),
                ("PG_CROSS 1", "MISSING"),
                ("10 10 10", "0 0 10"),
                ("10 10 10", "10 11 10"),
                ("10 10 10", "10 10 0"),
                ("1e-8 1e-14", "1e-6 1e-14"),
                ("1e-8 1e-14", "1e-8 1e-12"),
            ):
                with self.subTest(old=old, new=new):
                    log.write_text(data.replace(old, new, 1))
                    with self.assertRaises(ValueError):
                        pgram.measure(log, 1, 1, 2, 2, 1, uniform=2)

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    def test_stability_driver(self):
        def launch(args, *, stdout, **kwargs):
            params = dict(arg.split("=") for arg in args[1:])
            case = int(params["pg.uniform"])
            self.assertEqual(params["pg.stability"], "1")
            self.assertEqual(params["pg.steps"], "62832")
            self.assertEqual(float(params["pg.spin"]), 0.001 if case == 1 else -0.001)
            stdout.write(uniform_trace(case, 1e-6 if case == 1 else 2e-6, case * 1e-6))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "lbm3d_pgram_flow").touch()
            with patch.object(pgram.subprocess, "run", side_effect=launch) as calls:
                with self.assertRaises(ValueError):
                    pgram.run(root, root / "bad", stability=True, reference=True)
                with self.assertRaises(SystemExit):
                    pgram.run(root, root / "series", stability=True)
                self.assertEqual(calls.call_count, 2)
            report = json.loads((root / "series" / "stability.json").read_text())
            self.assertFalse(report["passed"])
            self.assertTrue(report["runs"]["rest10"]["passed"])
            reverse = report["runs"]["uniform10"]
            self.assertEqual(reverse["samples"], 248)
            self.assertEqual(reverse["exceeded"], [513, 62832])
            self.assertEqual(reverse["sampled"]["velocity"]["step"], 513)
            self.assertEqual(reverse["sampled"]["density"]["step"], 62832)
            self.assertIn("pg.uniform=2", reverse["argv"])
