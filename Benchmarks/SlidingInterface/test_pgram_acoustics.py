"""Replay both relaxation modes and reject partial or mismatched pulse logs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import axial, pgram_acoustics as study, tail


def trace(amp, paired, variable):
    relax = ".500144 .16 128" if variable else "1 0 0"
    rows = [
        f"PG_CASE 1 1 2 2 {paired} .001",
        "PG_INPUT 0 1 0",
        "PG_GRID 192 96 96 18 120",
        f"PG_RELAX {relax}",
        f"PG_PULSE {amp}",
    ]
    if variable:
        rows.append("PG_KINETIC 1e-16")
    for t, probes in enumerate(axial._d1q3(amp)):
        rows.append(f"PG_AXIAL {t} " + " ".join(map(str, list(probes) * 2)))
        if t in (0, 96, 240):
            rows.extend([f"PG_AUDIT {t} 0 0 0 0", f"PG_READBACK {t} 0 0 0 0"])
    if variable:
        rows.append("PG_TAU .500144 .500162")
    return "\n".join(rows + ["PG_COMPLETE 240"])


class PgramPulse(unittest.TestCase):
    def test_axial_cap_replay_requires_matching_partition_and_source(self):
        text = trace(0.001, 1, True).replace("PG_CASE 1 1 2 2", "PG_CASE 1 2 2 1")
        text = text.replace(
            "PG_PULSE",
            "PG_STUDY surfel_incident_volume\nPG_COUPLING 1 0 0\n"
            "PG_BGK 300000000\nPG_RINGS 4 20 20 60 60 60 60 120 120\n"
            "PG_STUDY all_volume 239600 13367504 6660 14237 3783384 0.1\n"
            "PG_SPOT 6 6\nPG_PULSE",
        )
        text = text.replace("PG_COMPLETE", "PG_REMAP 1e-19 1e-6\nPG_COMPLETE")
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text(text)

            def replay(cap, spot):
                return study._read(
                    log,
                    0.001,
                    1,
                    0.500144,
                    0.16,
                    bgk=True,
                    shape=2,
                    incident=True,
                    cap=cap,
                    spot=spot,
                )

            self.assertEqual(replay("F", True)[1]["remap"]["fragments"], 239600)
            for cap, spot in (("F", False), ("U", True), ("S", True), (None, True)):
                with self.assertRaises(ValueError):
                    replay(cap, spot)
            log.write_text(text.replace("PG_REMAP 1e-19", "PG_REMAP 1e-9"))
            with self.assertRaises(ValueError):
                replay("F", True)
            side = text.replace(
                "all_volume 239600 13367504 6660 14237 3783384 0.1",
                "swept_volume 122688 6522944",
            )
            log.write_text(side)
            self.assertEqual(replay("SR", True)[1]["remap"]["fragments"], 122688)
            with self.assertRaises(ValueError):
                replay("S", True)
            log.write_text(side.replace("PG_RINGS 4 20 20 60 60 60 60 120 120\n", ""))
            with self.assertRaises(ValueError):
                replay("SR", True)

    def test_cap_response_matched_signs_and_exit_norm(self):
        import numpy as np

        def sample(path, amp, paired, *args, cap, spot, **kwargs):
            self.assertEqual(
                path.parent.name,
                ("ref" if not paired else cap)
                + ("_positive" if amp > 0 else "_negative"),
            )
            self.assertTrue(spot)
            row = np.stack([axial._d1q3(amp)] * 2, axis=1)
            if cap == "U":
                # Double the outgoing perturbation only at the off-axis exit.
                row[:, 1, 4] = 1 + 2 * (row[:, 1, 4] - 1)
                row[:, 1, 5] *= 2
            return row, {"remap": {"fragments": 2, "bytes": 80}}

        with (
            patch.object(study, "_read", side_effect=sample) as read,
            patch.object(study, "_sha256", return_value="fixture"),
        ):
            data = study.cap_response(Path("example"), spot=True)
            self.assertEqual(read.call_count, 8)
            read.reset_mock()
            matched = study.cap_response(Path("example"), spot=True, matched_rings=True)
            self.assertEqual(read.call_count, 6)
            self.assertEqual(set(matched["probes"]["axis"]), {"ref", "SR", "F"})
        for probe in ("axis", "radius9"):
            u = data["probes"][probe]["U"]
            self.assertEqual(u["return_l2"], 0)
            self.assertEqual(u["B"]["relative_l2"], 0)
            factor = 2 if probe == "radius9" else 1
            self.assertAlmostEqual(u["C"]["relative_l2"], factor - 1)
            self.assertAlmostEqual(u["C"]["amplitude_l2"], factor)

    def test_geometry_replay_allows_only_torque_and_package_id(self):
        import numpy as np
        from .pgram_consistency import _geometry

        def sample(package, force, torque):
            return (
                np.zeros(2),
                np.zeros(3),
                np.array([[0, force, 0, torque]]),
                dict(package=[package, "1"]),
                np.zeros((1, 6)),
            )

        ref = sample("old", 1, 2)
        _geometry(ref, sample("new", 1, 3))
        with self.assertRaisesRegex(ValueError, "flow or forces"):
            _geometry(ref, sample("new", 2, 3))

    def test_fixed_pair_does_not_extrapolate_missing_turns(self):
        import numpy as np
        from .pgram_consistency import _turns
        from .pgram_open import ENDS

        ticks = np.array([0, *ENDS])
        loads = np.column_stack((ticks, ticks, ticks, -2 * ticks))
        pressure = np.zeros((ENDS[-1] + 1, 1))
        net = np.zeros((4, 6))
        net[:, 0] = ticks
        net[:, 5] = np.arange(4)
        result = _turns(
            (None, pressure[: ENDS[0] + 1], loads[:2]),
            (None, pressure, loads, None, net),
        )
        self.assertEqual(result[0]["downstream_std"], 0)
        self.assertEqual(
            result[1:],
            [dict(mean_torque=-2, angular_grid_gap=0, angular_hit_gap=1)] * 2,
        )

    def test_wall_replay_restores_motion_once(self):
        import numpy as np
        from .pgram_attribution import split_torque

        raw = np.array([[0, 0, 0, 0], [1, 0, -1, -1], [2, 1, -2, -1.5]], float)
        actual = np.array([[0, 0], [1, -1], [2, -2.5]])
        terms = split_torque(raw, actual, -2, True)
        np.testing.assert_array_equal(terms[2], [-3, 1, 0.5, -1])
        corrupt = raw.copy()
        corrupt[1, 3] = 0.1
        with self.assertRaises(ValueError):
            split_torque(corrupt, actual, -2, True)
        with self.assertRaises(ValueError):
            split_torque(raw, actual, -2, False)
        raw[:, 2] = raw[:, 1]
        raw[1, 3] = 0
        actual[1, 1] = -2
        fixed = split_torque(raw, actual, -2, False)
        np.testing.assert_array_equal(fixed.sum(axis=1), actual[:, 1])

    def test_matched_packet_rejects_equal_ring_count(self):
        import numpy as np
        from . import pgram, pgram_remap

        def sample(root, tag, key, sub, *, remap, packet, swept_rings):
            self.assertTrue(packet)
            self.assertEqual(swept_rings, tag.startswith("evidence/SR_"))
            name = Path(tag).name.split("_")[-1]
            info = {
                "shear": {"vortex": 0, "plus": 1, "minus": -1}[name],
                "seed": [1, 2],
                "section": np.ones((2, 3, 4)),
                "remap": {"rings": pgram.R18_RINGS} if swept_rings else {},
            }
            return (None, None, None, info), {"package": "example"}

        with patch.object(pgram_remap, "_read_case", side_effect=sample):
            with self.assertRaisesRegex(ValueError, "Mismatched packet rings"):
                pgram_remap.packets(Path("example"), matched_rings=True)

    def test_absolute_phase_and_signed_packet(self):
        import numpy as np
        from .pgram_attribution import order_report, responses

        for start, n in ((0, 6284), (12568, 6282)):
            t = start + np.arange(1, n + 1)
            wave = np.cos(0.160 * t + 0.35)
            result = order_report(wave, start)
            self.assertEqual(result["peak"], 160)
            z = complex(*result["lines"]["160"]["locked"])
            self.assertAlmostEqual(np.angle(z), 0.35, places=6)
            self.assertAlmostEqual(result["band_rms"], 2**-0.5, places=6)
        r = responses(5.0, 9.0, 3.0)
        self.assertEqual(r, dict(vortex=5.0, odd=3.0, even=1.0))

    def test_short_sphere_load_does_not_qualify_as_a_turn_or_packet(self):
        from .pgram_open import _read

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("PG_OPEN_INPUT C 1 640\n")
            with self.assertRaisesRegex(ValueError, "duration"):
                _read("C2", log)
            with self.assertRaisesRegex(ValueError, "short sphere load"):
                _read("C2", log, "packet", short_load=True)
            with self.assertRaisesRegex(ValueError, "completion"):
                _read("C2", log, short_load=True)
            log.write_text("PG_OPEN_INPUT C 1 6284\n")
            with self.assertRaisesRegex(ValueError, "duration"):
                _read("C2", log, short_load=True)

    def test_short_sphere_requires_matching_ring_identity(self):
        from .pgram_open import _read

        header = (
            "PG_OPEN_INPUT C 1 640\nPG_EB_INPUT 1 .001 .04 .500144 .16 640\n"
            "PG_STUDY surfel_incident_volume 2 1\n"
        )
        rings = "PG_RINGS 4 20 20 60 60 60 60 120 120\n"
        swept = "PG_STUDY swept_volume 122688 6522944\nPG_REMAP 1e-19 1e-6\n"
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            for extra, mode, matched, error in (
                (swept, 2, True, "Missing matched swept rings"),
                (rings + swept, 2, False, "Invalid concentric ring"),
                (rings, False, False, "unexpected remap"),
                (rings + swept, 2, True, "D24 bridge"),
            ):
                log.write_text(header + extra + "PG_OPEN_END 640\n")
                with self.assertRaisesRegex(ValueError, error):
                    _read("C2", log, remap=mode, swept_rings=matched, short_load=True)

    def test_open_torque_sources_and_distinct_levers(self):
        from .pgram_open import _arm_budget

        result = _arm_budget({"2": [-3, 1, 2, 4], "6": [-8, 4, 8, 5]}, 2, 6)
        self.assertEqual(result["hit"], -2)
        self.assertEqual(result["inertial_grid"], -10)

    def test_open_order_amplitude_and_window_end(self):
        import numpy as np
        from .pgram_open import _orders, _bands

        for n in (6282, 6284):
            wave = np.sin(2 * np.pi * 160 * np.arange(n + 1) / n)
            ports = np.tile(wave[:, None], (1, 6))
            self.assertAlmostEqual(_orders(ports)["160"], 2**-0.5, places=6)
            windows = _bands([ports, ports, -ports], 0, n)
            self.assertEqual(windows[-1]["start"], n - 2047)
            for record in windows:
                for band in record["bands"]:
                    np.testing.assert_allclose(
                        band["difference_rms"],
                        [0, 2 * band["rms"][0], 2 * band["rms"][0]],
                        atol=1e-14,
                    )

    def test_open_angular_uses_only_synchronized_steps(self):
        import numpy as np
        from .pgram_open import _sync_angular

        wall = np.zeros((5, 14))
        wall[:, 0] = np.arange(5)
        wall[:, 5] = [0, 100, 2, 200, 4]
        wall[:, -1] = [0, 7, 3, 8, 6]
        angular = np.zeros((3, 5))
        angular[:, 0] = [0, 2, 4]
        angular[:, 4] = [0, -2, -4]
        net = _sync_angular(angular, wall)
        np.testing.assert_array_equal(net[:, 4], [0, 0, 0])
        np.testing.assert_array_equal(net[:, 5], [0, 1, 2])
        angular[1, 0] = 1
        with self.assertRaises(ValueError):
            _sync_angular(angular, wall)

    def test_spin_up_impulse(self):
        import math
        import numpy as np

        from .pgram_eb import _spin_impulse

        # Independent spectral integral for exp(t) erfc(sqrt(t)).
        x, weights = np.polynomial.legendre.leggauss(128)
        rate = np.tan((x + 1) * math.pi / 4) ** 2
        for step in (0, 8, 16, 32):
            t = step / 216
            h = t + np.dot(weights, -np.expm1(-t * rate)) / 6
            expected = -8 * math.pi * 6**5 * 0.001 * h
            actual = _spin_impulse(6, 1 / 6, 0.001, step)
            self.assertAlmostEqual(actual, expected, places=10)
            self.assertAlmostEqual(
                _spin_impulse(12, 1 / 6, -0.00025, 4 * step), -8 * actual
            )

    def test_spin_up_counts_wrap_and_hit_arm_separately(self):
        from .pgram_eb import stokes

        omega = 0.1 / 216
        rows = [
            "PG_STUDY stokes 12 2 48 0.1",
            "PG_EB_INPUT 0 0 0 1 0 32",
            "PG_EB 12 900 1 1 1 1 1",
            "PG_EB_ARMS 5 4 0",
            f"PG_EB_LINEAR {omega} 5 0 1 -10",
            "PG_EB_REPLAY -10 0 0",
        ]
        for t in (0, 1, 2, 3, 4, 8, 16, 24, 32):
            rows += [
                f"PG_EB_WALL {t} 0 0 0 0 {-8 * t} 0 0 0 {-8 * t} 0 0 0 {-10 * t}",
                f"PG_EB_MOMENT {t} {-7 * t} {-3 * t} {t} 0 0 0",
                f"PG_STOKES {t} {9 * t} {t} {t}",
                f"PG_EB_BALANCE {t} 0 0 0 0 0 0 0 0 0",
            ]
        data = "\n".join(rows + ["PG_EB_COMPLETE 32"])
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text(data)
            result = stokes(log)["windows"][2]
            self.assertEqual(result["steps"], [8, 16])
            self.assertEqual(result["torque"], -10)
            self.assertEqual(result["grid_balance"], 0)
            self.assertAlmostEqual(
                result["centroid_balance"], 1 / result["reference_torque"]
            )
            log.write_text(data.replace("PG_STOKES 1 9 1 1", "PG_STOKES 1 9 1 -1"))
            with self.assertRaisesRegex(ValueError, "grid angular"):
                stokes(log)

    def test_incident_requires_paired_unfiltered_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            body = (
                trace(0.001, 1, True)
                .replace("PG_CASE 1 1 2 2", "PG_CASE 1 1 2 0")
                .replace(
                    "PG_GRID",
                    f"PG_STUDY surfel_incident_volume\nPG_COUPLING 2 0 0\nPG_BGK {19 * 8 * 192 * 96**2}\nPG_GRID",
                )
            )

            def read(data, incident=True, phase=study.INCIDENT_PHASE):
                log.write_text(data)
                return study._read(
                    log,
                    0.001,
                    1,
                    0.500144,
                    0.16,
                    bgk=True,
                    incident=incident,
                    phase=phase,
                )

            read(body, phase=0)
            with self.assertRaises(ValueError):
                read(body)
            body = body.replace("PG_CASE 1 1 2 0", "PG_CASE 1 1 2 1")
            read(body)
            with self.assertRaises(ValueError):
                read(body, False)
            for marker in ("PG_MODE_STUDY shared_angular", "  PG_FORK 0"):
                with self.assertRaisesRegex(ValueError, "Diagnostic Pgram"):
                    read(body.replace("PG_COMPLETE", marker + "\nPG_COMPLETE"))
            for bad in (
                body.replace("PG_STUDY surfel_incident_volume", ""),
                body.replace("PG_COUPLING 2 0 0", "PG_COUPLING 2 .03 .025"),
                body.replace("PG_CASE 1 1 2 1", "PG_CASE 1 1 2 2"),
            ):
                with self.assertRaises(ValueError):
                    read(bad)

    def test_eb_replay_rejects_mismatched_evidence(self):
        from . import pgram_eb

        def trace(case):
            paired = int(case != "single")
            rotor = case == "rotor"
            rows = [
                f"PG_EB_INPUT {paired} {0.001 if rotor else 0} .04 .500144 .16 32",
                "PG_EB 123 7189.8 2624 5880 58632 67584 9264",
            ]
            if not rotor:
                rows += [
                    "PG_STUDY eb_linear_wall 0.001",
                    "PG_EB_LINEAR .001 100 0 10 -82",
                    "PG_EB_REPLAY -82 0 0",
                ]
            if paired:
                rows.append("PG_STUDY surfel_incident_volume 2 1")
            for t in range(33):
                rows.append(f"PG_PORTS {t} 0 0 0 0 0 0")
                if t <= 4 or t == 32:
                    grid, body = (-80, -82) if t else (0, 0)
                    y, z = (t, -t) if rotor else (0, 0)
                    load = (10 * t, t) if rotor and t == 4 else (y, z)
                    if case == "fixed":
                        load = (t / 4, 0)
                    rows += [
                        f"PG_EB_WALL {t} 0 0 {y} {z} 0 0 0 0 {grid} 0 0 0 {body}",
                        f"PG_EB_MOMENT {t} {grid} {body - grid} 0 0 {load[0]} {load[1]}",
                        f"PG_EB_BALANCE {t} 0 0 0 0 0 0 0 .04 0",
                    ]
            return "\n".join(rows + ["PG_EB_COMPLETE 32"])

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pgram_eb.sphere_pressure, "STEPS", 32),
            patch.object(pgram_eb.sphere_pressure, "compare", return_value={}),
        ):
            paths = [Path(tmp) / name for name in ("single", "fixed", "rotor")]
            for p in paths:
                p.write_text(trace(p.name))
            report = pgram_eb.compare(*paths)
            self.assertEqual(report["runs"]["fixed"]["axial_angular_impulse"], -82)
            rotor = report["runs"]["rotor"]
            self.assertEqual(rotor["fluid_loss_yz"], [32, -32])
            self.assertEqual(rotor["max_abs_wall_minus_fluid_yz"], [36, 8])
            differences = report["load_diagnostics"]
            for name, delta in (
                ("fixed_minus_single", 8),
                ("rotor_minus_fixed", 24),
                ("rotor_minus_single", 32),
            ):
                y = differences[name]["streamwise"]
                self.assertEqual(y["final_impulse_delta"], delta)
                self.assertEqual(y["mean_load_delta"], delta / 32)
            y = differences["rotor_minus_single"]["streamwise"]
            self.assertEqual(y["peak_step"], 4)
            self.assertEqual(y["peak_impulse_delta"], 40)
            for old, new in (
                ("PG_EB 123", "PG_EB 124"),
                ("volume 2", "volume 1"),
                ("PG_EB_REPLAY -82", "PG_EB_REPLAY -80"),
                ("PG_PORTS 5 ", "PG_PORTS 6 "),
                ("PG_EB_MOMENT 4 -80", "PG_EB_MOMENT 4 -82"),
                ("PG_EB_BALANCE 1 0", "PG_EB_BALANCE 1 nan"),
                ("PG_EB_COMPLETE", "PG_MODE_STUDY dual_arc_K\nPG_EB_COMPLETE"),
                ("PG_EB_COMPLETE", "  PG_FORK 0\nPG_EB_COMPLETE"),
                ("PG_EB_COMPLETE 32", ""),
            ):
                with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                    paths[1].write_text(trace("fixed").replace(old, new))
                    pgram_eb.compare(*paths)

    def test_open_turn_retains_first_partial_window(self):
        import numpy as np
        from .pgram_open import _turn, _window
        from .pgram_eb import _load_difference

        base = np.zeros((4, 4))
        base[:, 0] = [0, 6284, 6400, 6528]
        a = _turn(base, 6284, 6528)
        base[:, 3] = [0, 50, 60, 60]
        b = _turn(base, 6284, 6528)
        report = _load_difference(a, b)["axial_torque"]
        self.assertEqual(report["worst_interval"], [6284, 6400])
        self.assertEqual(report["mean_load_delta"], 10 / 244)
        row = np.ones((3, 11))
        row[:, 0] = [0, 2, 4]
        row[:, 2] = 0
        row[:, 5] = [0.1, 0.3, 0.2]
        self.assertFalse(_window(row, 0, 2)["passed"])
        self.assertTrue(_window(row, 2, 4)["passed"])

    def test_load_diagnostics_keep_cancellation_and_short_tail(self):
        import numpy as np

        from .pgram_eb import _load_difference

        base = np.zeros((5, 4))
        base[:, 0] = [0, 4, 128, 256, 268]
        base[:, 3] = [0, -1, -10, -8, -12]
        candidate = base.copy()
        candidate[:, 3] += [0, -9, 4, 3, 0]
        result = _load_difference(base, candidate)
        torque = result["axial_torque"]
        self.assertEqual(torque["final_impulse_delta"], 0)
        self.assertEqual(torque["peak_impulse_delta"], -9)
        self.assertEqual(torque["peak_step"], 4)
        self.assertEqual(torque["relative_l1"], 0.5)
        self.assertEqual(torque["mean_abs_load_delta"], 8 / 268)
        self.assertEqual(torque["worst_interval"], [256, 268])
        self.assertEqual(torque["worst_mean_load_delta"], -0.25)
        self.assertIsNone(result["streamwise"]["relative_l1"])

    def test_sphere_wall_and_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            rows = [
                "PG_CASE 1 1 2 2 0 0",
                "PG_INPUT 0 1 0",
                "PG_GRID 48 96 96 18 120",
                "PG_SPHERE 7208 10368 .001 .04",
                "PG_RELAX 1 0 0",
                "PG_COUPLING 1 0 0",
                f"PG_BGK {19 * 8 * 48 * 96**2}",
            ]
            for t in range(6285):
                if t % 512 == 0 or t in (96, 6284):
                    rows.extend(
                        [
                            f"PG_WALL {t} 0 0 0 0 0 0 0 0 0 0",
                            f"PG_AUDIT {t} 0 0 0 0",
                            f"PG_READBACK {t} 0 0 0 0",
                        ]
                    )
                rows.append(f"PG_PORTS {t} 0 0 0 0 0 0")
            body = "\n".join(rows + ["PG_COMPLETE 6284"])

            def read(data):
                log.write_text(data)
                return study._read(log, 0, 0, 1, 0, bgk=True, sphere=True)

            self.assertEqual(read(body)[0].shape, (6285, 6))
            for src, dst in (
                ("PG_CASE 1 1 ", "PG_CASE 1 2 "),
                ("PG_WALL 512 0", "PG_WALL 512 1"),
                ("PG_WALL 96 ", "PG_MISSING 96 "),
                ("PG_SPHERE 7208", "PG_SPHERE 0"),
                ("PG_PORTS 24 ", "PG_PORTS 25 "),
            ):
                with self.assertRaises(ValueError):
                    read(body.replace(src, dst))

    def test_cylinder_keeps_its_own_collision_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("PG_CASE 1 2 2 2 1 .001\nPG_COUPLING 2 .03 .025\n")
            with self.assertRaisesRegex(ValueError, "Mismatched AA interface"):
                study._read(log, 0.0001, 1, 0.500144, 0.16, wave=16, bgk=True, shape=2)
            with self.assertRaisesRegex(ValueError, "Capped cylinder"):
                study.run(None, Path(tmp), shape=2)

    def test_wall_impulse_not_covered_by_pressure_gate(self):
        runs = {
            "ref_sphere": {"wall_impulse": {32: [0] * 7 + [10, 0, -2]}},
            "pgram_sphere": {"wall_impulse": {32: [0] * 7 + [11, 1, -3]}},
        }
        result = study._wall_comparison(runs)[32]
        self.assertEqual(result["axial_moment"]["relative"], 0.5)
        self.assertIsNone(result["z"]["relative"])
        self.assertEqual(result["y"]["difference"], 1)
        self.assertIsNone(result["y"]["interval_difference"])
        for run in runs.values():
            run["wall_impulse"][0] = [0] * 10
        runs["ref_sphere"]["wall_impulse"][64] = [0] * 7 + [10, 1, -5]
        runs["pgram_sphere"]["wall_impulse"][64] = [0] * 7 + [12, 0, -4]
        windows = study._wall_comparison(runs)
        self.assertEqual(windows[32]["axial_moment"]["interval_difference"], -1)
        self.assertEqual(windows[64]["from_step"], 32)
        self.assertEqual(windows[64]["axial_moment"]["interval_difference"], 2)
        self.assertEqual(windows[64]["z"]["interval_difference"], -2)
        runs["ref_sphere"]["wall_impulse"].clear()
        with self.assertRaises(ValueError):
            study._wall_comparison(runs)

    def test_aa_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            amp = 0.001
            rows = trace(amp, 0, False)

            def read(line, bgk=True):
                log.write_text(rows.replace("PG_INPUT", line + "\nPG_INPUT"))
                return study._read(log, amp, 0, 1, 0, bgk=bgk)

            ok = f"PG_COUPLING 1 0 0\nPG_BGK {19 * 8 * 192 * 96**2}"
            read(ok)
            for bad in ("", "PG_BGK 32", ok + "\n" + ok, ok + "\nPG_MIX .5"):
                with self.assertRaises(ValueError):
                    read(bad)
            with self.assertRaises(ValueError):
                read(ok, False)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variable in (False, True):
                for i, name in enumerate(("ref", "pgram")):
                    for sign, amp in tail._pulses(tail.AMPLITUDE).items():
                        (root / f"{name}_{sign}.log").write_text(
                            trace(amp, i, variable)
                        )
                if variable:
                    with patch.object(axial, "_d1q3", side_effect=AssertionError):
                        report = study.run(None, root, 0.500144, 0.16)
                else:
                    report = study.run(None, root)
                self.assertEqual(set(report["probes"]), {"axis", "radius9"})
                for probe in report["probes"].values():
                    self.assertEqual("d1q3_max_abs_error" in probe, not variable)
                    paired = probe["cases"]["pgram"]
                    self.assertEqual(paired["C"]["transmission_l2"], 1)
                    self.assertEqual(paired["all"]["reflection_l2"], 0)
                    self.assertFalse(paired["all"]["window"]["resolved"])
                self.assertEqual(len(list(root.iterdir())), 4)

    def test_bad_stress(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            raw = trace(0.001, 1, True)
            for token in ("PG_TAU", "PG_KINETIC", ".500162", "1e-16"):
                with self.subTest(token=token), self.assertRaises(ValueError):
                    log.write_text(raw.replace(token, "nan"))
                    study._read(log, 0.001, 1, 0.500144, 0.16)

    def test_corrupt_run(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "run.log"
            raw = trace(0.001, 1, False)
            for valid, wrong in (
                ("PG_PULSE 0.001", "PG_PULSE -0.001"),
                ("PG_RELAX 1 0 0", "PG_RELAX 1 0 128"),
                ("PG_AXIAL 6 ", "PG_AXIAL 6 nan "),
                ("PG_AXIAL 51 ", "PG_AXIAL 50 "),
                ("PG_READBACK 96 0 0 0 0", "PG_READBACK 96 0 0 1 0"),
                ("PG_AUDIT 240 0", "PG_AUDIT 240 1e-12"),
                ("PG_COMPLETE 240", ""),
            ):
                with self.subTest(valid=valid), self.assertRaises(ValueError):
                    log.write_text(raw.replace(valid, wrong))
                    study._read(log, 0.001, 1, 1, 0)
