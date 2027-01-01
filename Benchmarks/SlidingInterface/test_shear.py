"""Full advancement order, subset coverage and false positives."""

import math
from pathlib import Path
import tempfile
import unittest

from . import shear


class ShearTests(unittest.TestCase):
    def test_relaxation_and_circular_wave(self):
        for mode in ("normal", "spatial", "ref"):
            self.assertEqual(shear.surface_shape(mode, False, None, 0.68, 0.1), 1)
        for args in (
            ("pair", False, 1, 0.68, 0),
            ("normal", False, 2, 0.68, 0),
            ("ref", True, None, 0.68, 0),
            ("normal", False, 1, 0.5, 0),
            ("ref", False, 1, 1, math.nan),
        ):
            with self.assertRaises(ValueError):
                shear.surface_shape(*args)
        for scale in (1, 2, 3):
            k = math.hypot(math.tau / 48, math.tau / 36) / scale
            t, amplitude = 96 * scale**2, 0.02 / scale
            decay = math.exp(-0.06 * k**2 * t)
            for cs in (0, 0.1):
                expected = (
                    amplitude * decay / (1 + cs**2 * k * amplitude * (1 - decay) / 0.06)
                    if cs
                    else amplitude * decay / math.sqrt(2)
                )
                self.assertAlmostEqual(
                    shear._wave_rms(scale, False, 1, 0.68, cs), expected, places=14
                )

    def test_closed_slab_proof(self):
        from .parallel import _check_closed, _inventory

        self.assertEqual(_inventory(1, 1)[0], (0, 46800, 10520, 2291820))
        header = """SI_CONFIG 2 5 .001 1 0 1 0 18 3 0
SI_SURFACE_FIT 20 13
SI_SURFACE 1 1200 780 24000 2500000
SI_COMPLETE 2 5 .001 4800 38100 .00001
SI_RAW 0 0 0 0 0
SI_STORED 0 0 0 0 0
SI_CUMULATIVE 0 0 0 0 0 .002
"""
        log = (
            header * 2 + "SI_SLAB 24 24 4 125 288 37400 14512 4162296\n"
            "SI_SLAB 0 24 4 117 288 29624 14512 4162296\n"
        )
        _check_closed(log, 2, 5, 0.001, 3, 1)
        for old, new in (
            ("117", "0"),
            ("288", "0"),
            ("24 24", "0 24"),
            ("29624", "30200"),
            ("4162296", "4162297"),
            ("24 4", "24 1"),
            (".002", "1.2"),
            ("20 13", "20 10"),
            ("SI_RAW", "SKIPPED"),
            ("SI_STORED", "SKIPPED"),
            (".00001", "-.00001"),
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                _check_closed(log.replace(old, new), 2, 5, 0.001, 3, 1)

    def test_sphere_slab_records(self):
        from .parallel import _sphere_data

        log = "".join(f"SI_PRESSURE {i} 1 2 3 4 5 6\n" for i in range(6))
        log += "".join(
            f"SI_WALL {i} 0 0 0 0 0 0\nSI_WALL {i} 1 0 3 .1 -2 0\n" for i in (1, 2, 5)
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.log"
            path.write_text(log)
            probes, loads = _sphere_data(path, 5)
            self.assertEqual(probes.shape, (6, 6))
            self.assertEqual(loads.shape, (6, 7))
            for old, new in (
                ("PRESSURE 5", "PRESSURE 4"),
                ("WALL 5 0", "WALL 5 1"),
                ("WALL 1 1", "MISSING 1 1"),
                ("3 .1 -2", "3 nan -2"),
                ("3 .1 -2", "3 .1 0"),
                ("0 0 0 0 0 0", "0 0 0 1 0 0"),
            ):
                with self.subTest(old=old), self.assertRaises(ValueError):
                    path.write_text(log.replace(old, new))
                    _sphere_data(path, 5)

    def test_surface_identity(self):
        from .run import check_surface

        normal = [1, 946, 490, 18920, 1639152]
        check_surface([normal], 1, 3784)
        for markers, method, n in (
            ([], 1, 3784),
            ([normal], 0, 3784),
            ([normal], 2, 3784),
            ([normal, normal], 1, 3784),
            ([normal], 1, 3780),
            ([[1, 946, 490, 18919, 1639152]], 1, 3784),
        ):
            with self.assertRaises(ValueError):
                check_surface(markers, method, n)
        for args in (("normal", True, 1), ("pair", False, 3), ("spatial", False, 6)):
            with self.assertRaises(ValueError):
                shear.surface_shape(*args)
        self.assertEqual(shear.surface_shape("normal", False, 4), 4)

    def test_stress_transfer_identity(self):
        from .run import _stress_accuracy

        log = """SI_FRAME_BALANCE 5e-15
SI_STRESS_MOMENTS 12 1e-16
SI_STRESS_RINGS 1 20736 .09 0
SI_STRESS_RINGS 2 82992 .0225 2
SI_STRESS_RINGS 3 186768 .01 2"""
        self.assertEqual(
            _stress_accuracy(log.splitlines())["SI_STRESS_RINGS"][-1][-1], 2
        )
        for invalid in (
            "",
            log.split("\n", 1)[1],
            log + "\n" + log,
            log.replace("5e-15", "1e-12"),
            log.replace("1e-16", "nan"),
            log.replace("1e-16", "1e-12"),
            log.replace("186768", "82992"),
            log.replace(".01 2", ".015 1"),
            log.replace(".01 2", ".01 1.9"),
            log.replace(".01 2", "inf nan"),
        ):
            with self.assertRaises(ValueError):
                _stress_accuracy(invalid.splitlines())

    def test_spatial_fit_identity(self):
        from .run import _measure

        cfg = [7, 96, 0.001, 1, 0, 1, 0, 12, 1, 0]
        fixed = """SI_CONFIG 7 96 .001 1 0 1 0 12 1 0
SI_ARCS 0
SI_STATE 0 82944 82944 0 0 0 0
SI_STATE 96 82944 82944 0 0 0 0
SI_COST 0 20 .002 .0003 0 2000000 4000000 0
SI_SURFACE 1 946 490 18920 1639152
SI_RAW 0 0 0 0 0
SI_STORED 0 0 0 0 0
SI_CUMULATIVE 0 0 0 0 0 .5
SI_COMPLETE 7 96 .001 3784 17000 0
"""
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "test.log"
            valid = "SI_SURFACE_FIT 20 13\n"
            log.write_text(fixed + valid)
            _measure(log, cfg, False, surface=1)
            relaxation = (
                "SI_STRESS_FIT 64 4 3\n"
                f"SI_RELAXATION .68 .1 {36**3 * 26 * 8} {3784 * 4 * 48}\n"
                "SI_TAU 0 .68 .68\nSI_TAU 1 .68 .69\nSI_TAU 96 .68 .70\n"
            )
            kinetic = "SI_SURFACE_FIT 64 10\n"
            options = dict(surface=1, tau=0.68, cs=0.1)
            wide = fixed.replace("2000000", "6400000").replace("1639152", "5741008")
            log.write_text(fixed.replace("2000000", "6400000") + kinetic + relaxation)
            with self.assertRaises(ValueError):
                _measure(log, cfg, False, **options)
            log.write_text(wide + kinetic + relaxation)
            result = _measure(log, cfg, False, **options)
            self.assertEqual(result["SI_TAU"][-1], [96, 0.68, 0.7])
            with self.assertRaises(ValueError):
                _measure(log, cfg, False, surface=1)
            packed = "SI_PACKED 14328 19200 1296\n" + relaxation.replace(
                str(36**3 * 26 * 8), "3498624"
            )
            log.write_text(wide + kinetic + packed)
            self.assertEqual(
                _measure(log, cfg, False, **options)["SI_PACKED"], [14328, 19200, 1296]
            )
            for bad in (
                packed.replace("1296", "1295"),
                packed.replace("14328", "14329"),
                packed.replace("19200", "0"),
                packed.replace("3498624", str(36**3 * 26 * 8)),
                packed.replace("3498624", str(3498624 - 20 * 1296)),
                packed.split("\n", 1)[1],
                "",
                relaxation * 2,
                relaxation.replace("64 4 3", "64 4 2"),
                relaxation.replace(".68 .1 ", ".68 .16 "),
                relaxation.replace("SI_TAU 1 ", "SI_TAU 0 "),
                relaxation.replace(".68 .69", ".69 .68"),
                relaxation.replace(".68 .70", ".67 .70"),
                relaxation.replace(".68 .70", ".68 nan"),
                relaxation.replace(".68 .70", ".68 .68").replace(".68 .69", ".68 .68"),
            ):
                log.write_text(wide + kinetic + bad)
                with self.assertRaises(ValueError):
                    _measure(log, cfg, False, **options)
            marker = "SI_RING_FILTER 0 1 16 8 3 80 3784 680000\n"
            filtered = fixed.replace("2000000", "3000000") + valid
            log.write_text(filtered + marker)
            _measure(log, cfg, False, surface=1, ring_filter=True)
            with self.assertRaises(ValueError):
                _measure(log, cfg, False, surface=1)
            for invalid in (
                "",
                marker * 2,
                marker.replace("16 8", "16 7"),
                marker.replace("3784", "3780"),
                marker.replace("680000", "3800000"),
                marker.replace("0 1", "1 1"),
            ):
                log.write_text(filtered + invalid)
                with self.assertRaises(ValueError):
                    _measure(log, cfg, False, surface=1, ring_filter=True)
            for bad in (
                "",
                valid * 2,
                valid.replace("13", "10"),
                valid.replace("20", "40"),
                valid + "SI_EB_MIN .021\n",
                valid + "SI_DIAMETER 24\n",
                valid + "SI_CENTROID 10 0.15\n",
                valid + "SI_PLANE_NODES 4\n",
                valid + "SI_SURFACE_SUPPORT 40\n",
            ):
                log.write_text(fixed + bad)
                with self.assertRaises(ValueError):
                    _measure(log, cfg, False, surface=1)

    def test_periodic_modes(self):
        self.assertEqual(shear._disk_points("unified", True), 0)
        self.assertEqual(shear._disk_points("unified", False), 20)
        with self.assertRaises(ValueError):
            shear._disk_points("compact", True)

    def test_side_gradient_identity(self):
        for mode in shear.SIDE_METHODS:
            self.assertEqual(shear.side_points(mode), 20)
            self.assertEqual(shear._disk_points(mode, True), 0)
            self.assertEqual(shear._disk_points(mode, False), 20)
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "side.log"
            valid = "SI_SIDE 20 88 8592 1326240\nSI_SIDE_GRADIENT 88 8592 715520 88 8592 289024\n"
            opts = shear.side_options("side_curvature")
            log.write_text(valid)
            shear.side_plan(log, 20, 18, **opts)
            self.assertNotIn("side_gradient", shear.SIDE_METHODS)
            self.assertEqual(opts, dict(side_curvature=1))
            for other in ("side20", "side_gradient"):
                with self.assertRaises(ValueError):
                    shear.side_plan(log, 20, 18, **shear.side_options(other))
            for bad in (
                valid.splitlines()[0],
                valid + valid.splitlines()[1],
                valid.replace("88 8592 289024", "88 8591 289024"),
                valid.replace("715520", "0"),
                valid.replace("289024", "0"),
                valid.replace("88 8592 289024", "0 0 0"),
            ):
                log.write_text(bad)
                with self.assertRaises(ValueError):
                    shear.side_plan(log, 20, 18, **opts)

    def test_closed_disk_coverage(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "disk.log"
            valid = "SI_DISK 20 20048\nSI_QUADRANT 526 4208 1415232\n"
            path.write_text(valid)
            self.assertEqual(shear.disk_links(path, 20, 18), 20048)
            for a, b in (
                ("20048", "20046"),
                ("526", "1052"),
                ("4208", "2104"),
                ("1415232", "0"),
            ):
                path.write_text(valid.replace(a, b))
                with self.assertRaises(ValueError):
                    shear.disk_links(path, 20, 18)

    def test_polar_disk_identity(self):
        self.assertEqual(shear._disk_points("polar", False), 20)
        with self.assertRaises(ValueError):
            shear._disk_points("polar", True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "polar.log"
            base = "SI_DISK 20 20048\nSI_QUADRANT 0 0 0\n"
            marker = "SI_POLAR 72 586 4688 358016\n"
            path.write_text(base + marker)
            self.assertEqual(shear.disk_links(path, 20, 18, polar=True), 20048)
            with self.assertRaises(ValueError):
                shear.disk_links(path, 20, 18)
            for malformed in (
                "",
                marker * 2,
                marker.replace("586", "526"),
                marker.replace("4688", "4208"),
                marker.replace("72", "71"),
                marker.replace("358016", "0"),
            ):
                path.write_text(base + malformed)
                with self.assertRaises(ValueError):
                    shear.disk_links(path, 20, 18, polar=True)

    def test_gradient_identity(self):
        self.assertEqual(shear._disk_points("gradient", False), 20)
        with self.assertRaises(ValueError):
            shear._disk_points("gradient", True)
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "gradient.log"
            base = "SI_DISK 20 20048\nSI_QUADRANT 0 0 0\nSI_POLAR 72 586 4688 920576\n"
            header = "SI_GRADIENT 586 4688 562560\n"
            log.write_text(base + header)
            options = shear.polar_options("gradient")
            self.assertEqual(shear.disk_links(log, 20, 18, **options), 20048)
            with self.assertRaises(ValueError):
                shear.disk_links(log, 20, 18, polar=True)
            for malformed in (
                "",
                header * 2,
                header.replace("586", "585"),
                header.replace("4688", "0"),
                header.replace("562560", "920576"),
            ):
                log.write_text(base + malformed)
                with self.assertRaises(ValueError):
                    shear.disk_links(log, 20, 18, **options)

    def test_diffusive_scaling_and_local_failure(self):
        rows = []
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "run.log"
            for s in (1, 2, 3):
                steps = 96 * s**2
                cells = 36 * 48**2 * s**3
                spin = 0.001 / s**2
                text = [
                    f"SI_DISK 40 {[8800, 35728, 80656][s - 1]}",
                    "SI_QUADRANT 0 0 0",
                    "SI_SIDE 40 0 0 0",
                    "SI_ARCS 0",
                    f"SI_CONFIG 7 {steps} {spin} 1 0 1 0 {12 * s} 2 0",
                    "SI_COST 0 20 .002 .0003 0 1000 4000 0",
                    "SI_RAW 0 0 0 0 0",
                    "SI_STORED 0 0 0 0 0",
                    "SI_CUMULATIVE 0 0 0 0 0 .5",
                ]
                for step in (0, steps):
                    text.append(f"SI_STATE {step} {cells} {cells} 0 0 0 0")
                    for zone, count in (
                        (0, cells),
                        (1, cells // 4),
                        (2, cells // 4),
                        (3, cells // 4),
                        (4, cells // 4),
                    ):
                        # Raw velocity is scaled by 1/s in addition to the error.
                        e = 1e-4 / s**3 if step else 0.0
                        text.append(f"SI_SHEAR {step} {zone} {count} {e} {e}")
                text.append(f"SI_COMPLETE 7 {steps} {spin} 40 100 0")
                log.write_text("\n".join(text))
                rows.append(shear.measure(log, "rings", s))
                with self.assertRaises(ValueError):
                    shear.measure(log, "rings", s, shear_windows=2)
                longer = [
                    line.replace(f" {steps} ", f" {2 * steps} ", 1)
                    if line.startswith(
                        ("SI_SHEAR ", "SI_STATE ", "SI_COMPLETE ", "SI_CONFIG ")
                    )
                    else line
                    for line in text
                ]
                log.write_text("\n".join(longer))
                x = shear.measure(log, "rings", s, shear_windows=2)
                expected = math.exp(
                    96 * ((math.tau / 48) ** 2 + (math.tau / 36) ** 2) / 6
                )
                self.assertAlmostEqual(
                    x["zones"]["all"]["relative_rms"]
                    / rows[-1]["zones"]["all"]["relative_rms"],
                    expected,
                )
                log.write_text("\n".join(text))
                with self.assertRaises(ValueError):
                    shear.measure(log, "pair", s)
                log.write_text("\n".join(text[:-2] + text[-1:]))
                with self.assertRaises(ValueError):
                    shear.measure(log, "rings", s)
        report = shear.summarize(rows)
        self.assertTrue(report["passed"])
        for order in report["orders"]["all"]:
            self.assertAlmostEqual(order, 2)
        with self.assertRaisesRegex(ValueError, "packed"):
            shear.summarize(
                [*rows[:-1], dict(rows[-1], SI_PACKED=[248872, 164136, 7056])]
            )
        rows[-1]["zones"]["side"]["relative_rms"] *= 1.5
        self.assertFalse(shear.summarize(rows)["passed"])
        rows[-1]["zones"]["side"]["relative_rms"] = math.nan
        with self.assertRaises(ValueError):
            shear.summarize(rows)
