"""Synthetic long-window histories. No solver or GPU required."""

from pathlib import Path
import tempfile
import unittest

from .stability import SLOW, STEPS, analyze


def _lines(case):
    speed = 0 if case == 1 else 0.030740852
    yield f"SI_CONFIG {case} {STEPS} .001 1 1 1 0 32 0 0"
    yield "SI_ARCS 1"
    for step in range(STEPS):
        if step % 512 <= 1:
            yield f"SI_TRACE {step} 0 0 0 0 0 0 0 0 0 0 0"
        if not step:
            yield f"SI_STATE 0 122880 122880 {speed} 0 0 0"
    yield "SI_RAW 0 0 0 0 0"
    yield "SI_STORED 0 0 0 0 0"
    yield "SI_CUMULATIVE 0 0 0 0 0 .1"
    yield f"SI_STATE {STEPS} 122880 122880 {speed} 0 0 0"
    yield f"SI_COMPLETE {case} {STEPS} .001 408 9056 0"


class StabilityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for case, name in enumerate(("rest10", "uniform10"), 1):
            folder = self.root / name
            folder.mkdir()
            (folder / "run.log").write_text("\n".join(_lines(case)))
        self.rest = self.root / "rest10" / "run.log"
        self.rows = self.rest.read_text().splitlines()

    def test_two_node_periodic_layout(self):
        for case, name in enumerate(("rest10", "uniform10"), 1):
            path = self.root / name / "run.log"
            data = (
                path.read_text()
                .replace("SI_ARCS 1", "SI_ARCS 0")
                .replace("1 1 1 0 32", "1 0 1 0 32")
            )
            if case == 2:
                data = data.replace(" .001 ", " -.001 ")
            path.write_text("SI_SIDE 20 102 1632 400000\n" + data)
        self.assertTrue(analyze(self.root, side=20)["passed"])
        self.assertFalse(analyze(self.root, side=40)["passed"])
        path.write_text(path.read_text().replace("1632", "816"))
        self.assertFalse(analyze(self.root, side=20)["passed"])

    def test_disk_rotation_and_sampling(self):
        for case, name in enumerate(("rest10", "uniform10"), 1):
            path = self.root / name / "run.log"
            text = path.read_text().replace("SI_ARCS 1", "SI_ARCS 0")
            text = text.replace("1 1 1 0 32 0 0", "1 0 1 0 18 2 0").replace(
                "122880", "442368"
            )
            if case == 2:
                text = text.replace(" .001 ", " -.001 ")
            path.write_text("SI_DISK 20 20048\nSI_QUADRANT 526 4208 1415232\n" + text)
        self.assertTrue(analyze(self.root, disk=True)["passed"])
        self.assertFalse(analyze(self.root)["passed"])
        path.write_text(path.read_text().replace(" -.001 ", " .001 "))
        self.assertFalse(analyze(self.root, disk=True)["passed"])

    def test_surface_fit_identity(self):
        for case, name in enumerate(("rest10", "uniform10"), 1):
            path = self.root / name / "run.log"
            data = (
                path.read_text()
                .replace("SI_ARCS 1", "SI_ARCS 0")
                .replace("1 1 1 0 32 0 0", "1 0 1 0 18 1 0")
                .replace("122880", "442368")
                .replace("408 9056", "8448 46800")
            )
            if case == 2:
                data = data.replace(" .001 ", " -.001 ")
            path.write_text(
                "SI_SURFACE 1 2112 1036 42240 3657184\nSI_SURFACE_FIT 20 13\nSI_COST 0 20 .01 .002 0 10184000 14155776 0\nSI_DISK 0 0\nSI_SIDE 40 0 0 0\nSI_QUADRANT 0 0 0\n"
                + data
            )
        study = analyze(self.root, surface=1)
        self.assertTrue(study["passed"])
        self.assertEqual(study["cases"]["rest10"]["SI_SURFACE_FIT"], [20, 13])
        self.assertEqual(study["cases"]["uniform10"]["SI_SURFACE"][0], 1)
        self.assertFalse(analyze(self.root, surface=2)["passed"])
        samples = [0, 1, *range(512, STEPS, 512), STEPS]
        markers = "SI_STRESS_FIT 64 4 3\n"
        markers += f"SI_RELAXATION .68 0 {48**3 * 26 * 8} {8448 * 4 * 48}\n"
        markers += "".join(f"SI_TAU {step} .68 .68\n" for step in samples)
        for name in ("rest10", "uniform10"):
            record = self.root / name / "run.log"
            record.write_text(
                markers
                + record.read_text()
                .replace("FIT 20 13", "FIT 64 10")
                .replace("3657184", "12814816")
                .replace("10184000", "21000000")
            )
        kinetic = analyze(self.root, surface=1, tau=0.68)
        self.assertTrue(kinetic["passed"])
        self.assertEqual(kinetic["cases"]["rest10"]["SI_STRESS_FIT"], [64, 4, 3])
        self.assertFalse(analyze(self.root, surface=1)["passed"])
        path.write_text(
            path.read_text().replace(markers, "").replace("FIT 64 10", "FIT 20 13")
        )
        self.assertFalse(analyze(self.root, surface=1, tau=0.68)["passed"])
        self.rest.write_text(
            self.rest.read_text().replace(markers, "").replace("FIT 64 10", "FIT 20 13")
        )
        path.write_text(path.read_text().replace("FIT 20 13", "FIT 20 10"))
        self.assertFalse(analyze(self.root, surface=1)["passed"])

    def test_inertial_target(self):
        result = analyze(self.root)
        self.assertTrue(result["passed"])
        # The uniform speed itself exceeds the perturbation threshold.
        self.assertGreater(result["cases"]["uniform10"]["final_speed"], 0.03)
        self.assertEqual(result["cases"]["uniform10"]["trace_count"], 246)

    def test_uniform_cannot_silently_become_rest(self):
        path = self.root / "uniform10" / "run.log"
        path.write_text(path.read_text().replace("0.030740852", "0"))
        self.assertFalse(analyze(self.root)["passed"])

    def test_slow_radius_and_phase(self):
        steps, spin, radius = SLOW
        for case, name in enumerate(("rest1", "uniform1"), 1):
            folder = self.root / name
            folder.mkdir()
            rows = [
                s
                for s in _lines(case)
                if not s.startswith("SI_TRACE ") or int(s.split()[1]) < steps
            ]
            rows[0] = f"SI_CONFIG {case} {steps} {spin} 1 1 1 0 {radius} 0 0"
            rows[-2] = rows[-2].replace(str(STEPS), str(steps))
            rows[-1] = f"SI_COMPLETE {case} {steps} {spin} 680 1 0"
            (folder / "run.log").write_text("\n".join(rows))
        report = analyze(self.root, slow=True)
        self.assertTrue(report["passed"])
        self.assertIn("seam_50_to_58", report["cases"]["rest1"]["trace_energy"])
        p = self.root / "rest1" / "run.log"
        p.write_text(p.read_text().replace("0 54 0 0", "0 32 0 0"))
        self.assertFalse(analyze(self.root, slow=True)["passed"])

    def test_transient_growth_and_checkerboard(self):
        self.rows[5:7] = [
            "SI_TRACE 512 .02 31 0 0 1 2 3 0 0 .003 0",
            "SI_TRACE 513 .01 28 .004 0 0 5 0 0 0 -.005 0",
        ]
        self.rest.write_text("\n".join(self.rows))
        report = analyze(self.root)
        self.assertFalse(report["passed"])
        run = report["cases"]["rest10"]
        self.assertTrue(run["complete"])
        self.assertEqual(run["final_velocity_error"], 0)
        self.assertEqual(run["first_excess_step"], 512)
        self.assertEqual(run["velocity_radius"], 31)
        self.assertEqual(run["density_step"], 513)
        self.assertEqual(run["trace_energy"]["seam_28_to_36"], dict(step=513, peak=5))
        self.assertAlmostEqual(
            run["sign_flips"]["inner_y"]["peak_half_difference"], 0.004
        )

    def test_final_frame_and_storage_budget(self):
        for idx, value in (
            (-2, f"SI_STATE {STEPS} 122880 122880 0 .001 0 0"),
            (-3, "SI_CUMULATIVE 0 0 0 0 0 1.01"),
        ):
            rows = self.rows.copy()
            rows[idx] = value
            self.rest.write_text("\n".join(rows))
            run = analyze(self.root)["cases"]["rest10"]
            self.assertTrue(run["complete"])
            self.assertFalse(run["passed"])

    def test_reject_legacy_gaps_duplicates_and_nonfinite(self):
        for bad in (
            self.rows[:1] + ["SI_ARCS 0"] + self.rows[2:],
            [s for s in self.rows if not s.startswith("SI_TRACE ")],
            self.rows[:5] + self.rows[6:],
            self.rows[:6] + self.rows[5:],
            self.rows[:-1],
            ["SI_CONFIG 2 62832 .001 1 1 1 0 32 0 0"] + self.rows[1:],
            self.rows[:4] + [self.rows[4].replace(" 0 ", " nan ", 1)] + self.rows[5:],
        ):
            self.rest.write_text("\n".join(bad))
            report = analyze(self.root)
            self.assertFalse(report["passed"])
            self.assertFalse(report["cases"]["rest10"]["complete"])
            self.assertTrue(report["cases"]["uniform10"]["passed"])
