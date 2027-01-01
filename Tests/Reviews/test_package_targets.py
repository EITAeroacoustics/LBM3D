"""Check T83 target combinations with disposable, synthetic package metadata."""

from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from Tests.Core import T83_package_contract as package_test


class PackageTargetTest(unittest.TestCase):
    def assert_table_restored(self, path):
        self.assertEqual(path.read_bytes(), b"AA1 fixture")

    def exercise(self, *targets, default_only=False, interrupt=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        calls = []
        pipes = []

        def launch(binary, text, ranks=1, check=False, error=None):
            calls.append((binary, text, ranks, check, error))
            for name in ("Manifest", "InitialMacros/Identity", "EbWork"):
                if (work / "package" / name).is_fifo():
                    self.assertEqual((binary, ranks, check), ("solve", 2, True))
                    self.assertIn(name, error)
                    pipes.append(name)
            if error in ("EbRoutes", "EbSamples"):
                self.assertEqual((ranks, check), (2, True))
                if not default_only:
                    self.assertIn("run.mapping = locality_sfc", text)
                hint = work / "package" / error
                present = hint.exists()
                if present:
                    self.assertEqual(hint.read_bytes(), b"AA1 fixtureextra")
                if interrupt == (error, present):
                    raise RuntimeError("interrupted table check")
            if error:
                return ""
            if binary == "preprocess":
                self.assertFalse(check)
                package = work / text.split("package.directory = ")[1].splitlines()[0]
                package.mkdir()
                version = "LBM3D_CASE_V25\n"
                if "sphere_static" in text:
                    self.assertEqual(ranks, 2)
                    self.assertIn("initial.velocity = 0 0 0", text)
                    self.assertIn("boundary.x_min.velocity = 0.02 0 -0.005", text)
                    for hint in ("EbRoutes", "EbSamples"):
                        (package / hint).write_bytes(b"AA1 fixture")
                        self.addCleanup(self.assert_table_restored, package / hint)
                    (package / "SurfaceSupportV2").mkdir()
                    (package / "EbWork").write_text("0 1\n")
                    (package / "Manifest").write_text(
                        version + "EbRoutes EbSamples SurfaceSupportV2/Identity "
                        "EbWork coarse_fine=chen2006_v1 InitialMacros_3/Identity "
                        "SpongeStrength/Identity EB2/Identity Level3/Surfels/Identity\n"
                    )
                else:
                    (package / "Complete").write_text(version)
                    (package / "Header").write_text(version + "a\nb\nc\n0 0 0\n")
                    (package / "Manifest").write_text(
                        "LBM3D_CASE_V25 levels=1 eb2=0 sponge=0 storage=mpio\n"
                    )
                    (package / "InitialMacros").mkdir()
                    (package / "InitialMacros/Identity").write_text("identity")
                    (package / "InitialMacros/Blocks.h5").write_text("data")
            elif "probe.inlet.output_file" in text:
                self.assertFalse(check)
                self.assertEqual((work / "package/EbWork").read_text(), "0 1\n")
                self.assertIn(f"inlet{ranks}.csv", text)
                (work / f"inlet{ranks}.csv").write_text(
                    "coarse_step,point,ux,uy,uz\n"
                    + "".join(
                        f"{step},{point},0.02,0,-0.005\n"
                        for step in (1, 2)
                        for point in range(4)
                    )
                )
                return "step=2 time=2 stop=simulation_time"

        with (
            patch.object(package_test.subprocess, "run", side_effect=AssertionError),
            redirect_stdout(io.StringIO()),
        ):
            package_test.check_targets(
                work,
                launch,
                "preprocess",
                "solve",
                set(targets),
                default_only=default_only,
            )
        expected = ["Manifest", "InitialMacros/Identity"] if "single" in targets else []
        if "manifest" in targets:
            expected.append("EbWork")
        self.assertCountEqual(pipes, expected)
        return calls

    def test_default_mapping_keeps_all_manifest_checks(self):
        calls = self.exercise("manifest", default_only=True)
        self.assertEqual(len(calls), 16)
        for _, text, *_ in calls:
            self.assertNotIn("run.mapping", text)
        self.assertEqual(
            [row[2:] for row in calls],
            [row[2:] for row in self.exercise("manifest")],
        )

    def test_input_only_does_not_write_a_package(self):
        calls = self.exercise("input")
        self.assertCountEqual(
            [call[-1] for call in calls],
            [
                "inward",
                "|velocity|",
                "mirror sponge",
                "same velocity",
                "same density",
                "missing required key",
            ],
        )
        self.assertTrue(
            all(binary == "preprocess" and check for binary, _, _, check, _ in calls)
        )

    def test_interrupted_manifest_restores_tables(self):
        for name in ("EbRoutes", "EbSamples"):
            for present in (True, False):
                with (
                    self.subTest(table=name, present=present),
                    self.assertRaisesRegex(RuntimeError, "interrupted table check"),
                ):
                    self.exercise("manifest", interrupt=(name, present))

    def test_input_rejection_needs_a_changed_fixture(self):
        template = package_test.ROOT / "Examples/RefinedSphere3D/preprocess.inputs"
        text = template.read_text().replace("boundary.z_max.density = 1", "")
        with (
            patch.object(Path, "read_text", return_value=text),
            self.assertRaisesRegex(AssertionError, "unchanged for same density"),
        ):
            self.exercise("input")

    def test_rejection_failure_reaches_caller(self):
        def reject(binary, text, ranks=1, check=False, error=None):
            if error == "same density":
                raise AssertionError("unexpected success")

        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(AssertionError, "unexpected success"):
                package_test.check_targets(
                    Path(folder), reject, "preprocess", "solve", {"input"}
                )

    def test_inlet_only_retains_three_ranks_and_omits_single_level(self):
        calls = self.exercise("inlet")
        self.assertEqual(
            [(binary, ranks) for binary, _, ranks, _, _ in calls],
            [("preprocess", 2), ("solve", 1), ("solve", 2), ("solve", 4)],
        )

    def test_groups_reuse_one_refined_package_and_keep_all_failures(self):
        full = self.exercise(*package_test.TARGETS)
        union = Counter()
        for name, expected in [
            ("single", 28),
            ("manifest", 16),
            ("control", 6),
            ("input", 6),
            ("inlet", 4),
        ]:
            part = self.exercise(name)
            self.assertEqual(len(part), expected, name)
            union |= Counter(part)
        self.assertEqual(Counter(full), union)
        self.assertEqual(len(full), 58)
        self.assertEqual(sum(bool(call[-1]) for call in full), 46)

    def test_default_and_explicit_targets_keep_distinct_reports(self):
        for options, expected in [
            ([], set(package_test.TARGETS)),
            (
                ["--only", "input", "--only", "inlet", "--only", "input"],
                {"input", "inlet"},
            ),
        ]:
            result = io.StringIO()
            with (
                patch.object(package_test, "check_targets") as run,
                patch.object(sys, "argv", ["test", __file__, __file__, *options]),
                redirect_stdout(result),
            ):
                package_test.main()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[-1], expected)
            self.assertEqual("T83_SELECTED_PASS" in result.getvalue(), bool(options))
