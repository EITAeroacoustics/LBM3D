"""Exercise T33's independent contract launches without MPI or GPUs."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import T33_sparse_sphere as sphere  # noqa: E402


class ContractDevicesTest(unittest.TestCase):
    def run_cli(self, *options):
        with tempfile.TemporaryDirectory() as tmp:
            self.calls = []
            argv = ["T33", __file__, __file__, str(Path(tmp) / "case")]
            argv.extend(("--subdivisions", "1", *options))
            with (
                patch.object(sys, "argv", argv),
                patch.object(sphere.subprocess, "run", self.launch),
                patch.object(sphere, "eb_solid_volume", return_value=100.0),
            ):
                sphere.main()

    def launch(self, command, *, env, stdout, **kwargs):
        ranks = int(command[2])
        log = Path(stdout.name)
        self.calls.append((log.stem, ranks, env.get("LBM_GPU_MAP")))
        if log.stem == "preprocess":
            package = log.parent / "package"
            package.mkdir()
            (package / "Complete").write_text("LBM3D_CASE_V24")
            (package / "Header").write_text("fixture")
        elif log.stem.startswith("package_contract_"):
            levels = " ".join(
                f"level{i}_macro_hash=ac level{i}_fluid_cells=1 level{i}_solid_volume=25"
                for i in range(4)
            )
            stdout.write(
                f"REFINEMENT_PACKAGE_PASS ranks={ranks} {levels} composite_solid_volume=100\n"
            )
        elif log.stem.startswith("transport_contract_"):
            stdout.write(
                "V24_TRANSPORT_CONTRACT boxes=1 sources=1 targets=1 gradients=1 hash=ac\n"
            )
        else:
            counts = ",".join(map(str, sphere.layout_counts(sphere.DEFAULT_LAYOUT)))
            stdout.write(
                "LBM_RUN_REFINED package=p version=LBM3D_CASE_V24 units=dimensionless "
                f"ranks={ranks} levels=4 level_cells={counts} ratio=2 nu=0.0048\n"
                "CASE PACKAGE completed step=10 time=10 fine_step=80 level_steps=10,20,40,80\n"
                f"LBM_IBM_MASS step=10 fluid_volume={384 * 192 * 192 - 100} fluid_mass=1\n"
            )
        return CompletedProcess(command, 0)

    def test_independent_gpu_maps(self):
        package = ("--package-contract", __file__)
        transport = ("--transport-package-contract", __file__)
        ordered = ("0", "0,1", "0,1,2,3")
        reversed_ids = ("3", "3,2", "3,2,1,0")
        custom = (*package, "--gpu-devices", "3,2,1,0")
        two_ranks = (*transport, "--ranks", "2")
        for options, checks, solver_map, maps in (
            ((), (), "0,1,2,3", ()),
            (custom, ("package",), "3,2,1,0", reversed_ids),
            (two_ranks, ("transport",), "0,1", ordered),
            ((*package, *transport), ("package", "transport"), "0,1,2,3", ordered),
        ):
            with self.subTest(options=options):
                self.run_cli(*options)
                ranks = len(solver_map.split(","))
                expected = [("preprocess", ranks, None)]
                for check in checks:
                    expected.extend(
                        (f"{check}_contract_{count}", count, devices)
                        for count, devices in zip((1, 2, 4), maps)
                    )
                self.assertEqual(self.calls, [*expected, ("solver", ranks, solver_map)])

    def test_reject_short_explicit_map_before_preprocessing(self):
        for option in ("--package-contract", "--transport-package-contract"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as error:
                    self.run_cli(
                        option, __file__, "--ranks", "2", "--gpu-devices", "2,3"
                    )
                self.assertEqual(error.exception.code, 2)
                self.assertIn("four GPU IDs", errors.getvalue())
                self.assertEqual(self.calls, [])
