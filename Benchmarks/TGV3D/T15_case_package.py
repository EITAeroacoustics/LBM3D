"""Verify distributed HDF5 packages against a one-rank reference package."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from T11_mpi_bitwise import run


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--two-gpu", action="store_true", help="Only use GPUs 0 and 1")
    args = parser.parse_args()
    ranks_to_test = (1, 2) if args.two_gpu else (1, 2, 3, 4)
    args.run_root.mkdir(parents=True, exist_ok=False)
    direct_logs = args.run_root / "direct"
    package_logs = args.run_root / "package"
    viscosity_logs = args.run_root / "viscosity"
    direct_logs.mkdir()
    package_logs.mkdir()
    viscosity_logs.mkdir()
    report = {"status": "running", "runs": [], "negative_cases": {}}
    report["rank_counts"] = ranks_to_test
    with tempfile.TemporaryDirectory(prefix="lbm3d-package-") as temporary:
        package = Path(temporary) / "case"
        baseline_package = Path(temporary) / "reference"
        preprocess_env = os.environ.copy()
        preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
        preprocess_env.pop("LBM_GPU_MAP", None)
        preprocess_env["OMP_NUM_THREADS"] = "1"
        # Header and option rejection should not preallocate most of GPU 0.
        negative_solver = [str(args.solver.resolve()), "amrex.the_arena_init_size=0"]
        solver_env = os.environ.copy()
        solver_env["CUDA_VISIBLE_DEVICES"] = "0"
        with (args.run_root / "preprocess-reference.log").open("w") as log:
            subprocess.run(
                [
                    str(args.preprocess.resolve(strict=True)),
                    str(HERE / "inputs_dns_re1600_128"),
                    "case.kind=tgv",
                    f"package.path={baseline_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if "|CPU|" in (baseline_package / "Header").read_text():
            raise ValueError("Case package must not save preprocessing hardware")
        baseline_header = baseline_package / "Header"
        valid_header = baseline_header.read_text()
        incomplete_boxes = valid_header.splitlines()
        box_header = next(
            index for index, line in enumerate(incomplete_boxes) if line.startswith("(")
        )
        box_count = int(incomplete_boxes[box_header].split()[0][1:])
        if box_count < 2:
            raise ValueError("Base coverage test requires at least two grid boxes")
        incomplete_boxes[box_header] = f"({box_count - 1} 0"
        del incomplete_boxes[box_header + 1]
        baseline_header.write_text("\n".join(incomplete_boxes) + "\n")
        missing_box_log = args.run_root / "missing_base_box.log"
        with missing_box_log.open("w") as log:
            missing_box = subprocess.run(
                [*negative_solver, f"package.path={baseline_package}", "max_step=0"],
                env=solver_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        baseline_header.write_text(valid_header)
        if (
            missing_box.returncode == 0
            or "Case package base boxes must cover their complete domain."
            not in missing_box_log.read_text()
        ):
            raise ValueError("Solver accepted a package with a missing base box")
        report["negative_cases"]["missing_base_box"] = "passed"
        command = [
            "mpirun",
            "--map-by",
            "ppr:1:numa",
            "--bind-to",
            "numa",
            "-np",
            "2",
            str(args.preprocess.resolve(strict=True)),
            str(HERE / "inputs_dns_re1600_128"),
            "case.kind=tgv",
            f"package.path={package}",
            "amrex.the_arena_init_size=0",
        ]
        with (args.run_root / "preprocess.log").open("w") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=preprocess_env,
                check=True,
            )
        if (package / "inputs").exists():
            raise ValueError("Case package must not contain runtime inputs")
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V23":
            raise ValueError("Case package is missing its completion marker")
        header_lines = (package / "Header").read_text().splitlines()
        if (
            header_lines[0] != "LBM3D_CASE_V23"
            or header_lines[1] != "dimensionless"
            or header_lines[2].split() != ["0"] * 6
        ):
            raise ValueError("Case package Header must not contain viscosity")
        if any("|CPU|" in line for line in header_lines):
            raise ValueError("Case package saved preprocessing rank metadata")
        if header_lines[-1] != "0":
            raise ValueError("Case package reserved rank mapping slot must be zero")
        for steps in (0, 2):
            direct, baseline = run(
                args.solver,
                direct_logs,
                steps,
                1,
                None,
                baseline_package,
            )
            report["runs"].append({"mode": "reference_package", **direct})
            assert baseline is not None
            if "CASE PACKAGE mapping=automatic" not in Path(direct["log"]).read_text():
                raise ValueError("Solver did not assign package boxes automatically")
            for ranks in ranks_to_test:
                result, _ = run(
                    args.solver,
                    package_logs,
                    steps,
                    ranks,
                    baseline,
                    package,
                    expected_boxes=box_count if steps == 0 else None,
                    two_gpu=args.two_gpu,
                )
                report["runs"].append({"mode": "package", **result})
                log = Path(result["log"]).read_text()
                if "CASE PACKAGE mapping=automatic" not in log:
                    raise ValueError(f"Unexpected mapping selection: {result['log']}")
        # Corrupt a single bound, index word or FP64 value independently.
        import h5py

        field = package / "InitialMacros" / "Blocks.h5"
        assert not (package / "InitialMacros_H").exists()
        for key in ("Boxes", "Index", "Values"):
            with h5py.File(field, "r+") as archive:
                original = archive[key][0]
                archive[key][0] = original + 1
            result = subprocess.run(
                [
                    *negative_solver,
                    f"package.path={package}",
                    "max_step=0",
                    "physics.nu=0.06",
                ],
                env=solver_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=90,
            )
            with h5py.File(field, "r+") as archive:
                archive[key][0] = original
            message = (
                "Invalid archive checksum" if key == "Values" else "invalid HDF5 Index"
            )
            if result.returncode == 0 or message not in result.stdout:
                raise AssertionError((key, result.stdout))
            report["negative_cases"]["corrupt_" + key] = "passed"
        header_path = package / "Header"
        valid_header = header_path.read_text()
        header_path.write_text(valid_header.rsplit("\n0\n", 1)[0] + "\n2\n")
        saved_rank_log = args.run_root / "saved_rank_mapping.log"
        with saved_rank_log.open("w") as log:
            saved_rank_result = subprocess.run(
                [
                    *negative_solver,
                    f"package.path={package}",
                    "physics.nu=0.06",
                    "max_step=0",
                ],
                env=solver_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        header_path.write_text(valid_header)
        if (
            saved_rank_result.returncode == 0
            or "Case package contains a saved rank mapping"
            not in saved_rank_log.read_text()
        ):
            raise ValueError("Solver accepted a saved preprocessing rank mapping")
        report["negative_cases"]["saved_rank_mapping"] = "passed"
        changed_viscosity, _ = run(
            args.solver,
            viscosity_logs,
            2,
            1,
            None,
            baseline_package,
            nu=0.06,
        )
        if changed_viscosity["sha256"] == direct["sha256"]:
            raise ValueError("Solver did not use the runtime viscosity")
        report["runs"].append({"mode": "changed_viscosity", **changed_viscosity})
        with (args.run_root / "missing_dimensionless_viscosity.log").open("w") as log:
            missing_viscosity = subprocess.run(
                [
                    *negative_solver,
                    f"package.path={package}",
                    "max_step=0",
                ],
                env=solver_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if (
            missing_viscosity.returncode == 0
            or "physics.nu"
            not in (args.run_root / "missing_dimensionless_viscosity.log").read_text()
        ):
            raise ValueError("Dimensionless package accepted default viscosity")
        report["negative_cases"]["missing_dimensionless_viscosity"] = "passed"
        header_path = package / "Header"
        original_header = header_path.read_text()
        header_path.write_text(
            original_header.replace("\ndimensionless\n", "\nsi\n", 1)
        )
        with (args.run_root / "invalid_units.log").open("w") as log:
            invalid_units = subprocess.run(
                [
                    *negative_solver,
                    f"package.path={package}",
                    "physics.nu=0.000025",
                    "max_step=0",
                ],
                env=solver_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        header_path.write_text(original_header)
        if (
            invalid_units.returncode == 0
            or "Case package requires dimensionless units."
            not in (args.run_root / "invalid_units.log").read_text()
        ):
            raise ValueError("Solver accepted a package with unsupported units")
        report["negative_cases"]["invalid_units"] = "passed"
        invalid_package = Path(temporary) / "invalid"
        with (args.run_root / "invalid_initial_field.log").open("w") as log:
            invalid_result = subprocess.run(
                [
                    str(args.preprocess),
                    str(HERE / "inputs_smoke_64"),
                    "case.kind=tgv",
                    "tgv.U0=1.e200",
                    f"package.path={invalid_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if invalid_result.returncode == 0 or invalid_package.exists():
            raise ValueError("Preprocessing accepted a nonfinite initial field")
        report["negative_cases"]["invalid_initial_field"] = "passed"
        blocked_parent = Path(temporary) / "not_a_directory"
        blocked_parent.write_text("occupied\n")
        blocked_package = blocked_parent / "case"
        blocked_log = args.run_root / "invalid_package_path.log"
        with blocked_log.open("w") as log:
            blocked_result = subprocess.run(
                [
                    "mpirun",
                    "-np",
                    "2",
                    str(args.preprocess),
                    str(HERE / "inputs_smoke_64"),
                    "case.kind=uniform",
                    f"package.path={blocked_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=30,
            )
        blocked_output = blocked_log.read_text()
        if (
            blocked_result.returncode == 0
            or "exaflow preprocess rank" not in blocked_output
            or str(blocked_package) not in blocked_output
        ):
            raise ValueError(
                "Preprocessing did not report the failed MPI package write"
            )
        report["negative_cases"]["invalid_package_path"] = "passed"
        open_inputs = Path(temporary) / "open_inputs"
        open_inputs.write_text(
            (HERE / "inputs_smoke_64")
            .read_text()
            .replace("geometry.is_periodic = 1 1 1", "geometry.is_periodic = 0 1 1")
        )
        for name, settings, message in (
            (
                "invalid_inlet_velocity",
                ("case.boundary_x=inlet_outlet", "case.ux=0.4"),
                "Open boundaries require finite |velocity| < 0.3 and positive density.",
            ),
            (
                "reversed_inherited_inlet",
                ("case.boundary_x=inlet_outlet", "case.ux=-0.02"),
                "boundary.x_min.velocity must point inward",
            ),
            (
                "invalid_outlet_density",
                ("case.boundary_x=inlet_outlet", "case.outlet_rho=-1"),
                "Open boundaries require finite |velocity| < 0.3 and positive density.",
            ),
            (
                "open_boundary_force",
                ("case.boundary_x=inlet_outlet", "case.force_x=1"),
                "open boundaries require zero force",
            ),
            (
                "boundary_geometry_mismatch",
                (),
                "Case boundary must match geometry.is_periodic",
            ),
        ):
            rejected_package = Path(temporary) / name
            log_path = args.run_root / f"{name}.log"
            with log_path.open("w") as log:
                rejected = subprocess.run(
                    [
                        str(args.preprocess),
                        str(open_inputs),
                        "case.kind=uniform",
                        *settings,
                        f"package.path={rejected_package}",
                    ],
                    env=preprocess_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if rejected.returncode == 0 or rejected_package.exists():
                raise ValueError(f"Preprocessing accepted {name}: {log_path}")
            if message not in log_path.read_text():
                raise ValueError(
                    f"Unexpected rejection of {name}, expected {message!r} in {log_path}"
                )
            report["negative_cases"][name] = "passed"
        for record in ("Header", "Complete"):
            path = package / record
            original = path.read_bytes()
            name = f"extra_{record.lower()}"
            try:
                path.write_bytes(original + b"EXTRA\n")
                result = subprocess.run(
                    [
                        *negative_solver,
                        f"package.path={package}",
                        "physics.nu=0.06",
                        "max_step=0",
                    ],
                    cwd=temporary,
                    env=solver_env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=60,
                    check=False,
                )
                (args.run_root / f"{name}.log").write_text(result.stdout)
                if (
                    not result.returncode
                    or f"Case package {record} has extra records" not in result.stdout
                ):
                    raise ValueError(f"Extra {record} record was not rejected")
                report["negative_cases"][name] = "passed"
            finally:
                path.write_bytes(original)
        (package / "Complete").unlink()
        with (args.run_root / "incomplete_package.log").open("w") as log:
            incomplete_result = subprocess.run(
                [
                    *negative_solver,
                    f"package.path={package}",
                    "physics.nu=0.06",
                    "max_step=0",
                ],
                env=solver_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if incomplete_result.returncode == 0:
            raise ValueError("Solver accepted a package without Complete")
        report["negative_cases"]["incomplete_package"] = "passed"
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"passed: {args.run_root / 'result.json'}")


if __name__ == "__main__":
    main()
