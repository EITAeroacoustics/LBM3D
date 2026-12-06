"""Verify distributed VisMF packages against a one-rank reference package."""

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
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    direct_logs = args.run_root / "direct"
    package_logs = args.run_root / "package"
    fallback_logs = args.run_root / "fallback"
    viscosity_logs = args.run_root / "viscosity"
    direct_logs.mkdir()
    package_logs.mkdir()
    fallback_logs.mkdir()
    viscosity_logs.mkdir()
    report = {"status": "running", "runs": [], "negative_cases": {}}
    with tempfile.TemporaryDirectory(prefix="lbm3d-package-") as temporary:
        package = Path(temporary) / "case"
        baseline_package = Path(temporary) / "reference"
        baseline_env = os.environ.copy()
        baseline_env["CUDA_VISIBLE_DEVICES"] = "0"
        with (args.run_root / "preprocess-reference.log").open("w") as log:
            subprocess.run(
                [
                    str(args.preprocess.resolve(strict=True)),
                    str(HERE / "inputs_dns_re1600_128"),
                    "case.kind=tgv",
                    f"package.path={baseline_package}",
                ],
                env=baseline_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        command = [
            "mpirun",
            "--map-by",
            "ppr:1:numa",
            "--bind-to",
            "numa",
            "-np",
            "2",
            "python3",
            str(HERE / "rank_gpu.py"),
            str(args.preprocess.resolve(strict=True)),
            str(HERE / "inputs_dns_re1600_128"),
            "case.kind=tgv",
            f"package.path={package}",
            "amrex.the_arena_init_size=0",
        ]
        env = os.environ.copy()
        env["LBM_GPU_MAP"] = "0,2"
        with (args.run_root / "preprocess.log").open("w") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True
            )
        if (package / "inputs").exists():
            raise ValueError("Case package must not contain runtime inputs")
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V4":
            raise ValueError("Case package is missing its completion marker")
        header_lines = (package / "Header").read_text().splitlines()
        if (
            header_lines[0] != "LBM3D_CASE_V4"
            or header_lines[1] != "dimensionless"
            or header_lines[2].split() != ["0"] * 6
        ):
            raise ValueError("Case package Header must not contain viscosity")
        cpu_package = any("|CPU|0.0|0" in line for line in header_lines)
        initial_baseline = None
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
            if steps == 0:
                initial_baseline = baseline
            for ranks in (1, 2, 4):
                result, _ = run(
                    args.solver,
                    package_logs,
                    steps,
                    ranks,
                    baseline,
                    package,
                )
                report["runs"].append({"mode": "package", **result})
                log = Path(result["log"]).read_text()
                expected_mapping = (
                    "recommended" if ranks == 2 and not cpu_package else "remapped"
                )
                if f"CASE PACKAGE mapping={expected_mapping}" not in log:
                    raise ValueError(f"Unexpected mapping selection: {result['log']}")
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
        swapped_env = env.copy()
        swapped_env["LBM_GPU_MAP"] = "2,0"
        swapped_log = args.run_root / "swapped_gpu_mapping.log"
        with swapped_log.open("w") as log:
            subprocess.run(
                [
                    "mpirun",
                    "--map-by",
                    "ppr:1:numa",
                    "--bind-to",
                    "numa",
                    "-np",
                    "2",
                    "python3",
                    str(HERE / "rank_gpu.py"),
                    str(args.solver.resolve(strict=True)),
                    f"package.path={package}",
                    "physics.nu=0.000025",
                    "max_step=0",
                    "amrex.the_arena_init_size=0",
                ],
                env=swapped_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if "CASE PACKAGE mapping=remapped" not in swapped_log.read_text():
            raise ValueError("Changing rank-to-GPU assignment reused a mapping")
        report["negative_cases"]["swapped_gpu_mapping"] = "passed"
        header = package / "Header"
        lines = header.read_text().splitlines()
        lines[-2] = '"unmatched-hardware"'
        header.write_text("\n".join(lines) + "\n")
        assert initial_baseline is not None
        result, _ = run(
            args.solver,
            fallback_logs,
            0,
            2,
            initial_baseline,
            package,
        )
        report["runs"].append({"mode": "mismatched_hardware", **result})
        if "CASE PACKAGE mapping=remapped" not in Path(result["log"]).read_text():
            raise ValueError("Hardware mismatch did not trigger remapping")
        with (args.run_root / "missing_dimensionless_viscosity.log").open("w") as log:
            missing_viscosity = subprocess.run(
                [str(args.solver), f"package.path={package}", "max_step=0"],
                env=baseline_env,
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
                    str(args.solver),
                    f"package.path={package}",
                    "physics.nu=0.000025",
                    "max_step=0",
                ],
                env=baseline_env,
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
                env=baseline_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if invalid_result.returncode == 0 or invalid_package.exists():
            raise ValueError("Preprocessing accepted a nonfinite initial field")
        report["negative_cases"]["invalid_initial_field"] = "passed"
        (package / "Complete").unlink()
        with (args.run_root / "incomplete_package.log").open("w") as log:
            incomplete_result = subprocess.run(
                [str(args.solver), f"package.path={package}", "max_step=0"],
                env=baseline_env,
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
