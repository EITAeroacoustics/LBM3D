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
    report = {"status": "running", "runs": []}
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
        package_inputs = (package / "inputs").read_text()
        if "max_step" in package_inputs or "physics.nu" in package_inputs:
            raise ValueError("Case package inputs must contain geometry only")
        header_lines = (package / "Header").read_text().splitlines()
        if header_lines[0] != "LBM3D_CASE_V2" or header_lines[1].split() != ["0"] * 6:
            raise ValueError("Case package Header must not contain viscosity")
        initial_baseline = None
        for steps in (0, 2):
            direct, baseline = run(
                args.solver,
                direct_logs,
                steps,
                1,
                64,
                None,
                baseline_package / "inputs",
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
                    64,
                    baseline,
                    package / "inputs",
                    package,
                )
                report["runs"].append({"mode": "package", **result})
                log = Path(result["log"]).read_text()
                expected_mapping = "recommended" if ranks == 2 else "remapped"
                if f"CASE PACKAGE mapping={expected_mapping}" not in log:
                    raise ValueError(f"Unexpected mapping selection: {result['log']}")
        changed_viscosity, _ = run(
            args.solver,
            viscosity_logs,
            2,
            1,
            64,
            None,
            baseline_package / "inputs",
            baseline_package,
            nu=0.06,
        )
        if changed_viscosity["sha256"] == direct["sha256"]:
            raise ValueError("Solver did not use the runtime viscosity")
        report["runs"].append({"mode": "changed_viscosity", **changed_viscosity})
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
            64,
            initial_baseline,
            package / "inputs",
            package,
        )
        report["runs"].append({"mode": "mismatched_hardware", **result})
        if "CASE PACKAGE mapping=remapped" not in Path(result["log"]).read_text():
            raise ValueError("Hardware mismatch did not trigger remapping")
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"passed: {args.run_root / 'result.json'}")


if __name__ == "__main__":
    main()
