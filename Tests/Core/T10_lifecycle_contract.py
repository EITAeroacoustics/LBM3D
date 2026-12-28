"""Check solver lifecycle failures and completed-step stop-time behavior."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs_contract_16"
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from compare_field_summary import sha256  # noqa: E402
from rank_gpu import selected_devices  # noqa: E402


CASES = {
    "advance_before_init": "LBM3D must be initialized before advancing.",
    "step_limit": "Cannot advance beyond the maximum AA step count.",
    "failed_step_retry": "LBM3D must be initialized before advancing.",
    "reader_before_init": "LBM3D must be initialized before reading its state.",
    "distribution_before_init": "LBM3D must be initialized before reading its state.",
    "halo_capacity_before_init": "LBM3D must be initialized before querying halo capacity.",
    "missing_initial_condition": "CaseDefinition initial_condition callback is required.",
    "invalid_boundary": "CaseDefinition boundary must pair periodic, no-slip or symmetry faces",
    "undersized_open_domain": "The x inlet/outlet axis needs at least three cells",
    "open_boundary_with_force": "Open boundaries currently require zero uniform body force.",
    "invalid_tau": "LBM3D relaxation time must be finite and greater than 0.5.",
    "force_impulse_overflow": "Uniform body-force impulse must be finite",
    "run_twice": "LBM3D is already initialized; create a new solver instance.",
    "fill_missing": "CaseDefinition initial_condition must initialize or restore the state",
    "fill_twice": "InitialStateWriter::Fill must be called exactly once.",
    "device_macro_field": "Initial macro field must use a host-accessible Arena",
    "partial_domain": "SingleLevelDriver requires grid boxes covering the complete geometry domain",
    "empty_core_layout": "GridLayout boxes must be nonempty, disjoint",
    "short_mapping": "GridLayout mapping must assign one MPI rank to every grid box.",
    "invalid_mapping_owner": "GridLayout mapping contains a rank outside this MPI job.",
    "zero_density": "LBM3D initial state has nonfinite values, nonpositive density, or nonpositive populations.",
    "nonfinite_velocity": "LBM3D initial state has nonfinite values, nonpositive density, or nonpositive populations.",
    "negative_population": "LBM3D initial state has nonfinite values, nonpositive density, or nonpositive populations.",
    "negative_max_step": "max_step must be nonnegative.",
    "restart_time_before": "stop_time precedes restart time.",
    "wall_restart_limit": "Reached the finest-level int step-count limit before wall time.",
    "invalid_stop_time": "stop_time must be finite and positive.",
    "negative_wall_limit": "lbm3d.wall_time_limit_s must be finite and nonnegative.",
    "missing_stop_limit": "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.",
    "zero_wall_only": "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.",
}

OVERRIDES = {
    "invalid_boundary": ["geometry.is_periodic=0 1 1"],
    "undersized_open_domain": [
        "geometry.is_periodic=0 1 1",
        "amr.n_cell=2 16 16",
        "amr.blocking_factor=1",
    ],
    "open_boundary_with_force": ["geometry.is_periodic=0 1 1"],
    "negative_max_step": ["max_step=-1"],
    "invalid_stop_time": ["stop_time=nan"],
    "negative_wall_limit": ["lbm3d.wall_time_limit_s=-1"],
    "invalid_tau": ["physics.nu=1.e308"],
    "force_impulse_overflow": ["geometry.prob_hi=32 32 32"],
    "restart_time_before": ["max_step=5", "stop_time=2.5"],
    "restart_time_equal": ["max_step=5", "stop_time=3"],
    "stop_after_threshold": ["max_step=10", "stop_time=1.0000005"],
    "fractional_time": [
        "max_step=12",
        "stop_time=1",
        "geometry.prob_hi=1.6 1.6 1.6",
    ],
    "wall_limit_only": ["lbm3d.wall_time_limit_s=1.e-9"],
    "wall_limit_at_max_step": ["max_step=1", "lbm3d.wall_time_limit_s=1.e-9"],
}


def group(mode):
    if mode in {
        "negative_max_step",
        "step_limit",
        "restart_time_before",
        "restart_time_equal",
        "wall_restart_limit",
        "invalid_stop_time",
        "negative_wall_limit",
        "missing_stop_limit",
        "zero_wall_only",
        "stop_after_threshold",
        "fractional_time",
        "wall_limit_only",
        "wall_limit_at_max_step",
    }:
        return "control"
    if mode in {
        "advance_before_init",
        "failed_step_retry",
        "reader_before_init",
        "distribution_before_init",
        "halo_capacity_before_init",
        "missing_initial_condition",
        "run_twice",
        "fill_missing",
        "fill_twice",
        "catch_invalid_initial_state",
    }:
        return "callback"
    return "init"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--second-gpu", type=int)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    parser.add_argument(
        "--only", action="append", choices=("control", "init", "callback", "mpi")
    )
    args = parser.parse_args()
    if args.only and "mpi" in args.only and args.second_gpu is None:
        parser.error("--only mpi requires --second-gpu")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    first = (
        selected_devices(os.environ, 1, "0")[0] if args.gpu is None else str(args.gpu)
    )
    devices = [first]
    if args.second_gpu is not None:
        if args.second_gpu < 0 or str(args.second_gpu) == first:
            parser.error("--second-gpu must be a distinct nonnegative GPU index")
        devices.append(str(args.second_gpu))
    if "LBM_GPU_MAP" in os.environ and not set(devices) <= set(
        os.environ["LBM_GPU_MAP"].split(",")
    ):
        parser.error("requested GPU is outside LBM_GPU_MAP")
    selected_devices(dict(os.environ, LBM_GPU_MAP=",".join(devices)), len(devices))
    binary = args.binary.resolve(strict=True)
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "binary_sha256": sha256(binary),
        "input_sha256": sha256(INPUT),
        "cases": {},
    }
    report_path = args.run_root / "result.json"
    for mode in (
        *CASES,
        "stop_after_threshold",
        "restart_time_equal",
        "fractional_time",
        "wall_limit_only",
        "wall_limit_at_max_step",
        "catch_invalid_initial_state",
    ):
        if args.only and group(mode) not in args.only:
            continue
        expected = CASES.get(mode)
        case_dir = args.run_root / mode
        case_dir.mkdir()
        log_path = case_dir / "run.log"
        input_path = INPUT
        if mode in ("missing_stop_limit", "zero_wall_only", "wall_limit_only"):
            input_path = case_dir / "inputs_no_limit"
            input_path.write_text(
                "\n".join(
                    line
                    for line in INPUT.read_text().splitlines()
                    if not line.startswith(("max_step", "stop_time"))
                )
                + "\n"
            )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env["LBM_GPU_MAP"] = first
        with log_path.open("w") as output:
            completed = subprocess.run(
                [str(binary), str(input_path), f"test.mode={mode}"]
                + OVERRIDES.get(mode, [])
                + (["lbm3d.wall_time_limit_s=0"] if mode == "zero_wall_only" else []),
                cwd=case_dir,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=False,
            )
        log = log_path.read_text(errors="replace")
        message_found = expected is None or expected in log
        if mode in (
            "partial_domain",
            "empty_core_layout",
            "short_mapping",
            "invalid_mapping_owner",
        ):
            message_found = (
                message_found
                and "Invalid grid reached initial-field callback." not in log
                and "LBM_STORAGE" not in log
            )
        if mode in ("zero_density", "nonfinite_velocity", "negative_population"):
            message_found = message_found and "invalid_cells=4096" in log
        if mode == "catch_invalid_initial_state":
            message_found = "INITIAL_STATE_EXCEPTION_CAUGHT" in log
        if mode == "failed_step_retry":
            message_found = message_found and "CORRECTION_FAILURE_CAUGHT" in log
        if mode == "step_limit":
            message_found = message_found and "LAST_AA_STEP_REACHED" in log
        if mode == "wall_limit_at_max_step":
            message_found = (
                "LBM STEP 1 ends." in log and "LBM wall time limit reached" not in log
            )
        passed = (
            completed.returncode == 0 and message_found
            if expected is None
            else completed.returncode != 0 and message_found
        )
        report["cases"][mode] = {
            "passed": passed,
            "exit_code": completed.returncode,
            "expected_message_found": message_found,
            "log": str(log_path),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{mode}: {'passed' if passed else 'failed'}", flush=True)
    if args.second_gpu is not None and (not args.only or "mpi" in args.only):
        env = os.environ.copy()
        env["LBM_GPU_MAP"] = ",".join(devices)

        def run_mpi_case(
            mode: str, command: list[str]
        ) -> tuple[int | None, bool, Path, str]:
            case_dir = args.run_root / mode
            case_dir.mkdir()
            log_path = case_dir / "run.log"
            with log_path.open("w") as output:
                try:
                    completed = subprocess.run(
                        command,
                        cwd=case_dir,
                        env=env,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        timeout=30,
                        check=False,
                    )
                    exit_code = completed.returncode
                    timed_out = False
                except subprocess.TimeoutExpired:
                    exit_code = None
                    timed_out = True
            return exit_code, timed_out, log_path, log_path.read_text(errors="replace")

        mode = "asymmetric_initialization"
        command = [
            args.mpirun,
            *shlex.split(args.mpi_options),
            "--oversubscribe",
            "--bind-to",
            "none",
            "-np",
            "1",
            "python3",
            str(RANK_WRAPPER),
            str(binary),
            str(INPUT),
            "test.mode=fill_missing",
            ":",
            "-np",
            "1",
            "python3",
            str(RANK_WRAPPER),
            str(binary),
            str(INPUT),
            "test.mode=success",
        ]
        exit_code, timed_out, log_path, log = run_mpi_case(mode, command)
        passed = (
            not timed_out
            and exit_code != 0
            and CASES["fill_missing"] in log
            and "MPI_ABORT was invoked on rank 0" in log
        )
        report["cases"][mode] = {
            "passed": passed,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "log": str(log_path),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{mode}: {'passed' if passed else 'failed'}", flush=True)
        two_ranks = [
            args.mpirun,
            *shlex.split(args.mpi_options),
            "--oversubscribe",
            "--bind-to",
            "none",
            "-np",
            "2",
            "python3",
            str(RANK_WRAPPER),
            str(binary),
            str(INPUT),
        ]
        clock_error = "Initial AA step must match on every MPI rank."
        for mode, expected in (
            (
                "sponge_presence_mismatch",
                "sponge_strength must be present on every MPI rank",
            ),
            ("restart_parity_mismatch", clock_error),
            ("empty_rank_step_mismatch", clock_error),
        ):
            command = [*two_ranks, f"test.mode={mode}"]
            if mode == "restart_parity_mismatch":
                command.append("amr.max_grid_size=8")
            exit_code, timed_out, log_path, log = run_mpi_case(mode, command)
            passed = (
                not timed_out
                and exit_code != 0
                and expected in log
                and "Mismatched sponge reached initial-field callback." not in log
            )
            report["cases"][mode] = {
                "passed": passed,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "log": str(log_path),
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{mode}: {'passed' if passed else 'failed'}", flush=True)
        mode = "collective_invalid_initial_state_catch"
        command = [*two_ranks, "test.mode=catch_invalid_initial_state"]
        exit_code, timed_out, log_path, log = run_mpi_case(mode, command)
        passed = (
            not timed_out
            and exit_code == 0
            and "INITIAL_STATE_EXCEPTION_CAUGHT" in log
            and "MPI_ABORT" not in log
        )
        report["cases"][mode] = {
            "passed": passed,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "log": str(log_path),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{mode}: {'passed' if passed else 'failed'}", flush=True)
    if not report["cases"]:
        raise SystemExit("No lifecycle cases selected")
    if args.only:
        report["selected"] = sorted(set(args.only))
    report["status"] = (
        ("selected_passed" if args.only else "passed")
        if all(case["passed"] for case in report["cases"].values())
        else "failed"
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
