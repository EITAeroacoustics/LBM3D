"""Check 64-cell four-level TGV against a streamed 512-cell reference."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from T27_fixed_refinement import (
    RANK_WRAPPER,
    run_plain,
    run_stream,
    sha256_file,
    source_snapshot_sha256,
    version_output,
)
from T28_four_level import (
    ARENA,
    CHECK,
    DONE,
    PRODUCTION_METRICS,
    FieldReference,
    gpu_map,
    hierarchy_input_text,
    macro_stream_bytes,
    single_level_input_text,
)


COARSE_CELLS = 64
FULL_FINE_CELLS = 512
INITIAL_DENSITY_SIGNAL_RMS = 3 * 0.02**2 / 16 * 4.5**0.5
HIERARCHY_MACRO = re.compile(
    r"^HIERARCHY_MACRO_STREAM levels=4 "
    r"cells=262144,262144,262144,262144$",
    re.M,
)
SINGLE_MACRO = re.compile(
    r"^REFINEMENT_MACRO_STREAM coarse_cells=262144 fine_cells=0$", re.M
)
FULL_FINE_MACRO = re.compile(
    r"^REFINEMENT_MACRO_STREAM coarse_cells=134217728 fine_cells=0$", re.M
)
HIERARCHY_FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=4 "
    r"cells=262144,262144,262144,262144 bytes=(\d+)$",
    re.M,
)
EXTREMA = re.compile(
    r"^LBM_COMPOSITE_EXTREMA step=(\d+) min_rho=([\d.eE+-]+) "
    r"min_f=([\d.eE+-]+) max_ma=([\d.eE+-]+)$",
    re.M,
)
OOM_MARKERS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "memory allocation failed",
    "std::bad_alloc",
    "no space left on device",
    "cuda error 2",
)


def refined_progress_matches(log: str, steps: int) -> bool:
    """Check synchronized clocks and active-cell diagnostics at every sample."""
    done = DONE.findall(log)
    metrics = PRODUCTION_METRICS.findall(log)
    extrema = EXTREMA.findall(log)
    samples = range(1, steps + 1) if steps else (0,)
    if len(done) != 1 or len(metrics) != len(samples) or len(extrema) != len(samples):
        return False
    coarse, time, finest, clocks = done[0]
    expected = [steps << level for level in range(4)]
    try:
        # Acoustic scaling gives dt0 = dx0 on the fixed [0,64]^3 domain.
        if (
            int(coarse) != steps
            or float(time) != steps * (64 / COARSE_CELLS)
            or int(finest) != expected[-1]
            or clocks != ",".join(map(str, expected))
        ):
            return False
        for step, metric, bounds in zip(samples, metrics, extrema):
            index, mass, momentum, kinetic = metric
            sample, density, population, mach = bounds
            components = momentum.split(",")
            values = (mass, *components, kinetic, density, population, mach)
            if (
                int(index) != step
                or int(sample) != step
                or len(components) != 3
                or not all(math.isfinite(float(value)) for value in values)
                or min(float(mass), float(density), float(population)) <= 0
            ):
                return False
    except ValueError:
        return False
    return True


class CapacityError(RuntimeError):
    """The test could not fit in device memory, host memory, or tmpfs."""


def classify_failure(
    label: str, log: str, return_code: int | None = None
) -> RuntimeError:
    if return_code in (-9, 137) or any(marker in log.lower() for marker in OOM_MARKERS):
        return CapacityError(f"Capacity limit reached in {label}")
    return RuntimeError(f"{label} failed; inspect its log")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("hierarchy_contract", type=Path)
    parser.add_argument("full_fine_contract", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("macro_compare", type=Path)
    parser.add_argument("coarse32_report", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--times", nargs="+", type=int, default=[0, 4, 8, 40])
    parser.add_argument("--bitwise-only", action="store_true")
    parser.add_argument("--production-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--git-commit")
    parser.add_argument("--dirty-diff-sha256")
    args = parser.parse_args()
    if sorted(set(args.times)) != args.times or any(
        physical_time not in (0, 4, 8, 40) for physical_time in args.times
    ):
        parser.error("--times must be an ascending subset of 0 4 8 40")
    if args.bitwise_only and args.production_only:
        parser.error("Select one T30 mode at a time")
    preprocess = args.preprocess.resolve(strict=True)
    hierarchy_contract = args.hierarchy_contract.resolve(strict=True)
    full_fine_contract = args.full_fine_contract.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    macro_compare = args.macro_compare.resolve(strict=True)
    binaries = {
        "preprocess": sha256_file(preprocess),
        "hierarchy_contract": sha256_file(hierarchy_contract),
        "full_fine_contract": sha256_file(full_fine_contract),
    }
    old_report = json.loads(args.coarse32_report.resolve(strict=True).read_text())
    if not args.bitwise_only and not args.production_only:
        if (
            old_report["status"] != "diagnostic_complete"
            or old_report["physical_domain"] != "[0,64]^3"
            or old_report["nu"] != 0.06
            or old_report["new_coarse_cells"] != 32
            or old_report["new_full_fine_cells"] != 256
            or old_report["physical_times"] != [0, 4, 8, 40]
        ):
            parser.error("The 32-cell reference report has a different TGV setup")
        old_binaries = old_report["evidence"]["binary_sha256"]
        for label, digest in binaries.items():
            if old_binaries[label] != digest:
                parser.error(f"The 32-cell report uses a different {label} binary")
    old_series = old_report["time_series"]
    args.run_root.mkdir(parents=True, exist_ok=False)
    report_path = args.run_root / "result.json"
    report: dict = {
        "status": "running",
        "grid": "L0/L1/L2/L3 each 64^3 valid; full fine 512^3; [0,64]^3",
        "physical_times": args.times,
        "nu": 0.06,
        "u0": 0.02,
        "initial_density_signal_rms": INITIAL_DENSITY_SIGNAL_RMS,
        "interface_band_physical_width": 2.0,
        "fields": {},
        "bitwise": {},
        "production_state_checks": {},
        "physical_criteria": {
            "global_density_below_32_at_t4_t8": True,
            "global_density_initial_signal_fraction_max": 0.10,
            "interface_density_below_32_at_same_time": True,
            "interface_density_initial_signal_fraction_max": 0.30,
            "global_velocity_reference_signal_fraction_max": 0.10,
            "interface_t40_max_over_early_peak": 1.25,
            "composite_mass_and_momentum_relative_drift_max": 1e-8,
            "refined_active_population_positive_each_production_step": True,
        },
        "physical_failures": [],
        "resources": {
            "device_inventory_before": version_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader",
                ]
            ),
            "host_memory_before": version_output(["free", "-h"]),
            "tmpfs_capacity_before": version_output(["df", "-h", "/dev/shm"]),
            "full_fine_population_bytes": FULL_FINE_CELLS**3 * 19 * 4,
            "full_fine_macro_bytes": FULL_FINE_CELLS**3 * 4 * 8,
            "input_package_storage": "/dev/shm temporary memory filesystem",
            "reference_output": "FIFO consumed one 128^3 FAB at a time; no full-field file",
        },
        "evidence": {
            "git_commit": args.git_commit or "unavailable in source snapshot",
            "dirty_diff_sha256": args.dirty_diff_sha256
            or "unavailable in source snapshot",
            "source_snapshot_sha256": source_snapshot_sha256(
                Path(__file__).resolve().parents[2]
            ),
            "binary_sha256": {
                **binaries,
                "solver": sha256_file(solver),
                "macro_compare": sha256_file(macro_compare),
            },
            "prior32_report": str(args.coarse32_report),
            "prior32_report_source_sha256": old_report["evidence"][
                "source_snapshot_sha256"
            ],
            "cuda_version": version_output(["/usr/local/cuda/bin/nvcc", "--version"]),
            "openmpi_version": version_output([args.mpirun, "--version"]),
            "gpu_mapping": {"rank1": "0"},
            "rerun_command": shlex.join(
                ["python3", str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
        },
    }

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    def preprocess_case(inputs: Path) -> None:
        label = inputs.stem
        log_path = args.run_root / f"preprocess-{label}.log"
        environment = os.environ.copy()
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment.pop("LBM_GPU_MAP", None)
        with log_path.open("w") as output:
            completed = subprocess.run(
                [str(preprocess), str(inputs)],
                stdout=output,
                stderr=subprocess.STDOUT,
                env=environment,
                timeout=args.timeout,
                check=False,
            )
        if completed.returncode != 0:
            raise classify_failure(
                f"preprocess {label}", log_path.read_text(), completed.returncode
            )
        print(f"preprocessed {label}", flush=True)

    def command(binary: Path, inputs: Path, steps: int, *extra: str) -> list[str]:
        return [
            args.mpirun,
            "-np",
            "1",
            "python3",
            str(RANK_WRAPPER),
            str(binary),
            str(inputs),
            f"test.steps={steps}" if binary != solver else f"max_step={steps}",
            *extra,
        ]

    def stream_small(
        binary: Path,
        inputs: Path,
        steps: int,
        expected_bytes: int,
        label: str,
        marker: re.Pattern,
    ) -> tuple[bytes, str]:
        log_path = args.run_root / f"{label}.log"
        try:
            code, log, raw = run_stream(
                command(binary, inputs, steps, "test.stream_macro=1"),
                "0",
                expected_bytes,
                log_path,
                args.timeout,
                "LBM_REFINEMENT_MACRO_FIFO",
            )
        except RuntimeError as error:
            log = log_path.read_text(errors="replace") if log_path.exists() else ""
            raise classify_failure(label, log) from error
        if code != 0 or marker.search(log) is None:
            raise classify_failure(label, log, code)
        return raw, log

    def production_check(inputs: Path, steps: int, label: str, *, refined: bool) -> str:
        log_path = args.run_root / f"production-{label}.log"
        code, log = run_plain(
            command(solver, inputs, steps, "lbm3d.metrics_interval=1"),
            "0",
            log_path,
            args.timeout,
        )
        arena = ARENA.search(log)
        passed = code == 0 and arena is not None and "CASE PACKAGE completed" in log
        if refined:
            passed = passed and refined_progress_matches(log, steps)
        report["production_state_checks"][label] = {
            "passed": passed,
            "steps": steps,
            "check": (
                "active 19-q positivity at every observed coarse step"
                if refined
                else "single-level finite state and capacity"
            ),
            "arena_allocated_max_mb": int(arena.group(2)) if arena else None,
            "log": str(log_path),
        }
        save()
        if not passed:
            raise classify_failure(f"production state check {label}", log, code)
        print(f"production state check {label}: passed", flush=True)
        return log

    def compare_full_fine(
        full_inputs: Path,
        full_steps: int,
        hierarchy_raw: bytes,
        coarse_raw: bytes,
        label: str,
        temporary: Path,
    ) -> tuple[dict, dict]:
        fifo = temporary / f"{label}.fifo"
        os.mkfifo(fifo)
        solver_log_path = args.run_root / f"{label}-fullfine.log"
        analyzer_log_path = args.run_root / f"{label}-analyzer.log"
        start = time.perf_counter()
        with analyzer_log_path.open("w") as analyzer_errors:
            analyzer = subprocess.Popen(
                [str(macro_compare), str(fifo)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=analyzer_errors,
            )
            assert analyzer.stdin is not None
            assert analyzer.stdout is not None
            try:
                analyzer.stdin.write(hierarchy_raw)
                analyzer.stdin.write(coarse_raw)
                analyzer.stdin.close()
                environment = os.environ.copy()
                environment["LBM_GPU_MAP"] = "0"
                environment["LBM_REFINEMENT_MACRO_FIFO"] = str(fifo)
                with solver_log_path.open("w") as output:
                    solver_process = subprocess.Popen(
                        command(
                            full_fine_contract,
                            full_inputs,
                            full_steps,
                            "test.stream_macro=1",
                        ),
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env=environment,
                    )
                    try:
                        solver_code = solver_process.wait(timeout=args.timeout)
                    except subprocess.TimeoutExpired:
                        solver_process.terminate()
                        solver_process.wait(timeout=5)
                        analyzer.terminate()
                        analyzer.wait(timeout=5)
                        raise
                if solver_code != 0:
                    analyzer.terminate()
                    analyzer.wait(timeout=5)
                    raise classify_failure(
                        label,
                        solver_log_path.read_text(errors="replace"),
                        solver_code,
                    )
                analyzer_code = analyzer.wait(timeout=args.timeout)
                analyzed = analyzer.stdout.read().decode()
            finally:
                if analyzer.poll() is None:
                    analyzer.terminate()
                    analyzer.wait(timeout=5)
        log = solver_log_path.read_text(errors="replace")
        if (
            analyzer_code != 0
            or FULL_FINE_MACRO.search(log) is None
            or "FULL_FINE_REFERENCE_PASS" not in log
        ):
            raise RuntimeError(f"Full-fine stream or analyzer failed: {label}")
        arena = ARENA.search(log)
        if arena is None:
            raise RuntimeError(f"Missing full-fine Arena peak: {label}")
        return json.loads(analyzed), {
            "elapsed_seconds_including_stream": time.perf_counter() - start,
            "arena_allocated_max_mb": int(arena.group(2)),
            "solver_log": str(solver_log_path),
            "analyzer_log": str(analyzer_log_path),
        }

    try:
        with tempfile.TemporaryDirectory(
            prefix="lbm3d-t30-", dir="/dev/shm"
        ) as directory:
            temporary = Path(directory)
            hierarchy_inputs = temporary / "hierarchy64.inputs"
            coarse_inputs = temporary / "coarse64.inputs"
            full_inputs = temporary / "fullfine512.inputs"
            hierarchy_inputs.write_text(
                hierarchy_input_text(
                    "tgv", temporary / "hierarchy64-package", coarse_cells=COARSE_CELLS
                )
            )
            coarse_inputs.write_text(
                single_level_input_text(
                    "tgv", COARSE_CELLS, temporary / "coarse64-package"
                )
            )
            full_inputs.write_text(
                single_level_input_text(
                    "tgv",
                    FULL_FINE_CELLS,
                    temporary / "fullfine512-package",
                    max_grid_size=128,
                )
            )
            if args.production_only:
                report["physical_times"] = [0, 100]
                report["physical_criteria"] = {
                    "composite_mass_and_momentum_relative_drift_max": 1e-8,
                    "active_population_positive_each_production_step": True,
                }
                preprocess_case(hierarchy_inputs)
                initial_log = production_check(
                    hierarchy_inputs, 0, "hierarchy64-step0", refined=True
                )
                long_log = production_check(
                    hierarchy_inputs, 100, "hierarchy64-step100", refined=True
                )
                initial_metrics = PRODUCTION_METRICS.findall(initial_log)
                step_metrics = PRODUCTION_METRICS.findall(long_log)
                done = DONE.findall(long_log)
                initial_mass = float(initial_metrics[0][1])
                initial_momentum = tuple(
                    float(value) for value in initial_metrics[0][2].split(",")
                )
                max_mass_drift = max(
                    abs(float(item[1]) - initial_mass) / initial_mass
                    for item in step_metrics
                )
                max_momentum_drift = max(
                    abs(float(value) - initial_momentum[component]) / initial_mass
                    for item in step_metrics
                    for component, value in enumerate(item[2].split(","))
                )
                report["long_run"] = {
                    "coarse_steps": 100,
                    "level_steps": done[0][3],
                    "active_19q_positive_each_step": True,
                    "max_mass_drift": max_mass_drift,
                    "max_momentum_drift": max_momentum_drift,
                    "mass_and_momentum_tolerance": 1e-8,
                }
                report["status"] = (
                    "passed"
                    if max_mass_drift < 1e-8 and max_momentum_drift < 1e-8
                    else "failed"
                )
                save()
                if report["status"] != "passed":
                    raise RuntimeError("100-step composite conservation failed")
                return
            if args.bitwise_only:
                preprocess_case(hierarchy_inputs)
                field_bytes = 4 * COARSE_CELLS**3 * 19 * 4
                report["physical_times"] = [0, 1, 2, 10]
                report["physical_criteria"] = {
                    "cross_rank_valid_19_component_storage_bytes_equal": True,
                    "composite_mass_and_momentum_relative_drift_max": 1e-8,
                }
                report["evidence"]["gpu_mapping"] = {
                    "rank1": "0",
                    "rank2": "0,2",
                    "rank4": "0,1,2,3",
                }
                for steps in (0, 1, 2, 10):
                    reference = FieldReference()
                    for ranks in (1, 2, 4):
                        label = f"step{steps}:rank{ranks}"
                        log_path = args.run_root / f"bits-{label.replace(':', '-')}.log"
                        field_command = [
                            args.mpirun,
                            "-np",
                            str(ranks),
                            "python3",
                            str(RANK_WRAPPER),
                            str(hierarchy_contract),
                            str(hierarchy_inputs),
                            f"test.steps={steps}",
                            "test.stream_field=1",
                        ]
                        code, log, raw = run_stream(
                            field_command,
                            gpu_map(ranks),
                            field_bytes,
                            log_path,
                            args.timeout,
                            "LBM_REFINEMENT_FIELD_FIFO",
                        )
                        marker = HIERARCHY_FIELD.search(log)
                        checks = CHECK.findall(log)
                        same_field, digest = reference.compare(raw)
                        passed = (
                            code == 0
                            and marker is not None
                            and int(marker.group(1)) == field_bytes
                            and len(checks) == 1
                            and int(checks[0][0]) == ranks
                            and int(checks[0][1]) == steps
                            and float(checks[0][8]) < 1e-8
                            and float(checks[0][9]) < 1e-8
                            and same_field
                            and "HIERARCHY_LEVEL_PASS" in log
                        )
                        report["bitwise"][label] = {
                            "passed": passed,
                            "field_sha256": digest,
                            "bytes": len(raw),
                            "max_mass_drift": float(checks[0][8]) if checks else None,
                            "max_momentum_drift": float(checks[0][9])
                            if checks
                            else None,
                            "log": str(log_path),
                        }
                        del raw
                        save()
                        print(
                            f"bitwise {label}: {'passed' if passed else 'failed'}",
                            flush=True,
                        )
                        if not passed:
                            raise RuntimeError(
                                f"Four-level 64^3 bitwise failed: {label}"
                            )
                report["status"] = "bitwise_passed"
                save()
                return
            for inputs in (hierarchy_inputs, coarse_inputs, full_inputs):
                preprocess_case(inputs)

            # The zero-step output exercises the largest allocation before any
            # long reference advance. Production also validates active cells.
            production_check(full_inputs, 1, "fullfine512-step1", refined=False)
            production_check(hierarchy_inputs, 4, "hierarchy64-step4", refined=True)
            hierarchy_bytes = 4 * macro_stream_bytes(COARSE_CELLS, 32)
            coarse_bytes = macro_stream_bytes(COARSE_CELLS, 32)
            for physical_time in args.times:
                label = f"t{physical_time}"
                hierarchy_raw, hierarchy_log = stream_small(
                    hierarchy_contract,
                    hierarchy_inputs,
                    physical_time,
                    hierarchy_bytes,
                    f"{label}-hierarchy",
                    HIERARCHY_MACRO,
                )
                checks = CHECK.findall(hierarchy_log)
                if len(checks) != 1 or int(checks[0][1]) != physical_time:
                    raise RuntimeError(f"Missing composite conservation: {label}")
                mass_drift = float(checks[0][8])
                momentum_drift = float(checks[0][9])
                if mass_drift >= 1e-8 or momentum_drift >= 1e-8:
                    raise RuntimeError(f"Composite conservation failed: {label}")
                coarse_raw, _ = stream_small(
                    full_fine_contract,
                    coarse_inputs,
                    physical_time,
                    coarse_bytes,
                    f"{label}-coarse",
                    SINGLE_MACRO,
                )
                comparison, full_run = compare_full_fine(
                    full_inputs,
                    8 * physical_time,
                    hierarchy_raw,
                    coarse_raw,
                    label,
                    temporary,
                )
                del hierarchy_raw, coarse_raw
                prior = old_series.get(str(physical_time))
                for zone, values in comparison.items():
                    values["density_ratio_to_32"] = (
                        values["density_rms"]
                        / prior["new_metrics"][zone]["density_rms"]
                        if prior is not None
                        else None
                    )
                report["fields"][str(physical_time)] = {
                    "coarse_steps": physical_time,
                    "full_fine_steps": 8 * physical_time,
                    "max_mass_drift": mass_drift,
                    "max_momentum_drift": momentum_drift,
                    "comparison": comparison,
                    "full_fine_run": full_run,
                }
                save()
                print(
                    f"t={physical_time}: density={comparison['global']['density_rms']:.9g} "
                    f"rho_signal_fraction={comparison['global']['density_relative_to_initial_signal']:.6g} "
                    f"Arena={full_run['arena_allocated_max_mb']}MB",
                    flush=True,
                )
            if max(args.times) > 4:
                last_step = max(args.times)
                production_check(
                    hierarchy_inputs,
                    last_step,
                    f"hierarchy64-step{last_step}",
                    refined=True,
                )

        if {4, 8}.issubset(args.times):
            for physical_time in (4, 8, 40):
                if physical_time not in args.times:
                    continue
                current = report["fields"][str(physical_time)]["comparison"]
                for zone, values in current.items():
                    if values["density_ratio_to_32"] >= 1.0:
                        report["physical_failures"].append(
                            f"t={physical_time} {zone} density did not improve over 32^3"
                        )
                    if (
                        zone != "global"
                        and values["density_relative_to_initial_signal"] >= 0.30
                    ):
                        report["physical_failures"].append(
                            f"t={physical_time} {zone} density exceeds 30% of initial signal"
                        )
                global_metrics = current["global"]
                if global_metrics["density_relative_to_initial_signal"] >= 0.10:
                    report["physical_failures"].append(
                        f"t={physical_time} global density exceeds 10% of initial signal"
                    )
                if global_metrics["velocity_relative_to_signal"] >= 0.10:
                    report["physical_failures"].append(
                        f"t={physical_time} global velocity exceeds 10% of reference signal"
                    )
            if 40 in args.times:
                for zone in ("interface1", "interface2", "interface3"):
                    late = report["fields"]["40"]["comparison"][zone]["density_rms"]
                    early_peak = max(
                        report["fields"][str(early)]["comparison"][zone]["density_rms"]
                        for early in (4, 8)
                    )
                    if late > 1.25 * early_peak:
                        report["physical_failures"].append(
                            f"{zone} density grows after early transient"
                        )
            report["status"] = (
                "physical_failed" if report["physical_failures"] else "passed"
            )
        else:
            report["status"] = "capacity_smoke_passed"
        save()
        if report["status"] == "physical_failed":
            raise SystemExit("T30 failed: " + "; ".join(report["physical_failures"]))
    except CapacityError as error:
        report["status"] = "capacity_failed"
        report["capacity_failure"] = str(error)
        save()
        raise SystemExit(str(error)) from error
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
