"""Fast mixed-precision AA parity and MPI decomposition gate on CPU or CUDA."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import compare_field_summary as compact


HERE = Path(__file__).resolve().parent
STORAGE = re.compile(
    r"^LBM_STORAGE mode=aa f_ncomp=19 f_ngrow=1 "
    r"f_bytes=4 f_representation=rest_deviation "
    r"macro_ncomp=0 macro_ngrow=0$",
    re.M,
)
RUN_RECORD = re.compile(
    r"^(?:(?:LBM_(?:RUN|STORAGE|METRICS|PRECISION)|CASE PACKAGE completed)\b.*|"
    r"AMReX \([^\n)]+\) finalized)$",
    re.M,
)
# StateSummary prints rho and velocity, then the 19 physical populations.
# The established population IDs start at 6, leaving components 4 and 5 unused.
SUMMARY_FIELDS = frozenset(f"0:{comp}" for comp in (*range(4), *range(6, 25)))
STAT_TOL = 1e-9
MASS_TOL = 1e-8


def parse_metrics(
    path: Path,
    expected_step: int,
    expected_ranks: int,
    expected_cs: float | None = None,
) -> dict:
    log = path.read_text(errors="replace")
    # Explicit Cs=0 and laminar runs can produce identical fields but carry
    # different model identities. Check the solver's resolved parameters.
    models = re.findall(r"^(?:TURBULENCE|CLOSURE)\b.*$", log, re.M)
    if expected_cs is not None:
        model = re.fullmatch(
            r"TURBULENCE model=smagorinsky cs=([\d.eE+-]+) wall=resolved",
            models[0] if models else "",
        )
        if (
            not model
            or float(model[1]) != expected_cs
            or models[1:] != ["CLOSURE v1 filter_width_ratio=1 (default) [h]"]
        ):
            raise ValueError(
                f"expected Smagorinsky Cs={expected_cs} and unit filter width: {path}"
            )
    elif models:
        raise ValueError(f"expected laminar run: {path}")

    # Keep the markers in emission order to bind all samples to one solve.
    records = RUN_RECORD.findall(log)
    if len(records) != 5 + max(1, expected_step):
        raise ValueError(f"incomplete or repeated AA run: {path}")
    run, storage, *metrics, precision, completed, finalized = records
    if (
        not run.startswith("LBM_RUN ")
        or not STORAGE.fullmatch(storage)
        or precision != "LBM_PRECISION real_bytes=8"
        or not finalized.startswith("AMReX ")
    ):
        raise ValueError(f"incomplete FP64-compute/FP32-storage run: {path}")
    if re.search(
        r"exiting improperly|exited on signal|MPI_ABORT was invoked|"
        r"returned a non-zero exit code",
        log,
        re.I,
    ):
        raise ValueError(f"abnormal MPI termination: {path}")
    metadata = re.findall(r" (ranks|cells|dt)=(\S*)", run)
    header = dict(metadata)
    mpi = re.findall(r"^MPI initialized with (\d+) MPI processes$", log, re.M)
    if (
        len(metadata) != 3
        or header.get("ranks") != str(expected_ranks)
        or (mpi and mpi != [str(expected_ranks)])
        or header.get("cells") != "64,64,64"
        or float(header.get("dt", "nan")) != 1
    ):
        raise ValueError(
            f"expected {expected_ranks} ranks, 64^3 cells and dt=1: {path}"
        )
    done = re.fullmatch(
        rf"CASE PACKAGE completed step={expected_step} time=(\S+)", completed
    )
    if not done or float(done[1]) != expected_step:
        raise ValueError(f"invalid AA completion at step {expected_step}: {path}")

    rows = []
    for step, line in enumerate(metrics, start=1 if expected_step else 0):
        tokens = line.split()
        try:
            fields = dict(item.split("=", 1) for item in tokens[1:])
            row = {
                name: float(fields[name])
                for name in (
                    "step",
                    "time",
                    "cells",
                    "mean_rho",
                    "mean_kinetic",
                    "nonfinite",
                    "min_rho",
                    "min_f",
                    "max_ma",
                )
            }
        except (KeyError, ValueError) as error:
            raise ValueError(f"malformed AA metrics at step {step}: {path}") from error
        if (
            tokens[0] != "LBM_METRICS"
            or len(fields) != len(tokens) - 1
            or fields["step"] != str(step)
            or row["time"] != step
            or row["cells"] != 64**3
            or not all(math.isfinite(value) for value in row.values())
            or row["nonfinite"] != 0
            or abs(row["mean_rho"] - 1.0) > MASS_TOL
            or row["mean_kinetic"] <= 0
            or row["min_rho"] <= 0
            or row["min_f"] <= 0
            or not 0 < row["max_ma"] < 0.3
        ):
            raise ValueError(f"invalid AA metrics at step {step}: {path}")
        rows.append(row)
    return {"initial": rows[0], "final": rows[-1], "samples": len(rows)}


def compare_runs(reference, run, results, key):
    for phase in ("initial", "final"):
        if reference["metrics"][phase]["max_ma"] != run["metrics"][phase]["max_ma"]:
            raise ValueError(f"peak Mach differs at {key}, {phase}")
    baseline, current = reference["fields"], run["fields"]
    difference = compact.max_numeric_difference(baseline, current)
    hashes_match = baseline.keys() == current.keys() and all(
        baseline[field][4:] == current[field][4:] for field in baseline
    )
    results[key] = {
        "max_abs_compact_stat_difference": difference,
        "position_hashes_match": hashes_match,
    }
    if difference > STAT_TOL or not hashes_match:
        raise ValueError(f"fields differ at {key}")


def compare_backends(cpu, cuda):
    if (
        not isinstance(cuda, dict)
        or cuda.get("backend") != "cuda"
        or cuda.get("status") != "passed"
    ):
        raise ValueError("expected a passing CUDA T08 report")
    for name in ("preprocess_sha256", "input_sha256", "smagorinsky_cs"):
        if name not in cuda or cpu[name] != cuda[name]:
            raise ValueError(f"CUDA reference differs in {name}")
    # Each backend has already checked its own rank matrix. Anchor every
    # CPU run to the same CUDA rank, even with fewer GPUs than CPU ranks.
    cpu["cuda_binary_sha256"] = cuda["binary_sha256"]
    results = cpu["cuda_comparisons"] = {}
    for key, run in cpu["runs"].items():
        step = key.split(":")[1]
        reference = cuda["runs"].get(f"1:{step}")
        if reference is None:
            raise ValueError(f"missing CUDA reference at step {step}")
        compare_runs(reference, run, results, key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    parser.add_argument("--rank-wrapper", type=Path, default=HERE / "rank_gpu.py")
    parser.add_argument("--smagorinsky-cs", type=float)
    parser.add_argument(
        "--template",
        type=Path,
        default=HERE.parents[1] / "Examples/TGV3D/preprocess.inputs",
    )
    parser.add_argument("--quick", action="store_true", help="Check steps 0, 2 and 3")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--two-gpu", action="store_true", help="limit to two allocated GPUs"
    )
    backend.add_argument("--cpu", action="store_true", help="use an MPI/OpenMP solver")
    parser.add_argument(
        "--cuda-reference",
        type=Path,
        help="compare CPU runs with a CUDA T08 result.json",
    )
    args = parser.parse_args()
    if args.cuda_reference and not args.cpu:
        parser.error("--cuda-reference requires --cpu")
    rank_counts = (1, 2) if args.two_gpu else (1, 2, 4)
    even, odd = (2, 3) if args.quick else (10, 11)
    if args.smagorinsky_cs is not None and not (0 <= args.smagorinsky_cs < math.inf):
        parser.error("expected finite nonnegative --smagorinsky-cs")
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    parser_template = args.template.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    inputs = args.run_root / "preprocess.inputs"
    inputs.write_bytes(parser_template.read_bytes())
    package_temp = tempfile.TemporaryDirectory(dir=args.run_root)
    package = Path(package_temp.name) / "package"
    prepare_env = os.environ.copy()
    prepare_env.pop("CUDA_VISIBLE_DEVICES", None)
    prepare_env.pop("LBM_GPU_MAP", None)
    with (args.run_root / "preprocess.log").open("w") as output:
        subprocess.run(
            [str(preprocess), "--config", str(inputs.resolve())],
            cwd=package.parent,
            env=prepare_env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report_path = args.run_root / "result.json"
    report = {
        "status": "running",
        "backend": "cpu" if args.cpu else "cuda",
        "smagorinsky_cs": args.smagorinsky_cs,
        "gate": f"mixed precision AA parity and {'/'.join(map(str, rank_counts))}-rank consistency",
        "binary_sha256": compact.sha256(binary),
        "preprocess_sha256": compact.sha256(preprocess),
        "input_sha256": compact.sha256(inputs),
        "limits": {
            "mass_drift": MASS_TOL,
            "compact_stat_atol": STAT_TOL,
        },
        "rank_counts": rank_counts,
        "runs": {},
        "comparisons": {},
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        cases = [(1, 0)] + [(n, step) for n in rank_counts for step in (even, odd)]
        for ranks, steps in cases:
            directory = args.run_root / f"r{ranks}_s{steps}"
            directory.mkdir()
            config = directory / "run.inputs"
            text = (
                f"package.directory = ../{package.parent.name}/package\n"
                "fluid.kinematic_viscosity = 0.06\n"
                f"run.max_steps = {steps}\n"
                "log.metrics_interval_steps = 1\n"
                "log.field_summary = 1\n"
            )
            if args.smagorinsky_cs is not None:
                text += f"turbulence.model = smagorinsky\nturbulence.cs = {args.smagorinsky_cs}\n"
            config.write_text(text)
            result = compact.run(
                binary,
                directory,
                ranks,
                args.mpirun,
                args.mpi_options,
                args.rank_wrapper,
                SUMMARY_FIELDS,
                two_gpu=args.two_gpu,
                cpu=args.cpu,
            )
            result["run_input_sha256"] = compact.sha256(config)
            result["metrics"] = parse_metrics(
                Path(result["log"]), steps, ranks, args.smagorinsky_cs
            )
            if ranks > 1 and not result["rank0_halo_send_values"]:
                raise ValueError(f"MPI halo was not exercised: {result['log']}")
            report["runs"][f"{ranks}:{steps}"] = result
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{ranks} ranks, {steps} steps: passed", flush=True)

        initial_energy = report["runs"]["1:0"]["metrics"]["final"]["mean_kinetic"]
        for ranks in rank_counts:
            energy_even = report["runs"][f"{ranks}:{even}"]["metrics"]["final"][
                "mean_kinetic"
            ]
            energy_odd = report["runs"][f"{ranks}:{odd}"]["metrics"]["final"][
                "mean_kinetic"
            ]
            if not initial_energy > energy_even > energy_odd > 0:
                raise ValueError(
                    f"energy did not decay through AA parity: {ranks} ranks"
                )

        for steps in (even, odd):
            for ranks in rank_counts[1:]:
                key = f"{ranks}:{steps}"
                compare_runs(
                    report["runs"][f"1:{steps}"],
                    report["runs"][key],
                    report["comparisons"],
                    key,
                )
        if args.cuda_reference:
            try:
                reference = json.loads(args.cuda_reference.read_text())
                compare_backends(report, reference)
            except (OSError, KeyError, TypeError, AttributeError, IndexError) as error:
                raise ValueError(f"invalid CUDA reference: {error}") from error
        report["status"] = "passed"
    except (RuntimeError, ValueError) as error:
        report["status"] = "failed"
        report["reason"] = str(error)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    package_temp.cleanup()
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
