"""Fast mixed-precision AA parity and MPI decomposition gate on four GPUs."""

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
METRICS = re.compile(r"^LBM_METRICS (.+)$", re.M)
FIELD_COUNT = 23
STAT_TOL = 1e-9
MASS_TOL = 1e-8


def parse_metrics(path: Path, expected_step: int) -> dict:
    log = path.read_text(errors="replace")
    if (
        len(STORAGE.findall(log)) != 1
        or len(re.findall(r"^LBM_PRECISION real_bytes=8$", log, re.M)) != 1
        or not re.search(r"^AMReX \([^)]+\) finalized$", log, re.M)
    ):
        raise ValueError(f"incomplete FP64-compute/FP32-storage run: {path}")
    rows = []
    for line in METRICS.findall(log):
        fields = dict(item.split("=", 1) for item in line.split())
        values = {
            name: float(fields[name])
            for name in (
                "step",
                "time",
                "cells",
                "mean_rho",
                "mean_kinetic",
                "nonfinite",
            )
        }
        if "min_rho" in fields:
            values["min_rho"] = float(fields["min_rho"])
            values["min_f"] = float(fields["min_f"])
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"nonfinite metric: {path}")
        rows.append(values)
    if (
        len(rows) != max(1, expected_step)
        or rows[-1]["step"] != expected_step
        or any(
            row["cells"] != 64**3
            or row["nonfinite"] != 0
            or abs(row["mean_rho"] - 1.0) > MASS_TOL
            or row["mean_kinetic"] <= 0
            for row in rows
        )
    ):
        raise ValueError(f"invalid AA time series: {path}")
    if (
        expected_step > 0
        and any(int(row["step"]) != index for index, row in enumerate(rows, start=1))
        or any(row.get("min_rho", 0) <= 0 or row.get("min_f", 0) <= 0 for row in rows)
    ):
        raise ValueError(f"missing or invalid AA parity metrics: {path}")
    return {"initial": rows[0], "final": rows[-1], "samples": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--mpi-options", default="")
    parser.add_argument("--rank-wrapper", type=Path, default=HERE / "rank_gpu.py")
    parser.add_argument("--smagorinsky-cs", type=float)
    args = parser.parse_args()
    if args.smagorinsky_cs is not None and not (0 <= args.smagorinsky_cs < math.inf):
        parser.error("expected finite nonnegative --smagorinsky-cs")
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    inputs = HERE / "inputs_smoke_64"
    args.run_root.mkdir(parents=True, exist_ok=False)
    package_temp = tempfile.TemporaryDirectory(prefix="lbm3d-smoke-")
    package = Path(package_temp.name) / "case"
    prepare_env = os.environ.copy()
    prepare_env.pop("CUDA_VISIBLE_DEVICES", None)
    prepare_env.pop("LBM_GPU_MAP", None)
    with (args.run_root / "preprocess.log").open("w") as output:
        subprocess.run(
            [str(preprocess), str(inputs), "case.kind=tgv", f"package.path={package}"],
            env=prepare_env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report_path = args.run_root / "result.json"
    report = {
        "status": "running",
        "smagorinsky_cs": args.smagorinsky_cs,
        "gate": "mixed precision AA parity and 1/2/4-rank consistency",
        "binary_sha256": compact.sha256(binary),
        "preprocess_sha256": compact.sha256(preprocess),
        "input_sha256": compact.sha256(inputs),
        "limits": {
            "mass_drift": MASS_TOL,
            "compact_stat_atol": STAT_TOL,
        },
        "runs": {},
        "comparisons": {},
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        for ranks, steps in (
            (1, 0),
            (1, 10),
            (1, 11),
            (2, 10),
            (2, 11),
            (4, 10),
            (4, 11),
        ):
            directory = args.run_root / f"r{ranks}_s{steps}"
            options = [
                f"package.path={package}",
                "physics.nu=0.06",
                "lbm3d.metrics_interval=1",
                "lbm3d.field_summary=1",
                "amrex.the_arena_init_size=0",
            ]
            if args.smagorinsky_cs is not None:
                options.extend(
                    [
                        "turbulence.model=smagorinsky",
                        f"turbulence.cs={args.smagorinsky_cs}",
                    ]
                )
            result = compact.run(
                binary,
                directory,
                ranks,
                args.mpirun,
                args.mpi_options,
                args.rank_wrapper,
                options,
                FIELD_COUNT,
                steps,
            )
            result["metrics"] = parse_metrics(Path(result["log"]), steps)
            if ranks > 1 and not result["rank0_halo_send_values"]:
                raise ValueError(f"MPI halo was not exercised: {result['log']}")
            report["runs"][f"{ranks}:{steps}"] = result
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{ranks} ranks, {steps} steps: passed", flush=True)

        initial_energy = report["runs"]["1:0"]["metrics"]["final"]["mean_kinetic"]
        for ranks in (1, 2, 4):
            energy_even = report["runs"][f"{ranks}:10"]["metrics"]["final"][
                "mean_kinetic"
            ]
            energy_odd = report["runs"][f"{ranks}:11"]["metrics"]["final"][
                "mean_kinetic"
            ]
            if not initial_energy > energy_even > energy_odd > 0:
                raise ValueError(
                    f"energy did not decay through AA parity: {ranks} ranks"
                )

        for steps in (10, 11):
            baseline = report["runs"][f"1:{steps}"]["fields"]
            for ranks in (2, 4):
                current = report["runs"][f"{ranks}:{steps}"]["fields"]
                difference = compact.max_numeric_difference(baseline, current)
                hashes_match = baseline.keys() == current.keys() and all(
                    baseline[key][4:] == current[key][4:] for key in baseline
                )
                report["comparisons"][f"{ranks}:{steps}"] = {
                    "max_abs_compact_stat_difference": difference,
                    "position_hashes_match": hashes_match,
                }
                if difference > STAT_TOL or not hashes_match:
                    raise ValueError(
                        f"MPI fields differ at {ranks} ranks, step {steps}"
                    )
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
