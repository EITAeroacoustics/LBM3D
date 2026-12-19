"""Check mixed precision TGV against the public Re=1600 spectral DNS table.

Use --binary to run 128^3, 256^3 and 512^3 cases, or pass all three logs to
reassess completed runs. Only online scalar diagnostics are read or written.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
DNS_URL = "https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag"
DNS_SHA256 = "60bfeaee2dd32de1b9e7171c70cf3774b6053d82a785d526c055547a0757017a"
INPUT_SHA256 = {
    128: "bd1eb80a6a7b8648876262f6eba941a0b3c0ae99f80f950bf7302d0bac3c6fdd",
    256: "cf1b63161c9816a13f1963449b7cc1656d091373a3aaa0b12ad7f19d531af3cc",
    512: "052302519d840eeb6ee66e329008e8841b1f3fb749e536a7484b5f1792f4196b",
}
GRIDS = (128, 256, 512)
U0 = 0.04
REYNOLDS = 1600
TARGET_TIME = 10.0
LIMITS = {
    "energy_relative_rms": 0.05,
    "dissipation_peak_normalized_rms": 0.10,
    "dissipation_peak_relative_error": 0.10,
    "dissipation_peak_time_error": 0.5,
    "mass_drift": 1e-8,
}
STORAGE = "f_bytes=4 f_representation=rest_deviation"
FINAL_STEP = re.compile(r"^LBM STEP (\d+) ends\.", re.M)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dns_table(path: Path) -> list[tuple[float, float, float]]:
    if sha256(path) != DNS_SHA256:
        raise ValueError("DNS table SHA256 differs from the pinned reference")
    rows = [
        tuple(map(float, line.split()[:3]))
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(rows) < 1001 or rows[0][0] != 0 or rows[-1][0] < TARGET_TIME:
        raise ValueError("DNS table has incomplete time coverage")
    if any(not all(math.isfinite(value) for value in row) for row in rows):
        raise ValueError("DNS table contains nonfinite values")
    return rows


def interpolate(
    rows: list[tuple[float, float, float]], times: list[float], time: float, column: int
) -> float:
    index = bisect.bisect_left(times, time)
    if index == 0:
        return rows[0][column]
    if index == len(rows):
        return rows[-1][column]
    before, after = rows[index - 1], rows[index]
    fraction = (time - before[0]) / (after[0] - before[0])
    return before[column] + fraction * (after[column] - before[column])


def parse_log(path: Path, grid: int) -> list[dict[str, float]]:
    log = path.read_text(errors="replace")
    # Resource logging adds one memory ledger per rank and level. Only a
    # representation declaration can establish the population precision.
    storage = [
        line
        for line in log.splitlines()
        if line.startswith("LBM_STORAGE ")
        and not re.fullmatch(
            r"LBM_STORAGE rank=\d+ level=\d+ aa_bytes=\d+(?: (?!f_bytes=)[a-z_]+=\d+)*",
            line,
        )
    ]
    if (
        len(storage) != 1
        or f" {STORAGE} " not in storage[0] + " "
        or not re.search(r"^AMReX \([^)]+\) finalized$", log, re.M)
    ):
        raise ValueError(f"incomplete mixed precision run: {path}")
    rows = []
    for line in log.splitlines():
        if not line.startswith("LBM_METRICS "):
            continue
        values = dict(item.split("=", 1) for item in line.split()[1:])
        row = {
            key: float(values[key])
            for key in (
                "step",
                "time",
                "cells",
                "mean_rho",
                "mean_kinetic",
                "nonfinite",
                "min_rho",
                "min_f",
            )
        }
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"nonfinite diagnostic in {path}")
        if (
            row["cells"] != grid**3
            or row["nonfinite"] != 0
            or row["min_rho"] <= 0
            or row["min_f"] <= 0
            or row["mean_kinetic"] <= 0
        ):
            raise ValueError(f"invalid diagnostic in {path}")
        if rows and (
            row["step"] <= rows[-1]["step"] or row["time"] <= rows[-1]["time"]
        ):
            raise ValueError(f"unordered diagnostics in {path}")
        rows.append(row)
    final_steps = [int(step) for step in FINAL_STEP.findall(log)]
    if (
        len(rows) < 100
        or not final_steps
        or rows[-1]["step"] != final_steps[-1]
        or rows[0]["time"] * U0 > 0.01
        or abs(rows[-1]["time"] * U0 - TARGET_TIME) > 0.01
    ):
        raise ValueError(f"missing TGV time series through t=10: {path}")
    return rows


def assess(
    log_path: Path, grid: int, reference: list[tuple[float, float, float]]
) -> dict:
    rows = parse_log(log_path, grid)
    times = [row["time"] * U0 for row in rows]
    energies = [row["mean_kinetic"] / U0**2 for row in rows]
    ref_times = [row[0] for row in reference]
    ref_peak, ref_peak_time = max(
        (row[2], row[0]) for row in reference if row[0] <= TARGET_TIME
    )
    relative_energy = [
        (energy - interpolate(reference, ref_times, time, 1))
        / interpolate(reference, ref_times, time, 1)
        for time, energy in zip(times, energies)
    ]
    dissipation = [
        -(energies[index + 1] - energies[index - 1])
        / (times[index + 1] - times[index - 1])
        for index in range(1, len(rows) - 1)
    ]
    dissipation_error = [
        (value - interpolate(reference, ref_times, time, 2)) / ref_peak
        for time, value in zip(times[1:-1], dissipation)
    ]
    peak, peak_time = max(zip(dissipation, times[1:-1]))
    results = {
        "grid": grid,
        "steps": int(rows[-1]["step"]),
        "samples": len(rows),
        "time_end": times[-1],
        "energy_end": energies[-1],
        "dns_energy_end": interpolate(reference, ref_times, times[-1], 1),
        "energy_relative_rms": math.sqrt(
            sum(value**2 for value in relative_energy) / len(relative_energy)
        ),
        "energy_relative_max": max(map(abs, relative_energy)),
        "dissipation_peak_normalized_rms": math.sqrt(
            sum(value**2 for value in dissipation_error) / len(dissipation_error)
        ),
        "dissipation_peak": peak,
        "dns_dissipation_peak": ref_peak,
        "dissipation_peak_relative_error": abs(peak - ref_peak) / ref_peak,
        "dissipation_peak_time": peak_time,
        "dns_dissipation_peak_time": ref_peak_time,
        "dissipation_peak_time_error": abs(peak_time - ref_peak_time),
        "mass_drift": max(abs(row["mean_rho"] - 1) for row in rows),
        "minimum_population": min(row["min_f"] for row in rows),
        "nonfinite": 0,
        "log_sha256": sha256(log_path),
    }
    results["checks"] = {name: results[name] <= limit for name, limit in LIMITS.items()}
    results["passed"] = all(results["checks"].values())
    return results


def run_case(
    binary: Path, preprocess: Path, grid: int, run_root: Path, gpu: int
) -> Path:
    input_path = HERE / f"inputs_dns_re1600_{grid}"
    log_path = run_root / f"mixed_{grid}.log"
    preprocess_env = os.environ.copy()
    preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    preprocess_env.pop("LBM_GPU_MAP", None)
    with tempfile.TemporaryDirectory(prefix="lbm3d-dns-") as temporary:
        package = Path(temporary) / "case"
        with (run_root / f"preprocess_{grid}.log").open("w") as output:
            subprocess.run(
                [
                    str(preprocess),
                    str(input_path),
                    "case.kind=tgv",
                    f"package.path={package}",
                ],
                env=preprocess_env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        command = [
            str(binary),
            f"package.path={package}",
            "physics.nu=0.000025",
            "max_step=100000",
            "stop_time=250",
            f"lbm3d.metrics_interval={grid * 25 // 128}",
            "amrex.the_arena_init_size=0",
        ]
        if grid == 512:
            env["LBM_GPU_MAP"] = "0,1,2,3"
            command = [
                "mpirun",
                "--map-by",
                "ppr:2:numa",
                "--bind-to",
                "numa",
                "-np",
                "4",
                "python3",
                str(HERE / "rank_gpu.py"),
                *command,
            ]
        with log_path.open("w") as output:
            result = subprocess.run(
                command,
                cwd=run_root,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
    if result.returncode:
        raise ValueError(f"{grid}^3 solver exited {result.returncode}: {log_path}")
    return log_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--preprocess", type=Path)
    parser.add_argument("--log-128", type=Path)
    parser.add_argument("--log-256", type=Path)
    parser.add_argument("--log-512", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="local copy of the pinned public DNS table"
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    supplied_logs = (args.log_128, args.log_256, args.log_512)
    if (args.binary is None and any(log is None for log in supplied_logs)) or (
        args.binary is not None and any(log is not None for log in supplied_logs)
    ):
        parser.error("provide --binary or all of --log-128/256/512")
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.binary and not args.preprocess:
        parser.error("--preprocess is required with --binary")
    args.run_root.mkdir(parents=True, exist_ok=args.binary is None)
    for grid, expected in INPUT_SHA256.items():
        if sha256(HERE / f"inputs_dns_re1600_{grid}") != expected:
            raise ValueError(f"{grid}^3 DNS input differs from the accepted case")
    reference_path = args.reference or args.run_root / "spectral_Re1600_512.gdiag"
    if not reference_path.exists():
        urllib.request.urlretrieve(DNS_URL, reference_path)
    reference = dns_table(reference_path)
    binary = args.binary.resolve(strict=True) if args.binary else None
    preprocess = args.preprocess.resolve(strict=True) if args.preprocess else None
    logs = (
        {
            grid: run_case(binary, preprocess, grid, args.run_root, args.gpu)
            for grid in GRIDS
        }
        if binary
        else {128: args.log_128, 256: args.log_256, 512: args.log_512}
    )
    cases = {str(grid): assess(logs[grid], grid, reference) for grid in GRIDS}
    refinement = all(
        cases["256"][name] < cases["128"][name]
        for name in ("energy_relative_rms", "dissipation_peak_normalized_rms")
    )
    refinement_512 = all(
        cases["512"][name] < cases["256"][name]
        for name in ("energy_relative_rms", "dissipation_peak_normalized_rms")
    )
    report = {
        "status": "passed"
        if refinement
        and refinement_512
        and all(case["passed"] for case in cases.values())
        else "failed",
        "model": "D3Q19 BGK AA; FP64 arithmetic, FP32 rest-deviation storage",
        "reynolds": REYNOLDS,
        "u0": U0,
        "mach": U0 * math.sqrt(3),
        "domain": "[0, 2*pi]^3; L=1",
        "nu": U0 / REYNOLDS,
        "reference_url": DNS_URL,
        "reference_sha256": DNS_SHA256,
        "reference_method": "dealiased 512^3 pseudo-spectral DNS",
        "definitions": {
            "time": "solver physical time * U0 / L",
            "energy": "mean(0.5*rho*u^2) / U0^2",
            "dissipation": "minus central difference of normalized energy in normalized time",
            "energy_relative_rms": "RMS of pointwise relative energy error",
            "dissipation_peak_normalized_rms": "RMS dissipation error divided by DNS peak dissipation",
        },
        "limits": LIMITS,
        "refinement_improves_rms": refinement,
        "refinement_512_improves_rms": refinement_512,
        "binary_sha256": sha256(binary) if binary else None,
        "inputs_sha256": {str(grid): value for grid, value in INPUT_SHA256.items()},
        "cases": cases,
    }
    report_path = args.run_root / "dns_re1600_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {report_path}")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
