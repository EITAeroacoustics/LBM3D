"""TGV online precision checks and compact field diagnostics."""


import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
METRICS = re.compile(r"^TGV_METRICS (.+)$", re.M)
PRECISION = re.compile(r"^TGV_PRECISION real_bytes=(\d+)$", re.M)
FIELDS = re.compile(
    r"^FIELD_SUMMARY lev=(\d+) comp=(\d+) "
    r"sum=(\S+) norm2=(\S+) min=(\S+) max=(\S+) "
    r"hash0=(\d+) hash1=(\d+)$", re.M)
EXPECTED_COMPONENTS = {0, 1, 2, 3, *range(6, 25)}
CHECKPOINTS = (0.0, 32.0, 64.0)
LIMITS = {"fp64": {"initial": 1.0e-12, "mass": 1.0e-8}}
FIELD_ATOL = 1.0e-10
FIELD_RTOL = 1.0e-10


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def full_field_files(directory: Path) -> list[str]:
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*")
                  if path.name.lower().startswith(("plt", "chk", "checkpoint"))
                  or path.suffix.lower() in (".h5", ".hdf5", ".bp"))


def numbers(fields: dict[str, str], names: tuple[str, ...]) -> dict[str, float]:
    result = {name: float(fields[name]) for name in names}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("TGV diagnostic has a non-finite metric")
    return result


def parse_metric(log: str, n: int, step: int) -> dict:
    rows = []
    for match in METRICS.finditer(log):
        fields = dict(word.split("=", 1) for word in match.group(1).split()
                      if "=" in word)
        values = numbers(fields, ("step", "time", "cells", "mean_rho",
                                  "mean_kinetic", "init_linf", "nonfinite"))
        rows.append(values)
    physical_time = 64.0 * step / n
    if len(rows) != 1:
        raise ValueError(f"expected one final TGV_METRICS row, found {len(rows)}")
    row = rows[0]
    if (row["step"] != step or not math.isclose(row["time"], physical_time,
                                              rel_tol=0.0, abs_tol=1.0e-12) or
        row["cells"] != n**3 or row["nonfinite"] not in (0.0, 1.0) or
        row["mean_rho"] <= 0.0 or row["mean_kinetic"] <= 0.0 or
        row["init_linf"] < 0.0):
        raise ValueError(f"invalid TGV metric at grid {n}, time {physical_time}")
    return row


def parse_fields(log: str) -> dict[str, dict]:
    fields = {}
    matches = FIELDS.findall(log)
    if not matches:
        raise ValueError("missing FIELD_SUMMARY diagnostic")
    for level, component, total, norm2, minimum, maximum, hash0, hash1 in matches:
        if level != "0" or int(component) not in EXPECTED_COMPONENTS or \
           component in fields:
            raise ValueError("unexpected or duplicate FIELD_SUMMARY component")
        values = [float(value) for value in (total, norm2, minimum, maximum)]
        if not all(math.isfinite(value) for value in values) or \
           values[1] < 0.0 or values[2] > values[3]:
            raise ValueError("invalid FIELD_SUMMARY value")
        fields[component] = dict(zip(("sum", "norm2", "min", "max"), values))
        fields[component].update(hash0=int(hash0), hash1=int(hash1))
    if {int(component) for component in fields} != EXPECTED_COMPONENTS:
        raise ValueError(f"expected 23 FIELD_SUMMARY components, found {len(fields)}")
    if fields["0"]["min"] <= 0.0 or \
       any(fields[str(component)]["min"] <= 0.0 for component in range(6, 25)):
        raise ValueError("nonpositive density or distribution function")
    return fields


def physics_checks(runs: dict[str, dict], limits: dict) -> dict[str, bool]:
    checks = {}
    for n in (64, 128):
        rows = {time: runs[str(n)][str(int(time))]["metric"]
                for time in CHECKPOINTS}
        initial = rows[0.0]
        energy = [rows[time]["mean_kinetic"] for time in CHECKPOINTS]
        checks[f"initial_{n}"] = (initial["init_linf"] <= limits["initial"] and
                                  abs(initial["mean_rho"] - 1.0) <= limits["initial"])
        checks[f"mass_{n}"] = all(
            abs(rows[t]["mean_rho"] - initial["mean_rho"]) /
            initial["mean_rho"] <= limits["mass"] for t in (32.0, 64.0))
        checks[f"decay_{n}"] = energy[0] > energy[1] > energy[2] > 0.0
    for physical_time in (32, 64):
        coarse = runs["64"][str(physical_time)]["metric"]["mean_kinetic"]
        fine = runs["128"][str(physical_time)]["metric"]["mean_kinetic"]
        checks[f"two_grid_{physical_time}"] = abs(coarse - fine) / fine <= 0.05
    checks["finite"] = all(
        case["metric"]["nonfinite"] == 0.0 for grid in runs.values()
        for case in grid.values())
    return checks


def reference_checks(runs: dict[str, dict]) -> dict[str, dict]:
    with (HERE / "reference_physics.csv").open(newline="") as source:
        reference = {(row["grid"], str(int(float(row["time"])))): row
                     for row in csv.DictReader(source)}
    checks = {}
    for n in (64, 128):
        for physical_time in (0, 32, 64):
            actual = runs[str(n)][str(physical_time)]["metric"]
            expected = reference[str(n), str(physical_time)]
            rho = float(expected["mean_rho"])
            energy = float(expected["mean_kinetic"])
            checks[f"{n}:{physical_time}"] = {
                "mean_rho_abs_error": abs(actual["mean_rho"] - rho),
                "mean_kinetic_rel_error": abs(actual["mean_kinetic"] - energy) / energy,
                "passed": abs(actual["mean_rho"] - rho) <= 1.0e-10 and
                          abs(actual["mean_kinetic"] - energy) / energy <= 1.0e-8,
            }
    return checks


def field_reference_checks(runs: dict[str, dict]) -> dict:
    """Compare all 23 compact components with frozen P1 FP64 results."""
    path = HERE / "reference_p1_fp64.json"
    reference = json.loads(path.read_text())["checkpoints"]
    worst = {"ratio": 0.0}
    passed = True
    for n in (64, 128):
        for physical_time in (0, 32, 64):
            expected = reference[str(n)][str(physical_time)]["fields"]
            actual = runs[str(n)][str(physical_time)]["fields"]
            if expected.keys() != actual.keys():
                raise ValueError("P1 reference and current field components differ")
            for component, old_field in expected.items():
                for statistic in ("sum", "norm2", "min", "max"):
                    old = old_field[statistic]
                    new = actual[component][statistic]
                    if statistic == "sum":
                        old /= n**3
                        new /= n**3
                    elif statistic == "norm2":
                        old /= math.sqrt(n**3)
                        new /= math.sqrt(n**3)
                    ratio = abs(old - new) / (FIELD_ATOL + FIELD_RTOL *
                                              max(abs(old), abs(new)))
                    if ratio > worst["ratio"]:
                        worst = {"ratio": ratio, "grid": n,
                                 "time": physical_time,
                                 "component": component,
                                 "statistic": statistic,
                                 "reference": old, "current": new}
                    passed &= ratio <= 1.0
    return {"passed": passed, "worst_field": worst,
            "reference": str(path), "reference_sha256": sha256(path)}



def run_case(binary: Path, inputs: Path, n: int, step: int, real_bytes: int,
             directory: Path, extra_options: list[str],
             gpu_index: int = 0) -> dict:
    directory.mkdir(parents=True)
    command = [str(binary), str(inputs), f"max_step={step}", *extra_options]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    binary_hash = sha256(binary)
    input_hash = sha256(inputs)
    start = time.monotonic()
    with (directory / "run.log").open("w") as output:
        code = subprocess.run(command, cwd=directory, env=env, stdout=output,
                              stderr=subprocess.STDOUT).returncode
    elapsed = time.monotonic() - start
    log = (directory / "run.log").read_text(errors="replace")
    result = {"binary": str(binary), "binary_sha256": binary_hash,
              "input": str(inputs), "input_sha256": input_hash,
              "command": command, "returncode": code,
              "log": str((directory / "run.log").resolve()),
              "log_sha256": sha256(directory / "run.log"),
              "elapsed_seconds": elapsed,
              "full_field_files": full_field_files(directory)}
    completed = (step == 0 or
                 re.search(rf"^LBM STEP {step} ends", log, re.M))
    if (code or result["full_field_files"] or
        sha256(binary) != binary_hash or sha256(inputs) != input_hash or
        not completed or
        "finalized" not in log):
        result["status"] = "failed"
        result["reason"] = "process, final step, or no-full-field requirement failed"
        return result
    try:
        precision = PRECISION.findall(log)
        if len(precision) != 1:
            raise ValueError("missing TGV_PRECISION diagnostic")
        result["real_bytes"] = int(precision[0])
        if result["real_bytes"] != real_bytes:
            raise ValueError(f"expected {real_bytes}-byte Real, got "
                             f"{result['real_bytes']}-byte Real")
        result["metric"] = parse_metric(log, n, step)
        result["fields"] = parse_fields(log)
    except (KeyError, ValueError) as error:
        result["status"] = "failed"
        result["reason"] = str(error)
        return result
    result["status"] = "passed"
    return result
