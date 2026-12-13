"""Trace the two 2:1 substeps for the planar CF04 shear case."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from CF01_05_interface import RATE, WRAPPER, gpu_map_for_ranks

CASES = [(v, 0) for v in (0.03, 0.06, 1 / 12, 0.12, 1 / 6)] + [(0.06, 0.04)]
# D3Q19 in solver order. Only the ten links crossing x=40 enter the budget.
PLUS = (1, 7, 9, 11, 13)
MINUS = (2, 8, 10, 12, 14)
CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0)
CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1)
CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1)
MOMENTS = ((1,) * 19, CX, CY, CZ)


def read_trace(path):
    runs = {case: {} for case in CASES}
    for line in path.read_text().splitlines():
        if not line.startswith("CF_STRESS "):
            continue
        _, nu, speed, mode, step, index, tau, *values = line.split()
        case = float(nu), float(speed)
        key = mode, int(step), int(index)
        row = tuple(map(float, values))
        expected = 0.5 + 3 * case[0] * (1 if mode == "C" else 2)
        if (
            case not in runs
            or key in runs[case]
            or len(row) != 57
            or not math.isclose(float(tau), expected, abs_tol=1e-13)
        ):
            raise ValueError(f"Invalid trace {case} {key}")
        if not all(math.isfinite(x) and x > 0 for x in row):
            raise ValueError(f"Invalid population {case} {key}")
        pre, eq, post = row[:19], row[19:38], row[38:]
        if (
            max(abs(f - (a - (a - b) / expected)) for a, b, f in zip(pre, eq, post))
            > 1e-14
        ):
            raise ValueError("BGK decomposition mismatch")
        runs[case][key] = pre, eq, post
    keys = {
        (mode, t, i)
        for mode, start in (("C", 38), ("F", 80), ("U", 79))
        for i in (start, start + 1)
        for t in (range(19, 35) if mode == "C" else range(38, 69))
    }
    for case, data in runs.items():
        if set(data) != keys:
            raise ValueError(f"Incomplete stress trace {case}")
    return runs


def tangential(values):
    return values[7] - values[9]


def stress(cell, tau, nu):
    pre, eq, _ = cell
    return (
        -(1 - 0.5 / tau)
        * sum(CX[q] * CY[q] * (pre[q] - eq[q]) for q in PLUS + MINUS)
        / (nu * RATE)
    )


def analyze(data, nu, speed):
    tau_c, tau_f = 0.5 + 3 * nu, 0.5 + 6 * nu
    phases = [[], []]
    residuals = {q: [] for q in PLUS + MINUS}
    balances = []
    paired = []
    reconstruction = []
    for t in range(19, 34):
        donor = data["C", t, 39]
        restricted = data["C", t + 1, 39][0]
        incoming = []
        outgoing = []
        reference = []
        for phase in range(2):
            k = 2 * t + phase
            fine = data["F", k + 1, 80]
            uniform = data["U", k, 79]
            incoming.append(fine[0])
            outgoing.append(data["F", k, 80][2])
            reference.append((uniform[2], data["U", k, 80][2]))

            # Planar shear is tangentially uniform. Chen has no normal
            # difference on this shell, so both substeps see the same donor.
            eq, post = donor[1], donor[2]
            reconstruction.extend(abs(post[q] - fine[0][q]) for q in PLUS)
            scale = RATE / 6
            eq_delta = (tangential(eq) - tangential(uniform[1])) / scale
            donor_neq = (tangential(post) - tangential(eq)) / scale
            uniform_neq = (tangential(uniform[2]) - tangential(uniform[1])) / scale
            actual = (tangential(fine[0]) - tangential(uniform[2])) / scale
            phases[phase].append(
                dict(
                    eq_delta=eq_delta,
                    donor_neq=donor_neq,
                    reference_neq=uniform_neq,
                    neq_delta=donor_neq - uniform_neq,
                    incoming_delta=actual,
                    fine_stress=stress(fine, tau_f, nu),
                    fine_interval_stress=(
                        stress(fine, tau_f, nu)
                        + stress(data["F", k + 1, 81], tau_f, nu)
                    )
                    / 2,
                    uniform_stress=stress(data["U", k + 1, 80], tau_f, nu),
                )
            )
        paired.append(
            (phases[0][-1]["incoming_delta"] + phases[1][-1]["incoming_delta"]) / 2
        )
        # Per unit area and coarse dt. Transversely invariant at the probe.
        for q in PLUS + MINUS:
            coarse = donor[2][q] if q in PLUS else restricted[q]
            side = incoming if q in PLUS else outgoing
            residuals[q].append(CX[q] * (coarse - (side[0][q] + side[1][q]) / 2))
        balances.append(
            [sum(m[q] * residuals[q][-1] for q in PLUS + MINUS) for m in MOMENTS]
        )
        for phase in (0, 1):
            a, b = reference[phase]
            phases[phase][-1]["flux_delta"] = sum(
                CX[q]
                * CY[q]
                * (
                    (incoming[phase][q] - a[q])
                    if q in PLUS
                    else (outgoing[phase][q] - b[q])
                )
                for q in PLUS + MINUS
            ) / (nu * RATE)

    def summarize(rows):
        return {key: mean(r[key] for r in rows) for key in rows[0]}

    half, full = map(summarize, phases)
    budget = [max(map(abs, col)) for col in zip(*balances)]
    if max(budget) > 1e-8 or max(reconstruction) > 1e-8:
        raise ValueError(f"Transfer closure failed {nu}, {speed}")
    return dict(
        nu=nu,
        speed=speed,
        tau_c=tau_c,
        tau_f=tau_f,
        half=half,
        full=full,
        stress_pair_mean=(half["fine_stress"] + full["fine_stress"]) / 2,
        stress_cf04=full["fine_interval_stress"],
        interval_pair_mean=(half["fine_interval_stress"] + full["fine_interval_stress"])
        / 2,
        coarse_stress=mean(stress(data["C", t, 39], tau_c, nu) for t in range(20, 35)),
        paired_delta=mean(paired),
        max_abs_paired_delta=max(map(abs, paired)),
        flux_pair_delta=(half["flux_delta"] + full["flux_delta"]) / 2,
        max_reconstruction_error=max(reconstruction),
        max_balance=budget,
        min_full_minus_half=min(
            b["fine_stress"] - a["fine_stress"] for a, b in zip(*phases)
        ),
        cumulative_balance=[math.fsum(col) for col in zip(*balances)],
        direction_sum={str(q): math.fsum(values) for q, values in residuals.items()},
        direction_max={
            str(q): max(map(abs, values)) for q, values in residuals.items()
        },
    )


def summarize(root, ranks):
    runs = read_trace(root / "stress1.log")
    for n in ranks:
        if n != 1 and read_trace(root / f"stress{n}.log") != runs:
            raise ValueError(f"Trace mismatch for {n} ranks")
    results = [analyze(values, *case) for case, values in runs.items()]
    # Frozen CF14 Chen reference, independent wide-snapshot implementation.
    baseline = {0: 1.0021596458283453, 0.04: 0.9910595193550701}
    for row in results:
        if row["nu"] == 0.06:
            row["cf04_difference"] = row["stress_cf04"] - baseline[row["speed"]]
            if abs(row["cf04_difference"]) > 1e-9:
                raise ValueError("Failed to reproduce the CF04 synchronized stress")
    return dict(
        ranks=ranks, records_per_run=sum(map(len, runs.values())), cases=results
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, help="Omit to analyze saved logs.")
    parser.add_argument(
        "--ranks", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4]
    )
    args = parser.parse_args()
    root = args.root.resolve()
    ranks = sorted(set(args.ranks))
    if 1 not in ranks:
        parser.error("Rank count 1 is required")
    if args.binary:
        binary = args.binary.resolve(strict=True)
        env = os.environ.copy()
        try:
            gpu_map = gpu_map_for_ranks(env.get("LBM_GPU_MAP", "0,1,2,3"), max(ranks))
        except ValueError as error:
            parser.error(str(error))
        env["LBM_GPU_MAP"] = gpu_map
        root.mkdir(parents=True, exist_ok=False)
        metadata = dict(
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            gpu_map=gpu_map,
            ranks=ranks,
        )
        (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for count in ranks:
            command = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(count),
                sys.executable,
                "-B",
                str(WRAPPER),
                str(binary),
                "amrex.the_arena_init_size=0",
            ]
            with (root / f"stress{count}.log").open("w") as log:
                subprocess.run(
                    command,
                    env=env,
                    cwd=root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    result = summarize(root, ranks)
    (root / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(root / "result.json")


if __name__ == "__main__":
    main()
