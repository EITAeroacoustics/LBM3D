"""Audit physical states, impulse ledgers and startup loads without changing the run."""

import argparse
import json
import math
import hashlib
from pathlib import Path

import numpy as np


def audit(path, speed, steps, *, sponge=False):
    lines = path.read_text().splitlines()

    def records(tag):
        return [
            dict(part.split("=", 1) for part in line.split()[1:])
            for line in lines
            if line.startswith(tag + " ")
        ]

    if "REFINED_SURFEL_PASS" not in lines:
        raise ValueError(f"{path} did not finish")
    states = records("WALL_STATE")
    ledgers = records("REFINED_SURFEL_LEDGER")
    loads = records("REFINED_SURFEL_LOAD")
    for level in range(4):
        series = [s for s in states if int(s["level"]) == level]
        if [int(s["step"]) for s in series] != list(range((steps << level) + 1)):
            raise ValueError(f"Incomplete subcycle trace for {path}, level {level}")
        if len({int(s["cells"]) for s in series}) != 1:
            raise ValueError("Level cell count changed")
    if sponge and ledgers:
        raise ValueError(
            "Recheck the sponge source term before interpreting this ledger"
        )
    for series in [loads] if sponge else [ledgers, loads]:
        if [int(s["step"]) for s in series] != list(range(1, steps + 1)):
            raise ValueError(f"Missing ledger or force at {path}")
    extrema = np.array(
        [[s["max_ma"], s["min_f"], s["min_rho"]] for s in states], dtype=float
    )
    if not np.isfinite(extrema).all() or (extrema[:, 0] < 0).any():
        raise ValueError(f"Invalid state extrema in {path}")
    ma = extrema[:, 0]
    min_f, min_rho = extrema[:, 1:].min(axis=0)
    peak = states[int(ma.argmax())]
    fraction = None
    if not sponge:
        residual = np.array(
            [
                [
                    float(x)
                    for x in (s["mass_residual"] + "," + s["momentum_residual"]).split(
                        ","
                    )
                ]
                for s in ledgers
            ]
        )
        mass = np.array([float(s["fluid_mass"]) for s in ledgers])
        if (
            residual.shape != (steps, 4)
            or not np.isfinite(residual).all()
            or not np.isfinite(mass).all()
            or (mass <= 0).any()
        ):
            raise ValueError(f"Invalid impulse ledger in {path}")
        fraction = np.abs(residual / mass[:, None]).max()
    force = np.array([list(map(float, s["force"].split(","))) for s in loads])
    cd = force[:, 0] / (0.5 * speed**2 * math.pi * 6**2) if speed else None
    valid = min_f > 0 and min_rho > 0 and ma.max() < 0.3
    if force.shape != (steps, 3) or not np.isfinite(force).all():
        raise ValueError(f"Invalid force in {path}")
    return {
        "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "coarse_steps": steps,
        "levels_sampled": len(states),
        "max_ma": float(ma.max()),
        "level": int(peak["level"]),
        "level_step": int(peak["step"]),
        "over_limit_level_steps": int((ma >= 0.3).sum()),
        "min_f": min_f,
        "min_rho": min_rho,
        "max_relative_residual": None if sponge else float(fraction),
        "state_pass": bool(valid),
        "cd_second_half": float(cd[steps // 2 :].mean()) if cd is not None else None,
        "state_and_ledger_pass": None if sponge else bool(valid and fraction <= 1e-9),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--diameter", type=int, choices=[48, 72, 96], default=48)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--prefix", default="ab")
    args = parser.parse_args()
    speed = 0.05 if args.slow else 0.1
    steps = round(args.diameter / (8 * speed))
    result = {}
    for path in sorted(args.case.glob(f"{args.prefix}-*.log")):
        result[path.stem] = audit(path, speed, steps)
    if not result:
        raise ValueError("No observations found")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
