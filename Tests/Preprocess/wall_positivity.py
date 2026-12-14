"""Compare full path checks with a second process that releases the paths."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from shear_replay import check


def compare(binary, shape, n, shift, steps, speed, gain=1, *, storage=False):
    args = (binary, shape, n, shift, steps, True, speed)
    audit = check(*args, storage=storage, gain=gain)
    compact = check(*args, storage=storage, gain=gain, compact=True)
    rows = audit["runs"]
    for i, row in enumerate(rows):
        full, fast = audit["states"][i], compact[i]
        if any(
            full[key] != fast[key]
            for key in (
                "step",
                "hash",
                "min_cell",
                "scale",
                "target_loss",
                "min_readback",
                "quantization",
            )
        ):
            raise AssertionError((full, fast))
        if not (
            full["min_readback"] > 0
            and (not storage or full["min_readback"] < 1)
            and row["base_bound"] > 0
            and row["guard_rows"] > 0
            and row["guard_bytes"] > 0
            and (row["chains"] > 0) == (row["repeated"] > 0)
            and (row["limited_groups"] > 0) == (row["scale"] < 1)
            and (row["target_loss"] > 0) == (row["scale"] < 1)
        ):
            raise AssertionError(row)
        if gain == 1 and (
            row["scale"] != 1 or row["slope_guards"] or row["raw_min"] <= 0
        ):
            raise AssertionError(row)
    if gain > 1 and not (rows[0]["raw_min"] < 0 and rows[0]["scale"] < 1):
        raise AssertionError(rows[0])
    if gain == 5000 and not (
        any(r["limited_multi"] for r in rows)
        and any(r["spin_factor"] < 1 for r in rows)
        and any(r["slope_guards"] for r in rows)
    ):
        raise AssertionError(rows)
    static = (
        "paths",
        "repeated",
        "guard_rows",
        "singles",
        "chains",
        "chain_hits",
        "guard_bytes",
        "receivers",
    )
    if any(len({r[key] for r in rows}) != 1 for key in static):
        raise AssertionError("plan changed during replay")
    maxima = (
        "drift",
        "momentum_error",
        "residual",
        "route_error",
        "angular_error",
        "odd_error",
        "endpoint_error",
        "restored_error",
        "target_loss",
        "limited_multi",
        "limited_groups",
        "spin_risks",
        "slope_guards",
    )
    minima = ("raw_min", "base_bound", "min_f", "min_cell", "scale", "spin_factor")
    return dict(
        shape=shape,
        subdivisions=n,
        shift=shift,
        steps=steps,
        speed=speed,
        gain=gain,
        storage=storage,
        min_readback=min(r["min_readback"] for r in compact) if storage else None,
        quantization=max(r["quantization"] for r in compact),
        worst_excess=max(r["worst_excess"] for r in audit["states"]),
        excess_groups=sum(r["excess_groups"] for r in audit["states"]),
        plan={k: int(rows[0][k]) for k in static},
        maxima={k: max(r[k] for r in rows) for k in maxima},
        minima={k: min(r[k] for r in rows) for k in minima},
        scan_us=median(r["scan_us"] for r in rows),
        guard_us=median(r["guard_us"] for r in rows),
        compact_guard_us=median(r["guard_us"] for r in compact),
        compact_momentum_error=max(r["momentum_error"] for r in compact),
        hashes=[format(r["hash"], "016x") for r in compact],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--storage", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    cases = [
        compare(binary, s, n, shift, 5, 0.003, storage=args.storage)
        for s, shift in (("sphere", 0), ("sphere", 0.17), ("corner", 0))
        for n in (1, 2, 4)
    ]
    cases.extend(
        compare(binary, s, 4, 0, 50, 0.03, storage=args.storage)
        for s in ("corner", "sphere")
    )
    cases.extend(
        compare(binary, "corner", 4, 0, 2, 0.03, gain, storage=args.storage)
        for gain in (1000, 5000)
    )
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                cases=cases,
            ),
            allow_nan=False,
            indent=2,
        )
    )
