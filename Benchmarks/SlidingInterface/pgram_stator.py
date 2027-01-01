"""Exercise AA slot ownership and split stator/rotor transport on two GPUs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .parallel import _devices, _launch
from .run import _sha256


def routes(log, ranks):
    rows = [
        line.split()[1:]
        for line in log.splitlines()
        if line.startswith("PG_STATOR_ROUTES ")
    ]
    expected = [
        [
            ranks,
            idle,
            2 if idle else 27,
            9792,
            5720,
            11112 if ranks == 2 and not idle else 0,
            434720,
            first,
        ]
        for idle in (0, 1)
        for first in (0, 1)
    ]
    if [list(map(int, row)) for row in rows] != expected:
        raise ValueError("Unexpected AA addresses, ownership or coverage")
    return expected


def snapshot(path, cells):
    data = np.fromfile(path, dtype=np.float64)
    if data.size != cells * 26 or path.stat().st_size != data.nbytes:
        raise ValueError(f"Truncated or extended snapshot {path}")
    data = data.reshape(cells, 26)
    keys = data[:, 0]
    if (
        not np.isfinite(data).all()
        or not np.all(keys == np.floor(keys))
        or keys[0] < 0
        or keys[-1] >= 32**3
        or not np.all(np.diff(keys) > 0)
        or not np.any(data[:, 20:])
    ):
        raise ValueError(f"Invalid addresses, populations or stress in {path}")
    return data


def compare(work, shape, steps, pulse, reference=None):
    counts = (26888, 8504) if shape == 1 else (23360, 11616)
    ticks = {t for t in (1, 2, 3, 4, 78, 79, 80, steps) if t <= steps}
    files = {f"side-{s}-{t}.bin" for s in (0, 1) for t in ticks}
    for ranks in (1, 2):
        folder = work / str(ranks)
        text = (folder / "lbm3d_pgram_stator.log").read_text()
        rows = [
            line.split()[1:]
            for line in text.splitlines()
            if line.startswith("PG_DOMAINS ")
        ]
        if [list(map(int, row)) for row in rows] != [
            [ranks, shape, steps, pulse, *counts]
        ]:
            raise ValueError(f"Incomplete stator or rotor in {folder}")
        if {p.name for p in folder.glob("*.bin")} != files:
            raise ValueError(f"Unexpected snapshot set in {folder}")
    checks = {}
    for name in sorted(files):
        side = int(name.split("-")[1])
        a, b = (work / str(n) / name for n in (1, 2))
        data = snapshot(a, counts[side])
        digest = _sha256(a)
        if _sha256(b) != digest:
            raise ValueError(f"Single and split states differ in {name}")
        entry = {"sha256": digest, "cells": len(data)}
        if pulse and side == 2 - pulse:
            base = snapshot(reference / "1" / name, counts[side])
            if not np.array_equal(base[:, 0], data[:, 0]):
                raise ValueError("Pulse changed native addresses")
            # Density and lattice velocity components are O(1) or smaller.
            delta = float(np.abs(base[:, 1:20] - data[:, 1:20]).max())
            if delta <= 64 * np.finfo(float).eps:
                raise ValueError(f"No cross-interface response in {name}")
            entry["response"] = delta
        checks[name] = entry
    return checks


def run(build, output, steps=81):
    if not 2 <= steps <= 96:
        raise ValueError("Expected 2 to 96 stator steps")
    exe = (build / "lbm3d_pgram_stator").resolve(strict=True)
    devices = _devices()
    output.mkdir(parents=True, exist_ok=False)
    result = {"executable": _sha256(exe), "steps": steps}
    for ranks in (1, 2):
        work = output / f"routes-{ranks}"
        work.mkdir()
        _, log = _launch(work, devices, ranks, exe, ["pg.routes=1"], 180)
        result[work.name] = routes(log, ranks)
    for shape, pulse in ((1, 0), (2, 0), (2, 1), (2, 2)):
        work = output / f"shape-{shape}-pulse-{pulse}"
        count = 2 if pulse else steps
        for ranks in (1, 2):
            folder = work / str(ranks)
            folder.mkdir(parents=True)
            _launch(
                folder,
                devices,
                ranks,
                exe,
                [f"pg.domains={count}", f"pg.shape={shape}", f"pg.pulse={pulse}"],
                240,
            )
        result[work.name] = compare(
            work, shape, count, pulse, output / "shape-2-pulse-0"
        )
    if _sha256(exe) != result["executable"]:
        raise ValueError("Executable changed during comparison")
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    # These snapshots exist only to compare both configurations. Leave all
    # files on failure. Remove only the exact files verified in this run.
    for key, group in result.items():
        if key.startswith("shape-"):
            for name, record in group.items():
                for n in (1, 2):
                    p = output / key / str(n) / name
                    if _sha256(p) != record["sha256"]:
                        raise ValueError(f"Snapshot changed during comparison: {p}")
                    p.unlink()
    print(f"Verified AA routes, split domains and two-way response in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=81)
    run(**vars(parser.parse_args()))
