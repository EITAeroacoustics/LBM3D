"""Pgram MPI launch helpers and archived SI partition checks."""

import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import os
import re
import sys

import numpy as np

from Benchmarks.TGV3D import rank_gpu
from .run import (
    check_ring_filter,
    check_surface,
)


def _planes(folder, steps, nx, probes=None, *, captures=None, first=0):
    files = {}
    for step in (1, 2, steps - 1, steps) if captures is None else captures:
        for x in range(nx):
            name = f"arrival-{step}-{x}.bin"
            path = folder / name
            # Each file has one valid physical owner per (y,z,q).
            values = np.fromfile(path, dtype=np.float64)
            if (
                values.size != 96 * 96 * 19
                or not np.isfinite(values).all()
                or not (values > 0).all()
            ):
                raise ValueError(f"{path}: invalid physical plane")
            if probes is not None:
                # Recover the six stator pressures independently from the
                # physical AA populations, including x=2 on the opposite rank.
                for port, (i, j, k) in enumerate(
                    (
                        (24, 80, 48),
                        (24, 15, 48),
                        (24, 48, 80),
                        (24, 48, 15),
                        (45, 48, 48),
                        (2, 48, 48),
                    )
                ):
                    if i == x:
                        p = (values.reshape(96, 96, 19)[k, j].sum() - 1) / 3
                        if abs(p - probes[step - first, port]) > 4e-15:
                            raise ValueError(
                                f"{path}: inconsistent pressure at port {port}"
                            )
            files[name] = hashlib.sha256(values).hexdigest()
    # SI02 has an axial density gradient. D24 has an undisturbed far field.
    if probes is None and len(set(files.values())) != len(files):
        raise ValueError("Unexpected identical planes in x-dependent fixture")
    return files


def _inventory(shape, ranks):
    # Count physical receivers directly from the analytic volume, without
    # using the C++ cut table, quadrant sharing or its overlap rows.
    x = np.arange(48)[:, None, None] - 23.5
    a = (np.arange(96) - 47.5) ** 2
    rr = a[:, None] + a[None, :]
    limit2 = {
        1: 324 - x**2,
        2: 324,
        3: (18 + x / 8) ** 2,
        4: (324 - x**2) * (9 / 8) ** 2,
        5: ((18 - x) / 2) ** 2,
    }[shape]
    inside = (abs(x) < 18) & (rr < limit2)
    boundary = np.zeros_like(inside)
    width = 48 // ranks
    owner = np.arange(48) // width
    cuts = np.zeros(48, dtype=int)
    seam = np.zeros_like(cuts)
    for delta in product((-1, 0, 1), repeat=3):
        if sum(map(abs, delta)) not in (1, 2):
            continue
        cross = inside != np.roll(inside, delta, axis=(0, 1, 2))
        boundary |= cross
        count = cross.sum(axis=(1, 2))
        cuts += count
        seam += count * (owner != np.roll(owner, delta[0]))
    return {
        lo: (
            seam[lo : lo + width].sum(),
            cuts[lo : lo + width].sum(),
            boundary.sum(),
            (boundary * rr).sum(),
        )
        for lo in range(0, 48, width)
    }


def _sphere_data(path, steps, *, first=0):
    from .qualification import trace

    probes = trace(path, steps, 6, first=first)
    times = [
        i for i in range(first + 1, steps + 1) if i <= 2 or i % 16 == 0 or i == steps
    ]
    loads = np.array(
        [
            list(map(float, line.split()[1:]))
            for line in path.read_text().splitlines()
            if line.startswith("SI_WALL ")
        ]
    )
    if (
        loads.shape != (2 * len(times), 7)
        or not np.isfinite(loads).all()
        or not np.array_equal(loads[:, :2], list(product(times, (0, 1))))
        or np.any(loads[::2, 2:])
        or np.any(loads[:, -1])
        or not np.any(loads[1::2, 3])
        or not np.any(loads[1::2, 5])
    ):
        raise ValueError(f"{path}: missing or invalid rotating sphere loads")
    return probes, loads


def _check_closed(
    text,
    ranks,
    steps,
    spin,
    shape,
    surface,
    sphere=False,
    *,
    first=0,
    ring_filter=False,
):
    def records(tag, count):
        rows = [
            list(map(float, line.split()[1:]))
            for line in text.splitlines()
            if line.startswith(tag + " ")
        ]
        if len(rows) != ranks or any(
            len(r) != count or not np.isfinite(r).all() for r in rows
        ):
            raise ValueError(f"Invalid {tag} on {ranks} ranks")
        return rows

    case, inflow = (6, 0.04) if sphere else (2, 0)
    if (
        records("SI_CONFIG", 10)
        != [[case, steps, spin, 1, 0, 1, 0, 18, shape, inflow]] * ranks
    ):
        raise ValueError("Wrong rotating slab configuration")
    if records("SI_SURFACE_FIT", 2) != [[20, 13]] * ranks:
        raise ValueError("Wrong spatial support")
    markers = records("SI_SURFACE", 5)
    complete = records("SI_COMPLETE", 6)
    for row in markers:
        check_surface([row], surface, 4 * row[1])
    if sorted(4 * r[1] for r in markers) != sorted(r[3] for r in complete) or any(
        r[:3] != [case, steps, spin] or r[4] <= 0 for r in complete
    ):
        raise ValueError("Missing closed-surface completion")
    slab = records("SI_SLAB", 8)
    width = 48 // ranks
    depth = slab[0][2]
    if (
        depth != int(depth)
        or not 1 <= depth <= width // 2
        or (depth == 1) != (ranks == 1)
    ):
        raise ValueError("Invalid old-moment halo")
    expected = _inventory(shape, ranks)
    for lo, w, h, remote, seam, total, cells, inertia in slab:
        if (
            (w, h) != (width, depth)
            or remote < 0
            or (remote > 0) != (ranks > 1)
            or (seam, total, cells, inertia) != expected.pop(lo, None)
        ):
            raise ValueError("Wrong closed-surface topology or ownership")
    budget = records("SI_CUMULATIVE", 6)
    if any(r != budget[0] or not 0 <= r[-1] <= 1 for r in budget):
        raise ValueError("Invalid post-storage balance")
    raw = records("SI_RAW", 5)
    stored = records("SI_STORED", 5)
    peaks = [a + b + [c[-1]] for a, b, c in zip(raw, stored, complete)]
    if any(r != peaks[0] or min(r) < 0 for r in peaks):
        raise ValueError("Invalid distributed SI peaks")
    if steps >= 30 and first == 0:
        radius = 26 if shape in (3, 4) else 23
        field = (width + (depth if ranks == 2 else 0)) * 96 * 96 * 32
        sent = depth * (2 * radius) ** 2 * 32 if ranks == 2 else 0
        for r in records("SI_COST", 8):
            if r[1] != 20 or r[6] != field or r[7] != sent:
                raise ValueError("Wrong old-moment allocation or halo volume")
    result = dict(ownership=slab, balance=budget[0], plan=markers, peaks=peaks[0])
    if ring_filter or "SI_RING_FILTER" in text:
        rows = records("SI_RING_FILTER", 8)
        check_ring_filter(rows, ring_filter, [c[3] for c in complete])
        result["SI_RING_FILTER"] = rows
    return result


def _devices():
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        len(set(devices)) != 2
        or len(devices) != 2
        or not all(d.isdigit() for d in devices)
    ):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to two distinct allocated indices")
    return rank_gpu.selected_devices(os.environ, 2)


def _launch(work, devices, ranks, exe, args, timeout):
    mask = ",".join(devices[:ranks])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=mask, LBM_GPU_MAP=mask)
    command = [
        "mpiexec",
        "--bind-to",
        "none",
        "-n",
        str(ranks),
        sys.executable,
        "-B",
        str(Path(rank_gpu.__file__).resolve()),
        "--bind-local-core",
        str(exe),
        "amrex.the_arena_init_size=134217728",
        *args,
    ]
    path = work / (exe.name + ".log")
    with path.open("x") as stream:
        print(json.dumps(command), file=stream, flush=True)
        subprocess.run(
            command,
            env=env,
            cwd=work,
            check=True,
            timeout=timeout,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    text = path.read_text()
    rank_gpu.checked_affinity(text, ranks)
    if not re.search(rf"MPI initialized with {ranks} MPI processes", text):
        raise ValueError(f"{path}: wrong process count")
    return path, text


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
