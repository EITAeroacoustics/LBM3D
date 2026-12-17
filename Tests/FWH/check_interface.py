"""Interface-only spatial response and actual AA gather/MPI microbenchmark."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_eitfwh import run
from check_geometry import BASE, check, surface
from check_sampling import WRAPPER

NAMES = ("B", "WLS8", "WLS12", "WLS16")
CORNERS = np.array(list(product((0, 1), repeat=3)))
OFFSETS = np.array(list(product(range(-2, 3), repeat=3)))
WAVES = (6, 8, 12, 16, 24, 32, 48, 64)
DIRECTIONS = np.array(
    [d for d in product((-1, 0, 1), repeat=3) if d > (0, 0, 0)], float
)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


def prepare(folder, pre):
    base = (
        BASE.replace("32 32 32", "64 64 64")
        + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 4 4 4\n"
    )
    amr = (
        base
        + """refinement.mode = regions
refinement.core.level = 1
refinement.core.lower_corner = 16 16 16
refinement.core.upper_corner = 48 48 48
"""
    )
    geo = base + surface(
        "plane",
        "box",
        lower_corner="16 16 16",
        upper_corner="48 48 48",
        cut_scale="half_cell",
    )
    for i, r in enumerate((16.21, 19.37, 22.85, 27.56)):
        geo += surface(
            f"ball{i}",
            "sphere",
            center="32.06 31.93 32.02",
            radius=r,
            cut_scale="half_cell",
        )
    for name, config in (("amr", amr), ("geo", geo)):
        (folder / name).write_text(config.replace("unused", name + "_pkg"))
        run(folder, "mpirun", "--bind-to", "none", "-np", 1, pre, "--config", name)


def fine(x):
    return np.all((x >= 16) & (x < 48), axis=-1)


def key(indices, level):
    return (
        (np.asarray(level, dtype=int) << 21)
        + (indices[..., 0] << 14)
        + (indices[..., 1] << 7)
        + indices[..., 2]
    )


def centers(keys):
    indices = np.stack([(keys >> shift) & 127 for shift in (14, 7, 0)], axis=-1)
    return (indices + 0.5) / (1 + (keys >> 21))[..., None]


def stencil(x):
    # At a fine-side centroid test the fine stencil before falling back.
    lev = fine(x).astype(int)
    idx = x * (1 + lev[:, None]) - 0.5
    idx = np.where(abs(idx - np.rint(idx)) < 2e-13, np.rint(idx), idx)
    lo = np.floor(idx).astype(int)
    f = idx - lo
    valid = fine((lo[:, None] + CORNERS + 0.5) / (1 + lev[:, None, None]))
    nonzero = np.all((CORNERS == 0) | (f[:, None] > 0), axis=-1)
    return np.any(nonzero & (valid != lev[:, None]), axis=1)


def points(folder):
    groups = []
    with h5py.File(folder / "geo_pkg/Fwh/Geometry.h5") as h:
        for name, face in h["surfaces"].items():
            x = face["centroid"][:]
            sel = stencil(x)
            p = x[sel]
            near = (np.min(abs(p[..., None] - [16, 48]), axis=-1) <= 0.5 + 1e-12).sum(
                axis=1
            )
            groups.append(
                (
                    p,
                    face["area"][:][sel],
                    np.zeros(len(p), int) if name == "plane" else near,
                )
            )
    return tuple(np.concatenate(items) for items in zip(*groups))


def virtual(x):
    lo = np.floor(x - 0.5).astype(int)
    frac = x - 0.5 - lo
    parent = lo[:, None] + CORNERS
    split = fine(parent + 0.5)
    weight = np.prod(np.where(CORNERS, frac[:, None], 1 - frac[:, None]), axis=2)
    child = parent[:, :, None] * 2 + CORNERS
    k = np.where(split[:, :, None], key(child, 1), key(parent, 0)[:, :, None])
    w = weight[:, :, None] * np.where(
        split[:, :, None], 0.125, (np.arange(8) == 0).astype(float)
    )
    return k.reshape(len(x), -1), w.reshape(len(x), -1)


def nearest(x, level):
    # Per-side Euclidean ordering with lexicographic tie break. Candidates
    # outside this five-cell cube are at least 2.5 local spacings away.
    z = x * (1 + level)
    candidates = np.floor(z).astype(int)[:, None] + OFFSETS
    delta = candidates + 0.5 - z[:, None]
    distance = np.sum(delta**2, axis=-1)
    distance[fine((candidates + 0.5) / (1 + level)) != level] = np.inf
    order = np.argsort(distance, axis=1, kind="stable")[:, :8]
    worst = np.take_along_axis(distance, order[:, -1:], axis=1)
    if np.any(worst >= 6.25):
        # Edges and corners may need a wider search for the eighth cell.
        wide = np.array(list(product(range(-4, 5), repeat=3)))
        mask = worst[:, 0] >= 6.25
        c = np.floor(z[mask]).astype(int)[:, None] + wide
        d = np.sum((c + 0.5 - z[mask, None]) ** 2, axis=-1)
        d[fine((c + 0.5) / (1 + level)) != level] = np.inf
        idx = np.argsort(d, axis=1, kind="stable")[:, :8]
        check(
            np.max(np.take_along_axis(d, idx, axis=1)) < 4.5**2,
            "support search too short",
        )
    result = np.take_along_axis(key(candidates, level), order, axis=1)
    if np.any(worst >= 6.25):
        result[mask] = np.take_along_axis(key(c, level), idx, axis=1)
    return result


def fit(x, k):
    delta = centers(k) - x[:, None]
    scale = 1 / np.linalg.norm(delta, axis=2)
    design = np.concatenate((np.ones((*k.shape, 1)), delta), axis=2) * scale[:, :, None]
    u, s, v = np.linalg.svd(design, full_matrices=False)
    check(np.min(s[:, -1] / s[:, 0]) > 1e-12, "rank deficient WLS")
    w = np.einsum("nij,nj->ni", u, v[:, :, 0] / s) * scale
    return w, s[:, 0] / s[:, -1]


def plans(x):
    tables = [[], [], [], []]
    for first in range(0, len(x), 512):
        a = x[first : first + 512]
        k, w = virtual(a)
        tables[0].append((k, w, np.ones(len(a))))
        coarse, finer = nearest(a, 0), nearest(a, 1)
        for i, n in enumerate((4, 6, 8), 1):
            k = np.concatenate((coarse[:, :n], finer[:, :n]), axis=1)
            w, cond = fit(a, k)
            tables[i].append((k, w, cond))
    return [tuple(np.concatenate(z) for z in zip(*rows)) for rows in tables]


def write_plan(file, x, k, w):
    owner = fine(x).astype(int)
    center = key(np.floor(x * (1 + owner[:, None])).astype(int), owner)
    count = (w != 0).sum(axis=1)
    # uint32 row owner and length followed by packed uint32/FP64 links.
    headers = 2 * np.arange(len(x)) + np.cumsum(count) * 3 - count * 3
    buf = np.empty(2 * len(x) + 3 * sum(count), dtype=np.uint32)
    buf[headers] = center
    buf[headers + 1] = count
    pos = np.repeat(headers + 2, count) + 3 * (
        np.arange(sum(count)) - np.repeat(np.cumsum(count) - count, count)
    )
    buf[pos] = k[w != 0]
    halves = w[w != 0].view(np.uint32).reshape(-1, 2)
    buf[pos + 1] = halves[:, 0]
    buf[pos + 2] = halves[:, 1]
    with file.open("wb") as f:
        np.array([len(x)], dtype=np.uint32).tofile(f)
        buf.tofile(f)


def write_inputs(folder, x, group, tables):
    for prefix, mask in (("all", group >= 0), ("curve", group > 0)):
        for i, (k, w, _) in enumerate(tables):
            write_plan(folder / f"{prefix}{i}.bin", x[mask], k[mask], w[mask])


def launch(folder, solver, prefix, ranks):
    run(
        folder,
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        ranks,
        "python3",
        WRAPPER,
        solver,
        "amr_pkg",
        prefix,
        60,
        "interface",
        8,
    )


def expected(k, w):
    p = centers(k)
    phase = (p[:, :, 0] + 2 * p[:, :, 1] + 2 * p[:, :, 2]) * (2 * np.pi / 24)
    return np.stack(
        [
            np.sum(w * field, axis=1)
            for field in (
                1 + 0.005 * np.cos(phase),
                0.005 * np.sin(phase),
                0.0001 * (p[:, :, 0] - 2 * p[:, :, 1] + p[:, :, 2]),
                np.full(w.shape, 0.001),
            )
        ],
        axis=1,
    )


def performance(folder, solver, x, groups, tables, names=NAMES):
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    check(len(os.environ["LBM_GPU_MAP"].split(",")) == 2, "select two GPUs")
    report = {}
    for prefix, mask in (("all", groups >= 0), ("curve", groups > 0)):
        results = {}
        reference = []
        for ranks in (1, 2):
            launch(folder, solver, prefix, ranks)
            logs = np.array(
                [np.loadtxt(folder / f"{prefix}{r}.txt") for r in range(ranks)]
            )
            for i, (name, (k, w, _)) in enumerate(zip(names, tables)):
                frames = logs[:, logs[0, :, 1] == i]
                check(
                    np.all(frames[:, :, 1] == i)
                    and np.all(frames[:, :, 2:9] == frames[:, :1, 2:9]),
                    "unstable plan",
                )
                check(
                    np.sum(frames[:, 0, 2]) == mask.sum()
                    and np.sum(frames[:, 0, 5]) == np.sum(frames[:, 0, 6]),
                    "row or traffic mismatch",
                )
                data = np.concatenate(
                    [
                        np.fromfile(
                            folder / f"{prefix}{i}.{rank}.out",
                            dtype=[("id", "u4"), ("m", "4f8")],
                        )
                        for rank in range(ranks)
                    ]
                )
                data.sort(order="id")
                check(np.array_equal(data["id"], np.arange(mask.sum())), "receiver IDs")
                if ranks == 1:
                    reference.append(data["m"].copy())
                else:
                    check(
                        np.array_equal(data["m"], reference[i]),
                        "partition-dependent sample",
                    )
                err = np.max(abs(data["m"] - expected(k[mask], w[mask])))
                check(err < 1e-8, ("AA sample", err))
                times = frames[:, :, 9:].max(axis=0)
                result = dict(
                    per_rank=frames[:, 0, 2:9].astype(int).tolist(),
                    max_rank_us=times.tolist(),
                    median_us=np.median(times, axis=0).tolist(),
                    payload_bytes=int(frames[:, 0, 5].sum()) * 32,
                    max_macro_error=float(err),
                )
                results.setdefault(name, {})[str(ranks)] = result
        for entry in results.values():
            entry["efficiency"] = entry["1"]["median_us"][0] / (
                2 * entry["2"]["median_us"][0]
            )
        report[prefix] = results
    return report


def accuracy(x, area, groups, k, w, cond, *, affine=True):
    # Response to the complex plane wave, divided by the exact centroid
    # value. A linear operator applies to both phase quadratures.
    delta = centers(k) - x[:, None]
    counts = (w != 0).sum(axis=1)
    first = np.max(abs(np.einsum("ij,ijk->ik", w, delta)))
    zero = np.max(abs(w.sum(axis=1) - 1))
    check(zero < 1e-11 and (not affine or first < 1e-11), "affine reproduction")
    negative = np.min(w, axis=1) < -1e-12
    noise = np.linalg.norm(w, axis=1)
    absolute = np.sum(abs(w), axis=1)
    masks = {
        "plane": groups == 0,
        "curve": groups > 0,
        "face": groups == 1,
        "edge": groups == 2,
        "corner": groups == 3,
        "coarse": (groups > 0) & ~fine(x),
        "fine": (groups > 0) & fine(x),
    }
    result = dict(constant=zero, linear=first, groups={})
    for label, sel in masks.items():
        result["groups"][label] = dict(
            rows=int(sel.sum()),
            mean_support=counts[sel].mean(),
            max_support=int(counts[sel].max()),
            negative_fraction=negative[sel].mean(),
            min_weight=w[sel].min(),
            l1_max=absolute[sel].max(),
            noise_rms=np.sqrt(np.mean(noise[sel] ** 2)),
            noise_max=noise[sel].max(),
            condition_p99=np.percentile(cond[sel], 99),
            condition_max=cond[sel].max(),
            wave={},
        )
    for wave in WAVES:
        response = np.empty((len(x), len(DIRECTIONS)), complex)
        for start in range(0, len(x), 1024):
            block = slice(start, start + 1024)
            phase = (delta[block] @ DIRECTIONS.T) * (2 * np.pi / wave)
            response[block] = np.einsum("ij,ijk->ik", w[block], np.exp(1j * phase))
        for label, sel in masks.items():
            v = response[sel]

            def rms(y):
                return np.sqrt(np.average(abs(y) ** 2, axis=0, weights=area[sel]))

            err = rms(v - 1)
            phase = np.abs(np.angle(v, deg=True))
            result["groups"][label]["wave"][wave] = dict(
                complex_rms=np.sqrt(np.mean(err**2)),
                worst_direction=err.max(),
                peak_error=np.max(abs(v - 1)),
                gain_rms=np.sqrt(np.mean(rms(abs(v) - 1) ** 2)),
                phase_rms_deg=np.sqrt(np.mean(rms(phase) ** 2)),
                phase_max_deg=phase.max(),
                direction_rms=err.tolist(),
            )
    return result


def pulse(folder, solver, x, a, g, tables, names=NAMES):
    # One real two-level pulse, identical AA state for all four plans.
    run(
        folder,
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        1,
        "python3",
        WRAPPER,
        solver,
        "amr_pkg",
        "all",
        64,
        "interface_pulse",
        1,
    )
    raw = np.memmap(folder / "bounds.bin", dtype=np.float64, mode="r").reshape(
        65, 4, len(x), 6
    )
    exact = np.zeros((65, len(x), 4))
    c = 1 / np.sqrt(3)
    for image in product((-1, 0, 1), repeat=3):
        y = x - 32 - 64 * np.array(image)
        r = np.linalg.norm(y, axis=1)
        sel = r < 64 * c + 8
        if not np.any(sel):
            continue
        r = r[sel]
        check(r.min() > 8, "exterior pulse")
        s = r - np.arange(65)[:, None] * c
        q = np.maximum(0, 1 - (s / 8) ** 2)
        p = 0.5e-5 * s * q**6 / r
        radial = (p + 1e-5 * 64 * q**7 / (28 * r**2)) / c
        exact[:, sel, 0] += p
        exact[:, sel, 1:] += (radial / r)[..., None] * y[sel]
    result = {}
    for idx, name in enumerate(names):
        result[name] = {}
        for label, mask in (
            ("plane", g == 0),
            ("curve", g > 0),
            ("face", g == 1),
            ("edge", g == 2),
            ("corner", g == 3),
        ):
            truth = exact[:, mask]
            frame = raw[:, idx][:, mask]
            error = frame[:, :, :4] - truth

            def norm(v):
                return np.einsum("ijk,j->k", v**2, a[mask])

            den = norm(truth)
            num = norm(error)
            p = frame[:, :, 0]
            peak = np.max(abs(truth[:, :, 0]))
            over = np.maximum(0, np.maximum(p - frame[:, :, 5], frame[:, :, 4] - p))
            neg = np.min(tables[idx][1][mask], axis=1) < -1e-12
            check(np.max(over[:, ~neg], initial=0) < 1e-13, "convex bound")
            result[name][label] = dict(
                pressure=np.sqrt(num[0] / den[0]),
                velocity=np.sqrt(num[1:].sum() / den[1:].sum()),
                peak=peak,
                max_overshoot=over.max(),
                relative_overshoot=over.max() / peak,
                exceed_count=int((over > 1e-13).sum()),
                samples=over.size,
                exceed_rows=int(np.any(over > 1e-13, axis=0).sum()),
            )
    return result


def evaluate(folder, solver):
    x, a, g = points(folder)
    tables = plans(x)
    write_inputs(folder, x, g, tables)
    perf = performance(folder, solver, x, g, tables)
    return dict(
        directions=DIRECTIONS.tolist(),
        performance=perf,
        pulse=pulse(folder, solver, x, a, g, tables),
        response={
            name: accuracy(x, a, g, *table) for name, table in zip(NAMES, tables)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key_name in ("preprocess", "solver", "output"):
        parser.add_argument("--" + key_name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare(folder, args.preprocess.resolve())
        report = evaluate(folder, args.solver.resolve())
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
