"""Compare bounded interface stencils on the same EB2 centroids as check_interface."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import check_interface as bench
from check_geometry import check


def separate(delta):
    # A strict separating plane certifies infeasibility. Test facets of the
    # support hull, including facets that do not face a coordinate direction.
    triples = np.array(list(combinations(range(len(delta)), 3)))
    a, b, c = delta[triples.T]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-10
    projection = (normal[keep] / length[keep, None]) @ delta.T
    return max(projection.min(axis=1).max(), -projection.max(axis=1).min())


def bounded(x, k, w):
    # KKT: w_i = max(0, [1,delta_i] @ dual) / r_i**2.
    # Solve on tentative active sets and verify both signs and moments.
    result = np.maximum(w, 0)
    todo = np.flatnonzero(w.min(axis=1) < -1e-14)
    feasible = np.ones(len(x), bool)
    free = w[todo] > 0
    for _ in range(12):
        if not len(todo):
            break
        delta = bench.centers(k[todo]) - x[todo, None]
        design = np.concatenate((np.ones((*free.shape, 1)), delta), axis=2)
        distance = np.linalg.norm(delta, axis=2)
        scaled = design / distance[:, :, None]
        u, s, v = np.linalg.svd(scaled * free[:, :, None], full_matrices=False)
        inv = np.divide(1, s, out=np.zeros_like(s), where=s > s[:, :1] * 1e-12)
        dual = np.einsum("nji,nj->ni", v, v[:, :, 0] * inv**2)
        score = np.einsum("nij,nj->ni", scaled, dual)
        weights = np.maximum(score, 0) / distance
        residual = np.einsum("nij,ni->nj", design, weights) - [1, 0, 0, 0]
        done = np.max(abs(residual), axis=1) < 1e-12
        result[todo[done]] = weights[done]
        todo = todo[~done]
        free = score[~done] > 0
    for i in todo:
        margin = separate(bench.centers(k[i]) - x[i])
        if margin > 1e-11:
            feasible[i] = False
            continue
        # Degenerate intermediate set: enumerate small inactive sets and
        # accept only a primal/dual certificate for the convex QP.
        delta = bench.centers(k[i]) - x[i]
        design = np.column_stack((np.ones(len(delta)), delta))
        distance = np.linalg.norm(delta, axis=1)
        scaled = design / distance[:, None]
        found = False
        for size in range(1, len(delta) - 3):
            masks = np.ones(
                (len(list(combinations(range(len(delta)), size))), len(delta))
            )
            indices = np.array(list(combinations(range(len(delta)), size)))
            masks[np.arange(len(masks))[:, None], indices] = 0
            gram = np.einsum("ni,nj,bn->bij", scaled, scaled, masks)
            dual = np.linalg.pinv(gram, rcond=1e-13)[:, :, 0]
            weights = np.maximum(dual @ scaled.T, 0) / distance
            ok = np.max(abs(weights @ design - [1, 0, 0, 0]), axis=1) < 1e-12
            if ok.any():
                result[i] = weights[np.argmax(ok)]
                found = True
                break
        check(found, ("unresolved QP", i, k.shape, x[i], margin))
    result[result < 1e-14] = 0
    result[~feasible] = 0
    # Restore partition of unity at machine precision before summing full density.
    result[feasible] /= result[feasible].sum(axis=1, keepdims=True)
    return result, feasible


def histogram(values):
    return {str(k): int(v) for k, v in zip(*np.unique(values, return_counts=True))}


def summary(w, mask, choice):
    return dict(
        rows=int(mask.sum()),
        selected=histogram(choice[mask]),
        support=histogram(np.count_nonzero(w[mask], axis=1)),
    )


def candidates(x, g):
    base, *fits = bench.plans(x)
    k = fits[0][0]
    inv = 1 / np.sum((bench.centers(k) - x[:, None]) ** 2, axis=2)
    tables = {
        "B": base,
        "WLS8": fits[0],
        "IDW8": (k, inv / inv.sum(axis=1, keepdims=True), np.ones(len(x))),
    }
    masks = {
        "all": g >= 0,
        "plane": g == 0,
        "curve": g > 0,
        "face": g == 1,
        "edge": g == 2,
        "corner": g == 3,
    }
    stats = {}
    adaptive = tuple(t.copy() for t in base)
    choice = np.zeros(len(x), int)
    for keys, w, cond in fits:
        n = keys.shape[1]
        name = f"NN{n}"
        weights, ok = bounded(x, keys, w)
        # A fixed-budget candidate falls back to B outside its convex hull.
        table = tuple(t.copy() for t in base)
        for dest, sel in ((table, ok), (adaptive, ok & (choice == 0))):
            dest[0][sel, :n] = keys[sel]
            dest[1][sel] = 0
            dest[1][sel, :n] = weights[sel]
            dest[2][sel] = cond[sel]
        choice[ok & (choice == 0)] = n
        tables[name] = table
        stats[name] = {
            label: summary(table[1], mask, np.where(ok, n, 0))
            for label, mask in masks.items()
        }
    tables["adaptive"] = adaptive
    stats["adaptive"] = {
        label: summary(adaptive[1], mask, choice) for label, mask in masks.items()
    }
    for name, (keys, w, cond) in tables.items():
        if name != "WLS8":
            check(w.min() >= 0, "negative weight")
        active = np.any(w != 0, axis=0)
        tables[name] = (keys[:, active], w[:, active], cond)
        if name != "IDW8":
            check(
                np.max(abs(w.sum(axis=1) - 1)) < 1e-11
                and np.max(
                    abs(np.einsum("ij,ijk->ik", w, bench.centers(keys) - x[:, None]))
                )
                < 1e-11,
                "moments",
            )
    return tables, stats


def stress():
    rng = np.random.default_rng(82)
    x = np.vstack(
        [
            16 + rng.uniform(-0.5, 0.5, (5000, 3)) + shift
            for shift in [[0, 0, 0], [0, 0, 5], [0, 5, 5]]
        ]
    )
    x = x[bench.stencil(x)]
    return candidates(x, (abs(x - 16) <= 0.5).sum(axis=1))[1]


def evaluate(folder, solver):
    x, a, g = bench.points(folder)
    tables, stats = candidates(x, g)
    report = dict(
        selection=stats, performance=[], pulse={}, directions=bench.DIRECTIONS.tolist()
    )
    for names in (("B", "WLS8", "IDW8", "NN8"), ("B", "NN12", "NN16", "adaptive")):
        batch = [tables[name] for name in names]
        bench.write_inputs(folder, x, g, batch)
        report["performance"].append(
            bench.performance(folder, solver, x, g, batch, names)
        )
        pulse = bench.pulse(folder, solver, x, a, g, batch, names)
        if report["pulse"]:
            check(report["pulse"]["B"] == pulse["B"], "inconsistent pulse")
        report["pulse"].update(pulse)
    report["response"] = {
        name: bench.accuracy(x, a, g, *table, affine=name != "IDW8")
        for name, table in tables.items()
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        bench.prepare(folder, args.preprocess.resolve())
        report = evaluate(folder, args.solver.resolve())
    report["stress"] = stress()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
