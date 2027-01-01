"""Localize T27 density error and replay centered T27/T28 in physical directions."""

import argparse
import json
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

from T28_four_level import hierarchy_input_text, hierarchy_macro_bytes
from T27_fixed_refinement import (
    RANK_WRAPPER,
    gpu_maps,
    input_text,
    run_stream,
    parse_macros,
    sha256_file,
)

N = 64
FINE = np.s_[32:96, 32:96, 32:96]


def average(a):
    n = len(a) // 2
    return a.reshape(n, 2, n, 2, n, 2).mean((1, 3, 5))


def masks():
    grid = np.indices((N,) * 3)
    depth = np.maximum(16 - grid, grid - 47)
    outer = depth.max(0)
    inner = np.maximum(-grid, grid - 63)
    return outer, inner.max(0), (depth > 0).sum(0), (inner >= -1).sum(0)


def budget(coarse, fine, reference, uniform):
    target = average(reference)
    outside, inside, axes, faces = masks()
    error = coarse - target
    base = uniform - target
    detail = fine - reference[FINE]
    far = outside > 1
    parts = {}

    def add(name, a, mask, vol):
        v = a[mask]
        parts[name] = dict(
            volume=float(v.size * vol),
            rms=float(np.sqrt(np.mean(v**2))),
            sse=float(vol * np.sum(v**2)),
        )

    add("coarse_far", error, far, 1)
    add("fine_core", detail, inside < -1, 0.125)
    for i, label in enumerate(("face", "edge", "corner"), 1):
        add("outer_" + label, error, (outside == 1) & (axes == i), 1)
        add("inner_" + label, detail, (inside >= -1) & (faces == i), 0.125)
    total = sum(r["sse"] for r in parts.values())
    band = [v for k, v in parts.items() if k.startswith(("outer_", "inner_"))]
    band_sse = sum(r["sse"] for r in band)
    volume = sum(r["volume"] for r in band)
    if sum(r["volume"] for r in parts.values()) != N**3:
        raise ValueError("Invalid active volume partition")
    return dict(
        rms=float(np.sqrt(total / N**3)),
        band_rms=float(np.sqrt(band_sse / volume)),
        band_share=band_sse / total,
        band_volume=volume / N**3,
        uniform_rms=float(np.sqrt(np.mean(base**2))),
        outer_change=float(np.max(np.abs((coarse - uniform)[far]))),
        core_change=float(np.max(np.abs(detail[inside < -1]))),
        parts=parts,
    )


# Independent physical-direction push reference for the centered box.
# Use z,y,x throughout. No solver storage or exchange indices are consumed.
VELOCITIES = [v for v in product((-1, 0, 1), repeat=3) if sum(map(abs, v)) <= 2]
WEIGHTS = [(1 / 3, 1 / 18, 1 / 36)[sum(map(abs, v))] for v in VELOCITIES]
CORE = np.s_[4:-4, 4:-4, 4:-4]


def quantize(a, w):
    return (a - w).astype(np.float32).astype(np.float64) + w


def initial(n, indices):
    z, y, x = np.meshgrid(
        *([2 * np.pi * (np.asarray(indices) + 0.5) / n] * 3), indexing="ij"
    )
    u = 0.02 * np.sin(x) * np.cos(y) * np.cos(z)
    v = -0.02 * np.cos(x) * np.sin(y) * np.cos(z)
    rho = 1 + 3 * 0.02**2 / 16 * (np.cos(2 * x) + np.cos(2 * y)) * (2 + np.cos(2 * z))
    return [
        quantize(a, w)
        for a, w in zip(equilibrium(rho, [np.zeros_like(u), v, u]), WEIGHTS)
    ]


def equilibrium(rho, velocity):
    speed = sum(u * u for u in velocity)
    for e, w in zip(VELOCITIES, WEIGHTS):
        cu = sum(i * u for i, u in zip(e, velocity))
        yield (
            w
            * rho
            * (1 + 3 * cu + 4.5 * cu**2 + 4.5 * cu**3 - 1.5 * speed - 4.5 * speed * cu)
        )


def collide(state, tau):
    rho = sum(state)
    velocity = [
        sum(e[d] * a for e, a in zip(VELOCITIES, state) if e[d]) / rho for d in range(3)
    ]
    return [
        quantize(a - (a - b) / tau, w)
        for a, b, w in zip(state, equilibrium(rho, velocity), WEIGHTS)
    ]


def push(a, e):
    return np.roll(a, e, (0, 1, 2))


def split(c, e, shell):
    gradient = []
    for d in range(3):
        ok = shell & np.roll(shell, 1, d) & np.roll(shell, -1, d)
        gradient.append(np.where(ok, (np.roll(c, -1, d) - np.roll(c, 1, d)) / 2, 0))
    along = sum(i * g for i, g in zip(e, gradient)) / max(1, sum(map(abs, e)))
    out = np.empty((2 * len(c),) * 3)
    for signs in product((-1, 1), repeat=3):
        sl = tuple(slice((s + 1) // 2, None, 2) for s in signs)
        out[sl] = (
            c + sum(s * (g - i * along) for s, g, i in zip(signs, gradient, e)) / 4
            if any(e)
            else c
        )
    return out


def box_shell(width):
    shell = np.zeros((width // 2 + 4,) * 3, dtype=bool)
    shell[1:-1, 1:-1, 1:-1] = True
    shell[2:-2, 2:-2, 2:-2] = False
    return shell


def advance(levels, dx, shadow=None):
    # Independent double-buffer push. Each valid child is embedded in a
    # virtual box. The outermost virtual cells are discarded after two hops.
    current = levels[0]
    n = len(current[0])
    lo = n // 4 - 2
    window = (slice(lo, -lo),) * 3
    outgoing = collide(current, 0.5 + 0.18 / dx)
    parent = [push(a, e) for a, e in zip(outgoing, VELOCITIES)]
    if len(levels) == 1:
        return [parent]
    shell = box_shell(n)
    children = levels[1:]
    virtual = [
        quantize(split(a[window], e, shell), w)
        for a, e, w in zip(outgoing, VELOCITIES, WEIGHTS)
    ]
    for phase in (0, 1):
        if shadow is not None and shadow[phase] is not None:
            virtual = [a.copy() for a in shadow[phase]]
        # First advance the child and its descendants as a periodic patch.
        # Its temporary wrapped incoming links are overwritten immediately.
        children = advance(children, dx / 2)
        for q, e in enumerate(VELOCITIES):
            field = children[0][q]
            # Undo the periodic shift to restore the outgoing child values.
            virtual[q][CORE] = push(field, tuple(-v for v in e))
            virtual[q] = push(virtual[q], e)
            field[:] = virtual[q][CORE]
    for a, v, w in zip(parent, virtual, WEIGHTS):
        a[window][shell] = quantize(average(v)[shell], w)
    return [parent, *children]


def first_step_test():
    coarse = initial(64, range(64))
    fine = initial(128, range(32, 96))
    ref0 = collide(initial(128, range(28, 100)), 0.86)
    free = [push(a, e) for a, e in zip(ref0, VELOCITIES)]
    ref1 = collide(free, 0.86)
    target = sum(push(a, e)[CORE] for a, e in zip(ref1, VELOCITIES))
    # Override only the first incoming links. Keep the second incoming
    # values unchanged by explicitly restoring the streamed Chen state.
    shell = box_shell(64)
    streamed = []
    for a, b, e, w in zip(
        collide(coarse, 0.68), collide(fine, 0.86), VELOCITIES, WEIGHTS
    ):
        v = quantize(split(a[14:50, 14:50, 14:50], e, shell), w)
        v[CORE] = b
        streamed.append(push(v, e))
    checks = {}
    for key, first, second in (
        ("chen", None, None),
        ("only_first", ref0, streamed),
        ("only_second", None, ref1),
        ("both", ref0, ref1),
        ("exact_initial_free_stream", ref0, None),
        ("free_second", None, free),
    ):
        _, test = advance([coarse, fine], 1, (first, second))
        checks[key] = float(np.sqrt(np.mean((sum(test) - target) ** 2)))
    if checks["both"] != 0:
        raise ValueError("Exact incident links failed to reproduce the fine reference")
    return checks


def four_level_check(temp, root, pre, hierarchy, device):
    widths = (16, 32, 64, 128)
    case = Path(temp) / "four.inputs"
    case.write_text(hierarchy_input_text("tgv", Path(temp) / "four"))
    with (root / "four.log").open("w") as log:
        subprocess.run(
            [str(pre), str(case)], stdout=log, stderr=subprocess.STDOUT, check=True
        )
    levels = [initial(n, range(n // 2 - 8, n // 2 + 8)) for n in widths]
    results = {}
    for step in range(1, 11):
        levels = advance(levels, 4)
        if step not in (1, 2, 10):
            continue
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "1",
            sys.executable,
            str(RANK_WRAPPER),
            str(hierarchy),
            str(case),
            f"test.steps={step}",
            "test.stream_macro=1",
        ]
        log = root / f"four-{step}.log"
        code, text, raw = run_stream(
            cmd, device, hierarchy_macro_bytes(), log, 180, "LBM_REFINEMENT_MACRO_FIFO"
        )
        if code or "HIERARCHY_LEVEL_PASS" not in text:
            raise RuntimeError(log)
        results[step] = []
        for n, state, data in zip(widths, levels, parse_macros(raw, widths)):
            low = n // 2 - 8
            rho = np.asarray(data[0]).reshape((n,) * 3)[(slice(low, low + 16),) * 3]
            diff = np.abs(sum(state) - rho)
            if n != 128:
                diff[4:12, 4:12, 4:12] = 0
            results[step].append(float(diff.max()))
        print("four", step, results[step], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    device = gpu_maps(1)["rank1"]
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    pre = args.preprocess.resolve(strict=True)
    level = (args.build / "lbm3d_refinement_level_contract").resolve(strict=True)
    single = (args.build / "lbm3d_full_fine_reference_contract").resolve(strict=True)
    hierarchy = (args.build / "lbm3d_refinement_hierarchy_contract").resolve(
        strict=True
    )
    report = dict(
        gpu_map=device,
        binaries={f.name: sha256_file(f) for f in (pre, level, single, hierarchy)},
        steps={},
    )
    report["first_step_fine_rms"] = first_step_test()
    print(report["first_step_fine_rms"], flush=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        report["four_max_difference"] = four_level_check(
            temp, root, pre, hierarchy, device
        )
        levels = [initial(64, range(64)), initial(128, range(32, 96))]
        previous = 0
        cases = {}
        for label, n in [("pair", 64), ("uniform", 64), ("full", 128)]:
            path = Path(temp) / label
            case = path.with_suffix(".inputs")
            case.write_text(input_text("tgv", n, path, N, label == "pair"))
            with (root / f"{label}.log").open("w") as log:
                subprocess.run(
                    [str(pre), str(case)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            cases[label] = case

        def sample(label, t):
            pair = label == "pair"
            n = 128 if label == "full" else N
            cmd = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                "1",
                sys.executable,
                str(RANK_WRAPPER),
                str(level if pair else single),
                str(cases[label]),
                f"test.steps={t * n // N}",
            ]
            if pair:
                cmd += ["test.uniform=0", "test.stream_macro=1"]
            size = (4 + 24 * (n // 32) ** 3 + 32 * n**3) * (2 if pair else 1)
            log = root / f"{label}-{t}.log"
            code, text, raw = run_stream(
                cmd, device, size, log, 180, "LBM_REFINEMENT_MACRO_FIFO"
            )
            marker = "REFINEMENT_LEVEL_PASS" if pair else "FULL_FINE_REFERENCE_PASS"
            if code or len(raw) != size or marker not in text:
                raise RuntimeError(log)
            data = parse_macros(raw, (N, 2 * N) if pair else (n,))
            return [np.asarray(v).reshape(4, w, w, w) for v, w in zip(data, [n, 2 * N])]

        for t in (0, 1, 2, 4, 10, 25, 50, 99, 100):
            c, f = sample("pair", t)
            (ref,) = sample("full", t)
            (u,) = sample("uniform", t)
            row = budget(c[0], f[0][FINE], ref[0], u[0])
            if t:
                for _ in range(previous, t):
                    levels = advance(levels, 1)
                previous = t
                predicted_c, predicted_f = map(sum, levels)
                row["max_coarse_difference"] = float(
                    np.max(np.abs((c[0] - predicted_c)[masks()[0] > 0]))
                )
                row["max_fine_difference"] = float(
                    np.max(np.abs(f[0][FINE] - predicted_f))
                )
                print(
                    t,
                    row["max_coarse_difference"],
                    row["max_fine_difference"],
                    flush=True,
                )
            if t == 1 and (row["outer_change"] or row["core_change"]):
                raise ValueError(
                    "First-step change outside the interface domain of dependence"
                )
            report["steps"][t] = row
            print(t, row["rms"], row["band_share"], flush=True)
            (root / "result.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
