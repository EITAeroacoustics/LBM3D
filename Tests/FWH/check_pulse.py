"""Joint AA propagation, centroid sampling and two-domain FW-H convergence."""

from observer_csv import write_observers
import argparse
from itertools import product
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_eitfwh import run
from check_geometry import BASE, check, surface
from check_sampling import group

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from read_fwh import anchor, fingerprint, mix, rows_digest  # noqa: E402

GRIDS = (48, 64, 96, 128)
BINS = np.arange(1, 11)
OMEGA = 2 * np.pi * BINS / 32
SOUND = 1 / np.sqrt(3)
RADIUS = 2.5
AMPLITUDE = 1e-5
POSITIONS = np.array([[24, 8, 8], [16, 24, 24]])
METHODS = ("central2", "central4", "frequency")


def generate(folder, args, n, *, faces=("cube", "ball"), region=None, interval=1):
    launch = ["mpirun", "--bind-to", "none", "-np", 1]
    config = (
        BASE.replace("unused", "package")
        .replace("domain.upper_corner = 32 32 32", "domain.upper_corner = 16 16 16")
        .replace("32 32 32", f"{n} {n} {n}")
    )
    config = config.replace(
        "initial.velocity = 0 0 0", f"initial.velocity = {args.stream} 0 0"
    )
    block = 2 if region is not None else 8
    config += f"grid.max_block_size_cells = 32\ngrid.blocking_factors = {block} {block} {block}\n"
    if region is not None:
        config += "refinement.mode = regions\nrefinement.patch.level = 1\n"
        for key, coords in zip(("lower", "upper"), region):
            config += f"refinement.patch.{key}_corner = {' '.join(map(str, coords))}\n"
    if "cube" in faces:
        config += surface("cube", "box", lower_corner="5 5 5", upper_corner="11 11 11")
    if "ball" in faces:
        config += surface("ball", "sphere", center="8 8 8", radius=3.63)
    (folder / "pre").write_text(config)
    (folder / "groups").write_text(
        group("wave", " ".join(faces), interval, start_step=0)
    )
    run(folder, *launch, args.preprocess, "--config", "pre")
    run(
        folder,
        *launch,
        args.solver,
        "package",
        "groups",
        n,
        "convected" if args.convected else "pulse",
        0,
    )


def integrate(folder, args):
    launch = ["mpirun", "--bind-to", "none", "-np", 1]
    write_observers(folder, " ".join(map(str, args.positions.flat)))
    for method in METHODS:
        text = f"""post.module = eitfwh
input.directory = pulse
input.group = wave
observer.file = observers.csv
input.batch_frames = 16
output.file = {method}.h5
"""
        if method == "frequency":
            text += (
                "eitfwh.domain = frequency\neitfwh.bins = "
                + " ".join(map(str, BINS))
                + "\n"
            )
        else:
            text += f"eitfwh.derivative = {method}\n"
        (folder / "post").write_text(text)
        run(folder, *launch, args.post, "--config", "post")


def outgoing(radius, t):
    # Exterior solution for zero initial velocity. The integrated pressure
    # contributes the 1/r^2 near field in the radial velocity.
    s = radius - SOUND * (t - 16)
    g = np.maximum(0, 1 - (s / RADIUS) ** 2)
    p = 0.5 * AMPLITUDE * s * g**6 / radius
    speed = (p + AMPLITUDE * RADIUS**2 * g**7 / (28 * radius**2)) / SOUND
    return p, speed


def field(x, t, stream):
    # Galilean translation in the laboratory frame. Only the perturbation
    # is returned. The second spherical branch vanishes for r+c*tau > a.
    if stream:
        check(
            np.min(np.linalg.norm(x, axis=1)) > RADIUS,
            "initial support touches stencil",
        )
        offset = np.broadcast_to(x, (len(t), *x.shape)).copy()
        offset[:, :, 0] -= stream * (t[:, None] - 16)
        radius = np.linalg.norm(offset, axis=2)
        p, speed = outgoing(radius, t[:, None])
        return np.concatenate(
            (p[..., None], (speed / radius)[..., None] * offset), axis=2
        )
    radius = np.linalg.norm(x, axis=1)
    check(radius.min() > RADIUS, "initial support touches stencil")
    p, speed = outgoing(radius, t[:, None])
    return np.concatenate((p[..., None], (speed / radius)[..., None] * x), axis=2)


def analytical_copy(folder, stream, *, evaluator=field, destination="control"):
    # Temporary control only. Preserve the published production series and
    # its geometry, replace values exclusively in a private copy.
    control = folder / destination
    root = control / "pulse/wave"
    shutil.copytree(folder / "pulse", control / "pulse")
    # The synthetic archive has different content. Recompute only its own
    # V3 seals in file order. The original is verified by the MPI reader first.
    seal = anchor(root / "geometry.h5")
    with h5py.File(root / "geometry.h5") as mesh:
        for part, path in enumerate(sorted(root.glob("samples_*.h5"))):
            with h5py.File(path, "r+") as h:
                words = h.attrs["integrity"][:16]
                for label in mesh.attrs["surface_names"].decode().split():
                    face = mesh["surfaces"][label]
                    checksum = 0
                    x = face["centroid"][:] - 8
                    start = int(face.attrs["first_surfel"])
                    for i in range(0, len(h["time"]), 16):
                        t = h["time"][i : i + 16]
                        data = evaluator(x, t, stream)
                        data[:, :, 1] += stream
                        data[:, :, 0] = 1 + 3 * data[:, :, 0]
                        h["samples"][i : i + 16, start : start + len(x)] = data
                        for j, values in enumerate(data):
                            checksum ^= rows_digest(i + j, start, values)
                    words += f"{checksum:016x}".encode()
                seal = fingerprint(words, mix(mix(seal ^ part) ^ len(h["time"])))
                h.attrs.modify("integrity", words)
                h.attrs.modify("prefix_seal", f"{seal:016x}".encode())
    token = root.parent / "Complete"
    token.write_text(
        "".join(
            f"wave.seal = {seal:016x}\n" if line.startswith("wave.seal = ") else line
            for line in token.read_text().splitlines(True)
        )
    )
    return control


def cells(folder, n, stream):
    trace = np.loadtxt(folder / "cells.txt").reshape(n, 2, 5)
    times = np.arange(n) * (16 / n)
    check(
        np.array_equal(trace[:, :, 0], np.broadcast_to(times[:, None], (n, 2))),
        "cell time",
    )
    # Face-adjacent and diagonal probes follow actual grid centers.
    points = np.array([[4.0, 0.0, 0.0], [2.0, 2.0, 2.0]]) + 8 / n
    exact = field(points, times + 16, stream)
    actual = trace[:, :, 1:]
    actual[:, :, 0] = (actual[:, :, 0] - 1) / 3
    actual[:, :, 1] -= stream
    diff = actual - exact
    result = {}
    for i, label in enumerate(("axis", "diagonal")):
        result[label + "_p"] = relative(diff[:, i, 0], exact[:, i, 0])
        result[label + "_u"] = relative(diff[:, i, 1:], exact[:, i, 1:])
    return result


class Support:
    """Only unique stencil cells, in physical AA order at release through N-1."""

    def __init__(self, folder, n):
        self.n = n
        self.nodes = np.loadtxt(folder / "support.txt", dtype=int, ndmin=2)
        self.ids = np.ravel_multi_index(self.nodes.T, (n,) * 3)
        check(np.all(np.diff(self.ids) > 0), "duplicate or unsorted support")
        self.used = np.zeros(len(self.ids), dtype=bool)
        self.trace = np.memmap(
            folder / "support.bin", dtype=np.float64, mode="r"
        ).reshape(n, len(self.ids), 4)

    def stencil(self, centers, area):
        # Independent host reconstruction, including the production rounding
        # convention for integer coordinates. Zero-weight neighbors are absent.
        index = centers / (16 / self.n) - 0.5
        rounded = np.rint(index)
        tol = 16 * np.finfo(float).eps * np.maximum(1, index + 0.5)
        index = np.where(abs(index - rounded) <= tol, rounded, index)
        low = np.floor(index).astype(int)
        frac = index - low
        links = []
        mass = np.zeros(len(self.ids))
        total = np.zeros(len(area))
        for corner in product((0, 1), repeat=3):
            weight = np.where(corner, frac, 1 - frac).prod(axis=1)
            rows = np.flatnonzero(weight > 0)
            if not len(rows):
                continue
            keys = np.ravel_multi_index((low[rows] + corner).T, (self.n,) * 3)
            slots = np.searchsorted(self.ids, keys)
            check(
                np.all(slots < len(self.ids)) and np.array_equal(self.ids[slots], keys),
                "missing support",
            )
            total[rows] += weight[rows]
            np.add.at(mass, slots, area[rows] * weight[rows])
            links.append((rows, slots, weight[rows]))
        check(np.max(abs(total - 1)) < 2e-15 and np.all(area > 0), "stencil partition")
        active = np.flatnonzero(mass > 0)
        self.used[active] = True
        # Each cell is read once, but L1 retains all area times weight contributions.
        return (
            active,
            mass[active],
            [(r, np.searchsorted(active, j), w) for r, j, w in links],
        )


class CompositeSupport:
    """Replay package rows by stable ID against two independent AA traces."""

    def __init__(self, folder, n):
        self.folder = folder
        self.slots = {}
        coordinates = []
        traces = []
        for level, prefix in enumerate(("support", "fine_support")):
            cells = np.loadtxt(folder / (prefix + ".txt"), dtype=int, ndmin=2)
            for cell in cells:
                key = (level, *cell)
                check(key not in self.slots, "repeated key")
                self.slots[key] = len(self.slots)
                coordinates.append((cell + 0.5) / (1 << level) - 0.5)
            traces.append(
                np.fromfile(folder / (prefix + ".bin"), dtype=np.float64).reshape(
                    n, len(cells), 4
                )
            )
        self.nodes = np.array(coordinates)
        self.used = np.zeros(len(self.nodes), dtype=bool)
        self.trace = np.concatenate(traces, axis=1)

    def stencil(self, centers, area):
        with (
            h5py.File(self.folder / "package/Fwh/Geometry.h5") as f,
            h5py.File(self.folder / "pulse/wave/geometry.h5") as geo,
        ):
            face = f["surfaces"][self.name]
            ids = face["surfel_id"][:]
            lookup = np.argsort(ids)
            order = lookup[
                np.searchsorted(ids[lookup], geo["surfaces"][self.name]["surfel_id"][:])
            ]
            check(
                np.array_equal(centers, face["centroid"][:][order]), "centroid mapping"
            )
            offsets = face["support_offsets"][:]
            counts = np.diff(offsets)[order]
            slots = np.array(
                [
                    self.slots[(level, *cell)]
                    for level, cell in zip(
                        face["support_level"][:], face["support_cell"][:]
                    )
                ]
            )
            weights = face["support_weight"][:]
            self.mixed = int(face["interpolation_type"][:].sum())
        # Signed WLS requires the Cauchy bound ||w||_1 * |w_i|.
        l1 = np.add.reduceat(abs(weights), offsets[:-1])[order]
        mass = np.zeros(len(self.nodes))
        links = []
        for j in range(counts.max()):
            rows = np.flatnonzero(counts > j)
            k = offsets[order[rows]] + j
            np.add.at(mass, slots[k], area[rows] * l1[rows] * abs(weights[k]))
            links.append((rows, slots[k], weights[k]))
        active = np.flatnonzero(mass > 0)
        self.used[active] = True
        return (
            active,
            mass[active],
            [(r, np.searchsorted(active, j), w) for r, j, w in links],
        )


def inner(left, right, area):
    components = np.einsum("ijk,j->k", left * right, area)
    return np.array([components[0], components[1:].sum()])


def samples(folder, name, n, stream, support, *, cap=False):
    root = folder / "pulse/wave"
    dx = 16 / n
    with h5py.File(root / "geometry.h5") as h:
        check(
            np.array_equal(h.attrs["reference_velocity"], [stream, 0, 0]),
            "reference velocity",
        )
        face = h["surfaces"][name]
        centers = face["centroid"][:]
        x = centers - 8
        area = face["area"][:]
        start = int(face.attrs["first_surfel"])
        check(
            np.max(np.abs(x)) + RADIUS + (SOUND + stream) * (16 - dx) < 16,
            "periodic return",
        )
    panel_count = len(x)
    select = slice(None)
    if cap:
        # Every radial ray in this fixed cap crosses the downstream patch.
        select = (x[:, 0] > 0) & (np.max(abs(x[:, 1:]), axis=1) <= 0.5)
        check(np.any(select), "empty downstream cap")
        centers, x, area = centers[select], x[select], area[select]
    support.name = name
    active, mass, links = support.stencil(centers, area)
    nodes = (support.nodes[active] + 0.5) * dx - 8
    sums = np.zeros((6, 2))
    prefix = 0.0
    replay = 0.0
    step = 0
    for path in sorted(root.glob("samples_*.h5")):
        with h5py.File(path) as h:
            for i in range(0, len(h["time"]), 8):
                t = h["time"][i : i + 8]
                check(
                    np.array_equal(t, dx * np.arange(step, step + len(t))),
                    "source time",
                )
                step += len(t)
                actual = h["samples"][i : i + 8, start : start + panel_count][:, select]
                actual[:, :, 0] = (actual[:, :, 0] - 1) / 3
                actual[:, :, 1] -= stream
                prefix = max(prefix, float(np.max(abs(actual[t <= 16]), initial=0)))
                check(prefix < (1e-8 if stream else 1e-15), ("nonquiet prefix", prefix))
                # Exclude synthetic prehistory from L1-L3, including step zero
                # of the physical evolution exactly once.
                actual = actual[t >= 16]
                t = t[t >= 16]
                if not len(t):
                    continue
                raw = support.trace[step - n - len(t) : step - n][:, active, :]
                raw[:, :, 0] = (raw[:, :, 0] - 1) / 3
                raw[:, :, 1] -= stream
                exact = field(x, t, stream)
                ref = field(nodes, t, stream)
                interp = np.zeros_like(actual)
                rebuilt = np.zeros_like(actual)
                for rows, slots, weight in links:
                    interp[:, rows] += weight[None, :, None] * ref[:, slots]
                    rebuilt[:, rows] += weight[None, :, None] * raw[:, slots]
                replay = max(replay, float(np.max(abs(actual - rebuilt))))
                sums[0] += inner(exact, exact, area)
                sums[1] += inner(raw - ref, raw - ref, mass)
                propagated = actual - interp
                spatial = interp - exact
                for row, delta in zip(sums[2:5], (propagated, spatial, actual - exact)):
                    row += inner(delta, delta, area)
                sums[5] += 2 * inner(propagated, spatial, area)
    check(
        step == 2 * n and replay < 2e-15,
        ("frame count or support replay", step, replay),
    )
    ratios = sums[1:] / sums[0]
    check(np.all(ratios[1] <= ratios[0] + 1e-12), "L2 exceeds L1")
    closure = np.max(abs(ratios[3] - ratios[1] - ratios[2] - ratios[4]))
    check(closure < 1e-12, ("squared error decomposition", closure))
    result = dict(
        panels=len(x),
        support_cells=len(active),
        links=sum(len(r) for r, _, _ in links),
        physical_frames=n,
        replay_max=replay,
        closure_max=float(closure),
        cross_pressure=ratios[4, 0],
        cross_velocity=ratios[4, 1],
    )
    if stream:
        result["prefix_max"] = prefix
    for label, pair in zip(
        ("support", "propagated", "interp", "sample"), np.sqrt(ratios[:4])
    ):
        result[label + "_p"], result[label + "_u"] = pair
    return result


def spectrum(distance):
    # Integrate in s = r-c(t-16), independent of either discrete time axis.
    nodes, weights = np.polynomial.legendre.leggauss(96)
    s = nodes * RADIUS
    f = 0.5 * AMPLITUDE * s * (1 - nodes**2) ** 6
    time = 16 + (distance - s) / SOUND
    return (
        2
        * RADIUS
        / (32 * SOUND * distance)
        * (np.exp(-1j * np.outer(OMEGA, time)) @ (weights * f))
    )


def relative(error, reference):
    return np.linalg.norm(error) / np.linalg.norm(reference)


def convected_spectrum(x, stream):
    # Solve |x-U*tau| = c*tau+s at both support edges. Quadrature in
    # laboratory time therefore includes the Doppler stretching exactly.
    beta = SOUND**2 - stream**2
    edges = np.array([RADIUS, -RADIUS])
    b = stream * x[0] + SOUND * edges
    lo, hi = (np.sqrt(b * b + beta * (x @ x - edges**2)) - b) / beta
    nodes, weights = np.polynomial.legendre.leggauss(96)
    tau = (lo + hi + (hi - lo) * nodes) / 2
    radius = np.linalg.norm(x - tau[:, None] * np.array([stream, 0, 0]), axis=1)
    p, _ = outgoing(radius, tau + 16)
    return (hi - lo) / 32 * (np.exp(-1j * np.outer(OMEGA, tau + 16)) @ (weights * p))


def observer(folder, key, n, position, stream):
    distance = np.linalg.norm(position - 8)
    ref = convected_spectrum(position - 8, stream) if stream else spectrum(distance)
    result = {}
    spectra = {}
    for method in METHODS:
        with h5py.File(folder / (method + ".h5")) as h:
            check(h.attrs["complete"] == 1 and h.attrs["source_frames"] == 2 * n, key)
            g = h[key]
            check(np.array_equal(g.attrs["position"], position), key)
            if method == "frequency":
                check(
                    np.array_equal(g["bin"][:], BINS)
                    and np.array_equal(g["frequency"][:], BINS / 32),
                    key,
                )
                value = g["p_total_real"][:] + 1j * g["p_total_imag"][:]
            else:
                t = g["time"][:]
                if stream:
                    distance = np.linalg.norm(
                        position - 8 - (t[:, None] - 16) * np.array([stream, 0, 0]),
                        axis=1,
                    )
                s = distance - SOUND * (t - 16)
                check(
                    s[0] >= RADIUS
                    and s[-1] <= -RADIUS
                    and np.allclose(np.diff(t), 16 / n),
                    (key, n, s[[0, -1]]),
                )
                p = g["p_total"][:]
                exact, _ = outgoing(distance, t)
                result[method + "_wave"] = relative(p - exact, exact)
                result[method + "_linf"] = np.max(abs(p - exact)) / np.max(abs(exact))
                result[method + "_tail"] = np.max(abs(p[abs(s) > RADIUS])) / np.max(
                    abs(exact)
                )
                # Preserve the absolute observer clock and the source period.
                value = np.exp(-1j * np.outer(OMEGA, t)) @ p / n
            spectra[method] = value
            ratio = value / ref
            result[method + "_complex"] = relative(value - ref, ref)
            result[method + "_gain_error"] = (abs(ratio) - 1).tolist()
            result[method + "_phase_deg"] = np.angle(ratio, deg=True).tolist()
    for method in METHODS[:2]:
        result[method + "_vs_frequency"] = relative(
            spectra[method] - spectra["frequency"], ref
        )
    return result


def summarize(rows, grids=GRIDS):
    summary = {}
    for name in rows[0]:
        if name == "cells":  # Two isolated probes are auxiliary only.
            continue
        for metric in rows[0][name]:
            if not metric.endswith(("_p", "_u", "_wave", "_complex", "_vs_frequency")):
                continue
            values = np.array([row[name][metric] for row in rows])
            order = -np.diff(np.log(values)) / np.diff(np.log(grids))
            summary[f"{name}/{metric}"] = dict(
                errors=values.tolist(),
                orders=order.tolist(),
                fit=-np.polyfit(np.log(grids), np.log(values), 1)[0],
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--convected",
        action="store_true",
        help="Use a uniform +x velocity of 0.04 and four observers",
    )
    parser.add_argument(
        "--light", action="store_true", help="Run only the 48 and 64 cell grids"
    )
    parser.add_argument(
        "--cross",
        action="store_true",
        help="Place the refinement boundary across both sampling surfaces",
    )
    args = parser.parse_args()
    args.stream = 0.04 if args.convected else 0.0
    args.positions = (
        np.vstack((POSITIONS, [[-8, 8, 8], [8, 24, 8]]))
        if args.convected
        else POSITIONS
    )
    for key in ("preprocess", "solver", "post"):
        setattr(args, key, getattr(args, key).resolve())
    rows = []
    grids = GRIDS[:2] if args.light else GRIDS
    for n in grids:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            region = ((10, 6, 6), (14, 10, 10)) if args.cross else None
            generate(folder, args, n, region=region)
            integrate(folder, args)
            control = analytical_copy(folder, args.stream)
            integrate(control, args)
            row = {"cells": cells(folder, n, args.stream)}
            support = CompositeSupport(folder, n) if args.cross else Support(folder, n)
            for face in ("cube", "ball"):
                row[face] = samples(folder, face, n, args.stream, support)
                if args.cross:
                    row[face]["wls8"] = support.mixed
                    if face == "ball":
                        check(support.mixed > 0, "no WLS rows")
                for i, position in enumerate(args.positions):
                    key = f"{face}/{i}"
                    row[key] = observer(folder, key, n, position, args.stream)
                    row["control/" + key] = {
                        k: v
                        for k, v in observer(
                            control, key, n, position, args.stream
                        ).items()
                        if k.endswith(("_complex", "_wave"))
                    }
            check(support.used.all(), "unreferenced support cell")
            del support
            rows.append(row)
            print(n, row["cube"], row["ball/1"]["frequency_complex"], flush=True)
    summary = summarize(rows, grids)
    args.output.write_text(
        json.dumps(
            dict(
                levels={
                    "L1": "support",
                    "L2": "propagated",
                    "L3": ["interp", "sample"],
                    "L4": "face/observer",
                    "auxiliary": "cells",
                },
                grids=grids,
                refinement=region,
                bins=BINS.tolist(),
                positions=args.positions.tolist(),
                **({"stream": [args.stream, 0, 0]} if args.convected else {}),
                results=rows,
                summary=summary,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for key, entry in summary.items():
        check(min(entry["orders"]) > 0, (key, entry))


if __name__ == "__main__":
    main()
