"""Small independent AMR seam, WLS-8 and restart oracles for FW-H."""

from observer_csv import write_observers
import argparse
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from check_geometry import BASE, check, surface
from check_package import fixed
from check_sampling import WRAPPER, group
from check_restart import Series


def patch(upper=12):
    return f"""refinement.mode = regions
refinement.region.level = 1
refinement.region.lower_corner = 4 4 4
refinement.region.upper_corner = {upper} 12 12
"""


def shapes():
    result = surface("aligned", "box", lower_corner="4 4 4", upper_corner="7 7 7")
    result += surface("flat", "box", lower_corner="3 3 3", upper_corner="7 7 7")
    result += surface("side", "sphere", center="4.13 8.14 8.21", radius=1.83)
    result += surface(
        "half", "sphere", center="4.13 8.14 8.21", radius=1.83, cut_scale="half_cell"
    )
    result += surface(
        "edge", "cylinder", axis="z", center="4.2 4.17 8", radius=1.83, length=4
    )
    result += surface(
        "corner", "implicit", expression='"3.51-(x-4.27)^2-(y-4.29)^2-(z-4.31)^2"'
    )
    for label, shift in (("minus", -1e-6), ("plus", 1e-6)):
        result += surface(label, "sphere", center=f"{4 + shift} 8.14 8.21", radius=1.83)
    return result


def configuration(block=8, fine=False, tgv=False, upper=12):
    base = BASE.replace("32 32 32", "16 16 16")
    if fine:
        base = base.replace(
            "grid.cell_counts = 16 16 16", "grid.cell_counts = 32 32 32"
        )
    else:
        base += patch(upper)
    if tgv:
        base = (
            base.replace("initial.density = 1", "")
            .replace("uniform", "tgv")
            .replace("initial.velocity = 0 0 0", "initial.velocity_amplitude = 0.02")
        )
    return (
        base + f"grid.max_block_size_cells = {block}\ngrid.blocking_factors = 2 2 2\n"
    )


def rings(face):
    xyz = list(map(tuple, np.round(face["vertices"][:], 12)))
    check(len(set(xyz)) == len(xyz), "duplicate vertex")
    off = face["offsets"][:]
    indices = face["connectivity"][:]
    edges = {}
    loops = []
    for i, (a, b) in enumerate(zip(off, off[1:])):
        loop = [xyz[k] for k in indices[a:b]]
        check(len(set(loop)) == len(loop) >= 3, "non-simple contour")
        ordered = list(zip(loop, loop[1:] + loop[:1]))
        for edge in ordered:
            check(edge not in edges, "duplicate oriented edge")
            edges[edge] = i
        loops.append(ordered)
    check(all(e[::-1] in edges for e in edges), "missing reverse")
    return loops, edges


def moments(face, raw):
    # Recover the constituent fine polygons by walking across all edges
    # except the measured outer boundary. No production grouping keys.
    loops, edges = rings(face)
    children, owner = rings(raw)
    area = raw["area"][:]
    vectors = area[:, None] * raw["preview/normal"][:]
    points = raw["centroid"][:]
    centers = face["centroid"][:]
    actual = face["area"][:][:, None] * face["preview/normal"][:]
    levels = face["level"][:]
    used = set()
    residual = np.zeros(2)
    for i, loop in enumerate(loops):
        perimeter = set(loop)
        pending = [owner[loop[0]]]
        subset = set()
        while pending:
            row = pending.pop()
            if row in subset:
                continue
            subset.add(row)
            pending.extend(owner[e[::-1]] for e in children[row] if e not in perimeter)
        outer = {
            e for row in subset for e in children[row] if owner[e[::-1]] not in subset
        }
        check(outer == perimeter and not used.intersection(subset), "child coverage")
        used.update(subset)
        ids = sorted(subset)
        vector = vectors[ids].sum(axis=0)
        moment = area[ids] @ (points[ids] - centers[i])
        residual = np.maximum(
            residual, [np.max(abs(vector - actual[i])), np.max(abs(moment))]
        )
    check(len(used) == len(children) and residual.max() < 2e-12, (face.name, residual))
    seam = sum(levels[i] != levels[edges[e[::-1]]] for e, i in edges.items()) // 2
    return dict(
        panels=len(loops),
        children=len(children),
        seam_edges=int(seam),
        vector_max=residual[0],
        moment_max=residual[1],
    )


def reference(face, upper=12):
    # Enumerate the entire two-level test domain, independently of the
    # packaged supports, AMReX block numbering and the production search box.
    low = np.array([4, 4, 4])
    high = np.array([upper, 12, 12])

    def inside(points):
        return ((points >= low) & (points < high)).all(axis=-1)

    coarse = np.indices((16, 16, 16)).reshape(3, -1).T
    fine = np.indices(tuple(2 * (high - low))).reshape(3, -1).T + 2 * low
    cells = [coarse[~inside(coarse)], fine]
    nodes = [(c + 0.5) / (1 << level) for level, c in enumerate(cells)]
    offsets = face["support_offsets"][:]
    src = np.column_stack([face["support_level"][:], face["support_cell"][:]])
    stored = face["support_weight"][:]
    mixed = face["interpolation_type"][:]
    levels = face["level"][:]
    owners = face["cell"][:]
    templates = {}
    error = 0.0
    max_l1 = 0.0
    negative = 0
    for i, (key, x) in enumerate(zip(face["surfel_id"][:], face["centroid"][:])):
        # For the axis-aligned matrix, the finest adjacent cell owns a tie.
        # The cap coordinates can differ from a grid plane by a few ulps.
        snapped = np.where(
            abs(x - np.rint(x)) <= 32 * np.finfo(float).eps * np.maximum(1, abs(x)),
            np.rint(x),
            x,
        )
        lev = int(((snapped >= low) & (snapped <= high)).all())
        scaled = snapped * (1 << lev)
        scaled = np.where(
            abs(scaled - np.rint(scaled))
            <= 32 * np.finfo(float).eps * np.maximum(1, abs(scaled)),
            np.rint(scaled),
            scaled,
        )
        owner = np.ceil(scaled).astype(int) - 1
        if lev:
            owner = np.maximum(owner, 2 * low)
        check(np.array_equal(owner, owners[i]), (face.name, i, x, owner, owners[i]))
        check(
            lev == levels[i] and inside((owners[i] + 0.5) / (1 << lev)) == bool(lev),
            (face.name, i, x, lev, levels[i]),
        )
        r = x * (1 << lev) - 0.5
        r = np.where(
            abs(r - r.round()) < 16 * np.finfo(float).eps * np.maximum(1, abs(r + 0.5)),
            r.round(),
            r,
        )
        base = np.floor(r).astype(int)
        offsets8 = np.array(list(product([0, 1], repeat=3)))[:, ::-1]
        w = np.prod(np.where(offsets8, r - base, 1 - (r - base)), axis=1)
        points = (base + offsets8)[w != 0]
        w = w[w != 0]
        cross = np.any(inside((points + 0.5) / (1 << lev)) != lev)
        check(cross == bool(mixed[i]), (face.name, x, "method"))
        if cross:
            check(offsets[i + 1] - offsets[i] == 8, ("unexpected pruned stencil", key))
            negative += int(np.any(stored[offsets[i] : offsets[i + 1]] < 0))
            expected = []
            delta = []
            for level in (0, 1):
                d = nodes[level] - x
                # np.indices enumerates x, y, z in lexicographic order.
                nearest = np.argsort((d * d).sum(axis=1), kind="stable")[:4]
                delta.extend(d[nearest])
                expected.extend((level, *c) for c in cells[level][nearest])
            scale = 1 / np.linalg.norm(delta, axis=1)
            design = np.column_stack([np.ones(8), delta])
            w = (
                np.linalg.lstsq((design * scale[:, None]).T, [1, 0, 0, 0], rcond=None)[
                    0
                ]
                * scale
            )
            check(np.max(abs(w @ design - [1, 0, 0, 0])) < 1e-12, "affine reproduction")
            max_l1 = max(max_l1, float(abs(w).sum()))
        else:
            expected = [(lev, *c) for c in points]
        sl = slice(offsets[i], offsets[i + 1])
        actual = {tuple(c): v for c, v in zip(src[sl], stored[sl])}
        check(
            len(actual) == len(stored[sl]) and actual.keys() <= set(expected),
            (face.name, x, expected, actual),
        )
        # Exact zero coefficients are pruned by the writer.
        error = max(error, max(abs(actual.get(c, 0) - v) for c, v in zip(expected, w)))
        templates[key] = list(zip(expected, w))
    check(error < 2e-12, (face.name, error))
    return templates, dict(
        mixed=int(mixed.sum()),
        weight_max=float(error),
        max_l1=max_l1,
        negative_rows=negative,
    )


def compare(first, second):
    def ordered(f):
        order = np.argsort(f["surfel_id"][:])
        off = f["support_offsets"][:]
        links = np.concatenate([np.arange(off[i], off[i + 1]) for i in order])
        result = [np.diff(off)[order]]
        for key in (
            "surfel_id",
            "level",
            "cell",
            "centroid",
            "area",
            "condition_frobenius",
            "interpolation_type",
            "support_cell",
            "support_level",
            "support_weight",
        ):
            result.append(f[key][:][links if key.startswith("support") else order])
        return result

    check(
        all(
            a.tobytes() == b.tobytes() for a, b in zip(ordered(first), ordered(second))
        ),
        first.name,
    )


def geometry_checks(work):
    def archive(name):
        return h5py.File(work / name / "Fwh/Geometry.h5")

    results = {}
    with (
        archive("grid") as grid,
        archive("fine") as fine,
        archive("split") as split,
        archive("remap") as remap,
        archive("thin") as thin,
    ):
        for label in grid["surfaces"]:
            path = "surfaces/" + label
            face = grid[path]
            compare(face, remap[path])
            compare(face, split[path])
            results[label] = moments(face, fine[path]) | reference(face)[1]
        results["thin"] = (
            moments(thin["surfaces/side"], fine["surfaces/side"])
            | reference(thin["surfaces/side"], 5)[1]
        )
    for label, stats in results.items():
        check((stats["seam_edges"] > 0) == (label != "aligned"), label)
        check((stats["mixed"] > 0) == (label != "flat"), label)
    return results


def flow(work, args, launch):
    templates = {}
    with h5py.File(work / "vortex/Fwh/Geometry.h5") as h:
        for name in ("side", "fast"):
            templates[name] = reference(h["surfaces/" + name])[0]
    keys = sorted(
        {
            key
            for surface_data in templates.values()
            for stencil in surface_data.values()
            for key, _ in stencil
        }
    )
    np.savetxt(
        work / "nodes.csv",
        [(np.array(c) + 0.5) / 2**level for level, *c in keys],
        delimiter=",",
        header="x,y,z",
        comments="",
    )
    settings = """package.directory = vortex
fluid.kinematic_viscosity = 0.01
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
    settings += group("mixed", "side", 1) + group("rapid", "fast", 3)
    settings = settings.replace("batch_frames = 8", "batch_frames = 3").replace(
        "frames_per_file = 64", "frames_per_file = 5"
    )

    def solve(label, ranks, stop, extra):
        return launch(
            args.solver,
            settings
            + f"run.max_steps = {stop}\nfwh.output_directory = {label}\n"
            + extra,
            ranks,
        )

    solve(
        "continuous",
        1,
        24,
        """probe.groups = replay
probe.replay.points_file = nodes.csv
probe.replay.output_file = nodes.out
probe.replay.interval_steps = 1
probe.replay.fields = density velocity_x velocity_y velocity_z
""",
    )
    solve("first", 1, 9, "checkpoint.prefix = state\ncheckpoint.hdf5_driver = mpio\n")
    log = solve(
        "branch", 2, 24, "restart.path = state_9\nfwh.restart_mode = continue\n"
    )
    plans = [line for line in log.splitlines() if line.startswith("FWH_PLAN")]
    check(
        any("level=1 " in line and "empty=1 " in line for line in plans)
        and any("level=0 " in line and "remote=0 " not in line for line in plans),
        plans,
    )
    (work / "fine.groups").write_text(group("rapid", "fast", 1, start_step=0))
    runner = subprocess.run(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "1",
            "python3",
            str(WRAPPER),
            str(args.trace.resolve()),
            "vortex",
            "fine.groups",
            "24",
            "fine_trace",
            "0",
        ],
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
    check(runner.returncode == 0, runner.stdout[-1500:])
    fine_keys = np.loadtxt(work / "fine_support.txt", dtype=int, ndmin=2)
    fine_slots = {(1, *c): j for j, c in enumerate(fine_keys)}
    fine_values = np.fromfile(work / "fine_support.bin", dtype=np.float64).reshape(
        49, len(fine_keys), 4
    )
    trace = np.loadtxt(work / "nodes.out", delimiter=",", skiprows=1).reshape(
        24, len(keys), -1
    )
    check(
        np.array_equal(
            trace[:, :, 0], np.broadcast_to(np.arange(1, 25)[:, None], trace.shape[:2])
        ),
        "probe clock",
    )
    check(np.all(trace[:, :, [6, 8, 9, 10]] == np.asarray(keys)), "probe identity")
    slots = {key: j for j, key in enumerate(keys)}
    results = {}
    for label, name, stride, level in [
        ("mixed", "side", 1, 0),
        ("rapid", "fast", 3, 1),
    ]:
        # Group defaults set start_l0_step to stride. Subsequent intervals
        # count updates on the base level of that group.
        start = stride << level

        def read(root):
            series = Series(work / root, label)
            with h5py.File(series.path / "geometry.h5") as h:
                ids = h["surfaces/" + name + "/surfel_id"][:]
            frames = list(series.frames(name))
            expected = list(range(start, 1 + (24 << level), stride))
            check(
                [s for s, _, _ in frames] == expected and series.level == level,
                "sample clock",
            )
            return ids[np.argsort(ids)], np.array(
                [v[np.argsort(ids)] for _, _, v in frames]
            )

        ids, values = read("continuous")
        other, split = read("branch")
        check(
            np.array_equal(ids, other) and values.tobytes() == split.tobytes(),
            (label, "partition or restart"),
        )
        check(np.all(np.ptp(values, axis=0).max(axis=0) > 1e-9), "stationary component")
        steps = np.arange(start, (24 << level) + 1, stride)
        sync = steps % (1 << level) == 0
        source = trace[(steps[sync] >> level) - 1, :, -4:]
        lookup = slots
        if level:
            lookup = fine_slots
            probe_ids = [slots[node] for node in fine_slots]
            check(
                np.array_equal(fine_values[steps[sync]], source[:, probe_ids]),
                "fine AA vs probes",
            )
            source = fine_values[steps]
        rebuilt = np.zeros_like(values)
        for j, key in enumerate(ids):
            for node, weight in templates[name][key]:
                rebuilt[:, j] += source[:, lookup[node]] * weight
        error = np.max(abs(rebuilt - values), axis=(0, 1))
        check(error.max() < 4e-14, (name, error))
        results[label] = dict(
            frames=len(values), probe_frames=int(sync.sum()), max_error=error.tolist()
        )
    write_observers(work, "26 8 8 4 25 8")
    for method in ("central2", "central4", "frequency"):
        for root, ranks in (("continuous", 1), ("branch", 1), ("branch", 2)):
            text = f"""post.module = eitfwh
input.directory = {root}
input.group = mixed
observer.file = observers.csv
input.batch_frames = 4
output.file = {root}_{ranks}_{method}.h5
"""
            text += (
                "eitfwh.domain = frequency\neitfwh.bins = 0 1 2 3\n"
                if method == "frequency"
                else f"eitfwh.derivative = {method}\n"
            )
            launch(args.post, text, ranks)
        # Separate changed segmentation/row order from the MPI reduction.
        with (
            h5py.File(work / f"continuous_1_{method}.h5") as continuous,
            h5py.File(work / f"branch_1_{method}.h5") as serial,
            h5py.File(work / f"branch_2_{method}.h5") as parallel,
        ):
            differences = {}
            for comparison, a, b in (
                ("restart", continuous, serial),
                ("mpi", serial, parallel),
                ("joint", continuous, parallel),
            ):
                maximum = 0.0
                for j in range(2):
                    g = a[f"side/{j}"]
                    for key in g.keys():
                        ref = g[key][:]
                        delta = np.max(abs(b[g.name][key][:] - ref))
                        if key.startswith("p_"):
                            maximum = max(maximum, float(delta))
                            check(
                                delta < 5e-15 + 1e-11 * abs(ref).max(),
                                (method, comparison, key, delta),
                            )
                        else:
                            check(delta == 0, (method, key))
                    signal = g["p_total_real" if method == "frequency" else "p_total"][
                        :
                    ]
                    check(np.ptp(signal) > 1e-10, "trivial receiver")
                differences[comparison] = maximum
            results[method] = differences
    results["plans"] = plans
    return results


def run(work, args):
    def launch(exe, text, ranks=1, error=None):
        (work / "input").write_text(text)
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if exe == args.solver:
            cmd += ["python3", str(WRAPPER)]
        proc = subprocess.run(
            cmd + [str(exe.resolve()), "--config", "input"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
            text=True,
        )
        check(
            proc.returncode == 0
            if not error
            else proc.returncode != 0 and error in proc.stdout,
            proc.stdout[-2400:],
        )
        return proc.stdout

    def prepare(name, text, ranks=1, error=None):
        log = launch(args.preprocess, text.replace("unused", name), ranks, error)
        check((work / name / "Complete").exists() == (error is None), name)
        if error:
            check("required_cell=" in log and "centroid=" in log, log[-1200:])
        print(name, flush=True)
        return log

    prepare("grid", configuration() + shapes())

    prepare("remap", configuration() + shapes(), 2)
    prepare("split", configuration(16) + shapes(), 2)
    prepare("fine", configuration(16, True) + shapes())
    prepare(
        "thin",
        configuration(upper=5)
        + surface("side", "sphere", center="4.13 8.14 8.21", radius=1.83),
    )
    prepare(
        "vortex",
        configuration(tgv=True)
        + surface("side", "sphere", center="4.13 8.14 8.21", radius=1.83)
        + surface("fast", "box", lower_corner="6 6 6", upper_corner="7 7 7"),
        2,
    )
    solid = fixed(work).replace(
        "package.directory = package", "package.directory = unused"
    )
    for name, radius, reason in [("near", 4.9, None), ("cut", 4.6, "FWH_SOLID_OR_CUT")]:
        prepare(
            name,
            solid + surface("wall", "sphere", center="8 8 8", radius=radius),
            2,
            reason,
        )
    sponge = (
        solid.replace("x_min.type = periodic", "x_min.type = velocity_inlet").replace(
            "x_max.type = periodic", "x_max.type = density_outlet"
        )
        + "boundary.reference_density = 1\nsponge.x_min.thickness_cells = 1\n"
    )
    prepare(
        "absorbing",
        sponge + surface("box", "box", lower_corner="1 1 1", upper_corner="15 15 15"),
        2,
        "FWH_SUPPORT_SPONGE",
    )
    return dict(
        geometry=geometry_checks(work),
        flow=flow(work, args, launch),
        exclusions=["near_wall_ok", "FWH_SOLID_OR_CUT", "FWH_SUPPORT_SPONGE"],
    )


def publish_report(output, result):
    # Concurrent runs can finish after both passed preflight. Link a complete
    # file on the same filesystem so even a late destination is never replaced.
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / "seams.json"
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("preprocess", "solver", "post", "trace", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory() as folder:
        result = run(Path(folder), args)
    try:
        publish_report(args.output, result)
    except OSError as exc:
        parser.error(f"cannot publish {args.output}: {exc}")
    print("PASS AMR geometry, WLS-8, AA replay, restart, waves and spectra")
