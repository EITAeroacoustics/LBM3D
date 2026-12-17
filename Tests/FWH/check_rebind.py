"""S5 distributed postprocessing: archived restarts and short history windows."""

from observer_csv import write_observers
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from check_acceptance import group, invoke, surface, check

ROOT = Path(__file__).resolve().parents[2]


def prepare_case(work, pre):
    text = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 8\ngrid.blocking")
    )
    text += surface(
        "shell",
        "box",
        lower_corner="8 8 8",
        upper_corner="24 24 24",
        cut_scale="half_cell",
    )
    text += surface("extra", "sphere", center="16.1 16.2 16.3", radius=3.7)
    text += surface("tiny", "box", lower_corner="5 5 5", upper_corner="6 6 6")
    (work / "pre").write_text(text)
    invoke(work, 2, pre, "--config", "pre", cpu=True)


def fixture(work, pre, solver):
    prepare_case(work, pre)

    def solve(name, ranks, stop, previous="", save=""):
        text = f"""package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = {stop}
fwh.output_directory = {name}
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
""" + group("g", "shell extra tiny", 2, start_step=0, batch_frames=2, frames_per_file=3)
        if name in ("changed", "early", "short"):
            text += "run.mapping = weighted_knapsack\n"
        if previous:
            text += f"restart.path = {previous}\nfwh.restart_mode = continue\n"
        if save:
            text += f"checkpoint.prefix = {save}\ncheckpoint.hdf5_driver = mpio\n"
        (work / "case").write_text(text)
        invoke(work, ranks, solver, "--config", "case")

    solve("single", 1, 48)
    solve("parent", 1, 12, save="state")
    solve("same", 1, 48, "state_12")
    solve("empty", 2, 13, "state_12", "mid")
    solve("changed", 2, 48, "mid_13")
    # One or three frames available at a fourth-order rebind.
    solve("seed", 1, 1, save="seed_state")
    solve("early", 2, 48, "seed_state_1")
    solve("three", 1, 5, save="three_state")
    solve("short", 2, 48, "three_state_5")
    for name in ["package", "state_12", "mid_13", "seed_state_1", "three_state_5"]:
        shutil.rmtree(work / name)
    check(not list((work / "empty/g").glob("samples*")), "nonempty middle segment")

    def ids(name):
        with h5py.File(work / name / "g/geometry.h5") as f:
            return f["surfaces/shell/surfel_id"][:]

    original = ids("parent")
    changed = ids("changed")
    check(
        np.array_equal(original, ids("same"))
        and np.array_equal(original, ids("empty")),
        "unexpected partition",
    )
    check(
        len(original) == 6144 and np.array_equal(np.sort(original), np.sort(changed)),
        "invalid IDs",
    )
    peers = {key: i // (len(original) // 2) for i, key in enumerate(original)}
    remote = sum(
        peers[key] != i // (len(original) // 2) for i, key in enumerate(changed)
    )
    check(remote > 0, "test did not change rank ownership")
    return int(remote)


def run(work, post, source, method, tag, ranks=2, batch=2, error=None, face="shell"):
    write_observers(work, "64 16 16")
    text = f"""post.module = eitfwh
input.directory = {source}
input.group = g
input.surfaces = {face}
observer.file = observers.csv
input.batch_frames = {batch}
output.file = {tag}.h5
"""
    text += (
        "eitfwh.domain = frequency\neitfwh.bins = 0 1 2 3\n"
        if method == "frequency"
        else f"eitfwh.derivative = {method}\n"
    )
    (work / "post").write_text(text)
    cmd = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        str(ranks),
        "sh",
        "-c",
        'exec /usr/bin/time -o "rss.$OMPI_COMM_WORLD_RANK" -f "%M %e" "$@"',
        "post",
        str(post.resolve()),
        "--config",
        "post",
    ]
    start = perf_counter()
    result = subprocess.run(
        cmd,
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=100,
        stdin=subprocess.DEVNULL,
    )
    elapsed = perf_counter() - start
    output = work / (tag + ".h5")
    if error:
        check(
            result.returncode and error in result.stdout and not output.exists(),
            result.stdout[-1400:],
        )
        return
    check(not result.returncode, result.stdout[-1500:])
    records = []
    for line in result.stdout.splitlines():
        if line.startswith("EITFWH_SCALE "):
            records.append(dict(item.split("=", 1) for item in line.split()[1:]))
    ranks_data = []
    for i in range(ranks):
        rss, seconds = (work / f"rss.{i}").read_text().split()
        ranks_data.append([int(rss), float(seconds)])
    print(tag, ranks_data, records, flush=True)
    return dict(ranks=ranks_data, wall_s=elapsed, profile=records)


def matrix(work, post, label):
    results = {}
    for source in ("single", "same", "changed"):
        for method in ("central2", "central4", "frequency"):
            name = source + "_" + method
            results[name] = run(work, post, source, method, label + name)
    return results


def compare(work, left, right, exact=False, face="shell"):
    peak = 0.0
    with h5py.File(work / (left + ".h5")) as a, h5py.File(work / (right + ".h5")) as b:
        first = a[face + "/0"]
        second = b[face + "/0"]
        check(set(first) == set(second) and set(a) == set(b) == {face}, (left, right))
        for key, dataset in first.items():
            x, y = dataset[:], second[key][:]
            check(
                x.shape == y.shape and x.dtype == y.dtype and np.isfinite(y).all(), key
            )
            if exact or not key.startswith("p_"):
                check(x.tobytes() == y.tobytes(), (left, right, key))
            else:
                delta = float(np.max(np.abs(x - y)))
                check(
                    delta <= 5e-15 + 1e-11 * np.abs(x).max(), (left, right, key, delta)
                )
                peak = max(peak, delta)
        signal = second["p_total" if "p_total" in second else "p_total_real"][:]
        check(np.ptp(signal) > 1e-12, "trivial signal")
    return peak


def validate(work, data, remote, post, small):
    widths = {"central2": 2, "central4": 4, "frequency": 0}
    for label, results in data.items():
        if label == "old":
            continue
        for name, record in results.items():
            source, method = name.split("_")
            count = widths[method]
            (info,) = record["profile"]
            check(int(info["sample_bytes"]) == 6144 * 25 * 32, name)
            check(int(info["aligned"]) == int(source != "single"), name)
            moved = source == "changed"
            check(int(info["reordered"]) == int(moved), name)
            check((int(info["identity_bytes"]) > 0) == moved, name)
            expected = remote * (8 + 32 * count) if moved and count else 0
            check(int(info["history_bytes"]) == expected, name)
            check((int(info["point_reads"]) > 0) == (label == "points"), name)
            if label == "small":
                check(
                    int(info["max_round_bytes"]) <= 8192
                    and int(info["topology_rounds"]) > 3,
                    name,
                )
                if expected:
                    check(int(info["history_rounds"]) > 1, name)
            if "old" in data:
                compare(work, "old" + name, label + name, True)
            compare(work, "current" + name, label + name, True)
            record["vs_single_max_abs"] = compare(
                work, "currentsingle_" + method, label + name
            )
    extras = {}
    for source, width in [("early", 1), ("short", 3)]:
        rec = run(work, small, source, "central4", source, batch=1)
        check(
            int(rec["profile"][0]["history_bytes"]) == remote * (8 + 32 * width), source
        )
        rec["vs_single_max_abs"] = compare(work, "currentsingle_central4", source)
        extras[source] = rec
    # Seven CPU readers for six panels. One rank reads no local panels.
    for ranks in (1, 7):
        tag = f"tiny{ranks}"
        extras[tag] = run(
            work, small, "changed", "central4", tag, ranks=ranks, face="tiny"
        )
    extras["tiny7"]["vs_single_max_abs"] = compare(work, "tiny1", "tiny7", face="tiny")
    for source in ("same", "changed"):
        geometry = work / source / "g/geometry.h5"
        backup = work / "saved.h5"
        shutil.copyfile(geometry, backup)
        try:
            with h5py.File(geometry, "r+") as h:
                h["surfaces/shell/centroid"][0, 0] += 1e-6
            run(
                work,
                post,
                source,
                "frequency",
                "bad_" + source,
                error="changed geometry or stable IDs",
            )
        finally:
            backup.replace(geometry)
    data["extra_checks"] = extras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "solver", "post", "small", "points", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", "0,1")
    with TemporaryDirectory(prefix="fwh_s5_") as tmp:
        work = Path(tmp)
        remote = fixture(work, args.preprocess, args.solver)
        data = {}
        for tag, exe in [
            ("old", args.baseline),
            ("current", args.post),
            ("small", args.small),
            ("points", args.points),
        ]:
            if exe:
                data[tag] = matrix(work, exe, tag)
        validate(work, data, remote, args.post, args.small)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
    print("PASS S5 archive rebind, selected reads, history and geometry rejection")


if __name__ == "__main__":
    main()
