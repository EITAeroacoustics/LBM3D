"""Reproduce the D48 receiver diagnostic, retaining results before the Ma gate."""

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import wall_d48 as d48
from wall_receiver_plan import ReceiverPlan, check, records, replay, trace, write_keys

BENCH = Path(__file__).resolve().parents[2] / "Benchmarks/ChannelWMLES"
WINDOW = BENCH / "d48_window_20261215"
REFERENCE = BENCH / "receiver_20261215"
RANKS = {"far": 4, "base": 2}
# Frozen from the independent locator and the 5.3 first limit / peak loss.
STEPS = (1, 18, 19, 38, *range(48, 78), 80)


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-14)


def check_history(text, name, ranks):
    """Match every physical AA digest, window, receiver count and load."""
    ref = json.loads((WINDOW / "results.json").read_text())[name]
    bands = d48.check_bands(text, ref, ref["loads"], ranks=ranks)
    readings = d48.readback(text, 80)
    peaks = list(d48.records(text, "WALL_RECEIVER_MACH"))
    frames = table(WINDOW / name / "fine.csv")
    digests = table(REFERENCE / "readback.csv")
    for i, (reading, peak, saved, digest) in enumerate(
        zip(readings, peaks, frames, digests, strict=True)
    ):
        check(
            peak["fine"] == int(saved["fine"]) == int(digest["fine"]) == i + 1
            and reading[:2] == (ref["receiver_count"], int(digest[name]))
            and peak["over"] == int(saved["over"])
            and close(peak["maximum"], float(saved["receiver_mach"]))
            and close(reading[2], float(saved["min_f"])),
            f"{name} trajectory mismatch at fine step {i + 1}",
        )
        step = d48.combine_bins(bands[20 * i : 20 * (i + 1)])
        for k in ("groups", "limited", "incident", "receiver", "both", "small", "tiny"):
            check(step[k] == int(saved[k]), f"Wrong {k} at fine step {i + 1}")
        for k in ("requested", "withheld", "minimum", "area", "clipped_area"):
            check(close(step[k], float(saved[k])), f"Wrong {k} at fine step {i + 1}")
    return peaks


def read_cells(path):
    keys = [tuple(map(int, s.split())) for s in path.read_text().splitlines()]
    check(
        keys and all(len(k) == 3 for k in keys) and sorted(set(keys)) == keys,
        "Invalid receiver keys",
    )
    return keys


def locate(folder, ranks, peaks):
    events = {}
    for _, fields in records(folder, "hot", ranks):
        check(len(fields) == 5, "Invalid locator")
        key = tuple(map(int, fields[:4]))
        value = float(fields[4])
        check(
            key not in events and 0.3 <= value < math.inf, "Invalid or duplicate event"
        )
        events[key] = value
    count = Counter(k[0] for k in events)
    check(
        count == Counter({int(p["fine"]): int(p["over"]) for p in peaks if p["over"]}),
        "Missing or shifted receiver events",
    )
    check(
        sorted({k[1:] for k in events}) == read_cells(REFERENCE / "cells.txt"),
        "Changed D48 receiver set",
    )
    return events


def check_package(folder, name):
    hashes = json.loads((WINDOW / "results.json").read_text())[name]["hashes"]
    for key, expected in hashes.items():
        if key != "points.csv":
            check(
                d48.sha256_file(folder / key) == expected,
                f"Unexpected {name} input {key}",
            )


def gpu_run(gpu, folder, ranks, flags, log):
    env = dict(os.environ, LBM_GPU_MAP="0,1,2,3", OMP_NUM_THREADS="2")
    env.pop(d48.PRIORITY, None)
    return d48.execute(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            sys.executable,
            d48.RANK_WRAPPER,
            gpu / "lbm3d_refined_surfel_contract",
            "package.path=package",
            "physics.nu=0.0048",
            "test.wall_feedback=1",
            "test.wall_bands=1",
            "test.smagorinsky_cs=0.16",
            "test.steps=10",
            "amrex.the_arena_init_size=0",
            *flags,
        ],
        folder,
        env,
        log,
    )


def prepare(args, work, name):
    work.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="2")
    env.pop(d48.PRIORITY, None)
    if name == "far":
        env[d48.PRIORITY] = "2.5"
    cost = d48.execute(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "4",
            args.cpu / "lbm3d_preprocess_contract",
            *d48.inputs(work, "d48"),
        ],
        work,
        env,
        work / "pre.log",
    )
    check_package(work, name)
    return cost


def generate(args, root, name, ranks, *, energy=False):
    work = root / name
    prep = prepare(args, work, name)
    return record(args, work, name, ranks, prep, energy=energy)


def record(args, work, name, ranks, prep, *, energy):
    cells = read_cells(REFERENCE / "cells.txt")
    write_keys(work / "receiver.cells", cells)
    plan_s = d48.execute(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            args.cpu / "lbm3d_eb_package_contract",
            "package.path=package",
            "test.wall_receiver_plan=1",
            "amrex.the_arena_init_size=0",
        ],
        work,
        dict(os.environ, OMP_NUM_THREADS="2"),
        work / "plan.log",
    )
    plan = ReceiverPlan(work, ranks, cells)
    write_keys(work / "receiver.groups", plan.groups)
    (work / "receiver.steps").write_text("".join(f"{s}\n" for s in STEPS))
    # The original locator is frozen. Verify its full event set in the same
    # pass as the targeted replay on subsequent runs.
    solve = gpu_run(
        args.gpu,
        work,
        ranks,
        ["test.wall_trace=1", "test.wall_locate=1"]
        + (["test.wall_energy=1"] if energy else []),
        work / "trace.log",
    )
    check_package(work, name)
    return dict(preprocess_s=prep, plan_s=plan_s, gpu_s=solve)


def analyze(root, output):
    cells = read_cells(REFERENCE / "cells.txt")
    result = {}
    rows = {}
    for name, ranks in RANKS.items():
        folder = root / name
        peaks = check_history((folder / "trace.log").read_text(), name, ranks)
        if name == "far":
            pilot = folder / "locate.log"
            if pilot.exists():
                check_history(pilot.read_text(), name, ranks)
            events = locate(folder, ranks, peaks)
        plan = ReceiverPlan(folder, ranks, cells)
        check(
            read_cells(folder / "receiver.cells") == cells
            and read_cells(folder / "receiver.groups") == plan.groups
            and tuple(map(int, (folder / "receiver.steps").read_text().split()))
            == STEPS,
            "Trace differs from the CPU plan",
        )
        if "plan" in result:
            check(plan.summary == result["plan"], "Partition-dependent receiver plan")
        result["plan"] = plan.summary
        run = {}
        for step, g, r, p in trace(folder, ranks, plan, STEPS):
            for row in replay(plan, step, g, r, p):
                key = tuple(row[k] for k in ("fine", "i", "j", "k"))
                run[key] = row
        observed = {k: v["ma"] for k, v in run.items() if v["ma"] >= 0.3}
        expected = events if name == "far" else {}
        check(
            observed.keys() == expected.keys()
            and all(close(observed[k], v) for k, v in expected.items()),
            "Inconsistent Ma crossing",
        )
        result[name] = dict(
            ranks=ranks,
            steps=STEPS,
            observations=len(run),
            over=sum(int(p["over"]) for p in peaks),
            mach_target_met=all(p["maximum"] < 0.3 for p in peaks),
            max_closure=max(v["closure"] for v in run.values()),
            max_rounding=max(abs(v["applied_ma"] - v["ma"]) for v in run.values()),
            limited_observations=sum(v["limited"] > 0 for v in run.values()),
            cap_observations=sum(int(v["cap"] < 1) for v in run.values()),
        )
        pairs = [run[k] for k in sorted(events)]
        result[name]["paired_means"] = {
            c: math.fsum(v[c] for v in pairs) / len(pairs)
            for c in (
                "base_ma",
                "direct_ma",
                "self_ma",
                "neighbor_ma",
                "applied_ma",
                "ma",
            )
        }
        result[name]["paired_crossings"] = {
            c: sum(int(v[c] >= 0.3) for v in pairs)
            for c in result[name]["paired_means"]
        }
        rows[name] = run
        d48.dump_rows(output / f"{name}.csv", run.values())
    peak = max(events, key=events.get)
    result["at_peak"] = {name: v[peak] for name, v in rows.items()}
    (output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["plan"], result["far"]["over"])
    return {name: result[name] for name in RANKS}


def arguments(description, *, partition=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="Existing sparse records in base/ and far/"
    )
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--gpu", type=Path)
    if partition:
        parser.add_argument(
            "--check-partition",
            action="store_true",
            help="Check far on two ranks in addition to four",
        )
    args = parser.parse_args()
    if args.replay:
        if args.cpu or args.gpu:
            parser.error("Use --replay alone")
    else:
        if not args.cpu or not args.gpu:
            parser.error("Provide --cpu and --gpu for new trajectories")
        args.cpu, args.gpu = args.cpu.resolve(), args.gpu.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    return args


def main():
    args = arguments(__doc__)
    if args.replay:
        checked = analyze(args.replay, args.output)
    else:
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            root = Path(tmp)
            times = {k: generate(args, root, k, n) for k, n in RANKS.items()}
            (args.output / "timing.json").write_text(json.dumps(times, indent=2) + "\n")
            checked = analyze(root, args.output)
    d48.check_mach(checked)


if __name__ == "__main__":
    main()
