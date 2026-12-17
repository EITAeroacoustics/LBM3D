"""Small workstation comparison of disabled, GPU-only and published sampling."""

import argparse
import csv
import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from check_acceptance import BASE, check, group, invoke, prepare, surface


def problem():
    text = (
        BASE.replace("32 32 32", "48 48 48")
        + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    )
    for name, start in zip("abcde", (6, 4, 8, 6, 5)):
        text += surface(
            name,
            "box",
            cut_scale="half_cell" if name in "abc" else "cell",
            lower_corner=" ".join([str(start)] * 3),
            upper_corner=" ".join([str(start + 36)] * 3),
        )
    return text


def inventory():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader",
            "-i",
            os.environ.get("LBM_GPU_MAP", "0,1"),
        ],
        text=True,
    ).splitlines()


def chunks(lines, faces, ranks, width):
    counts = {(int(r), face): int(n) for r, face, n in lines}
    touch = {}
    offset = 0
    for face in faces:
        for rank in range(ranks):
            stop = offset + counts[rank, face]
            if stop > offset:
                for i in range(offset // width, (stop - 1) // width + 1):
                    touch.setdefault(i, set()).add(rank)
            offset = stop
    return dict(
        chunks=len(touch),
        shared=sum(len(s) > 1 for s in touch.values()),
        rank_touches=sum(map(len, touch.values())),
        writers_max=max(map(len, touch.values())),
    )


def measure(args, folder, faces, interval, ranks, cells=48**3):
    label = f"{faces}_{interval}_r{ranks}"
    (folder / "groups").write_text(
        group("monitor", " ".join(faces), interval, start_step=10 + interval)
    )
    before = inventory()
    log = invoke(folder, ranks, args.test, "package", "groups", 30, "bench", 3)
    after = inventory()
    (args.output / (label + ".log")).write_text(log)
    trials = []
    spans = []
    loads = []
    routes = []
    metadata = {}
    for line in log.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] in ("FWH_PART", "FWH_TIME", "FWH_BUFFER", "FWH_GROUP"):
            metadata[words[0]] = dict(item.split("=", 1) for item in words[1:])
        if "SPAN" in words:
            spans.append(words[words.index("SPAN") + 1 :])
        if "ROUTE" in words:
            route = words[words.index("ROUTE") + 1 :]
            if route[:2] == ["0", "write"]:
                routes.append(list(map(int, route[2:])))
        if "LOAD" in words:
            load = words[words.index("LOAD") + 1 :]
            if load[:2] == ["0", "write"]:
                loads.append(list(map(int, load[2:])))
        if words[0] == "TRIAL":
            _, rep, mode, build, seconds, rss = words
            trials.append(
                dict(
                    rep=int(rep),
                    mode=mode,
                    setup=float(build),
                    seconds=float(seconds),
                    rss_kib=int(rss),
                    **metadata,
                )
            )
            metadata = {}
    check(
        len(trials) == 9 and len(loads) == ranks and len(spans) == ranks * len(faces),
        (label, trials, spans, loads),
    )
    write = [t for t in trials if t["mode"] == "write"]
    group_info = write[0]["FWH_GROUP"]
    count = int(group_info["rows"])
    frames = 20 // interval
    check(
        sum(r[1] for r in loads) == count
        and sum(r[4] for r in loads) == sum(r[5] for r in loads)
        and sum(r[-1] for r in loads) == cells,
        loads,
    )
    durations = {
        mode: median(t["seconds"] for t in trials if t["mode"] == mode)
        for mode in ["off", "sample", "write"]
    }
    values = dict(
        faces=faces,
        interval=interval,
        ranks=ranks,
        rows=count,
        rows_per_cell=count / cells,
        frames=frames,
        peak_over_mean=float(group_info["peak_over_mean"]),
        sources=sum(r[2] for r in loads),
        remote=sum(r[4] for r in loads),
        device_plan_peak=max(r[6] for r in loads),
        pinned_plan_peak=max(r[7] for r in loads),
        buffer_peak=int(write[0]["FWH_BUFFER"]["max_bytes"]),
        rss_peak_kib=max(t["rss_kib"] for t in trials),
        batch=int(group_info["batch"]),
        rounds=int(group_info["rounds"]),
        **chunks(spans, faces, ranks, int(group_info["chunk_rows"])),
    )
    for mode, seconds in durations.items():
        values[mode + "_ms"] = seconds * 1000
        values[mode + "_setup_ms"] = 1000 * median(
            t["setup"] for t in trials if t["mode"] == mode
        )
        values[mode + "_step_ms"] = seconds * 1000 / 20
        values[mode + "_overhead_pct"] = 100 * (seconds / durations["off"] - 1)
        values[mode + "_extra_ms_per_frame"] = (
            (seconds - durations["off"]) * 1000 / frames
        )
    values["payload_MB_s"] = frames * count * 32 / 1e6 / durations["write"]
    for name, key in (
        ("gather", "FWH_TIME"),
        ("interpolate", "FWH_TIME"),
        ("wait", "FWH_TIME"),
        ("copy", "FWH_PART"),
        ("write", "FWH_PART"),
        ("seal", "FWH_PART"),
    ):
        values[name + "_stage_ms"] = 1000 * median(
            float(t[key]["max_" + name + "_s"]) for t in write
        )
    for name, key in (
        ("build", "FWH_TIME"),
        ("export_sync", "FWH_TIME"),
        ("import_enqueue", "FWH_TIME"),
        ("prepare", "FWH_PART"),
        ("select_digest", "FWH_PART"),
        ("store", "FWH_PART"),
    ):
        field = "max_" + name + "_s"
        if field in write[0][key]:
            values[name + "_stage_ms"] = 1000 * median(
                float(t[key][field]) for t in write
            )
    check(all(int(t["FWH_PART"]["frames"]) == frames for t in write), label)
    for rep in range(3):
        out = folder / f"batch{rep}"
        check((out / "Complete").is_file(), "missing marker")
        with h5py.File(out / "monitor/samples_000000.h5") as h:
            digest = hashlib.sha256()
            for key in sorted(h):
                for frame in h[key]:
                    digest.update(np.asarray(frame).tobytes())
            sig = digest.hexdigest()
            check(
                values.setdefault("sample_sha256", sig) == sig, "repeat sample mismatch"
            )
        if rep == 0:
            values["disk_bytes"] = sum(
                p.stat().st_size for p in out.rglob("*") if p.is_file()
            )
            with h5py.File(out / "monitor/geometry.h5") as h:
                rows = len(h["surfaces"][faces[0]]["area"])
            with h5py.File(out / "monitor/samples_000000.h5") as h:
                samples = h["samples"]
                check(samples.shape == (frames, count, 4), samples.shape)
                for key, frame_slice in [("one", slice(1)), ("window", slice(None))]:
                    times = []
                    for _ in range(3):
                        start = perf_counter()
                        data = samples[frame_slice, :rows, :]
                        times.append(perf_counter() - start)
                        check(np.isfinite(data).all(), key)
                    values[key + "_read_ms"] = median(times) * 1000
        shutil.rmtree(out)
    print("PASS", label, count, durations, flush=True)
    return dict(
        summary=values,
        loads=sorted(loads),
        routes=sorted(routes),
        spans=spans,
        trials=trials,
        gpus=[before, after],
    )


def main(args):
    args.output.mkdir(exist_ok=True, parents=True)
    if args.storage_probe:
        root = args.output.resolve()
        data = {}
        with (
            TemporaryDirectory(dir=root) as local,
            TemporaryDirectory(dir="/dev/shm") as memory,
        ):
            prepare(args, Path(local), problem())
            (Path(memory) / "package").symlink_to(Path(local) / "package")
            for name, directory in [("local", local), ("tmpfs", memory)]:
                args.output = root / "contrast" / name
                args.output.mkdir(parents=True, exist_ok=True)
                data[name] = measure(args, Path(directory), "abc", 1, 2)
        (root / "storage.json").write_text(json.dumps(data, indent=2) + "\n")
        return
    if args.weak:
        data = []
        for ranks in (1, 2):
            with TemporaryDirectory(dir=args.output.resolve()) as tmp:
                text = problem()
                if ranks == 2:
                    text = text.replace("48 48 48", "96 48 48") + surface(
                        "f",
                        "box",
                        cut_scale="half_cell",
                        lower_corner="54 6 6",
                        upper_corner="90 42 42",
                    )
                prepare(args, Path(tmp), text)
                data.append(
                    measure(
                        args, Path(tmp), "af"[:ranks], 2, ranks, cells=ranks * 48**3
                    )
                )
        check(
            data[1]["summary"]["rows"] == 2 * data[0]["summary"]["rows"],
            "weak scaling rows",
        )
        (args.output / "weak.json").write_text(json.dumps(data, indent=2) + "\n")
        return
    results = []
    if args.quick:
        with TemporaryDirectory(dir=args.output.resolve()) as tmp:
            folder = Path(tmp)
            text = (
                BASE + "grid.max_block_size_cells = 8\ngrid.blocking_factors = 8 8 8\n"
            )
            for name, lo, hi in [("a", 4, 28), ("b", 2, 18)]:
                text += surface(
                    name,
                    "box",
                    cut_scale="half_cell" if name == "b" else "cell",
                    lower_corner=" ".join([str(lo)] * 3),
                    upper_corner=" ".join([str(hi)] * 3),
                )
            prepare(args, folder, text)
            for faces in ("a", "ab"):
                for n in (1, 2):
                    results.append(measure(args, folder, faces, 1, n, 32**3))
        check(results[-1]["summary"]["remote"] > 0, "missing cross-rank route")
        # Weak pair: duplicate both the flow domain and the first shell.
        with TemporaryDirectory(dir=args.output.resolve()) as tmp:
            folder = Path(tmp)
            weak = text.replace("32 32 32", "64 32 32") + surface(
                "f", "box", lower_corner="36 4 4", upper_corner="60 28 28"
            )
            prepare(args, folder, weak)
            results.append(measure(args, folder, "af", 1, 2, 2 * 32**3))
        check(
            results[-1]["summary"]["rows"] == 2 * results[0]["summary"]["rows"],
            "weak rows",
        )
        if args.reference:
            baseline = json.loads(args.reference.read_text())
            check(len(baseline) == len(results), "quick matrix")
            for old, new in zip(baseline, results):
                check(old["loads"] == new["loads"], "different MPI layout")
                for key in ("faces", "ranks", "frames", "rows", "sample_sha256"):
                    check(old["summary"][key] == new["summary"][key], key)
                check(
                    len(new["routes"]) == new["summary"]["ranks"],
                    "missing route metrics",
                )
        (args.output / "trials.json").write_text(json.dumps(results, indent=2) + "\n")
        return
    with TemporaryDirectory(dir=args.output.resolve()) as tmp:
        folder = Path(tmp)
        prepare(args, folder, problem())
        for faces, interval in [
            ("d", 1),
            ("a", 1),
            ("abc", 1),
            ("abc", 2),
            ("abc", 5),
            ("abc", 10),
            ("abcde", 5),
        ]:
            for n in (1, 2):
                results.append(measure(args, folder, faces, interval, n))
                (args.output / "trials.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
    with (args.output / "scaling.csv").open("w", newline="") as stream:
        fields = list(results[0]["summary"]) + [
            mode + "_efficiency" for mode in ["off", "sample", "write"]
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for i, r in enumerate(results):
            row = r["summary"]
            if row["ranks"] == 2:
                for mode in ["off", "sample", "write"]:
                    key = mode + "_ms"
                    row[mode + "_efficiency"] = results[i - 1]["summary"][key] / (
                        2 * row[key]
                    )
            writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "test", "output"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--storage-probe", action="store_true")
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--weak", action="store_true")
    parser.add_argument(
        "--reference", type=Path, help="compare quick matrix to baseline trials.json"
    )
    options = parser.parse_args()
    if options.reference and not options.quick:
        parser.error("--reference requires --quick")
    main(options)
