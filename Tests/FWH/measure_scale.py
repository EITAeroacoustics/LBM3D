"""R3: vary one factor on a fixed, archived 32-cubed TGV signal."""

from observer_csv import write_observers
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from check_rebind import fixture, check


def rank_records(path, prefix, ranks):
    return [
        [
            {
                key: float(value)
                for key, value in (item.split("=") for item in line.split())
            }
            for line in (path / f"{prefix}.{i}").read_text().splitlines()
        ]
        for i in range(ranks)
    ]


def measure(
    work, exe, source, count, method, ranks=2, batch=2, bins=4, signals=None, limit=None
):
    points = " ".join(f"64 {16 + i % 4} {16 + i // 4}" for i in range(count))
    settings = (
        "eitfwh.domain = frequency\neitfwh.bins = " + " ".join(map(str, range(bins)))
        if method == "frequency"
        else ""
    )
    if limit:
        settings += f"\nresources.max_memory_mib_per_rank = {limit}"
    mode = "--check-config" if method == "check" else "--config"
    with TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp)
        write_observers(path, points)
        (path / "post").write_text(f"""post.module = eitfwh
input.directory = ../{source}
input.group = g
input.surfaces = shell
observer.file = observers.csv
input.batch_frames = {batch}
{settings}
output.file = result.h5
""")
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            "sh",
            "-c",
            'exec /usr/bin/time -o "rss.$OMPI_COMM_WORLD_RANK" -f "%M" "$@"',
            "post",
            exe.resolve(),
            mode,
            "post",
        ]
        start = perf_counter()
        result = subprocess.run(
            cmd,
            cwd=path,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=90,
            stdin=subprocess.DEVNULL,
        )
        elapsed = perf_counter() - start
        check(result.returncode == 0, result.stdout[-1600:])
        stats = {}
        for line in result.stdout.splitlines():
            if limit and line.startswith("EITFWH_MEMORY "):
                stats.update(
                    item.split("=", 1)
                    for item in line.split()[1:]
                    if item.startswith(("phase_cache_bytes=", "peak_rank_bytes="))
                )
            if line.startswith(("EITFWH_SCALE ", "EITFWH_RUN ")):
                stats.update(item.split("=", 1) for item in line.split()[1:])
        stats = {key: float(value) for key, value in stats.items() if key != "surface"}
        stats["wall_s"] = elapsed
        stats["rss_kib"] = [int((path / f"rss.{i}").read_text()) for i in range(ranks)]
        if (path / "acoustic.0").exists():
            stats["rank_stats"] = rank_records(path, "acoustic", ranks)
        output = path / "result.h5"
        if method == "check":
            check(not output.exists() and "CONFIG_OK" in result.stdout, "check")
        else:
            digest = hashlib.sha256()
            with h5py.File(output) as f:
                check(f.attrs["complete"] == 1 and len(f["shell"]) == count, "result")
                for obs in range(count):
                    g = f[f"shell/{obs}"]
                    if signals is not None:
                        signals.append(
                            g["p_total_real"][:] + 1j * g["p_total_imag"][:]
                            if method == "frequency"
                            else g["p_total"][:]
                        )
                    for field in sorted(g):
                        x = g[field][:]
                        check(np.isfinite(x).all(), field)
                        digest.update(repr((obs, field, x.shape, x.dtype.str)).encode())
                        digest.update(x.tobytes())
                    check(
                        np.ptp(
                            g["p_total_real" if method == "frequency" else "p_total"][:]
                        )
                        > 1e-12,
                        "signal",
                    )
            stats["digest"] = digest.hexdigest()
        return stats


def matrix(work, programs, repeats):
    cases = [
        ("single", 1, "check"),
        ("same", 1, "check"),
        ("changed", 1, "check"),
        ("changed", 16, "check"),
        ("single", 1, "time"),
        ("changed", 1, "time"),
        ("changed", 16, "time"),
        ("changed", 16, "time", 1),
        ("changed", 16, "time", 2, 16),
        ("changed", 1, "frequency"),
        ("changed", 16, "frequency"),
    ]
    records = {}
    for repeat in range(repeats):
        for case in cases:
            key = "_".join(map(str, case))
            data = records.setdefault(key, {})
            for label, exe in programs[:: (-1 if repeat % 2 else 1)]:
                stats = measure(work, exe, *case)
                for earlier in data.values():
                    check(stats.get("digest") == earlier[0].get("digest"), (label, key))
                data.setdefault(label, []).append(stats)
                print(
                    key,
                    label,
                    *[
                        round(1000 * stats.get(k, 0), 2)
                        for k in (
                            "total_s",
                            "plan_s",
                            "geometry_s",
                            "integral_s",
                            "output_s",
                        )
                    ],
                    flush=True,
                )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("post", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    programs = [("current", args.post)]
    if args.baseline:
        programs.insert(0, ("baseline", args.baseline))
    if args.reference:
        programs.insert(0, ("reference", args.reference))
    with TemporaryDirectory() as tmp:
        work = args.archives.resolve() if args.archives else Path(tmp)
        if not args.archives:
            folder = args.post.resolve().parent
            fixture(work, folder / "lbm3d_preprocess", folder / "lbm3d")
        results = matrix(work, programs, args.repeat)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
