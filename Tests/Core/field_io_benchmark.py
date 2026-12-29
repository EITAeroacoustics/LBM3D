"""Paired workstation replay. Use a fresh results directory on the target disk."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")

ROOT = Path(__file__).resolve().parents[2]
check_mpi_exit = runpy.run_path(str(ROOT / "Benchmarks/TGV3D/mpi_log.py"))[
    "check_mpi_exit"
]
FIELDS = """plane.output = y
plane.axis = y
plane.position = 16
plane2.output = z
plane2.axis = z
plane2.position = 16
surface.output = surface
"""
VOLUME = "volume.output = volume\n"
# UniformFlow fixture with upper_corner and cell_counts both set to 384 352 8.
SLAB = (
    """plane.output = z
plane.axis = z
plane.position = 4
plane2.output = x
plane2.axis = x
plane2.position = 192
"""
    + VOLUME
)


def update_digest(digest, dataset):
    """Hash numeric fields in C order, independent of HDF5 chunk layout."""
    if not dataset.size:
        return
    # Slice complete leading-axis rows to keep the same byte order as
    # dataset[...].tobytes(). A single row may exceed the 1 MiB target.
    if dataset.nbytes <= 1 << 20:
        digest.update(dataset[...])
        return
    rows = len(dataset)
    batch = max(1, (1 << 20) // (dataset.nbytes // rows))
    for first in range(0, rows, batch):
        digest.update(dataset[first : first + batch])


def sync_outputs(path):
    """Measure the post-exit sync tail on this private trial directory only."""
    start = time.monotonic()
    allocated = 0
    for entry in sorted(path.iterdir()):
        if entry.suffix not in (".h5", ".xdmf"):
            continue
        with entry.open("r+b") as stream:
            os.fsync(stream.fileno())
            allocated += os.fstat(stream.fileno()).st_blocks * 512
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return time.monotonic() - start, allocated


def frame_summary(times):
    """Use the slowest rank for each step, excluding frame zero and warmup."""
    samples = sorted(times[11:])
    if not samples:
        raise ValueError("at least 11 steps required")
    return {
        "mean_ms": statistics.mean(samples) * 1000,
        "p95_ms": samples[(95 * len(samples) - 1) // 100] * 1000,
        "p99_ms": samples[(99 * len(samples) - 1) // 100] * 1000,
        "max_ms": samples[-1] * 1000,
    }


def selection_trace(text, ranks, sizes):
    """Verify each frame against the logical sizes of the closed datasets."""
    traces = {name: [[] for _ in range(ranks)] for name in sizes}
    for line in text.splitlines():
        if not line.startswith("FIELD_TRACE "):
            continue
        row = dict(item.split("=", 1) for item in line.split()[1:])
        name, rank = Path(row["file"]).name, int(row["rank"])
        assert name in traces and 0 <= rank < ranks, line
        counts = {
            key: int(row[key])
            for key in (
                "writes",
                "empty",
                "segments",
                "selection_bytes",
                "min_segment_bytes",
                "max_segment_bytes",
            )
        }
        size, n = counts["selection_bytes"], counts["segments"]
        low, high = counts["min_segment_bytes"], counts["max_segment_bytes"]
        writes, empty = counts["writes"], counts["empty"]
        assert writes > 0 and 0 <= empty <= writes and size == int(row["bytes"]), line
        if writes == empty:
            assert size == n == low == high == 0, line
        else:
            assert n >= writes - empty and 0 < low <= high, line
            assert (n - 1) * low + high <= size <= (n - 1) * high + low, line
        traces[name][rank].append(counts)
    for name, by_rank in traces.items():
        assert all(len(rows) == len(sizes[name]) for rows in by_rank), name
        for step, frame in enumerate(zip(*by_rank, strict=True)):
            assert len({row["writes"] for row in frame}) == 1, (name, step)
            total = sum(row["selection_bytes"] for row in frame)
            assert total == sizes[name][step], (name, step, total, sizes[name][step])
    return traces


def save_failed_launch(path, destination, cmd, binary, gpu_map, error, status):
    failed = path.rename(destination)
    record = {
        "command": cmd,
        "gpu_map": gpu_map,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "returncode": status,
        "error": str(error),
    }
    try:
        digest = hashlib.sha256()
        with binary.open("rb") as src:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                digest.update(chunk)
        record["binary_sha256"] = digest.hexdigest()
    except OSError as exc:
        record["binary_hash_error"] = str(exc)
    (failed / "failure.json").write_text(json.dumps(record, indent=2))


@contextmanager
def measured_run(binary, package, root, label, ranks, launch, fields, steps):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        config = (
            f"""package.directory = {package}
fluid.kinematic_viscosity = 0.02
run.max_steps = {steps}
log.resource_usage = 1
series.interval_steps = 1
"""
            + fields
        )
        (path / "run.inputs").write_text(config)
        cmd = [
            launch["mpirun"],
            *shlex.split(launch["mpi_options"]),
            "-np",
            str(ranks),
            *shlex.split(launch["rank_options"].get(str(ranks), "--bind-to none")),
            sys.executable,
            str(ROOT / "Benchmarks/TGV3D/rank_gpu.py"),
            str(binary),
            "--config",
            "run.inputs",
        ]
        log = root / (label + ".log")
        gpu_map = launch["gpu_maps"][str(ranks)]
        # Retain the private run until sync and readback have succeeded.
        status = None
        try:
            with log.open("x") as stream:
                start = time.monotonic()
                result = subprocess.run(
                    cmd,
                    cwd=path,
                    env=dict(os.environ, LBM_GPU_MAP=gpu_map),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=max(300, steps),
                )
                status = result.returncode
            yield path, log, time.monotonic() - start
        except Exception as error:
            try:
                save_failed_launch(
                    path,
                    log.with_suffix(".failed"),
                    cmd,
                    binary,
                    gpu_map,
                    error,
                    getattr(error, "returncode", status),
                )
            except OSError as capture_error:
                print(
                    f"Could not save {log} evidence: {capture_error}", file=sys.stderr
                )
            raise


def measure(
    binary,
    package,
    root,
    label,
    ranks,
    launch,
    fields,
    sync=False,
    steps=30,
    *,
    trace=False,
):
    import h5py

    reader = runpy.run_path(str(ROOT / "Postprocess/FWH/mpio.py"))["archive"]

    with measured_run(
        binary, package, root, label, ranks, launch, fields, steps
    ) as run:
        path, log, wall = run
        extra = {}
        if sync:
            tail, size = sync_outputs(path)
            extra.update(sync_s=tail, allocated_bytes=size, synced_wall_s=wall + tail)
        text = log.read_text()
        check_mpi_exit(text)
        ends = re.findall(
            r"^(?:CASE PACKAGE completed .*|AMReX \([^)]+\) finalized)$", text, re.M
        )
        if (
            len(ends) != 2
            or not ends[0].startswith(f"CASE PACKAGE completed step={steps} ")
            or not ends[1].startswith("AMReX ")
        ):
            raise ValueError(f"Incomplete field output run: {log}")
        phases = {}
        for phase in ("run", "finalize_outputs"):
            durations = re.findall(
                rf"LBM_RESOURCE phase={phase} rank=(\d+) seconds=([\d.e+-]+)", text
            )
            assert sorted(int(r) for r, _ in durations) == list(range(ranks)), log
            phases[phase] = dict((int(r), float(t)) for r, t in durations)
        rows = re.findall(
            r"LBM_RESOURCE phase=frame rank=(\d+) seconds=([\d.e+-]+) step=(\d+) peak_rss_kib=(\d+)",
            text,
        )
        elapsed = {(int(step), int(rank)): float(t) for rank, t, step, _ in rows}
        assert len(elapsed) == len(rows) == (steps + 1) * ranks, log
        times = [max(elapsed[i, r] for r in range(ranks)) for i in range(steps + 1)]
        digest = hashlib.sha256()
        schema = hashlib.sha256()
        payload = 0
        sizes = {}
        files = sorted(path.glob("*.h5"))
        assert len(files) == fields.count(".output = ")
        for file in files:
            if trace:
                sizes[file.name] = [0] * (steps + 1)
            assert file.with_suffix(".xdmf").is_file()
            with reader(file) as archive:
                assert set(archive) == {f"Step_{i}" for i in range(steps + 1)}

                def collect(name, dataset):
                    nonlocal payload
                    if isinstance(dataset, h5py.Dataset):
                        if trace:
                            step = int(name.partition("/")[0].removeprefix("Step_"))
                            sizes[file.name][step] += dataset.nbytes
                        if name.startswith(f"Step_{steps}/"):
                            payload += dataset.nbytes
                        entry = file.name, name, dataset.shape, dataset.dtype.str
                        schema.update(json.dumps(entry).encode())
                        digest.update(name.encode())
                        update_digest(digest, dataset)

                archive.visititems(collect)
        if trace:
            return dict(
                digest=digest.hexdigest(),
                schema=schema.hexdigest(),
                selections=selection_trace(text, ranks, sizes),
            )
        summary = frame_summary(times)
        return dict(
            gpu_map=launch["gpu_maps"][str(ranks)],
            wall_s=wall,
            **extra,
            first_ms=times[0] * 1000,
            **summary,
            finalize_ms=max(phases["finalize_outputs"].values()) * 1000,
            run_finalize_s=max(
                phases["run"][r] + phases["finalize_outputs"][r] for r in range(ranks)
            ),
            mib_s=payload / 2**20 * 1000 / summary["mean_ms"],
            bytes_per_frame=payload,
            peak_rss_kib=max(int(r[3]) for r in rows),
            digest=digest.hexdigest(),
            schema=schema.hexdigest(),
            frame_seconds=times,
        )


def launch_profile(counts, mpi_options=None):
    """Select allocated GPUs while preserving the workstation placement."""
    profile = json.loads(
        (ROOT / "Benchmarks/SquareDuctScaling/workstation.json").read_text()
    )
    if mpi_options is not None:
        profile["mpi_options"] = mpi_options
    select = runpy.run_path(str(ROOT / "Benchmarks/TGV3D/rank_gpu.py"))[
        "selected_devices"
    ]
    profile["gpu_maps"] = {
        str(n): ",".join(select(os.environ, n, profile["gpu_maps"][str(n)]))
        for n in counts
    }
    profile["rank_options"] = {
        str(n): profile["rank_options"].get(str(n), "--bind-to none") for n in counts
    }
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "package", "results"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--ranks", type=int, nargs="+", default=[4, 2, 1], choices=[1, 2, 4]
    )
    parser.add_argument(
        "--sync", action="store_true", help="Time output fsync after each solver exit"
    )
    parser.add_argument(
        "--mpi-options",
        help="Override common MPI options for both programs, retaining rank placement",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--case",
        choices=("mesh", "volume", "all", "slab"),
        default="mesh",
        help="slab requires a UniformFlow package with upper_corner and cell_counts both set to 384 352 8",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        help="Replay once per rank count with lbm3d_field_io_trace after all timed pairs",
    )
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    if len(set(args.ranks)) != len(args.ranks):
        parser.error("--ranks must be distinct")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.steps < 11:
        parser.error("--steps must include 10 warmup steps and at least one sample")
    root = args.results.resolve()
    root.mkdir()
    launch = launch_profile(args.ranks, args.mpi_options)
    (root / "launch.json").write_text(json.dumps(launch, indent=2))
    (root / "devices.txt").write_text(
        subprocess.check_output(["nvidia-smi", "-L"], text=True)
    )
    fields = {"mesh": FIELDS, "volume": VOLUME, "all": FIELDS + VOLUME, "slab": SLAB}[
        args.case
    ]
    records = {}
    for ranks in args.ranks:
        for rep in range(args.repeats):
            pair = ["baseline", "candidate"]
            for version in pair[:: (-1 if rep % 2 else 1)]:
                label = f"r{ranks}-{rep}-{version}"
                record = measure(
                    getattr(args, version).resolve(),
                    args.package.resolve(),
                    root,
                    label,
                    ranks,
                    launch,
                    fields,
                    args.sync,
                    args.steps,
                )
                if args.case == "slab":
                    assert (
                        record["bytes_per_frame"]
                        == (384 * 352 * 8 + 384 * 352 + 352 * 8) * 32
                    )
                records[label] = record
                print(
                    label,
                    record["first_ms"],
                    record["mean_ms"],
                    record["mib_s"],
                    flush=True,
                )
                (root / "results.json").write_text(json.dumps(records, indent=2))
            for key in ("digest", "schema"):
                assert (
                    records[f"r{ranks}-{rep}-baseline"][key]
                    == records[f"r{ranks}-{rep}-candidate"][key]
                ), key
        keys = [
            "first_ms",
            "mean_ms",
            "p95_ms",
            "p99_ms",
            "max_ms",
            "mib_s",
            "finalize_ms",
            "run_finalize_s",
            "wall_s",
        ]
        if args.sync:
            keys.extend(["sync_s", "synced_wall_s"])
        for key in keys:
            print(
                ranks,
                key,
                [
                    statistics.median(
                        records[f"r{ranks}-{i}-{v}"][key] for i in range(args.repeats)
                    )
                    for v in pair
                ],
                flush=True,
            )

    # Keep instrumented runs outside the production comparisons. Verify every
    # dataset first, then retain per-file, per-rank, per-frame selection counts.
    if args.trace:
        for ranks in args.ranks:
            label = f"r{ranks}-trace"
            trace = measure(
                args.trace.resolve(),
                args.package.resolve(),
                root,
                label,
                ranks,
                launch,
                fields,
                steps=args.steps,
                trace=True,
            )
            for key in ("digest", "schema"):
                assert trace[key] == records[f"r{ranks}-0-candidate"][key], key
            (root / f"{label}.json").write_text(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
