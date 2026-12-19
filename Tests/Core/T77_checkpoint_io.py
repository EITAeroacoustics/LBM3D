"""Measure synchronized writes and remapped reads on a shared filesystem."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import blocks, digest as archive_digest  # noqa: E402
from T74_mpi_profile import node_placement  # noqa: E402


def signature(folder):
    """Compare the same logical AA state across different writer maps."""
    import h5py

    raw = (folder / "Header").read_bytes()
    header = raw.splitlines(keepends=True)
    if not header or len(header[0].split()) != 4:
        raise ValueError(f"Invalid checkpoint header in {folder}")
    magic, step, levels, driver = header[0].split()
    if (
        magic != b"LBM3D_RESTART_HDF5_2"
        or driver != b"mpio"
        or (folder / "Complete").read_bytes()
        != magic + f" {archive_digest(raw, 0)}\n".encode()
        or not 0 < int(levels) < len(header)
        or header[1 + int(levels) : 1 + 2 * int(levels)]
        != [f"{i} {int(step) << i}\n".encode() for i in range(int(levels))]
    ):
        raise ValueError(f"Invalid checkpoint identity or level clock in {folder}")
    digest = hashlib.sha256(
        step + b" " + levels + b"\n" + b"".join(header[1 + int(levels) :])
    )
    count = 0
    for level in range(int(levels)):
        path = folder / f"AA_{level}"
        with h5py.File(path / "State.h5") as archive:
            values = archive["AA"]
            width = values.dtype.itemsize
            for block in blocks(path):
                digest.update(str(block.relative_to(folder)).encode() + b"\0")
                if block.offset % width or block.length % width:
                    raise ValueError("Unaligned AA block")
                for offset in range(0, block.length, 1 << 20):
                    first = (block.offset + offset) // width
                    length = min(block.length - offset, 1 << 20) // width
                    digest.update(values[first : first + length].tobytes())
                count += 1
    if not count:
        raise ValueError("Missing checkpoint")
    return count, digest.hexdigest()


def run(args, work, mode, trial, read):
    ranks = args.read_ranks if read else args.ranks
    command = ["mpirun", *shlex.split(args.mpi_options), "-np", str(ranks)]
    command += ["env", f"LD_PRELOAD={args.output}/rss.so"]
    command += [
        "python3",
        str(ROOT / "Benchmarks/TGV3D/rank_gpu.py"),
        str(args.solver),
        f"package.path={args.package}",
        f"physics.nu={args.nu}",
        "amrex.the_arena_init_size=0",
        "max_step=2",
    ]
    if args.smagorinsky_cs is not None:
        command += [
            "turbulence.model=smagorinsky",
            f"turbulence.cs={args.smagorinsky_cs}",
        ]
    if read:
        command += [
            "restart.path=state_1",
            "checkpoint.prefix=resumed",
            "checkpoint.hdf5_driver=mpio",
            "lbm3d.mapping=weighted_knapsack",
        ]
    else:
        command += ["checkpoint.interval=1", "checkpoint.prefix=state"]
        command += [f"checkpoint.hdf5_driver={mode}"]
    phase = "read" if read else "write"
    log = args.output / f"{trial}-{mode}-{phase}.log"
    start = time.monotonic()
    with log.open("w") as output:
        result = subprocess.run(
            command,
            cwd=work,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            env=dict(os.environ, LBM_GPU_MAP=args.gpu_map),
        )
    elapsed = time.monotonic() - start
    result.check_returncode()
    text = log.read_text()
    if "CASE PACKAGE completed step=2" not in text:
        raise RuntimeError(f"Incomplete run in {log}")
    if f"LBM_HDF5 {phase} driver={mode} " not in text:
        raise RuntimeError(f"Wrong driver in {log}")
    writer = "mpio" if read else mode
    if f"LBM_CHECKPOINT_DRIVER requested={writer} driver={writer}" not in text:
        raise RuntimeError(f"Wrong checkpoint driver selection in {log}")
    if read and f"LBM_RESTART path=state_1 step=1 driver={mode}" not in text:
        raise RuntimeError(f"Wrong restart driver in {log}")
    writes = re.findall(
        rf"^LBM_CHECKPOINT .* format=hdf5 driver={writer} bytes=(\d+) seconds=(\S+)",
        text,
        re.M,
    )
    if len(writes) != (1 if read else 2):
        raise RuntimeError(f"Missing checkpoint in {log}")
    samples = re.findall(
        r"LBM_TEST_RSS rank=(\d+) host=(\S+) kib=(\d+) gpu=(\S+)", text
    )
    nodes = node_placement(
        ((rank, host, gpu) for rank, host, _, gpu in samples), ranks, args.min_nodes
    )
    buffers = re.findall(
        rf"^LBM_HDF5 {phase} driver={mode} .*max_batch_bytes=(\d+) max_block_bytes=(\d+)",
        text,
        re.M,
    )
    if not buffers or any(
        not 0 < int(batch) <= 32 * 2**20 or int(block) <= 0 for batch, block in buffers
    ):
        raise RuntimeError(f"Invalid batch or block accounting in {log}")
    metrics = dict(
        max_batch_bytes=max(int(batch) for batch, _ in buffers),
        max_block_bytes=max(int(block) for _, block in buffers),
        wall_s=elapsed,
        ranks=ranks,
        log=log.name,
        hosts=sorted(nodes),
        gpu_to_rank=nodes,
        peak_rss_kib={rank: int(value) for rank, _, value, _ in samples},
    )
    if read:
        samples = re.findall(r"^LBM_RESTART_LEVEL .* seconds=(\S+)", text, re.M)
        if len(samples) != len(list((work / "state_1").glob("AA_*"))):
            raise ValueError("Missing level timer")
        metrics["read_s"] = sum(map(float, samples))
    else:
        metrics["bytes"] = [int(x) for x, _ in writes]
        metrics["write_s"] = [float(t) for _, t in writes]
        metrics["files"] = sum(p.is_file() for p in (work / "state_1").rglob("*"))
    return metrics


def io_summary(records):
    """Compare effective AA payloads without counting reader rewrites as writes."""
    summary = {}
    for driver in sorted({record["driver"] for record in records}):
        trials = [record for record in records if record["driver"] == driver]
        saves = [
            (size, elapsed)
            for trial in trials
            for size, elapsed in zip(
                trial["write"]["bytes"], trial["write"]["write_s"], strict=True
            )
        ]
        # Every read resumes the first checkpoint, never the second one.
        restores = [
            (trial["write"]["bytes"][0], trial["read"]["read_s"]) for trial in trials
        ]
        row = {
            "trials": len(trials),
            "max_files_step1": max(r["write"]["files"] for r in trials),
            "max_rank_rss_kib": max(
                max(r[phase]["peak_rss_kib"].values())
                for r in trials
                for phase in ("write", "read")
            ),
        }
        for operation, samples in (("write", saves), ("read", restores)):
            if not samples or not all(
                size > 0 and math.isfinite(elapsed) and elapsed > 0
                for size, elapsed in samples
            ):
                raise ValueError("Invalid AA payload or checkpoint timing")
            row[operation] = {
                "samples": len(samples),
                "median_seconds": statistics.median(t for _, t in samples),
                "max_seconds": max(t for _, t in samples),
                "median_MB_per_second": statistics.median(
                    b / t / 1e6 for b, t in samples
                ),
            }
        summary[driver] = row
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument(
        "output",
        type=Path,
        help="New shared directory for logs and temporary checkpoints",
    )
    parser.add_argument("--smagorinsky-cs", type=float)
    parser.add_argument("--nu", type=float, required=True)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--read-ranks", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--mpi-options", default="--bind-to none")
    parser.add_argument(
        "--min-nodes",
        type=int,
        default=1,
        help="minimum distinct MPI hosts for both write and read",
    )
    parser.add_argument("--gpu-map", default="0,1,2,3")
    parser.add_argument("--subfiling", action="store_true")
    args = parser.parse_args()
    if min(args.ranks, args.read_ranks, args.repeats, args.timeout) < 1:
        parser.error("Counts must be positive")
    if not 1 <= args.min_nodes <= min(args.ranks, args.read_ranks):
        parser.error("--min-nodes must fit both writer and reader rank counts")
    args.solver = args.solver.resolve(strict=True)
    args.package = args.package.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True)
    subprocess.run(
        [
            "mpicxx",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("checkpoint_rss.cpp")),
            "-o",
            str(args.output / "rss.so"),
        ],
        check=True,
    )
    modes = ["mpio"]
    if args.subfiling:
        modes.append("subfiling")
    expected = None
    records = []
    for trial in range(args.repeats):
        for mode in modes:
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                work = Path(tmp)
                write = run(args, work, mode, trial, False)
                read = run(args, work, mode, trial, True)
                if mode == "mpio":
                    reference = signature(work / "state_2")
                    if expected is None:
                        expected = reference
                    if reference != expected:
                        raise AssertionError("Unstable continuous run")
                if signature(work / "resumed_2") != expected:
                    raise AssertionError(
                        "Restored AA state differs from continuous run"
                    )
                record = dict(
                    trial=trial,
                    smagorinsky_cs=args.smagorinsky_cs,
                    driver=mode,
                    write=write,
                    read=read,
                    blocks=expected[0],
                    sha256=expected[1],
                )
                records.append(record)
                with (args.output / "results.jsonl").open("a") as output:
                    print(json.dumps(record), file=output)
                print(json.dumps(record), flush=True)
        modes = modes[1:] + modes[:1]
    (args.output / "summary.json").write_text(
        json.dumps(io_summary(records), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
