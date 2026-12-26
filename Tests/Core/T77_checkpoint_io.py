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
from block_archive import open_archive, blocks, digest as archive_digest  # noqa: E402
from T74_mpi_profile import node_placement  # noqa: E402


def trial_order(driver, repeats):
    """Alternate paired trials to limit filesystem warm-up and order bias."""
    for trial in range(repeats):
        pair = ("mpio", "subfiling") if driver == "both" else (driver,)
        for selected in reversed(pair) if trial % 2 else pair:
            yield trial, selected


def signature(folder, expected_driver=None):
    """Compare the same logical AA state across different writer maps."""

    raw = (folder / "Header").read_bytes()
    header = raw.splitlines(keepends=True)
    if not header or len(header[0].split(maxsplit=3)) != 4:
        raise ValueError(f"Invalid checkpoint header in {folder}")
    magic, step, levels, tag = header[0].split(maxsplit=3)
    driver = {b"mpio storage=1\n": "mpio", b"subfiling\n": "subfiling"}.get(tag)
    if (
        magic != b"LBM3D_RESTART_HDF5_2"
        or driver is None
        or (expected_driver is not None and driver != expected_driver)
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
        with open_archive(path / "State.h5") as archive:
            if (archive.attrs.get("exaflow_mpio") == 1) != (driver == "mpio"):
                raise ValueError(f"Header and storage disagree in {path}")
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


def archive_buffers(text, phase, driver="subfiling"):
    """Check individual transfers and retained scratch separately from the FAB."""
    rows = [
        line
        for line in text.splitlines()
        if line.startswith(f"LBM_HDF5 {phase} driver={driver} ")
    ]
    keys = ("max_batch_bytes", "max_block_bytes", "max_staging_bytes")
    if not rows:
        raise ValueError("missing HDF5 transfer statistics")
    maxima = dict.fromkeys(keys, 0)
    for row in rows:
        fields = dict(item.split("=", 1) for item in row.split()[2:])
        batch, block, staging = (int(fields.get(k, -1)) for k in keys)
        limit = 32 * 2**20
        if not (0 < batch <= limit and block > 0 and 0 <= staging <= limit):
            raise ValueError(f"invalid archive buffer accounting: {row}")
        for key in keys:
            maxima[key] = max(maxima[key], int(fields[key]))
    return maxima


def checkpoint_writes(text, read, driver="subfiling"):
    writes = re.findall(
        r"^LBM_CHECKPOINT path=(\S+) step=(\d+) format=hdf5 driver=(\S+) "
        r"bytes=(\d+) seconds=(\S+)",
        text,
        re.M,
    )
    expected = [("resumed_2", 2)] if read else [("state_1", 1), ("state_2", 2)]
    if [(path, int(step)) for path, step, *_ in writes] != expected or any(
        actual != driver for _, _, actual, _, _ in writes
    ):
        raise ValueError("Missing or unexpected checkpoint publication")
    samples = [(int(size), float(t)) for _, _, _, size, t in writes]
    if not all(size > 0 and math.isfinite(t) and t > 0 for size, t in samples):
        raise ValueError("Invalid checkpoint size or duration")
    return samples


def restart_time(text, state):
    samples = re.findall(r"^LBM_RESTART_LEVEL path=(\S+) seconds=(\S+)", text, re.M)
    expected = {f"{state.name}/{path.name}" for path in state.glob("AA_*")}
    times = [float(t) for _, t in samples]
    if (
        not expected
        or len(samples) != len(expected)
        or {path for path, _ in samples} != expected
        or not all(math.isfinite(t) and t > 0 for t in times)
    ):
        raise ValueError("Missing, duplicate or invalid level timer")
    return sum(times)


def run(args, work, trial, read, driver):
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
            "lbm3d.mapping=weighted_knapsack",
        ]
    else:
        command += ["checkpoint.interval=1", "checkpoint.prefix=state"]
    command.append(f"checkpoint.hdf5_driver={driver}")
    phase = "read" if read else "write"
    log = args.output / f"{trial}-{driver}-{phase}.log"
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
    if f"LBM_HDF5 {phase} driver={driver} " not in text:
        raise RuntimeError(f"Wrong driver in {log}")
    if f"LBM_CHECKPOINT_DRIVER requested={driver} driver={driver}" not in text:
        raise RuntimeError(f"Wrong checkpoint driver selection in {log}")
    if read and f"LBM_RESTART path=state_1 step=1 driver={driver}" not in text:
        raise RuntimeError(f"Wrong restart driver in {log}")
    writes = checkpoint_writes(text, read, driver)
    samples = re.findall(
        r"LBM_TEST_RSS rank=(\d+) host=(\S+) kib=(\d+) gpu=(\S+)", text
    )
    nodes = node_placement(
        ((rank, host, gpu) for rank, host, _, gpu in samples), ranks, args.min_nodes
    )
    metrics = dict(
        **archive_buffers(text, phase, driver),
        wall_s=elapsed,
        ranks=ranks,
        log=log.name,
        hosts=sorted(nodes),
        gpu_to_rank=nodes,
        peak_rss_kib={rank: int(value) for rank, _, value, _ in samples},
    )
    if read:
        metrics["read_s"] = restart_time(text, work / "state_1")
    else:
        metrics["bytes"] = [size for size, _ in writes]
        metrics["write_s"] = [t for _, t in writes]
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
    parser.add_argument(
        "--driver",
        choices=("mpio", "subfiling", "both"),
        default="mpio",
        help="Use both for interleaved MPIO/Subfiling trials (repeats per driver)",
    )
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
    expected = None
    records = []
    for trial, driver in trial_order(args.driver, args.repeats):
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            work = Path(tmp)
            write = run(args, work, trial, False, driver)
            read = run(args, work, trial, True, driver)
            reference = signature(work / "state_2", driver)
            if expected is None:
                expected = reference
            if reference != expected:
                raise AssertionError("Unstable continuous run")
            if signature(work / "resumed_2", driver) != expected:
                raise AssertionError("Restored AA state differs from continuous run")
            record = dict(
                trial=trial,
                smagorinsky_cs=args.smagorinsky_cs,
                driver=driver,
                write=write,
                read=read,
                blocks=expected[0],
                sha256=expected[1],
            )
            records.append(record)
            with (args.output / "results.jsonl").open("a") as output:
                print(json.dumps(record), file=output)
            print(json.dumps(record), flush=True)
    (args.output / "summary.json").write_text(
        json.dumps(io_summary(records), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
