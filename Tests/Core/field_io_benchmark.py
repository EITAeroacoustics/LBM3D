"""Paired workstation replay. Use a fresh results directory on the target disk."""

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
FIELDS = """plane.output = y
plane.axis = y
plane.position = 16
plane2.output = z
plane2.axis = z
plane2.position = 16
surface.output = surface
"""
VOLUME = "volume.output = volume\n"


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


def measure(binary, package, root, label, ranks, launch, fields):
    import h5py

    reader = runpy.run_path(str(ROOT / "Postprocess/FWH/subfiles.py"))["archive"]

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        config = (
            f"""package.directory = {package}
fluid.kinematic_viscosity = 0.02
run.max_steps = 30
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
        with log.open("w") as stream:
            subprocess.run(
                cmd,
                cwd=path,
                env=dict(os.environ, LBM_GPU_MAP=launch["gpu_maps"][str(ranks)]),
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
        rows = re.findall(
            r"LBM_RESOURCE phase=frame rank=(\d+) seconds=([\d.e+-]+) step=(\d+) peak_rss_kib=(\d+)",
            log.read_text(),
        )
        elapsed = {(int(step), int(rank)): float(t) for rank, t, step, _ in rows}
        assert len(elapsed) == len(rows) == 31 * ranks, log
        times = [max(elapsed[i, r] for r in range(ranks)) for i in range(31)]
        digest = hashlib.sha256()
        schema = hashlib.sha256()
        payload = 0
        files = sorted(path.glob("*.h5"))
        assert len(files) == fields.count(".output = ")
        for file in files:
            assert file.with_suffix(".xdmf").is_file()
            with reader(file) as archive:
                assert len(archive) == 31

                def collect(name, dataset):
                    nonlocal payload
                    if isinstance(dataset, h5py.Dataset):
                        if name.startswith("Step_30/"):
                            payload += dataset.nbytes
                        entry = file.name, name, dataset.shape, dataset.dtype.str
                        schema.update(json.dumps(entry).encode())
                        digest.update(name.encode())
                        update_digest(digest, dataset)

                archive.visititems(collect)
        mean = statistics.mean(times[11:])
        return dict(
            first_ms=times[0] * 1000,
            mean_ms=mean * 1000,
            mib_s=payload / 2**20 / mean,
            bytes_per_frame=payload,
            peak_rss_kib=max(int(r[3]) for r in rows),
            digest=digest.hexdigest(),
            schema=schema.hexdigest(),
            frame_seconds=times,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "package", "results"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--ranks", type=int, nargs="+", default=[4, 2, 1], choices=[1, 2, 4]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--case", choices=("mesh", "volume", "all"), default="mesh")
    args = parser.parse_args()
    root = args.results.resolve()
    root.mkdir()
    launch = json.loads(
        (ROOT / "Benchmarks/SquareDuctScaling/workstation.json").read_text()
    )
    (root / "devices.txt").write_text(
        subprocess.check_output(["nvidia-smi", "-L"], text=True)
    )
    fields = {"mesh": FIELDS, "volume": VOLUME, "all": FIELDS + VOLUME}[args.case]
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
        for key in ("first_ms", "mean_ms", "mib_s"):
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


if __name__ == "__main__":
    main()
