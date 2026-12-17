"""Small Linux CPU MPI resource matrix for the P2-E archive writer."""

import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np

from check_p2e import SAMPLE, build, exact, prepare, read_frames, require
from p2a_fixture import fixture, fields
from write_p2b import write_h5, xdmf

PROFILE = (
    "rss_start_kib rss_peak_kib batch_b scratch_b cache_b segments "
    "exchange_s fields_s slice_s clock_s commit_s arrival_lag_s append_s close_s writer_s"
).split()


def subdivide(mesh):
    """Split each planar fixture face into four, sharing edge midpoints."""
    points = mesh["vertices"]
    edges = {}
    faces = []

    def append(indices):
        points.append(np.mean([points[i] for i in indices], axis=0).tolist())
        return len(points) - 1

    for item in mesh["elements"]:
        loop = item["vertices"]
        mid = []
        for i, a in enumerate(loop):
            edge = tuple(sorted((a, loop[(i + 1) % len(loop)])))
            if edge not in edges:
                edges[edge] = append(edge)
            mid.append(edges[edge])
        if len(loop) == 3:
            faces.extend([[a, mid[i], mid[i - 1]] for i, a in enumerate(loop)])
            faces.append(mid)
        else:
            center = append(loop)
            faces.extend([[a, mid[i], center, mid[i - 1]] for i, a in enumerate(loop)])
    mesh["elements"] = [
        dict(surfel_id=i, vertices=loop) for i, loop in enumerate(faces)
    ]


def refined_source(root):
    data = fixture()
    data["frames"] = []
    for mesh in data["surfaces"].values():
        subdivide(mesh)
    path = root / "geometry.h5"
    with (
        h5py.File(path, "x") as file,
        h5py.File(SAMPLE.with_suffix(".h5"), "r") as base,
    ):
        write_h5(file, data)
        file["Metadata"].attrs.modify("complete", 0)
        for name, group in file["Surfaces"].items():
            geo = group["Geometry"]
            original = base["Surfaces"][name]["Geometry"]
            for key in ("area", "normal"):
                ref = np.repeat(original[key][:], 4, axis=0)
                np.testing.assert_allclose(
                    geo[key][:], ref / 4 if key == "area" else ref, rtol=0, atol=1e-12
                )
    return path


def memory(key):
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/self/status").read_text().splitlines()
            if line.startswith(key + ":")
        )
    )


def publish(path):
    # Fresh interpreter per case: keep XML's RSS separate from MPI and validation.
    start = memory("VmRSS")
    begin = perf_counter()
    with h5py.File(path, "r") as file:
        require(file["Metadata"].attrs["complete"] == 1, "unpublished archive")
        tree = xdmf(file)
    tree.write(path.with_suffix(".xdmf"), encoding="utf-8", xml_declaration=True)
    print(
        json.dumps(
            dict(
                xml_s=perf_counter() - begin,
                xml_start_kib=start,
                xml_peak_kib=memory("VmHWM"),
            )
        )
    )


def storage(path, hdf5, frames, cells):
    log = subprocess.check_output(
        [hdf5 / "bin/h5stat", "-S", path], text=True, timeout=30
    )

    def size(label):
        return int(re.search(re.escape(label) + r":\s+(\d+) bytes", log).group(1))

    metadata = size("File metadata")
    raw = size("Raw data")
    free = size("Amount/Percent of tracked free space")
    other = size("Unaccounted space")
    total = path.stat().st_size
    with h5py.File(path, "r") as file:
        geometry = sum(
            ds.nbytes
            for s in file["Surfaces"].values()
            for ds in s["Geometry"].values()
        )
        time_index = sum(ds.nbytes for ds in file["Time"].values())
        datasets = [0]

        def count(_, obj):
            if isinstance(obj, h5py.Dataset):
                datasets[0] += 1

        file.visititems(count)
    payload = frames * cells * 40
    require(datasets[0] == 27 + 12 * frames and time_index == frames * 16 + 8, log)
    require(
        geometry + time_index + payload == raw
        and total == raw + metadata + free + other,
        log,
    )
    return dict(
        geometry_b=geometry,
        time_index_b=time_index,
        payload_b=payload,
        metadata_b=metadata,
        free_b=free,
        other_b=other,
        h5_b=total,
        xml_b=path.with_suffix(".xdmf").stat().st_size,
        datasets=datasets[0],
    )


def verify(entry, source, frames, scale):
    count = 0
    with h5py.File(source, "r") as reference:
        for frame in read_frames(entry):
            count += 1
            require(
                (frame.step, frame.time, frame.segment_start)
                == (2 * count, 0.5 * count, count == 1),
                count,
            )
            for name, surface in frame.surfaces.items():
                if count == 1:
                    for key, array in surface["geometry"].items():
                        exact(
                            array,
                            reference["Surfaces"][name]["Geometry"][key][:],
                            (name, key),
                        )
                values = frame.fields[name]
                rows = np.column_stack(
                    (
                        values["density"],
                        values["velocity"],
                        values["pressure_fluctuation"],
                    )
                )
                ref = np.array([fields(name, i, frame.step) for i in range(len(rows))])
                exact(rows, ref, (name, count))
            require(
                sum(len(f["density"]) for f in frame.fields.values()) == 24 * scale,
                count,
            )
    require(count == frames, count)


def parse(log, ranks, active, scale, frames):
    rows = {}
    samples = {}
    commits = []
    for line in log.splitlines():
        if line.startswith("PROFILE "):
            _, rank, *values = line.split()
            require(int(rank) not in rows, line)
            rows[int(rank)] = dict(
                zip(
                    PROFILE,
                    [int(x) for x in values[:6]] + [float(x) for x in values[6:]],
                    strict=True,
                )
            )
        if line.startswith("RANK "):
            _, rank, *values = line.split()
            samples[int(rank)] = list(map(int, values[:7]))
        if line.startswith("COMMIT "):
            commits.append(int(line.split()[1]))
    require(
        commits == list(range(2, frames + 1, 2))
        and sorted(rows) == sorted(samples) == list(range(ranks)),
        log,
    )
    width = 24 * scale // active
    offsets = np.array([0, 6, 12, 16, 24]) * scale
    for rank, row in rows.items():
        local, first, owned, sent, geo, copied, written = samples[rank]
        n = width if rank < active else 0
        segments = (
            sum(first < b and first + n > a for a, b in zip(offsets, offsets[1:]))
            if n
            else 0
        )
        require(
            (local, first, owned, copied, written)
            == (n, n * rank, n, 0, n * frames * 40),
            samples,
        )
        require(
            sent
            == sum(
                (i + 1) % active == rank and i // width != rank
                for i in range(24 * scale)
            ),
            rank,
        )
        require(
            row["segments"] == segments * 3 * frames
            and row["batch_b"] == 2 * n * 40
            and row["scratch_b"] == 2 * n * 40,
            row,
        )
        require(
            all(np.isfinite(v) and v >= 0 for v in row.values())
            and row["rss_peak_kib"] >= row["rss_start_kib"] > 0,
            row,
        )
        require(
            row["writer_s"] >= row["append_s"] >= row["fields_s"] >= row["slice_s"] > 0,
            row,
        )
        row.update(
            rank=rank,
            local=n,
            samples=n * frames,
            sent_rows=sent * frames,
            geometry_local_b=geo,
            written_b=written,
        )
    return [rows[i] for i in range(ranks)]


def run(exe, hdf5, source, scale, frames, ranks, active):
    with TemporaryDirectory(dir=exe.parent) as tmp:
        path = Path(tmp) / "fwh.h5"
        start = perf_counter()
        prepare(source, path, 0)
        with h5py.File(path, "r+") as file:
            file["Metadata"].attrs.modify("end_step", frames * 2)
        prep = perf_counter() - start
        cmd = [
            "mpiexec",
            "--bind-to",
            "none",
            "-n",
            str(ranks),
            exe,
            source,
            path,
            "0",
            str(frames),
            "0",
            "0",
            str(scale),
            str(active),
        ]
        log = subprocess.check_output(cmd, text=True, timeout=90)
        rows = parse(log, ranks, active, scale, frames)
        xml = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from check_p2f import publish,Path,sys;publish(Path(sys.argv[1]))",
                    path,
                ],
                cwd=Path(__file__).resolve().parent,
                text=True,
                timeout=60,
            )
        )
        entry = path.with_suffix(".xdmf")
        require(set(path.parent.iterdir()) == {path, entry}, path)
        archive = storage(path, hdf5, frames, 24 * scale)
        require(
            sum(row["geometry_local_b"] for row in rows) == archive["geometry_b"],
            archive,
        )
        verify(entry, source, frames, scale)
        for row in rows:
            row.update(prep_s=prep, **xml, **archive)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    matrix = list(product((1, 4), (4, 40), ((1, 1), (2, 2), (4, 4), (4, 3))))
    records = []
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "profile"
        build(exe, args.hdf5)
        sources = {1: SAMPLE.with_suffix(".h5"), 4: refined_source(exe.parent)}
        for repeat in range(1, args.rounds + 1):
            for scale, frames, (ranks, active) in (
                matrix if repeat == 1 else reversed(matrix)
            ):
                rows = run(exe, args.hdf5, sources[scale], scale, frames, ranks, active)
                records.extend(
                    dict(
                        repeat=repeat,
                        cells=scale * 24,
                        frames=frames,
                        ranks=ranks,
                        active=active,
                        **row,
                    )
                    for row in rows
                )
                print("PASS", repeat, scale * 24, frames, ranks, active, flush=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    print("PASS P2-F", len(records), "rank records")


if __name__ == "__main__":
    main()
