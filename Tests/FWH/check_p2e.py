"""CPU MPI/HDF5 exercise for the four-surface manufactured V1 pair only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from write_p2b import xdmf

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample/fwh.xdmf"
sys.path.insert(0, str(HERE.parents[1]))
from Postprocess.FWH.replay import read_frames  # noqa: E402
from Postprocess.FWH.motion import moving_surfaces  # noqa: E402


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(entry):
    result = []
    for path in (entry, entry.with_suffix(".h5")):
        value = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(65536), b""):
                value.update(chunk)
        result.append(value.hexdigest())
    return result


def authorize(source, checkpoint):
    if checkpoint is None:
        return 0
    require(checkpoint["source"] == digest(source), "parent digest mismatch")
    count = checkpoint["count"]
    step = checkpoint["step"]
    with h5py.File(source.with_suffix(".h5"), "r") as file:
        attrs = file["Metadata"].attrs
        require(
            attrs["complete"] == 1
            and attrs["interval_steps"] == 2
            and attrs["start_step"] == 2,
            "unpublished or incompatible source",
        )
        require(
            0 < count <= attrs["committed_count"]
            and count == step // 2
            and file["Time/step"][count - 1] <= step,
            "invalid checkpoint prefix",
        )
    return count


def prepare(source, target, prefix):
    # Bootstrap only compact descriptors. Geometry, clocks and fields are MPIO.
    with (
        h5py.File(source.with_suffix(".h5"), "r") as src,
        h5py.File(target, "x", libver="v110") as dst,
    ):
        attrs = dst.create_group("Metadata").attrs
        attrs.update(src["Metadata"].attrs)
        attrs.modify("complete", 0)
        attrs.modify("committed_count", 0)
        clock = dst.create_group("Time")
        segments = [0, prefix] if prefix else [0]
        clock.create_dataset(
            "segment_start", data=segments, dtype="<i8", maxshape=(None,)
        )
        for name, region in src["Regions"].items():
            dst.create_group(f"Regions/{name}/Motion").attrs.update(
                region["Motion"].attrs
            )
        for name, surface in src["Surfaces"].items():
            group = dst.create_group(f"Surfaces/{name}")
            group.attrs.update(surface.attrs)
            group["Motion"] = dst[f"Regions/{group.attrs['region_id']}/Motion"]
            group.create_group("Geometry")
            group.create_group("Fields")


def stats(log, ranks, prefix, total):
    commits = []
    rows = {}
    for line in log.splitlines():
        if line.startswith("COMMIT "):
            commits.append(int(line.split()[1]))
        if line.startswith("RANK "):
            rank, local, first, owned, sent, geo, copied, written, *timing = (
                line.split()[1:]
            )
            require(int(rank) not in rows, line)
            rows[int(rank)] = list(
                map(int, (local, first, owned, sent, geo, copied, written))
            ) + list(map(float, timing))
    require(
        commits == [min(i + 2, total) for i in range(prefix, total, 2)]
        and sorted(rows) == list(range(ranks)),
        log,
    )
    active = min(3, ranks)
    width = 24 // active
    for rank, row in rows.items():
        count = width if rank < active else 0
        require(
            row[:3] == [count, rank * count, count]
            and row[3]
            == sum(
                (cell + 1) % active == rank and cell // width != rank
                for cell in range(24)
            )
            and row[5:7] == [count * 40 * prefix, count * 40 * (total - prefix)],
            (rank, row),
        )
        require(len(row) == 10 and np.isfinite(row).all() and min(row) >= 0, row)
    require(
        sum(row[4] for row in rows.values()) == geometry_bytes(), "static copy size"
    )
    return dict(commits=commits, ranks=rows)


def geometry_bytes():
    with h5py.File(SAMPLE.with_suffix(".h5"), "r") as file:
        return sum(
            ds.nbytes
            for group in file["Surfaces"].values()
            for ds in group["Geometry"].values()
        )


def run(
    exe, label, ranks, source=SAMPLE, checkpoint=None, total=4, stale=False, save_step=0
):
    before = digest(source)
    prefix = authorize(source, checkpoint)
    folder = exe.parent / label
    folder.mkdir()
    target = folder / "fwh.h5"
    entry = target.with_suffix(".xdmf")
    prepare(source, target, prefix)
    command = [
        "mpiexec",
        "--bind-to",
        "none",
        "-n",
        str(ranks),
        str(exe),
        str(source.with_suffix(".h5")),
        str(target),
        str(prefix),
        str(total),
        str(int(stale)),
        str(save_step),
    ]
    proc = subprocess.run(
        command,
        timeout=60,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
    )
    evidence = stats(proc.stdout, ranks, prefix, total)
    if save_step:
        values = [
            list(map(int, line.split()[1:]))
            for line in proc.stdout.splitlines()
            if line.startswith("CHECKPOINT ")
        ]
        require(values == [[save_step, save_step // 2]], values)
        evidence["checkpoint"] = values[0]

    with h5py.File(target, "r") as file:
        meta = file["Metadata"].attrs
        require(meta["complete"] == 1 and meta["committed_count"] == total, label)
        for key in ("step", "time"):
            ds = file["Time"][key]
            require(
                ds.chunks == (2,)
                and ds.id.get_create_plist().get_alloc_time()
                == h5py.h5d.ALLOC_TIME_EARLY,
                f"{ds.name}: clock allocation policy",
            )
        tree = xdmf(file)
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    require(set(folder.iterdir()) == {entry, target}, label)
    require(digest(source) == before, "source changed")
    if save_step:
        step, count = evidence["checkpoint"]
        (exe.parent / f"step{step}.json").write_text(
            json.dumps(dict(step=step, count=count, source=digest(entry)))
        )
    evidence.update(
        label=label,
        prefix=prefix,
        source=before,
        output=digest(entry),
        clock_copy_bytes=prefix * 16,
        clock_append_bytes=(total - prefix) * 16,
    )
    print(json.dumps(evidence, sort_keys=True), flush=True)
    return entry


def exact(actual, expected, where):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype
        and actual.tobytes() == expected.tobytes(),
        where,
    )


def verify(entry, total=4, prefix=0, stale=False, marker=False):
    reference = iter(read_frames(SAMPLE))
    frames = 0
    for row, frame in enumerate(read_frames(entry)):
        ref = next(reference)
        require(
            frame.row == row
            and frame.step == ref.step
            and frame.time == ref.time
            and frame.segment_start == (row == 0 or row == prefix),
            row,
        )
        require(
            frame.motions == ref.motions
            and frame.surfaces.keys() == ref.surfaces.keys(),
            row,
        )
        for name, surface in frame.surfaces.items():
            baseline = ref.surfaces[name]
            require(surface["attributes"] == baseline["attributes"], name)
            for key, value in surface["geometry"].items():
                exact(value, baseline["geometry"][key], (row, name, key))
            if stale and row >= 2:
                ref.fields[name]["velocity"][:, 0] += 1.0
            if marker and row == 0 and name == "rear_blades":
                ref.fields[name]["velocity"][0, 2] += 0.25
            for key, value in frame.fields[name].items():
                exact(value, ref.fields[name][key], (row, name, key))
        for (name, moved), (other, expected) in zip(
            moving_surfaces(frame), moving_surfaces(ref), strict=True
        ):
            require(name == other, name)
            for key, value in vars(moved).items():
                exact(value, getattr(expected, key), (row, name, key))
        frames += 1
    reference.close()
    require(frames == total, entry)
    print("PASS", entry.parent.name, frames * 24, "samples", flush=True)


def build(exe, hdf5):
    subprocess.run(
        [
            "mpicxx",
            "-std=c++17",
            "-DOMPI_SKIP_MPICXX",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{hdf5}/include",
            str(HERE / "p2e_mpi.cpp"),
            f"-L{hdf5}/lib",
            "-lhdf5",
            "-lm",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
        timeout=60,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, type=Path, help="Parallel HDF5 prefix")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "p2e_mpi"
        build(exe, args.hdf5)
        for ranks in (1, 2, 4):
            verify(run(exe, f"continuous{ranks}", ranks))
        for step, total in ((3, 1), (5, 4)):
            parent = run(
                exe, f"parent{step}", 2, total=total, stale=step == 5, save_step=step
            )
            verify(parent, total, stale=step == 5)
            count = step // 2
            checkpoint = json.loads((exe.parent / f"step{step}.json").read_text())
            verify(run(exe, f"resume{step}", 4, parent, checkpoint), prefix=count)
            if step == 5:
                for bad in (
                    dict(checkpoint, count=4),
                    dict(checkpoint, count=1),
                    dict(checkpoint, source=[]),
                ):
                    try:
                        authorize(parent, bad)
                    except ValueError as error:
                        print("REJECT", error)
                    else:
                        raise ValueError("invalid checkpoint authorized")
                # A second, deliberately distinct prefix rules out regeneration.
                marker = (
                    Path(shutil.copytree(parent.parent, exe.parent / "marker"))
                    / "fwh.xdmf"
                )
                with h5py.File(marker.with_suffix(".h5"), "r+") as file:
                    file["Surfaces/rear_blades/Fields/00000000/velocity"][0, 2] += 0.25
                verify(marker, stale=True, marker=True)
                verify(
                    run(
                        exe,
                        "resume_marker",
                        4,
                        marker,
                        dict(checkpoint, source=digest(marker)),
                    ),
                    prefix=count,
                    marker=True,
                )
    print("PASS P2-E")


if __name__ == "__main__":
    main()
