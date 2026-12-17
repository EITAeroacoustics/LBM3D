"""Small CPU MPI FW-H preprocessing regression. Linux, Open MPI and GNU time."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import shutil

import h5py
import numpy as np
from check_geometry import BASE, check, surface
from check_seams import compare, configuration, rings, shapes


def cases():
    for depth, width in [(0, 14), (1, 14), (2, 14), (3, 14), (2, 8), (2, 20)]:
        text = BASE + "grid.max_block_size_cells = 8\ngrid.blocking_factors = 2 2 2\n"
        if depth:
            text += "refinement.mode = regions\n"
        for level in range(1, depth + 1):
            region = f"refinement.r{level}"
            text += f"{region}.level = {level}\n"
            for side, sign in (("lower", -1), ("upper", 1)):
                coords = [x + sign * 8 / 2**level for x in (8, 16, 16)]
                text += f"{region}.{side}_corner = " + " ".join(map(str, coords)) + "\n"
        lo, hi = 16 - width // 2, 16 + width // 2
        yield (
            f"gap{depth}_width{width}",
            text
            + surface(
                "shell",
                "box",
                lower_corner=f"9 {lo} {lo}",
                upper_corner=f"{9 + width} {hi} {hi}",
            ),
        )
    yield "curved", configuration(16) + shapes()
    yield (
        "thin",
        configuration(8, upper=5)
        + surface("side", "sphere", center="4.13 8.14 8.21", radius=1.83),
    )


def digest(directory):
    # Compare logical bytes in file order, including signed zeros, rather
    # than internal HDF5 allocation addresses and object timestamps.
    result = {}

    def record(name, obj):
        h = hashlib.sha256()

        def add(key, values):
            v = np.asarray(values)
            h.update(repr((key, v.dtype.str, v.shape)).encode())
            h.update(v.tobytes())

        for key in sorted(obj.attrs):
            add(key, obj.attrs[key])
        if isinstance(obj, h5py.Dataset):
            add(name, obj[...])
        result[name] = h.hexdigest()

    with h5py.File(directory / "Fwh/Geometry.h5") as h:
        record("/", h)
        h.visititems(record)
        blocks = sum(
            int(np.count_nonzero(np.diff(face["block_surfel_offsets"][:])))
            for face in h["surfaces"].values()
        )
    for name in ("Header", "Fwh/Geometry.xdmf"):
        result[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    return result, blocks


def measure(exe, text, ranks, save=None):
    with TemporaryDirectory(prefix="fwh_s3_") as tmp:
        folder = Path(tmp)
        (folder / "input").write_text(text.replace("unused", "pkg"))
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            "sh",
            "-c",
            'exec /usr/bin/time -f "%M %e" -o "stats.$OMPI_COMM_WORLD_RANK" "$@"',
            "measure",
            str(exe),
            "--config",
            "input",
        ]
        start = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
            stdin=subprocess.DEVNULL,
        )
        wall = time.monotonic() - start
        check(proc.returncode == 0, proc.stdout[-2000:])
        stats = []
        for rank in range(ranks):
            rss, seconds = (folder / f"stats.{rank}").read_text().split()
            stats.append(dict(rank=rank, rss_kib=int(rss), seconds=float(seconds)))
        levels = []
        for line in proc.stdout.splitlines():
            if line.startswith("FWH_CUT "):
                fields = dict(item.split("=", 1) for item in line.split()[1:])
                levels.append(
                    {
                        key: float(value) if key == "seconds" else int(value)
                        for key, value in fields.items()
                    }
                )
        check((folder / "pkg/Complete").is_file(), "incomplete package")
        if save:
            shutil.copyfile(folder / "pkg/Fwh/Geometry.h5", save)
        signatures, blocks = digest(folder / "pkg")
        return dict(
            wall_s=wall,
            ranks=stats,
            levels=levels,
            nonempty_blocks=blocks,
            signatures=signatures,
        )


def aligned(exe, ranks):
    # The lower-index cell owns the tie even when EB2 cuts its neighbour.
    with TemporaryDirectory(prefix="fwh_boundary_") as tmp:
        paths = [Path(tmp) / str(block) for block in (8, 32)]
        for path in paths:
            text = (
                BASE
                + f"grid.max_block_size_cells = {path.name}\ngrid.blocking_factors = 2 2 2\n"
            )
            text += surface(
                "shell", "box", lower_corner="8 8 8", upper_corner="24 24 24"
            )
            measure(exe, text, ranks if path == paths[0] else 1, path)
        with h5py.File(paths[0]) as a, h5py.File(paths[1]) as b:
            faces = [h["surfaces/shell"] for h in (a, b)]
            for face in faces:
                rings(face)
                area = face["area"][:]
                check(len(area) == 1536 and np.all(area == 1), "aligned area")
            compare(*faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--aligned",
        action="store_true",
        help="also compare block-aligned shell against a single block",
    )
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    if args.aligned:
        aligned(args.exe.resolve(), args.ranks)
    ref = json.loads(args.reference.read_text()) if args.reference else None
    results = {}
    for name, text in cases():
        data = measure(args.exe.resolve(), text, args.ranks)
        if ref:
            current = data["signatures"]
            old = ref[name]["signatures"]
            check(
                current == old,
                (
                    name,
                    [
                        key
                        for key in current.keys() | old.keys()
                        if current.get(key) != old.get(key)
                    ],
                ),
            )
        results[name] = data
        print(
            name,
            [item["rss_kib"] for item in data["ranks"]],
            round(data["wall_s"], 3),
            len(data["levels"]),
            flush=True,
        )
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
