"""Profile the T76 five-level D96 fixture and remapped V24 reads on demand."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "Benchmarks" / "RefinedSphere3D"))
from block_archive import blocks, checked_records, digest as python_digest  # noqa: E402
from generate_d96_box_wake import (  # noqa: E402
    L0_CELLS,
    SPONGE_WIDTH,
    d96_package_layout,
    generate,
    sponge_settings,
)
from sphere_layout_reference import Box  # noqa: E402
from sphere_test_common import (  # noqa: E402
    IBM_LOAD,
    parse_loads,
    sha256_file,
)
from T33_sparse_sphere import D48_BINARY_STL_SHA256, DONE, RUN  # noqa: E402
from T34_sparse_sphere_bits import (  # noqa: E402
    D96_BOX_LAYOUT_SHA256,
    input_values,
    reviewed_sphere_geometry,
)

READ_RANKS = {1: 4, 2: 1, 4: 2}
# The physical domain spans (384, 192, 192). L0 dx=2, L4 dx=1/8,
# so the same diameter-12 STL used at D48 now spans 96 finest cells.
INTERIOR = (SPONGE_WIDTH,) * 3 + tuple(n - SPONGE_WIDTH for n in L0_CELLS)


def d96_inputs(root: Path) -> str:
    layout = root / "refinement_layout.txt"
    surface = root / "sphere.stl"
    if (
        not layout.is_file()
        or not surface.is_file()
        or sha256_file(layout) != D96_BOX_LAYOUT_SHA256
        or sha256_file(surface) != D48_BINARY_STL_SHA256
    ):
        raise ValueError(f"Expected the T76 D96 layout and binary sphere STL: {root}")
    text = (root / "inputs").read_text()
    if (
        not reviewed_sphere_geometry(text)
        or input_values(text, "refinement.n_levels", int) != (5,)
        or any(
            input_values(text, f"sphere.boundary_{axis}", str) != ("far_field",)
            for axis in "yz"
        )
        or not text.endswith(sponge_settings())
    ):
        raise ValueError(f"Expected the five-level D96 inputs: {root}")
    return text


def package_layout(root: Path, package: Path) -> list[list[Box]]:
    d96_inputs(root)
    return d96_package_layout(package)


def archive_checksum(build: Path):
    # Never load executable code from an output directory. An archived run
    # remains readable with the portable reference on an analysis machine.
    library = build / "liblbm3d_eb_profile.so"
    if not library.is_file():
        return python_digest
    native = ctypes.CDLL(str(library.resolve())).EbDigest
    native.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
    native.restype = ctypes.c_uint64

    def checksum(data):
        return native(data, len(data))

    for sample in (b"", b"abc", bytes(range(256))):
        if checksum(sample) != python_digest(sample):
            raise ValueError("Native archive checksum disagrees with FNV-1a")
    return checksum


def run(root: Path, build: Path) -> None:
    root = root.resolve()
    generate(root)
    text = d96_inputs(root)
    shutil.copyfile(build / "liblbm3d_eb_profile.so", root / "profile.so")
    for ranks in READ_RANKS:
        directory = root / f"np{ranks}"
        directory.mkdir()
        inputs = directory / "inputs"
        inputs.write_text(
            text.replace(str(root / "package"), str(directory / "package"))
        )
        launch(
            root,
            directory / "run.log",
            ranks,
            build / "lbm3d_preprocess_contract",
            str(inputs),
        )
        audit(root, build, ranks)


def launch(root: Path, path: Path, ranks: int, program: Path, option: str) -> None:
    with path.open("x") as log:
        subprocess.run(
            [
                "/usr/bin/time",
                "-f",
                "wall=%e",
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                "env",
                f"LD_PRELOAD={root / 'profile.so'}",
                str(program),
                option,
            ],
            env=dict(os.environ, OMP_NUM_THREADS="4"),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def audit(root: Path, build: Path, ranks: int) -> None:
    directory = root / f"np{ranks}"
    package_layout(root, directory / "package")
    launch(
        root,
        directory / "read.log",
        READ_RANKS[ranks],
        build / "lbm3d_eb_package_contract",
        f"package.path={directory / 'package'}",
    )


def solve(root: Path, solver: Path) -> None:
    # Read the four-writer package on two GPUs. Timestamps describe when the
    # launcher sees progress messages, not pure kernel or MPI execution times.
    package = (root / "np4/package").resolve()
    package_layout(root, package)
    prefix, env = launch_prefix(os.environ, 2, gpu=True, unbound=True)
    command = [
        *prefix,
        "/usr/bin/env",
        f"LD_PRELOAD={root / 'profile.so'}",
        str(solver),
        f"package.path={package}",
        "package.mapping_detail=1",
        "physics.nu=0.0048",
        "max_step=2",
        "ibm.load_interval=1",
        "lbm3d.metrics_interval=1",
        "amrex.the_arena_init_size=0",
    ]
    start = time.monotonic()
    milestones = {}
    with (
        (root / "solve.log").open("x") as log,
        subprocess.Popen(
            command,
            env=dict(env, OMP_NUM_THREADS="1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", file=log, flush=True)
            for prefix in (
                "CASE_MAPPING level=4",
                "LBM_IBM_MOMENT_CENTER",
                "LBM STEP 1 ends",
                "LBM STEP 2 ends",
            ):
                if line.startswith(prefix):
                    milestones[prefix] = time.monotonic() - start
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
        print(f"wall={time.monotonic() - start:.3f}", file=log)
    (root / "progress.json").write_text(json.dumps(milestones, indent=2))


def profile(log: Path, count: int, *, solver: bool = False) -> dict:
    text = log.read_text()
    rows = [{} for _ in range(count)]
    for prefix in ("EB_PROFILE",) if solver else ("EB_PROFILE", "EB2"):
        records = re.findall(rf"^{prefix} rank=(\d+) (.*)$", text, re.M)
        if sorted(int(i) for i, _ in records) != list(range(count)):
            raise ValueError(f"Incomplete {prefix} in {log}")
        for i, tokens in records:
            for pair in tokens.split():
                name, value = pair.split("=")
                rows[int(i)][name] = float(value) if name.endswith("_s") else int(value)
    if any(row.get("mpi_invalid", 0) for row in rows):
        raise ValueError("Invalid MPI transfer or byte count")
    # T72 posts exact-size Irecv buffers. IOC blocking receives may have
    # spare capacity, so recv counts actual bytes from their MPI status.
    # Archived runs before Subfiling recorded only nonblocking calls.
    balance = sum(row["isend"] - row["irecv"] for row in rows)
    if any("send" in row or "recv" in row for row in rows):
        if not all("send" in row and "recv" in row for row in rows):
            raise ValueError("Incomplete blocking MPI byte counts")
        balance += sum(row["send"] - row["recv"] for row in rows)
    if balance:
        raise ValueError("Unbalanced MPI point-to-point byte counts")
    if any(row["rss_kib"] <= 0 or row["rchar"] < 0 or row["wchar"] < 0 for row in rows):
        raise ValueError("Missing Linux process counters")
    (wall,) = re.findall(r"^wall=([\d.]+)$", text, re.M)
    return {"wall_s": float(wall), "ranks": rows}


def overlap(a: Box, b: Box) -> int:
    return math.prod(
        max(0, min(a[d + 3], b[d + 3]) - max(a[d], b[d])) for d in range(3)
    )


def rank_work(root: Path, mapping: list[dict], checksum=python_digest) -> list[dict]:
    """Intersect actual mapped half-open boxes with finer coverage and L0 sponge."""
    package = root / "np4/package"
    levels = package_layout(root, package)
    if len(mapping) != len(levels):
        raise ValueError("Missing D96 mapping level")
    work = [dict(sponge_cells=0, facets=0, weighted_updates=0) for _ in range(2)]
    # V24 stores the block index inside the HDF5 archive. Read it once for
    # all ranks, retaining the solver's global box order.
    facets = blocks(package / f"Level{len(levels) - 1}/SurfelFacets")
    if len(facets) != len(levels[-1]):
        raise ValueError("EB2 facet block count differs from the finest layout")
    for level, boxes in enumerate(levels):
        owners = mapping[level]
        if set(owners) != {"0", "1"} or sorted(
            owners["0"]["boxes"] + owners["1"]["boxes"]
        ) != list(range(len(boxes))):
            raise ValueError("Non-partitioning D96 solver map")
        children = (
            [tuple(v // 2 for v in box) for box in levels[level + 1]]
            if level + 1 < len(levels)
            else []
        )
        for rank, row in owners.items():
            local = [boxes[i] for i in row["boxes"]]
            if sum(overlap(box, box) for box in local) != row["cells"]:
                raise ValueError("Solver cell count differs from package")
            row["uncovered_cells"] = row["cells"] - sum(
                overlap(box, child) for box in local for child in children
            )
            totals = work[int(rank)]
            totals["weighted_updates"] += row["cells"] * (1 << level)
            if level == 0:
                # The face slabs overlap. Count edge and corner cells only once.
                totals["sponge_cells"] = row["cells"] - sum(
                    overlap(box, INTERIOR) for box in local
                )
            if level + 1 == len(levels):
                for i in row["boxes"]:
                    data = facets[i].read_bytes(checksum=checksum)
                    marker, box_id, count = data[: data.index(b"\n")].split()
                    if marker != b"LBM3D_EB2_FACETS_V1" or int(box_id) != i:
                        raise ValueError("Incorrect EB2 facet block")
                    totals["facets"] += int(count)
    return work


def solver_report(root: Path, checksum=python_digest) -> dict:
    log = root / "solve.log"
    report = profile(log, 2, solver=True)
    text = log.read_text()
    runs = RUN.findall(text)
    if (
        len(runs) != 1
        or runs[0][:4] != ("LBM3D_CASE_V24", "dimensionless", "2", "5")
        or DONE.findall(text) != [("2", "4", "32", "2,4,8,16,32")]
    ):
        raise ValueError("D96 solve did not complete two coarse steps at time 4")
    mapping = [{} for _ in range(5)]
    for line in text.splitlines():
        if line.startswith("CASE_MAPPING "):
            values = dict(re.findall(r"(\w+)=([0-9,]+)", line))
            level = int(values.get("level", 0))
            rank = values["rank"]
            box_ids = list(map(int, values["box_ids"].split(",")))
            if (
                level >= len(mapping)
                or rank in mapping[level]
                or len(box_ids) != int(values["boxes"])
            ):
                raise ValueError("Duplicate or incomplete solver mapping")
            mapping[level][rank] = {"boxes": box_ids, "cells": int(values["cells"])}
    loads = parse_loads(text, IBM_LOAD, 2)
    work = rank_work(root, mapping, checksum)
    if runs[0][4] != ",".join(
        str(sum(row["cells"] for row in owners.values())) for owners in mapping
    ):
        raise ValueError("D96 level sizes disagree with solver")
    if f"sparse_cells={sum(row['sponge_cells'] for row in work)} " not in runs[0][5]:
        raise ValueError("Sponge coverage disagrees with solver")
    return dict(
        report,
        rank_work=work,
        mapping=mapping,
        force_torque=loads,
        progress_s=json.loads((root / "progress.json").read_text()),
    )


def summarize(root: Path, checksum=python_digest) -> dict:
    report = {}
    reference = None
    for ranks, readers in READ_RANKS.items():
        directory = root / f"np{ranks}"
        package = directory / "package"
        levels = package_layout(root, package)
        with (root / "sphere.stl").open("rb") as stl:
            stl.seek(80)
            (triangles,) = struct.unpack("<I", stl.read(4))
        writer = profile(directory / "run.log", ranks)
        reader = profile(directory / "read.log", readers)
        for i, row in enumerate(writer["ranks"]):
            row["stl_triangles"] = triangles * (i + 1) // ranks - triangles * i // ranks
        totals = {}
        for key in ("cuts", "sources", "paths", "target_rows", "blocks"):
            totals[key] = sum(row[key] for row in writer["ranks"])
            if totals[key] != sum(row[key] for row in reader["ranks"]):
                raise ValueError(f"Changed {key} after remapping")
        if totals["blocks"] != len(levels[-1]):
            raise ValueError("Expected one EB2 block per finest D96 box")
        # Test-only streaming digest. No field or mesh is collected by MPI.
        digest = hashlib.sha256()
        files = sorted(p for p in package.rglob("*") if p.is_file())
        records = 0
        for path, data in checked_records(package, checksum=checksum):
            digest.update(str(path).encode() + b"\0")
            digest.update(data)
            records += 1
        if not records:
            raise ValueError("Missing D96 archive records")
        signature = digest.hexdigest()
        if reference is not None and reference != (signature, totals):
            raise ValueError("V24 geometry changed with the writer partition")
        reference = signature, totals
        report[str(ranks)] = {
            "case": "D96",
            "write": writer,
            "read_audit": reader,
            "totals": totals,
            "files": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "header_bytes": (package / "Header").stat().st_size,
            "static_sha256": signature,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--solver", type=Path, help="Also run two coarse steps on two GPUs"
    )
    args = parser.parse_args()
    if not args.summarize_only:
        run(args.root.resolve(), args.build.resolve(strict=True))
    if args.solver and not args.summarize_only:
        solve(args.root.resolve(), args.solver.resolve(strict=True))
    checksum = archive_checksum(args.build)
    report = summarize(args.root, checksum)
    if args.solver:
        report["gpu_4_to_2"] = solver_report(args.root, checksum)
    print(json.dumps(report, indent=2))
