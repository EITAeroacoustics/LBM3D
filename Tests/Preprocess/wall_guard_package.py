"""Cross-partition EB2 departure bounds and connected-component labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from block_archive import blocks  # noqa: E402

SHAPES = ("NonconvexSTL", "FixedSTL")


def run(root, build, ranks, name, *args):
    proc = subprocess.run(
        ["mpirun", "--bind-to", "none", "-np", str(ranks), str(build / name), *args],
        cwd=root,
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=240,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2500:])
    return proc.stdout


def sample_rows(data):
    # V23 block prefix contains three integer indices and three axis records.
    magic, _, subdivisions, _ = struct.unpack_from("=Q3i", data)
    if magic != 0x4542325F56323005:
        raise AssertionError("Missing sampling records")
    pos = struct.calcsize("=Q3i") + 3 * struct.calcsize("=2i2d")
    (count,) = struct.unpack_from("=Q", data, pos)
    pos += 8
    for _ in range(count):
        row = struct.unpack_from("=3i6dQ", data, pos)
        pos += struct.calcsize("=3i6dQ")
        shift, links = row[-2:]
        if not (1 <= links <= 8 and 0 <= shift <= 0.5):
            raise AssertionError(row)
        support = {}
        for _ in range(links):
            entry = struct.unpack_from("=3id", data, pos)
            pos += struct.calcsize("=3id")
            support[entry[:3]] = entry[3]
        if len(support) != links:
            raise AssertionError("Duplicate EB2 sampling cell")
        yield subdivisions, row[:3], row[-3], shift, support


def sample_stats(data, stats):
    stats["bytes"] += struct.calcsize("=Q")
    for _, _, _, shift, support in sample_rows(data):
        stats["facets"] += 1
        stats["shifted"] += int(shift > 0)
        stats["max_shift"] = max(stats["max_shift"], shift)
        stats["links"] += len(support)
        stats["bytes"] += struct.calcsize("=3i6dQ") + len(support) * struct.calcsize(
            "=3id"
        )


def prepare_inputs(root, shape, sampling):
    case = ROOT / "Examples" / shape
    config = (case / "preprocess.inputs").read_text()
    for name in ("body.stl", "layout.txt"):
        (root / name).write_bytes((case / name).read_bytes())
    if sampling:
        config += "\nsurface.eb_wall_sampling = 1\n"
    (root / "pre.inputs").write_text(config + "\nsurface.eb_wall_guard = 1\n")


def check(root, build, shape, sampling=False):
    prepare_inputs(root, shape, sampling)
    report = {}
    reference = None
    # Keep only the two-rank package for the optional GPU checks in this
    # private directory. All three writer/reader pairs remain independent.
    for writer, reader in ((1, 4), (4, 1), (2, 2)):
        package = root / "package"
        run(root, build, writer, "exaflow_preprocess", "--config", "pre.inputs")
        if not (package / "Complete").is_file():
            raise AssertionError("Missing Complete")
        digest = hashlib.sha256()
        samples = dict(facets=0, links=0, shifted=0, max_shift=0, bytes=0)
        for block in blocks(package / "EB2"):
            data = block.read_bytes()
            digest.update(data)
            if sampling:
                sample_stats(data, samples)
        if reference is not None and digest.hexdigest() != reference:
            raise AssertionError("Wall plan depends on writer rank count")
        reference = digest.hexdigest()
        log = run(
            root, build, reader, "lbm3d_eb_package_contract", "package.path=package"
        )

        def read(prefix):
            (line,) = [
                line for line in log.splitlines() if line.startswith(prefix + " ")
            ]
            return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}

        stats = read("guard")
        if not (
            stats["rows"] > 0
            and stats["cross"] > 0
            and stats["bytes"] >= stats["peak"] > 0
            and (reader > 1) == (stats["requests"] > 0)
        ):
            raise AssertionError(stats)
        report[reader] = stats
        if reader == 1:
            groups = read("groups")
            if (groups["multi"] > 0) != (shape == "NonconvexSTL"):
                raise AssertionError(groups)
        if writer != 2:
            shutil.rmtree(package)
    result = dict(sha256=reference, readers=report, groups=groups)
    if sampling:
        if samples["facets"] != groups["facets"] or (
            shape == "NonconvexSTL" and not samples["shifted"]
        ):
            raise AssertionError((groups, samples))
        result["samples"] = samples
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--wall-sampling", action="store_true")
    parser.add_argument("--only", action="append", choices=SHAPES)
    args = parser.parse_args()
    build = args.cpu.resolve(strict=True)
    result = {}
    for shape in dict.fromkeys(args.only or SHAPES):
        with tempfile.TemporaryDirectory(prefix="wall-guard-") as folder:
            result[shape] = check(Path(folder), build, shape, args.wall_sampling)
    print(json.dumps(result, indent=2))
