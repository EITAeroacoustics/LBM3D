"""Exercise region input, whole-block pruning and exact replay on installed binaries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from math import prod
import os
import runpy
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from make_l_shape_stl import triangles

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


ROOT = Path(__file__).resolve().parents[2]

BASE = """case.type = fixed_stl
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = 16 16 16
grid.cell_counts = 16 16 16
grid.max_block_size_cells = 8
grid.blocking_factors = 2 2 2
boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = periodic
boundary.z_max.type = periodic
initial.velocity = 0.02 0 0
initial.density = 1
surface.stl_file = body.stl
surface.eb_subdivisions = 2
"""
REGIONS = """refinement.mode = regions
refinement.layout_output = actual.txt
refinement.outer.level = 1
refinement.outer.lower_corner = 4 4 4
refinement.outer.upper_corner = 12 12 12
refinement.middle.level = 2
refinement.middle.lower_corner = 5 5 5
refinement.middle.upper_corner = 11 11 11
refinement.inner.level = 3
refinement.inner.lower_corner = 6 6 6
refinement.inner.upper_corner = 10 10 10
"""
REPLAY = """refinement.mode = layout
refinement.layout_file = actual.txt
"""
COARSEN = "refinement.coarsen_solid_interior = true\n"
RUN = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 2
checkpoint.prefix = state
checkpoint.hdf5_driver = auto
"""


open_archive = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "Postprocess/FWH/mpio.py")
)["archive"]


def cube(path, lower=6.46, length=3.08):
    faces = triangles({(0, 0, 0)})
    with path.open("wb") as stream:
        stream.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            vertices = [lower + x * length for point in face for x in point]
            stream.write(struct.pack("<12fH", 0, 0, 0, *vertices, 0))


def active_cells(box):
    # The two-step checkpoint is even on all levels. Exclude only covered
    # parents and cells analytically inside [6.46,9.54]^3. Retain cut cells.
    level, x, y, z, x_end, y_end, z_end = box
    k, j, i = np.ogrid[z:z_end, y:y_end, x:x_end]
    if level == 3:
        lower, upper = 52, 76
    else:
        lower, upper = [(4, 12), (10, 22), (24, 40)][level]
    return (
        (i < lower)
        | (i >= upper)
        | (j < lower)
        | (j >= upper)
        | (k < lower)
        | (k >= upper)
    )


def hashes(path, boxes, key):
    result = {}
    with open_archive(path) as archive:
        values = archive[key]
        index = archive["Index"][:].reshape(-1, 6)
        assert len(index) == len(boxes)
        for number, (box, row) in enumerate(zip(boxes, index)):
            offset, size = (int(x) // values.dtype.itemsize for x in row[2:4])
            data = values[offset : offset + size].tobytes()
            assert len(data) == int(row[3])
            if key == "Records":
                # V25 renumbers retained blocks and recomputes the record checksum.
                assert struct.unpack_from("=i", data, 16)[0] == number
                data = data[:16] + data[20:-8]
                result[box] = hashlib.sha256(data).digest()
            else:
                mask = active_cells(box)
                field = np.frombuffer(data, dtype=values.dtype).reshape(
                    (19, *mask.shape)
                )
                result[box] = (
                    hashlib.sha256(data).digest(),
                    hashlib.sha256(field[:, mask].tobytes()).digest(),
                )
    return result


def check_layout_capacity(log, boxes):
    """Compare the preflight with the final half-open layout, including holes."""
    cells = [0] * (max(box[0] for box in boxes) + 1)
    for level, *bounds in boxes:
        cells[level] += prod(bounds[d + 3] - bounds[d] for d in range(3))
    rows = [
        dict(item.split("=", 1) for item in line.split()[2:])
        for line in log.splitlines()
        if line.startswith("# capacity ")
    ]
    assert len(rows) == len(cells) + 1, rows
    leaf = 0
    for level, count in enumerate(cells):
        row = rows[level]
        covered = cells[level + 1] // 8 if level + 1 < len(cells) else 0
        assert int(row["level"]) == level and int(row["cells"]) == count
        assert int(row["leaf_cells"]) == count - covered
        assert int(row["macro_bytes"]) == 32 * count
        leaf += count - covered
    total = rows[-1]
    assert int(total["levels"]) == len(cells)
    assert int(total["boxes"]) == len(boxes) and int(total["leaf_cells"]) == leaf
    assert int(total["sponge_cells"]) == 0
    assert int(total["peak_global_field_bytes"]) == 32 * max(cells)
    assert int(total["field_archive_lower_bytes"]) == 32 * sum(cells) + 96 * len(boxes)


def exercise(root, writer, solver):
    def execute(work, ranks, binary, *args):
        cmd, env = launch_prefix(os.environ, ranks, gpu=binary == solver, unbound=True)
        return subprocess.run(
            [*cmd, str(binary), *args],
            env=dict(env, OMP_NUM_THREADS="2"),
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )

    def launch(work, ranks, binary, *args, failure=None):
        run = execute(work, ranks, binary, *args)
        if failure:
            assert run.returncode and failure in run.stdout, run.stdout
        elif run.returncode:
            raise RuntimeError(run.stdout)
        return run.stdout

    for text, reason in [
        (REGIONS.replace("level = 2", "level = 3"), "missing region for level 2"),
        (REGIONS.replace("6 6 6", "11 6 6"), "invalid region bounds"),
        (REGIONS.replace("6 6 6", "5 6 6"), "needs two parent cells"),
        (REGIONS.replace("inner.level", "inner.missing"), "missing required key"),
        (REGIONS.replace("6 6 6", "nan 6 6"), "finite number"),
        (REGIONS + "refinement.n_levels = 4\n", "remove refinement.n_levels"),
        (REPLAY + COARSEN, "requires fixed STL"),
        (
            REGIONS + "refinement.coarsen_solid_interior = yes\n",
            "expected true or false",
        ),
    ]:
        (root / "bad.inputs").write_text(BASE + text)
        launch(root, 2, writer, "--check-config", "bad.inputs", failure=reason)

    # A failed or interrupted job can leave a private partial file. Neither
    # entry point may truncate it or follow dangling links at publication.
    cube(root / "body.stl")
    final = root / "actual.txt"
    partial = root / "actual.txt.partial"

    # A sparse file represents the first unbroadcastable length. AMReX
    # needs an extra byte for its terminator, even in preflight.
    (root / "bad.inputs").write_text(BASE + REPLAY)
    with final.open("xb") as stream:
        stream.truncate(2**31 - 2)
    launch(
        root, 2, writer, "--check-config", "bad.inputs", failure="AMReX broadcast limit"
    )
    assert final.stat().st_size == 2**31 - 2
    assert not partial.exists() and not (root / "package").exists()
    final.unlink()

    def reject_layout(
        mode="--check-config", package="package", error="refinement.layout_output:"
    ):
        config = BASE.replace("= package", f"= {package}") + REGIONS
        (root / "bad.inputs").write_text(config)
        launch(root, 2, writer, mode, "bad.inputs", failure=error)
        assert not (root / package).exists()

    partial.write_bytes(b"unfinished layout")
    for mode in ("--check-config", "--config"):
        reject_layout(mode)
        assert partial.read_bytes() == b"unfinished layout"
        assert not final.exists()
    partial.unlink()
    final.symlink_to("missing")
    reject_layout()
    assert final.is_symlink() and not (root / "missing").exists()
    final.unlink()
    reject_layout(package=partial.name)
    assert not final.exists() and not partial.exists()

    # A layout file cannot be a directory needed later by the package writer.
    (root / "parent-link").symlink_to(".", target_is_directory=True)
    for mode in ("--check-config", "--config"):
        for package in (
            "actual.txt/package",
            "parent-link/actual.txt/nested/package",
            "actual.txt.partial/package",
        ):
            reject_layout(mode, package)
        reject_layout(mode, "body.stl/package", "package.directory:")
        assert not final.exists() and not partial.exists()
    (root / "parent-link").unlink()

    # V25 requires exact parent coverage even for a one-cell-wide patch
    # with non-aligned bounds and different maximum block sizes per axis.
    thin = root / "thin"
    thin.mkdir()
    template = ROOT / "Examples/RefinedTGV/preprocess.inputs"
    source = (
        template.read_text()
        .replace("size_cells = 16", "size_cells = 16 8 16")
        .replace("factors = 8 8 8", "factors = 8 4 8")
        .replace("lower_corner = 8 8 8", "lower_corner = 3 4 7")
        .replace("upper_corner = 24 24 24", "upper_corner = 4 15 20")
    )
    (thin / "preprocess.inputs").write_text(source)
    check = launch(thin, 1, writer, "--check-config", "preprocess.inputs")
    assert not (thin / "package").exists()
    actual = launch(thin, 2, writer, "--config", "preprocess.inputs")
    for log in (check, actual):
        assert "level=1 dx=0.5 blocks=6 cells=1144" in log, log
    header = (thin / "package/Header").read_text()
    assert header.startswith("LBM3D_CASE_V25\n")
    assert "((3,4,7) (3,14,19) (0,0,0))" in header
    print("V25 exact thin patch PASS", flush=True)

    # Exercise a concave STL and overlapping regions with no removable block.
    concave = ROOT / "Examples/NonconvexSTL"
    (root / "body.stl").write_bytes((concave / "body.stl").read_bytes())
    text = (concave / "preprocess.inputs").read_text().split("refinement.mode")[0]
    (root / "concave.inputs").write_text(
        text
        + """refinement.mode = regions
refinement.outer.level = 1
refinement.outer.lower_corner = 8 8 8
refinement.outer.upper_corner = 24 24 24
refinement.middle.level = 2
refinement.middle.lower_corner = 12 12 12
refinement.middle.upper_corner = 20 20 20
refinement.inner.level = 3
refinement.inner.lower_corner = 14 14 14
refinement.inner.upper_corner = 18 18 18
refinement.extra.level = 3
refinement.extra.lower_corner = 14.4 14.4 14.4
refinement.extra.upper_corner = 17.8 17.8 17.8
"""
        + COARSEN
    )
    log = launch(root, 2, writer, "--check-config", "concave.inputs")
    assert "REGIONS level=3 requested_cells=32768" in log
    assert log.count("removed_blocks=0 removed_cells=0") == 3
    assert "CONFIG_OK" in log and not (root / "package").exists()

    # A larger solid and smaller blocks expose a second removable level.
    deep = root / "deep"
    deep.mkdir()
    cube(deep / "body.stl", 5.54, 4.92)
    text = BASE.replace("size_cells = 8", "size_cells = 4") + REGIONS
    for old, new in [(4, 3), (12, 13), (5, 4), (11, 12), (6, 5), (10, 11)]:
        text = text.replace(
            f"corner = {old} {old} {old}", f"corner = {new} {new} {new}"
        )
    (deep / "preprocess.inputs").write_text(text + COARSEN)
    log = launch(deep, 4, writer, "--config", "preprocess.inputs")
    assert "removed_blocks=512 removed_cells=32768" in log, log
    assert "removed_blocks=8 removed_cells=512" in log, log
    assert (deep / "package/Complete").exists()
    print("two-level pruning PASS", flush=True)

    layouts = {}
    for name, write, read in [
        ("full", 2, 1),
        ("default", 1, 4),
        ("on", 4, 2),
        ("replay", 2, 1),
    ]:
        work = root / name
        work.mkdir()
        cube(work / "body.stl")
        config = BASE + REGIONS
        if name == "full":
            config += "refinement.coarsen_solid_interior = false\n"
        elif name == "on":
            config += COARSEN
        elif name == "replay":
            config = BASE + REPLAY
            (work / "actual.txt").write_text(layouts["on"])
        (work / "preprocess.inputs").write_text(config)
        (work / "run.inputs").write_text(RUN)
        log = launch(work, write, writer, "--check-config", "preprocess.inputs")
        assert "CONFIG_OK" in log and not (work / "package").exists()
        assert (work / "actual.txt").exists() == (name == "replay")
        assert not (work / "actual.txt.partial").exists()
        written = launch(work, write, writer, "--config", "preprocess.inputs")
        for report in (log, written):
            if name == "on":
                assert "removed_blocks=8 removed_cells=4096" in report, report
            else:
                assert "SOLID_COARSEN" not in report, report
        assert not (work / "actual.txt.partial").exists()
        actual = (work / "actual.txt").read_text()
        layouts[name] = actual
        if name == "default":
            assert actual == layouts["full"]
        elif name == "replay":
            assert actual == layouts["on"]
        boxes = [tuple(map(int, line.split())) for line in actual.splitlines()[2:]]
        check_layout_capacity(log, boxes)
        assert len(set(boxes)) == len(boxes)
        assert len(boxes) == (107 if name in ("full", "default") else 99)
        launch(work, read, solver, "--config", "run.inputs")
        assert (work / "state_2/Complete").exists()
        state = {}
        for level in range(4):
            selected = [box for box in boxes if box[0] == level]
            state.update(hashes(work / f"state_2/AA_{level}/State.h5", selected, "AA"))
        transport = hashes(work / "package/EB2/Blocks.h5", selected, "Records")
        if name == "full":
            original, baseline = state, transport
            original_boxes = boxes
        elif name == "default":
            assert state == original and transport == baseline
        else:
            # Coarsening must preserve the order and extent of every retained
            # BoxArray entry, including all unchanged parent levels.
            assert boxes == [box for box in original_boxes if box in state]
            removed = original.keys() - state.keys()
            assert len(removed) == 8
            assert all(
                b[0] == 3 and min(b[1:4]) >= 56 and max(b[4:]) <= 72 for b in removed
            )
            assert all(baseline[b] == v for b, v in transport.items())
            if name == "on":
                reference = state
            else:
                assert reference == state
            changed = [b for b, v in state.items() if v[1] != original[b][1]]
            assert not changed, changed
        print(name, write, read, len(boxes), "PASS", flush=True)

    # Distinct packages contend for one layout. The loser may fail during
    # preflight, exclusive creation, or publication. Only the winner can
    # write a package, and its exact BoxArray order must survive the race.
    def contend(name):
        work = root / name
        config = (work / "preprocess.inputs").read_text()
        config = config.replace("= package", "= contender").replace(
            "= actual.txt", "= ../actual.txt"
        )
        (work / "contender.inputs").write_text(config)
        run = execute(work, 2, writer, "--config", "contender.inputs")
        if run.returncode:
            assert "refinement.layout_output:" in run.stdout, run.stdout
            assert not (work / "contender").exists()
            return False
        assert (work / "contender/Complete").exists()
        return True

    names = ("default", "on")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(contend, names))
    assert sum(results) == 1, results
    winner = root / names[results.index(True)]
    assert final.read_bytes() == (winner / "actual.txt").read_bytes()
    print("layout publication PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", type=Path)
    parser.add_argument("solver", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        exercise(Path(directory), args.writer.resolve(), args.solver.resolve())
