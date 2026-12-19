"""Production mixed archive, row identities and checkpoint trust boundaries."""

from pathlib import Path
import sys
import shutil
import tempfile
import subprocess
import numpy as np
from check_p3 import (
    fixture_payload,
    archive_fixture,
    CORE,
    ROOT,
    options,
    run,
    read_frames,
)
from check_p3_archive import paraview, digest

sys.path.insert(0, str(ROOT))
from Postprocess.FWH import replay  # noqa: E402


def source_rows(package, frame):
    from Benchmarks.RefinedSphere3D.block_archive import blocks

    records = {}
    for block in blocks(package / "Level3/SurfelFacets"):
        with block.open() as stream:
            next(stream)
            for line in stream:
                fields = line.split()
                sub, i, j, k = map(int, fields[:4])
                points = np.array(
                    [next(stream).split() for _ in range(int(fields[7]))], dtype=float
                )
                assert sub not in records
                records[sub] = ((i, j, k), np.array(fields[4:7], dtype=float), points)
    for name in ("wall", "top"):
        g = frame.surfaces[name]["geometry"]
        cursor = 0
        last = None
        for index, sub in enumerate(g["subcell_id"]):
            cell, normal, points = records.pop(int(sub))
            key = (*reversed(cell), int(sub))
            assert last is None or last < key
            last = key
            assert tuple(g["surfel_cell"][index]) == cell
            np.testing.assert_array_equal(g["normal"][index], normal)
            np.testing.assert_array_equal(
                g["coordinates"][cursor : cursor + len(points)], points
            )
            cursor += len(points)
        assert cursor == len(g["coordinates"])
    assert not records


def compare(entry, reference, starts):
    frames = list(read_frames(entry))
    assert [f.row for f in frames if f.segment_start] == starts
    assert len(frames) == len(reference)
    for f, r in zip(frames, reference):
        assert f.integrity == "P4_ROWS_2" and (f.step, f.time) == (r.step, r.time)
        assert f.fields.keys() == r.fields.keys() == {"wall", "top", "envelope"}
        for name in f.fields:
            assert f.surfaces[name]["attributes"] == r.surfaces[name]["attributes"]
            for a, b in [
                (f.fields[name], r.fields[name]),
                (f.surfaces[name]["geometry"], r.surfaces[name]["geometry"]),
            ]:
                assert a.keys() == b.keys()
                for k in a:
                    np.testing.assert_array_equal(
                        a[k], b[k], err_msg=f"{entry} {name} {k}"
                    )
    return frames


def exercise(root, pre, solver, pv):
    w = root / "dual"
    shutil.copytree(ROOT / "Examples/Assembly", w)
    inp = (
        (w / "preprocess.inputs")
        .read_text()
        .replace("size_cells = 16", "size_cells = 32")
        .replace("subdivisions = 4", "subdivisions = 2")
    )
    run(pre, w, inp)
    data = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 8
surface_sampling.wall.type = solid
surface_sampling.wall.body = lower
surface_sampling.top.type = solid
surface_sampling.top.body = upper
""" + options("2 2 2 30 30 30 2")

    def job(name, ranks, extra="", reject=None):
        folder = root / name
        folder.mkdir()
        (folder / "package").symlink_to(w / "package")
        log = run(
            solver, folder, data + extra, ranks, check=bool(reject), reject=reject
        )
        if reject:
            assert not list(folder.glob("fwh*"))
        print(name, *[x for x in log.splitlines() if "FWH_SOLID" in x], flush=True)
        return log

    job("one", 1)
    ref = list(read_frames(root / "one/fwh.xdmf"))
    assert [f.step for f in ref] == [2, 4, 6, 8]
    assert np.ptp(ref[-1].fields["wall"]["density"]) > 0
    source_rows(w / "package", ref[0])
    other = root / "reblock"
    shutil.copytree(ROOT / "Examples/Assembly", other)
    run(pre, other, inp.replace("size_cells = 32", "size_cells = 16"))
    run(solver, other, data.replace("max_steps = 8", "max_steps = 2"))
    [changed] = read_frames(other / "fwh.xdmf")
    source_rows(other / "package", changed)
    for name in ("wall", "top"):
        for key, values in ref[0].surfaces[name]["geometry"].items():
            np.testing.assert_array_equal(
                changed.surfaces[name]["geometry"][key], values
            )
    print("PASS 32/16 block sizes, source facet identities", flush=True)
    job("two", 2, CORE["SAVE"].format(checkpoint=5))
    src = root / "two/fwh.h5"
    compare(src.with_suffix(".xdmf"), ref, [0])
    checkpoint = root / "two/state_5"
    restart = f"restart.path = {checkpoint}\n"

    def repair(label, reason=None):
        prefix = root / label
        proc = subprocess.run(
            [
                sys.executable,
                ROOT / "Postprocess/FWH/repair.py",
                checkpoint,
                "--output",
                prefix,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if reason:
            assert proc.returncode and reason in proc.stderr, proc.stderr
            assert not list(root.glob(label + ".*"))
        else:
            assert proc.returncode == 0, proc.stderr
            compare(prefix.with_suffix(".xdmf"), ref[:2], [0])

    original = fixture_payload(src).read_bytes()
    with archive_fixture(src, "r+") as h:
        h["Surfaces/wall/Fields/00000002/density"][0] = -1.0
    stamp = digest(src)
    log = job("four", 4, restart)
    assert "local_facets=0 " in log
    entry = root / "four/fwh.xdmf"
    frames = compare(entry, ref, [0, 2])
    repair("prefix")
    assert stamp == digest(src)
    paraview(pv, entry, frames)
    print("PASS mixed 1/2/4 ranks, empty owner, 2->4 restart and repair", flush=True)
    for mode, reason in [
        ("duplicate", "invalid solid identity"),
        ("normal", "winding or projected area"),
        ("centroid", "inconsistent centroid"),
        ("pressure", "pressure-density mismatch"),
        ("shift", "authorized prefix checksum mismatch"),
    ]:
        fixture_payload(src).write_bytes(original)
        with archive_fixture(src, "r+") as h:
            wall = h["Surfaces/wall"]
            geo = wall["Geometry"]
            if mode == "duplicate":
                geo["subcell_id"][1] = geo["subcell_id"][0]
            elif mode == "normal":
                geo["normal"][0] *= -1
            elif mode == "centroid":
                geo["centroid"][0, 0] += 0.25
            elif mode == "pressure":
                group = wall["Fields/00000000"]

                def seal():
                    return replay.rows(
                        group.name,
                        np.column_stack([group[k][:] for k in replay.DYNAMIC]),
                    )[1]

                before = seal()
                group["pressure_fluctuation"][0] += 1
                group.attrs.modify(
                    "checksum",
                    np.uint64(int(group.attrs["checksum"]) ^ before ^ seal()),
                )
            else:
                cells = geo["surfel_cell"]
                before = replay.rows(cells.name, cells[:])[1]
                cells[:, 0] += 1
                geo.attrs.modify(
                    "checksum",
                    np.uint64(
                        int(geo.attrs["checksum"])
                        ^ before
                        ^ replay.rows(cells.name, cells[:])[1]
                    ),
                )
        stamp = digest(src)
        try:
            list(read_frames(src.with_suffix(".xdmf")))
            assert mode == "shift"
        except ValueError as exc:
            assert mode != "shift" and reason in str(exc), exc
        repair("reject_" + mode, reason)
        job(
            mode,
            2,
            restart,
            "pressure relation" if mode == "pressure" else "parent geometry mismatch",
        )
        assert stamp == digest(src)
        print("PASS reject", mode, flush=True)

    # Simulate the old schema only, without claiming old executable compatibility.
    fixture_payload(src).write_bytes(original)
    xml = src.with_suffix(".xdmf")
    xml.write_text(xml.read_text().replace("P4_ROWS_2", "P4_ROWS_1"))
    with archive_fixture(src, "r+") as h:
        h["Metadata"].attrs.modify("integrity", "P4_ROWS_1")
        for name in ("top", "wall"):
            g = h["Surfaces"][name]
            g.attrs.modify("ordering_version", 1)
            geo = g["Geometry"]
            value = int(geo.attrs["checksum"])
            for key in ("subcell_id", "surfel_cell"):
                value ^= replay.rows(geo[key].name, geo[key][:])[1]
                del geo[key]
            geo.attrs.modify("checksum", np.uint64(value))
    assert [f.integrity for f in read_frames(xml)] == ["P4_ROWS_1"] * 4
    repair("legacy", "repair requires P3_ROWS_1 or P4_ROWS_2")
    print("PASS legacy schema read only")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp), *(Path(s).resolve() for s in sys.argv[1:]))
