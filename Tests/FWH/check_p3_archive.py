"""Two production surfaces, real checkpoint authorization and failed publication."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
from unittest.mock import patch

import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_p3 import archive_fixture, CORE, ROOT, SPEC, options, read_frames, run  # noqa: E402

sys.path.insert(0, str(ROOT / "Postprocess/FWH"))
from mpio import export  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pair(path, reference, starts, steps=(2, 4, 6, 8)):
    frames = list(read_frames(path))
    assert [f.step for f in frames] == list(steps)
    assert [f.row for f in frames if f.segment_start] == starts
    for f, ref in zip(frames, reference, strict=True):
        assert set(f.fields) == {"envelope", "outer"}
        for name, fields in f.fields.items():
            for key, array in fields.items():
                assert array.tobytes() == ref.fields[name][key].tobytes()
            for key, array in f.surfaces[name]["geometry"].items():
                np.testing.assert_array_equal(
                    array, ref.surfaces[name]["geometry"][key]
                )
    return frames


def check_export(source, folder):
    folder.mkdir()
    entry = source.with_suffix(".xdmf")
    data, xml = folder / source.name, folder / entry.name
    before = digest(source), digest(entry)

    def interrupt(src, dst, length):
        dst.write(src.read(17))
        raise OSError("interrupted export")

    with patch("shutil.copyfileobj", interrupt):
        with np.testing.assert_raises_regex(OSError, "interrupted export"):
            export(source, folder)
    assert not list(folder.iterdir())
    xml.write_bytes(b"reserved")
    with np.testing.assert_raises(FileExistsError):
        export(source, folder)
    assert list(folder.iterdir()) == [xml] and xml.read_bytes() == b"reserved"

    link = os.link

    def replace(src, dst):
        if dst == xml:
            data.unlink()
            data.write_bytes(b"foreign")
        link(src, dst)

    with patch("os.link", replace), np.testing.assert_raises(FileExistsError):
        export(source, folder)
    assert data.read_bytes() == b"foreign"
    xml.unlink()
    with np.testing.assert_raises(FileExistsError):
        export(source, folder)
    assert not xml.exists() and data.read_bytes() == b"foreign"
    data.unlink()
    export(source, folder)
    assert set(folder.iterdir()) == {data, xml}
    assert before == (digest(data), digest(xml)) == (digest(source), digest(entry))
    xml.unlink()
    export(data, folder / "solo")
    assert list((folder / "solo").iterdir()) == [folder / "solo" / data.name]
    print("PASS export interruption, conflict, replacement, retry and HDF5 only")


def paraview(exe, entry, frames):
    folder = entry.parent / "viz"
    source = entry.with_suffix(".h5")
    export(source, folder)
    assert digest(source) == digest(folder / source.name)
    entry = folder / entry.name
    output = entry.with_suffix(".json")
    subprocess.run(
        [exe, Path(__file__).with_name("read_p3_paraview.py"), entry, output],
        check=True,
        timeout=90,
    )
    readers = json.loads(output.read_text())
    assert len(readers) == 2
    for reader in readers:
        assert [r for r, _ in reader] == [3, 0, 2, 1, 3]
        for row, grids in reader:
            assert grids.keys() == frames[row].fields.keys()
            for name, data in grids.items():
                expected = {
                    **frames[row].surfaces[name]["geometry"],
                    **frames[row].fields[name],
                }
                # Solid identity columns are HDF5-only and have no XDMF attributes.
                for key in ("surfel_cell", "subcell_id"):
                    expected.pop(key, None)
                assert data.keys() == expected.keys()
                for key, value in data.items():
                    np.testing.assert_array_equal(value, expected[key])
    print(
        "PASS ParaView 2 readers x 5 frames x",
        len(frames[0].fields),
        "surfaces",
        flush=True,
    )


def check(args, root):
    run(args.preprocess, root, CORE["TGV"], gpu=False)
    base = CORE["BASE"].format(stop=8)
    save = CORE["SAVE"].format(checkpoint=3)
    inner = options(SPEC[:-1] + "2")
    outer = options("4 4 4 12 12 12 2", "outer", "")
    sample = inner + outer

    def job(name, extra="", ranks=1, control=sample, check=False, reason=None, stop=8):
        w = root / name
        w.mkdir()
        (w / "package").symlink_to(root / "package")
        limits = (
            base.replace("run.max_steps = 8", "run.wall_time_limit_seconds = 1.e-9")
            if stop is None
            else CORE["BASE"].format(stop=stop)
        )
        log = run(
            args.solver,
            w,
            limits + extra + control,
            ranks,
            check=check,
            reject=reason,
            gpu=not args.cpu,
        )
        if check or reason:
            assert not list(w.glob("fwh.*"))
        return log

    def sampling_capacity(log):
        (capacity,) = [
            dict(pair.split("=", 1) for pair in line.split()[1:])
            for line in log.splitlines()
            if line.startswith("SAMPLING_CAPACITY ")
        ]
        return capacity

    def check_active_storage(capacity):
        if args.cpu:
            assert int(capacity["job_host_bytes"]) > 0
            assert int(capacity["job_device_bytes"]) == 0
            assert int(capacity["job_pinned_subset_bytes"]) == 0
        else:
            assert int(capacity["job_device_bytes"]) > 0

    original = job("original", save)
    assert "FWH_BATCH " not in original and "FWH_BUFFER " not in original
    assert "FWH_QUEUE " not in original
    assert "phase=sampling_plan " not in original
    parent = root / "original/fwh.h5"
    check_export(parent, root / "export")
    reference = list(read_frames(parent.with_suffix(".xdmf")))
    verify_pair(parent.with_suffix(".xdmf"), reference, [0])
    with archive_fixture(parent, "r+") as data:
        for name in ("outer", "envelope"):
            for i in (2, 3):
                data[f"Surfaces/{name}/Fields/{i:08d}/velocity"][:, 0] += 1.0
        data["Metadata"].attrs.modify("complete", 0)
    # Mimic interruption after data commit and before XDMF publication.
    parent.with_suffix(".xdmf").unlink()
    before = digest(parent)
    restart = f"restart.path = {root}/original/state_3\n"
    job("preflight", restart, 2, check=True)
    # The first wall poll is after step 1 (no frame), or step 4 on resume
    # (one copied frame and one new frame). No free-space assumptions.
    wall = job("wall", check=True, stop=None)
    assert "clock_upper_bound=1" in wall
    assert wall.split("required_payload_bytes=")[1].split()[0] == "0"
    # The first poll may stop before any frame, but later frames are possible.
    check_active_storage(sampling_capacity(wall))
    bounded = job(
        "bounded",
        control=sample + "surface_sampling.end_step = 5\n",
        check=True,
        stop=None,
    )
    assert "new_frames=2 " in bounded and "clock_upper_bound" not in bounded
    size = bounded.split("archive_payload_bytes=")[1].split()[0]
    assert int(size) > 0
    resumed = job("wall_resume", restart, 2, stop=None)
    assert "clock_upper_bound=1" in resumed
    assert resumed.split("required_payload_bytes=")[1].split()[0] == size
    assert "step=4 time=4 stop=wall_time" in resumed
    verify_pair(root / "wall_resume/fwh.xdmf", reference[:2], [0, 1], steps=(2, 4))
    log = job("resume", restart + save, 2, outer + inner)
    print(*[s for s in log.splitlines() if "FWH_RESTORE" in s], flush=True)
    assert "FWH_RESTORE frames=1 " in log
    entry = root / "resume/fwh.xdmf"
    frames = verify_pair(entry, reference, [0, 1])
    assert digest(parent) == before
    if args.pvpython:
        paraview(args.pvpython, entry, frames)
    job("second", f"restart.path = {root}/resume/state_6\n")
    verify_pair(root / "second/fwh.xdmf", reference, [0, 1, 3])
    assert before == digest(parent)
    print("PASS 1->2->1 steps 3 and 6, ignored altered tail, two boxes", flush=True)
    window = sample + "surface_sampling.start_step = 3\nsurface_sampling.end_step = 5\n"
    job("window", save, control=window)
    for start in (3, 6):
        log = job(
            f"window{start}",
            f"restart.path = {root}/window/state_{start}\nlog.resource_usage = 1\n",
            2,
            window,
        )
        # Both resumes validate the same two surfaces. Only the first
        # computes step 4. The second must copy its authorized prefix.
        assert "FWH_PLAN envelope " in log and "FWH_PLAN outer " in log
        capacity = sampling_capacity(log)
        assert int(capacity["job_host_bytes"]) > 0
        if start == 3:
            assert "FWH_WINDOW new_frames=1 prefix_frames=0 " in log
            assert log.count("FWH_BATCH rank=") == 2
            check_active_storage(capacity)
        else:
            assert "FWH_WINDOW new_frames=0 prefix_frames=1 " in log
            assert "FWH_RESTORE frames=1 " in log and "FWH_BATCH " not in log
            assert int(capacity["job_device_bytes"]) == 0
            assert int(capacity["job_pinned_subset_bytes"]) == 0
        verify_pair(root / f"window{start}/fwh.xdmf", reference[1:2], [0], steps=(4,))
    defaults = sample.replace("surface_sampling.interval_steps = 2\n", "")
    # The first frame after a full batch must survive a partial batch commit.
    checkpoint_step = 9
    alias = options(SPEC, "alias", "")
    log = job(
        "default",
        "log.resource_usage = 1\n" + CORE["SAVE"].format(checkpoint=checkpoint_step),
        ranks=2,
        control=defaults + alias,
        stop=12,
    )
    batches = {}
    bound_device = {}
    overlap = {}
    wire_bytes = logical_bytes = 0
    peers = {}
    requested = {}
    rows = {}
    buffers = {}
    frame_rows = {}
    assert "FWH_QUEUE " not in log and "FWH_OVERLAP " not in log
    for line in log.splitlines():
        if line.startswith(("FWH_BATCH ", "FWH_PLAN ", "FWH_BUFFER phase=write ")):
            values = dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
            rank = int(values["rank"])
            if line.startswith("FWH_BATCH "):
                assert rank not in batches and int(values["surfaces"]) == 3
                batches[rank] = int(values["reads"])
                bound_device[rank] = int(values["device_bytes"])
                overlap[rank] = int(values["local_rows"]), int(values["local_runs"])
                wire_bytes += int(values["remote_bytes"])
                sends = int(values["send_peers"])
                peers[rank] = (sends, int(values["recv_peers"]))
                assert sends == int(int(values["remote_bytes"]) > 0)
            elif line.startswith("FWH_BUFFER "):
                assert rank not in buffers and int(values["component_bytes"]) == 0
                buffers[rank] = int(values["row_bytes"])
            else:
                frame_rows[rank] = frame_rows.get(rank, 0) + int(values["rows"])
                rows[rank] = max(rows.get(rank, 0), int(values["rows"]))
                if line.split()[1] != "alias":
                    logical_bytes += int(values["remote"]) * 4 * 8
                    requested[rank] = requested.get(rank, 0) + int(values["reads"])
    assert batches.keys() == requested.keys() == {0, 1}
    # Affine surfaces have one device layout and one reading per batch.
    # Their separate arena allocations can both exceed the logical payload.
    capacity = sampling_capacity(log)
    assert int(capacity["device_bytes"]) == max(bound_device.values())
    assert int(capacity["job_device_bytes"]) == sum(bound_device.values())
    assert int(capacity["device_rank"]) == max(
        sorted(bound_device), key=bound_device.get
    )
    assert peers[0] == peers[1][::-1]
    # The duplicate surface must not increase the per-frame payload.
    assert 0 < wire_bytes <= logical_bytes
    for rank in batches:
        assert log.count(f"LBM_RESOURCE phase=sampling_plan rank={rank} ") == 1
        local, runs = overlap[rank]
        assert 0 <= runs <= local <= frame_rows[rank]
        assert bool(runs) == bool(local and peers[rank][1])
    assert "FWH_COST frames=12 " in log
    assert all(batches[r] <= requested[r] for r in batches)
    assert buffers.keys() == rows.keys() == batches.keys()
    # All surfaces reuse one exact-capacity buffer for the largest local slice.
    for rank, maximum in rows.items():
        assert buffers[rank] == maximum * 5 * 8
    with archive_fixture(root / "default/fwh.h5") as archive:
        assert archive.attrs["exaflow_mpio"] == 2
        for surface in archive["Surfaces"].values():
            for frame in surface["Fields"].values():
                for field in frame.values():
                    props = field.id.get_create_plist()
                    assert props.get_fill_time() == h5py.h5d.FILL_TIME_NEVER
    assert "FWH_IO data_flush=" in log
    default_frames = list(read_frames(root / "default/fwh.xdmf"))
    assert [f.step for f in default_frames] == list(range(1, 13))
    job(
        "partial",
        f"restart.path = {root}/default/state_{checkpoint_step}\n",
        control=defaults + alias,
        stop=12,
    )
    resumed = list(read_frames(root / "partial/fwh.xdmf"))
    assert [f.row for f in resumed if f.segment_start] == [0, checkpoint_step]
    assert [f.field_digest for f in resumed] == [f.field_digest for f in default_frames]
    for frame in default_frames:
        for field, data in frame.fields["envelope"].items():
            np.testing.assert_array_equal(frame.fields["alias"][field], data)
    job(
        "emptywindow",
        control=window.replace("end_step = 5", "end_step = 3"),
        check=True,
        reason="empty sampling window",
    )
    existing = root / "original"
    run(args.solver, existing, base + sample, check=True, reject="fwh", gpu=not args.cpu)
    assert digest(parent) == before
    print(
        "PASS zero prefix, history-only continuation, default cadence and file protection",
        flush=True,
    )
    for name, control in (
        ("interval", sample.replace("steps = 2", "steps = 1")),
        ("moved", sample.replace("6.25", "6.75")),
        ("missing", ""),
    ):
        job(name, restart, control=control, check=True, reason="surface_sampling")
    job(
        "bad",
        control=sample + "surface_sampling.outer.spacing = 2\n",
        check=True,
        reason="spacing",
    )
    job(
        "collapsed",
        control=sample.replace("9.75", "6.4"),
        check=True,
        reason="collapsed",
    )
    cylinders = "surface_sampling.output = fwh\n"
    for axis in "xyz":
        key = f"surface_sampling.pipe_{axis}."
        cylinders += f"""{key}type = permeable
{key}shape = cylinder
{key}axis = {axis}
{key}center = 8.125 8.125 8.125
{key}length = 5.5
{key}radius = 2.3
"""
    job(
        "short",
        control=cylinders.replace("length = 5.5", "length = 0.1"),
        check=True,
        reason="collapsed",
    )
    job(
        "bad_axis",
        control=cylinders.replace("axis = z", "axis = w"),
        check=True,
        reason="expected x",
    )
    implicit = "".join(
        row for row in cylinders.splitlines(True) if ".type =" not in row
    )
    report = job("pipes", save, 2, implicit)
    assert "requested_length=5.5 actual_length=6" in report and "new_frames=8" in report
    assert "archive_payload_bytes=" in report and "available_bytes=" in report
    zero = job(
        "future", control=inner + "surface_sampling.start_step = 10\n", check=True
    )
    assert "no new samples" in zero and "new_frames=0" in zero
    assert "FWH_PLAN envelope " in zero
    assert int(sampling_capacity(zero)["job_device_bytes"]) == 0
    equal = job("equal", control=inner + options(SPEC, "copy", ""), check=True)
    assert "coincides with" in equal
    job(
        "conflict",
        control=inner + "surface_sampling.envelope.body = wall\n",
        check=True,
        reason="use surface_sampling.bodies",
    )
    job(
        "conflict_type",
        control=inner.replace("permeable", "solid"),
        check=True,
        reason="cannot specify shape",
    )
    print(
        "PASS inferred type, alignment, zero window, byte budgets, duplicate warning and type conflicts",
        flush=True,
    )
    pipes = list(read_frames(root / "pipes/fwh.xdmf"))
    assert len(pipes) == 8
    for a, axis in enumerate("xyz"):
        geo = pipes[0].surfaces[f"pipe_{axis}"]["geometry"]
        pts = geo["coordinates"]
        links = geo["connectivity"].reshape(-1, 6)[:, 2:]
        edges = [
            (int(i), int(j)) for row in links for i, j in zip(row, np.roll(row, -1))
        ]
        assert len(set(edges)) == len(edges) and set(edges) == {
            (j, i) for i, j in edges
        }
        assert pts[:, a].min() == 5 and pts[:, a].max() == 11
        x = pts[links]
        u = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        v = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])
        np.testing.assert_allclose(
            (u + v) * 0.5, geo["normal"] * geo["area"][:, None], atol=1e-13
        )
        w = np.linalg.norm(u, axis=1)[:, None]
        z = np.linalg.norm(v, axis=1)[:, None]
        centroid = (
            w * x[:, [0, 1, 2]].mean(axis=1) + z * x[:, [0, 2, 3]].mean(axis=1)
        ) / (w + z)
        np.testing.assert_allclose(centroid, geo["centroid"], rtol=0, atol=1e-13)
        assert np.all(((centroid - 8.125) * geo["normal"]).sum(axis=1) > 0)
        side = abs(geo["normal"][:, a]) < 0.5
        radial = np.delete(x[side] - 8.125, a, axis=2)
        np.testing.assert_allclose(np.linalg.norm(radial, axis=2), 2.3)
    resume = f"restart.path = {root}/pipes/state_3\n"
    job(
        "pipe_changed",
        resume,
        1,
        cylinders.replace("radius = 2.3", "radius = 2.4"),
        check=True,
        reason="authorization",
    )
    job("pipe_resume", resume, 1, cylinders)
    continued = list(read_frames(root / "pipe_resume/fwh.xdmf"))
    assert len(continued) == len(pipes)
    for original, restored in zip(pipes, continued):
        for name, fields in original.fields.items():
            for key, array in fields.items():
                np.testing.assert_array_equal(restored.fields[name][key], array)
    print(
        "PASS xyz cylinder alignment, closure, panel geometry and 2->1 restart",
        flush=True,
    )
    job("overlap", "volume.output = fwh\n", check=True, reason="fwh")
    job("duplicate", control=sample + sample, check=True, reason="surface_sampling")
    with archive_fixture(parent, "r+") as data:
        data["Surfaces/outer/Fields/00000000/velocity"][0, 1] += 0.001
    job("damaged", restart, 2, check=True, reason="checksum mismatch")
    parent.unlink()
    # Reject bad support on the second surface before scanning a missing parent.
    invalid = inner + options("0.1 6 6 5 8 8 2", "outer", "")
    job("support_first", restart, 2, invalid, check=True, reason="invalid L0 support")
    print("PASS reversed surface declarations and support before history", flush=True)
    job("lost", restart, check=True, reason="fwh.h5")
    print(
        "PASS rejected changed cadence, geometry, disabled, obsolete spacing, collision, duplicate, damage, missing parent",
        flush=True,
    )


def compare_sampling(args, root):
    run(args.preprocess, root, CORE["TGV"] + CORE["PATCH"], gpu=False)
    for name, exe, spec in [
        ("base", args.solver, None),
        ("off", args.solver, None),
        ("both", args.solver, SPEC),
    ]:
        w = root / name
        w.mkdir()
        (w / "package").symlink_to(root / "package")
        inputs = (
            CORE["BASE"].format(stop=2)
            + CORE["SAVE"].format(checkpoint=2)
            + "plane.output = center\nplane.axis = y\nplane.position = 8\nvolume.output = volume\nseries.interval_steps = 1\n"
        )
        log = run(exe, w, inputs, 2, spec, gpu=not args.cpu)
        print(
            name,
            *[s for s in log.splitlines() if "max space (MB) used" in s],
            sep="\n",
            flush=True,
        )
        if not spec:
            assert "FWH_" not in log and not list(w.glob("fwh.*"))
        for kind in ("volume", "center"):
            assert (root / "base" / f"{kind}.xdmf").read_bytes() == (
                w / f"{kind}.xdmf"
            ).read_bytes()
        for key in (
            "volume.h5",
            "center.h5",
            "state_2/AA_0/State.h5",
            "state_2/AA_1/State.h5",
        ):
            with (
                archive_fixture(root / "base" / key) as f,
                archive_fixture(w / key) as g,
            ):

                def datasets(h):
                    out = {}

                    def visit(k, v):
                        if isinstance(v, h5py.Dataset):
                            out[k] = (v.dtype, v.shape, v[:].tobytes())

                    h.visititems(visit)
                    assert out
                    return out

                assert datasets(f) == datasets(g), key
        if not spec:
            for file in ("Header", "Complete"):
                assert (root / "base/state_2" / file).read_bytes() == (
                    w / "state_2" / file
                ).read_bytes()
    print(
        "PASS repeated disabled vs combined L1 plane/volume series, AA, disabled checkpoint header"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "pvpython"):
        parser.add_argument(
            "--" + key, type=lambda p: Path(p).resolve(), required=key != "pvpython"
        )
    if not __debug__:
        parser.error("enable assertions")
    parser.add_argument("--compare-sampling", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="use an MPI/OpenMP solver")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        if args.compare_sampling:
            compare_sampling(args, Path(temp))
        else:
            check(args, Path(temp))


if __name__ == "__main__":
    main()
