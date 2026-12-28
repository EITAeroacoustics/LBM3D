"""Exercise distributed content seals and CPU-only authorized repair."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
CPU = HERE.parents[1] / "Postprocess/FWH"
sys.path[:0] = [str(HERE), str(CPU)]
from check_p3 import archive_fixture, CORE, SPEC, options, run  # noqa: E402
from check_p3_r0 import check_with_p3, marker, prepare_package  # noqa: E402
from replay import read_frames, storage_driver, summarize, INTEGRITY  # noqa: E402
import repair  # noqa: E402


def check_repair_space(work, root):
    # Two surfaces, sixteen rows on disk, only eight authorized. The three
    # output time axes each occupy one chunk.
    data = work / "fwh.h5"
    original = data.read_bytes()
    with archive_fixture(data) as f:
        memory = repair.replay.check_replay(f, 8)
        size = 3 * 1024 * 8
        for surface in f["Surfaces"].values():
            size += sum(a.nbytes for a in surface["Geometry"].values())
            for row in range(8):
                size += sum(a.nbytes for a in surface[f"Fields/{row:08d}"].values())
    required = 2 * size + 512
    for stage, free in (
        ("repair staging", [required - 1]),
        ("MPIO repack", [required, 0]),
    ):
        with (
            patch.object(
                shutil, "disk_usage", side_effect=[Mock(free=n) for n in free]
            ) as usage,
            patch.object(repair, "copy_prefix", wraps=repair.copy_prefix) as copy,
            patch.object(subprocess, "run", side_effect=AssertionError("started pack")),
        ):
            try:
                repair.repair(work / "state_8", root / "no_space")
            except ValueError as exc:
                assert f"insufficient disk space for {stage}" in str(exc), exc
            else:
                raise AssertionError(stage)
            assert copy.call_count == len(free) - 1
            assert [call.args for call in usage.call_args_list] == [(root,)] * len(free)
        assert data.read_bytes() == original
        assert not list(root.glob("no_space.*")) and not list(root.glob(".fwh-*"))
    print("PASS repair prefix and repack disk space limits", flush=True)
    # A later change to host headroom must also prevent publication.
    for limits in ([memory - 1], [memory, memory - 1]):
        with (
            patch.object(repair.replay, "available", side_effect=limits),
            patch.object(repair, "copy_prefix", wraps=repair.copy_prefix) as copy,
        ):
            try:
                repair.repair(work / "state_8", root / "no_memory")
            except repair.replay.BudgetError as exc:
                assert "memory required=" in str(exc)
            else:
                raise AssertionError(limits)
            assert copy.call_count == len(limits) - 1
        assert data.read_bytes() == original
        assert not list(root.glob("no_memory.*")) and not list(root.glob(".fwh-*"))
    print("PASS repair host budget before copy and before replay", flush=True)


def check(args, root, prepared=None):
    prepare_package(args, root, prepared or {})
    control = CORE["BASE"].format(stop=16) + CORE["SAVE"].format(checkpoint=8)
    control += options(SPEC) + options("4 4 4 12 12 12 1", "outer", "")

    def produce(name, ranks, extra=""):
        work = root / name
        work.mkdir()
        (work / "package").symlink_to(root / "package")
        run(args.solver, work, control + extra, ranks)
        return work

    work = produce("single job", 1)
    entry = work / "fwh.xdmf"
    data = work / "fwh.h5"
    assert storage_driver(data) == "mpio"
    original = data.read_bytes()
    reference = summarize(entry)
    # A nonzero launcher exit alone is insufficient. Before the single-rank
    # guard, one writer could still win exclusive creation and leave a file.
    invalid = root / "multiple writers.h5"
    result = subprocess.run(
        ["mpirun", "-np", "2", "exaflow_fwh_pack", data, invalid, "mpio-v2"],
        capture_output=True,
        text=True,
        timeout=30,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    assert result.returncode and "requires a single process" in result.stderr
    assert not invalid.exists() and data.read_bytes() == original
    print("PASS multi-rank pack rejected before file creation", flush=True)
    assert reference["last_step"] == 16
    assert next(read_frames(entry)).integrity == INTEGRITY
    check_repair_space(work, root)
    dual = produce("dual", 2)
    assert summarize(dual / "fwh.xdmf") == reference
    tools = root / "portable tools"
    tools.mkdir()
    for program in ("repair.py", "replay.py", "mpio.py"):
        shutil.copyfile(CPU / program, tools / program)

    def replay(reader, xml):
        result = subprocess.run(
            [sys.executable, "-B", reader, xml],
            cwd=root,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert json.loads(result.stdout) == reference

    print("PASS 1 and 2 GPU, two surfaces x 16 frames", flush=True)

    def recover(name, stop=16, reason=None, source=work):
        target = root / name
        before = (source / "fwh.h5").read_bytes()
        command = [
            sys.executable,
            "-B",
            tools / "repair.py",
            source / f"state_{stop}",
            "--output",
            target,
        ]
        result = subprocess.run(
            command,
            cwd=root,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            text=True,
            capture_output=True,
            timeout=40,
        )
        assert (source / "fwh.h5").read_bytes() == before
        assert not list(root.glob(".fwh-*"))
        xml = target.with_suffix(".xdmf")
        if reason:
            assert result.returncode and reason in result.stderr, result.stderr
            assert not target.with_suffix(".h5").exists()
            return
        assert not result.returncode, result.stderr
        assert storage_driver(xml.with_suffix(".h5")) == "mpio"
        frames = list(read_frames(xml))
        assert [frame.step for frame in frames] == list(range(1, stop + 1))
        return xml

    for case, key, loc in (
        ("field", "Fields/00000009/velocity", (0, 0)),
        ("area", "Geometry/area", 0),
        ("node", "Geometry/coordinates", (0, 2)),
        ("index", "Geometry/connectivity", slice(2, 4)),
        ("checksum", "Fields/00000001", None),
    ):
        data.write_bytes(original)
        with archive_fixture(data, "r+") as f:
            field = f["Surfaces/outer/" + key]
            if case == "index":
                field[loc] = field[loc][::-1]
            elif case == "checksum":
                del field.attrs["checksum"]
            else:
                field[loc] += 0.125
        label = (
            "/Surfaces/outer/" + key.rsplit("/", 1)[0]
            if loc is not None
            else "missing /Surfaces/outer/Fields/00000001@checksum"
        )
        try:
            list(read_frames(entry))
        except ValueError as exc:
            assert label in str(exc), exc
        else:
            raise AssertionError(case)
        recover(case, reason=label)
    print(
        "PASS changed fields, geometry, connectivity and missing seal rejected",
        flush=True,
    )
    data.write_bytes(original)
    with archive_fixture(data, "r+") as file:
        file["Time/time"][3] += 0.25
    recover("clock", reason="time step mismatch")
    data.write_bytes(original)
    with archive_fixture(data, "r+") as file:
        file["Regions/fixed/Motion"].attrs.modify("motion_type", "invalid")
    recover("motion", reason="unknown motion")
    data.write_bytes(original)
    with archive_fixture(data, "r+") as file:
        del file["Metadata"].attrs["integrity"]
    recover("profile", reason="requires P3_ROWS_1")
    try:
        list(read_frames(entry))
    except ValueError as exc:
        assert "missing integrity declaration" in str(exc)
    else:
        raise AssertionError("missing profile silently downgraded")
    data.write_bytes(original)
    entry.write_bytes(b"protected")
    fixed = recover("fixed")
    assert summarize(fixed) == reference and entry.read_bytes() == b"protected"
    moved = root / "moved"
    moved.mkdir()
    shutil.copyfile(fixed, moved / fixed.name)
    archive = fixed.with_suffix(".h5")
    os.link(archive, moved / archive.name)
    replay(tools / "replay.py", moved / fixed.name)
    print("PASS portable CPU repair, relocated pair and CLI digest", flush=True)
    (root / "taken.xdmf").write_bytes(b"keep")
    recover("taken", reason="output exists")
    assert (root / "taken.xdmf").read_bytes() == b"keep"
    state = work / "state_16"
    head = state / "Header"
    saved = head.read_bytes()
    first, record = saved.split(b"\nFWH_BOX 1 ")
    parts = record.split(b" ", 4)
    parts[3] = str(int(parts[3]) ^ 1).encode()
    changed = first + b"\nFWH_BOX 1 " + b" ".join(parts)
    head.write_bytes(changed)
    recover("badmarker", reason="invalid checkpoint marker")
    (state / "Complete").write_bytes(marker(changed))
    recover("baddigest", reason="authorized prefix checksum mismatch")
    # A retired MPIO header must still fail even with a valid complete marker.
    retired = saved.replace(b" mpio storage=2\n", b" mpio\n", 1)
    assert retired != saved
    head.write_bytes(retired)
    (state / "Complete").write_bytes(marker(retired))
    recover("retired", reason="invalid checkpoint header")
    missing_model = saved.replace(b" turbulence=laminar wall=resolved", b"", 1)
    assert missing_model != saved
    head.write_bytes(missing_model)
    (state / "Complete").write_bytes(marker(missing_model))
    recover("implicit_model", reason="missing current checkpoint model identity")
    head.write_bytes(saved)
    (state / "Complete").write_bytes(marker(saved))
    print(
        "PASS terminal 16, protected XML, no overwrite, independent checkpoint seal",
        flush=True,
    )
    with archive_fixture(data, "r+") as f:
        f["Metadata"].attrs.modify("complete", 0)
        f["Surfaces/envelope/Fields/00000008/velocity"][0, 0] += 0.125
    partial = recover("partial", 8)
    expected = list(read_frames(fixed))[:8]
    assert [f.field_digest for f in read_frames(partial)] == [
        f.field_digest for f in expected
    ]
    with archive_fixture(partial.with_suffix(".h5")) as f:
        assert (
            len(f["Surfaces/outer/Fields"]) == 8
            and f["Metadata"].attrs["end_step"] == 8
        )
    data.write_bytes(original)
    resumed = produce("continued", 1, f"restart.path = {dual}/state_8\n")
    pair = recover("segments", source=resumed)
    assert summarize(pair) == summarize(resumed / "fwh.xdmf")
    with archive_fixture(resumed / "fwh.h5", "r+") as f:
        f["Time/segment_start"][1] = 7
    recover("shift", reason="checksum mismatch", source=resumed)
    print(
        "PASS incomplete parent, unauthorized tail excluded, multi-segment repair and altered boundary",
        flush=True,
    )

    if args.conflict:
        race = root / "race"
        race.mkdir()
        (race / "package").symlink_to(root / "package")
        sentinel = race / "fwh.xdmf"

        def occupy():
            deadline = time.monotonic() + 30
            while not (race / "fwh.h5").exists():
                if time.monotonic() > deadline:
                    return
                time.sleep(0.0005)
            with sentinel.open("xb") as file:
                file.write(b"protected")

        worker = threading.Thread(target=occupy, daemon=True)
        worker.start()
        run(args.solver, race, control, reject="fwh.xdmf")
        worker.join(2)
        assert summarize(recover("conflict", source=race)) == reference
        assert sentinel.read_bytes() == b"protected"
        print("PASS actual XML collision and 16-frame offline repair", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver"):
        parser.add_argument("--" + key, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument(
        "--conflict", action="store_true", help="also inject a competing XML publisher"
    )
    parser.add_argument(
        "--with-p3-r0",
        action="store_true",
        help="share the validated L0 package in a quick batch",
    )
    if not __debug__:
        parser.error("enable assertions")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prepared = {}
        if args.with_p3_r0:
            (root / "prior").mkdir()
            prior = argparse.Namespace(
                preprocess=args.preprocess,
                solver=args.solver,
            )
            prepared = check_with_p3(prior, root / "prior")
        check(args, root, prepared)
