"""Check sealed checkpoint extensions, parent state and optional cross-build reads."""

import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_p3 import (
    archive_fixture,
    CORE,
    SPEC,
    check_p3,
    options,
    read_frames,
    run,
)  # noqa: E402


def marker(header):
    value = 0
    for byte in header:
        value = ((value ^ byte) * 1099511628211) % (1 << 64)
    return b"LBM3D_RESTART_HDF5_3 %d\n" % value


def prepare_package(args, root, prepared):
    coarse = prepared.get((args.preprocess, 1, CORE["TGV"]))
    if coarse is None:
        run(args.preprocess, root, CORE["TGV"])
    else:
        (root / "package").symlink_to(coarse / "package")
    return coarse


def check(args, root, prepared=None):
    prepared = prepared or {}
    coarse = prepare_package(args, root, prepared)
    base = CORE["BASE"].format(stop=4)
    save = CORE["SAVE"].format(checkpoint=3)
    sample = options(SPEC[:-1] + "2")
    solver = args.solver

    def job(
        name,
        source=None,
        enabled=True,
        preflight=False,
        reason=None,
        ranks=1,
        step=3,
    ):
        work = root / name
        control = save if source is None else f"restart.path = {source}/state_{step}\n"
        inputs = base + control + (sample if enabled else "")
        if coarse and name in ("off", "original") and not (preflight or reason):
            cached = prepared.pop((solver, ranks, inputs), None)
            if cached:
                # Sealed headers bind absolute paths. R0 takes sole ownership after P3.
                return cached
        work.mkdir()
        (work / "package").symlink_to(root / "package")
        run(solver, work, inputs, ranks, check=preflight, reject=reason)
        if preflight or reason:
            assert not list(work.glob("fwh.*")) and not list(work.glob("state_*"))
        return work

    def compare(child):
        frames = list(read_frames(child / "fwh.xdmf"))
        assert [(f.step, f.segment_start) for f in frames] == [(2, True), (4, True)]
        for f, ref in zip(frames, reference, strict=True):
            for key, field in ref.fields["envelope"].items():
                assert field.tobytes() == f.fields["envelope"][key].tobytes()

    off = job("off", enabled=False)
    original = job("original")
    reference = list(read_frames(original / "fwh.xdmf"))
    job("disabled", original, False, preflight=True, reason="requires surface_sampling")
    job("noauth", off, preflight=True, reason="missing checkpoint authorization")
    header = original / "state_3/Header"
    seal = header.with_name("Complete")
    saved = header.read_bytes()
    assert seal.read_bytes() == marker(saved)
    core, record = saved.split(b"\nFWH_BOX 1 ")
    ext = b"\nFWH_BOX 1 " + record
    for name, suffix, reason in (
        ("unsealed", ext + b"x", "Incompatible or incomplete checkpoint"),
        ("duplicate", ext * 2, "Duplicate checkpoint extension"),
        (
            "unknown",
            ext + b"\nOTHER 1 required\n",
            "Unknown required checkpoint extension",
        ),
        (
            "version",
            ext.replace(b"BOX 1 ", b"BOX 2 "),
            "Unsupported checkpoint extension",
        ),
        ("broken", ext[:-1], "Malformed checkpoint extension"),
        (
            "trailing",
            ext[:-1] + b" extra\n",
            "invalid surface_sampling checkpoint record",
        ),
        (
            "unsigned",
            b"\nFWH_BOX 1 -1 " + record.split(b" ", 1)[1],
            "incompatible checkpoint authorization",
        ),
    ):
        header.write_bytes(core + suffix)
        if name != "unsealed":
            seal.write_bytes(marker(core + suffix))
        job(name, original, preflight=True, reason=reason)
    header.write_bytes(saved)
    seal.write_bytes(marker(saved))
    print(
        "PASS seal, framing, duplicate, required, version and payload guards",
        flush=True,
    )

    parent = original / "fwh.h5"
    pristine = parent.read_bytes()
    # Place an HDF5 signature at offset zero. Both readers must reject this
    # foreign layout before opening the otherwise intact MPIO archive.
    foreign = pristine[512:520] + pristine[8:]
    parent.write_bytes(foreign)
    job("layout", original, preflight=True, reason="invalid surface archive", ranks=2)
    try:
        list(read_frames(parent.with_suffix(".xdmf")))
    except ValueError as exc:
        assert "512-byte MPIO user block" in str(exc), exc
    else:
        raise AssertionError("foreign archive layout accepted")
    assert parent.read_bytes() == foreign
    parent.write_bytes(pristine)
    # Preserve the user block and value while invalidating only the tag type.
    # Both readers must reject before authorizing a copy.
    with archive_fixture(parent, "r+") as f:
        assert f.userblock_size == 512
        del f.attrs["exaflow_mpio"]
        f.attrs["exaflow_mpio"] = np.int64(2)
    before = parent.read_bytes()
    job("driver", original, preflight=True, reason="MPIO storage marker", ranks=2)
    try:
        list(read_frames(parent.with_suffix(".xdmf")))
    except ValueError as exc:
        assert "MPIO storage marker" in str(exc), exc
    else:
        raise AssertionError("invalid production storage marker accepted")
    assert parent.read_bytes() == before
    for name, key, value in (
        ("missing", "complete", None),
        ("unexpected", "complete", 9),
        ("negative", "complete", -1),
        ("real", "complete", 1.0),
        ("narrow", "complete", np.int32(1)),
        ("array", "complete", [1]),
        ("short", "committed_count", 0),
        ("wrong_end", "end_step", 2),
        ("blank", "solver_version", " "),
        ("previous", "format", "EXAFLOW_FWH_V1"),
        ("future", "format", "EXAFLOW_FWH_V3"),
        ("semantics", "pressure_definition", "absolute"),
    ):
        parent.write_bytes(pristine)
        with archive_fixture(parent, "r+") as f:
            attrs = f["Metadata"].attrs
            del attrs[key]
            if value is not None:
                attrs[key] = value
        before = parent.read_bytes()
        job(
            name,
            original,
            preflight=True,
            reason=key,
            ranks=2 if name == "unexpected" else 1,
        )
        assert parent.read_bytes() == before
    print(
        "PASS storage marker and 12 parent guards, no output, parent unchanged",
        flush=True,
    )
    parent.write_bytes(pristine)
    with archive_fixture(parent, "r+") as f:
        f["Metadata"].attrs.modify("solver_version", "exaflow-0.1.1")
    job("patch", original, ranks=2, reason="solver_version", preflight=True)
    try:
        list(read_frames(parent.with_suffix(".xdmf")))
    except ValueError as exc:
        assert "solver_version" in str(exc), exc
    else:
        raise AssertionError("old producer accepted by offline reader")
    parent.write_bytes(pristine)
    with archive_fixture(parent, "r+") as f:
        f["Metadata"].attrs.modify("complete", 0)
        # Model a crash between end_step and committed_count writes.
        f["Metadata"].attrs.modify("committed_count", 1)
    try:
        list(read_frames(original / "fwh.xdmf"))
    except ValueError as exc:
        assert "/Metadata@complete" in str(exc), exc
    else:
        raise AssertionError("incomplete archive accepted by offline reader")
    before = parent.read_bytes()
    compare(job("partial", original))
    assert parent.read_bytes() == before
    print("PASS rejected previous producer and accepted valid incomplete prefix", flush=True)

    # R1 must reject the same modified value in both readers.
    parent.write_bytes(pristine)
    entry = parent.with_suffix(".xdmf")
    with archive_fixture(parent, "r+") as f:
        velocity = f["Surfaces/envelope/Fields/00000000/velocity"]
        velocity[0, 0] += 0.125
    job("tamper", original, preflight=True, reason="checksum mismatch")
    try:
        list(read_frames(entry))
    except ValueError as exc:
        assert "/Surfaces/envelope/Fields/00000000 checksum mismatch" in str(exc), exc
    else:
        raise AssertionError("modified velocity passed offline verification")

    # Recreate the state after an XML conflict, without racing the file system.
    parent.write_bytes(pristine)
    xml = entry.read_bytes()
    entry.write_bytes(b"protected")
    same = job("same_step", original, step=4)
    assert entry.read_bytes() == b"protected" and parent.read_bytes() == pristine
    assert not list(same.glob("fwh.*"))
    print(
        "PASS sealed replay and no-step restart preserves conflict",
        flush=True,
    )

    entry.write_bytes(xml)
    check_unsealed_parent(original, job)


def check_unsealed_parent(original, job):
    """Recreate the pre-seal layout. This is not an old executable test."""
    entry = original / "fwh.xdmf"
    data = entry.with_suffix(".h5")
    entry.write_text(
        "".join(
            line
            for line in entry.read_text().splitlines(True)
            if 'Name="Integrity"' not in line and 'Name="SamplingSignature"' not in line
        )
    )
    with archive_fixture(data, "r+") as f:
        for name in ("integrity", "time_step", "sampling_signature"):
            del f["Metadata"].attrs[name]
    for case, group, key in (
        ("count", "Metadata", "surface_count"),
        ("geometry", "Surfaces/envelope/Geometry", "checksum"),
        ("field", "Surfaces/envelope/Fields/00000000", "checksum"),
    ):
        before = data.read_bytes()
        try:
            list(read_frames(entry))
        except ValueError as exc:
            assert "missing integrity" in str(exc), exc
        else:
            raise AssertionError(case)
        work = job(
            "partial_" + case,
            original,
            preflight=case != "field",
            ranks=2 if case == "field" else 1,
            reason="missing integrity",
        )
        assert not list(work.glob(".fwh-history-*"))
        assert data.read_bytes() == before
        with archive_fixture(data, "r+") as f:
            del f[group].attrs[key]
    with archive_fixture(data, "r+") as f:
        del f["Surfaces/envelope/Fields/00000001"].attrs["checksum"]
    before = data.read_bytes()
    try:
        list(read_frames(entry))
    except ValueError as exc:
        assert "missing integrity" in str(exc), exc
    else:
        raise AssertionError("unsealed archive accepted")
    job("unsealed_parent", original, ranks=2, reason="missing integrity")
    assert data.read_bytes() == before
    print("PASS partial and absent integrity refused")


def check_with_p3(args, root):
    prepared = {}
    (root / "p3").mkdir()
    check_p3(args, root / "p3", prepared)
    check(args, root, prepared)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solver", "preprocess"):
        parser.add_argument(
            "--" + name,
            type=lambda x: Path(x).resolve(),
            required=True,
        )
    parser.add_argument(
        "--with-p3",
        action="store_true",
        help="run P3 first and reuse matching L0 fixtures",
    )
    if not __debug__:
        parser.error("enable assertions")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.with_p3:
            check_with_p3(args, root)
        else:
            check(args, root)


if __name__ == "__main__":
    main()
