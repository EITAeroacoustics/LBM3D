"""Boundary, isolation and authorization tests for single-pass P3 recovery."""

import argparse
import hashlib
from pathlib import Path
import re
import struct
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "Postprocess/FWH")]
from check_p3 import fixture_payload, archive_fixture, CORE, run  # noqa: E402
from check_p3_r0 import marker  # noqa: E402
from check_p3_r3 import build_trace, control  # noqa: E402
from replay import digest, read_frames  # noqa: E402


def exercise(args, root):
    exe = build_trace(args, "fwh_traffic")
    run(args.preprocess, root, CORE["TGV"])
    frames = 257
    parent = root / "source"
    parent.mkdir()
    (parent / "package").symlink_to(root / "package")
    run(
        args.build / "exaflow",
        parent,
        CORE["BASE"].format(stop=frames)
        + CORE["SAVE"].format(checkpoint=frames)
        + control(1, "history"),
    )
    archive = parent / "history.h5"
    state = parent / "state_257"
    header = state / "Header"
    core, record = header.read_bytes().split(b"\nFWH_BOX 1 ")
    parts = record.split(b" ", 4)

    def reseal():
        text = core + b"\nFWH_BOX 1 " + b" ".join(parts)
        header.write_bytes(text)
        (state / "Complete").write_bytes(marker(text))

    # Manufacture a segment at each step, keeping real distributions, fields
    # and geometry. Recompute both independent checks without 257 restarts.
    with archive_fixture(archive, "r+") as file:
        starts = file["Time/segment_start"]
        starts.resize((frames,))
        starts[:] = np.arange(frames)
        context = digest(struct.pack("<dqqq", 1.0, 1, 1, 1), int(parts[0]))
        auth = int(parts[3])
        for row in range(1, frames):
            auth ^= digest(f"segment {row} {row}".encode())
            group = file[f"Surfaces/box0/Fields/{row:08d}"]
            value = int(group.attrs["checksum"])
            for start in (0, 1):
                value ^= digest(
                    struct.pack("<qdQ", row + 1, float(row + 1), start), context
                )
            group.attrs.modify("checksum", np.uint64(value))
    parts[2:4] = [str(frames).encode(), str(auth).encode()]
    reseal()

    def job(name, check=False, stop=258, error=None):
        work = root / name
        work.mkdir()
        (work / "package").symlink_to(root / "package")
        inputs = (
            CORE["BASE"].format(stop=stop)
            + f"restart.path = {state}\n"
            + control(1, "out")
        )
        before = hashlib.sha256(fixture_payload(archive).read_bytes()).digest()
        log = run(exe, work, inputs, 2, check=check, reject=error)
        assert hashlib.sha256(fixture_payload(archive).read_bytes()).digest() == before
        assert not list(work.glob(".fwh-history-*")), log
        if check or error or stop == 257:
            assert not list(work.glob("out.*")), log
        if not error:
            # Each rank scans the parent exactly once. A metadata-only
            # open on rank zero must not appear as another transfer.
            scans = re.findall(
                r"P3_PARENT rank=(\d+) reads=(\d+) fields=(\d+) axes=(\d+) ", log
            )
            assert sorted(scans) == [
                (rank, "783", "771", "6") for rank in ("0", "1")
            ], log
            assert (
                "FWH_VALIDATE frames=257"
                if check or stop == 257
                else "FWH_RESTORE frames=257"
            ) in log, log
        return work

    job("dry", check=True)
    job("zero", stop=257)
    work = job("copy")
    reference = [
        (f.step, f.time, f.field_digest) for f in read_frames(parent / "history.xdmf")
    ]
    actual = list(read_frames(work / "out.xdmf"))
    assert len(actual) == 258 and all(f.segment_start for f in actual)
    assert [(f.step, f.time, f.field_digest) for f in actual[:-1]] == reference
    print(
        "PASS 257 clocks and segments, preflight, zero advance, 1->2 and append",
        flush=True,
    )
    parts[3] = str(auth ^ 1).encode()
    reseal()
    job("wrong_auth", error="authorized prefix checksum mismatch")
    parts[3] = str(auth).encode()
    reseal()
    with archive_fixture(archive, "r+") as file:
        file["Time/time"][256] += 0.5
    job("clock", error="clock row 256")
    with archive_fixture(archive, "r+") as file:
        file["Time/time"][256] = 257.0
        file["Surfaces/box0/Fields/00000256/density"][0] += 0.1
    for check in (True, False):
        job("damage" + str(check), check=check, error="00000256 checksum mismatch")
    print(
        "PASS invalid final digest, last clock and field rejected, no staged or published file",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "preprocess", "hdf5"):
        parser.add_argument("--" + key, type=lambda x: Path(x).resolve(), required=True)
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        exercise(parser.parse_args(), Path(tmp))
