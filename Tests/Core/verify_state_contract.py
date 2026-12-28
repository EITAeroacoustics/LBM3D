"""Developer-only fault fixtures for the installed HDF5 checkpoint comparator."""

import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import h5py

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "Benchmarks/RefinedSphere3D")
)
from block_archive import blocks as read_index, digest  # noqa: E402


def write(path, *, reverse=False, fault=None):
    # Keep the last element just beyond the comparator's first chunk.
    blocks = [[1.0] * (1 << 18) + [-0.0 if fault == "sign" else 0.0], [3.0]]
    offsets = [4, 0] if reverse else [0, len(blocks[0]) * 4]
    if fault in ("gap", "overlap"):
        offsets[1] += 4 if fault == "gap" else -4
    rows = []
    identity = 0
    for box, (values, offset) in enumerate(zip(blocks, offsets)):
        data = struct.pack(f"<{len(values)}f", *values)
        row = [box + 1, 0, offset, len(data), digest(data) ^ int(fault == "payload")]
        check = digest(struct.pack("<5Q", *row))
        rows.extend([*row, check ^ int(fault == "index")])
        identity ^= check
    values = blocks[1] + blocks[0] if reverse else blocks[0] + blocks[1]
    if fault == "empty":
        values = []
    if fault == "truncated":
        values.pop()
    scratch = path.with_suffix(".image")
    with h5py.File(scratch, "w") as archive:
        archive.create_dataset("Index", data=rows, dtype="<u8")
        archive.create_dataset(
            "AA", data=values, dtype="<f8" if fault == "type" else "<f4"
        )
    path.unlink(missing_ok=True)
    subprocess.run(["exaflow_fwh_pack", scratch, path, "mpio-v2"], check=True)
    scratch.unlink()
    return str(identity ^ int(fault == "identity"))


def compare(program, first, second, expected, actual, message, *, reject=False):
    result = subprocess.run(
        [program, first, second, expected, actual],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != int(reject) or message not in result.stdout + result.stderr:
        raise ValueError(f"{message}: {result}")


def check(program, directory):
    first, second = directory / "a.h5", directory / "State.h5"
    expected = write(first)
    for token in ("mpio", "mpio-v2"):
        attempt = subprocess.run(
            ["exaflow_fwh_pack", first, second, token], capture_output=True, timeout=30
        )
        assert attempt.returncode and not second.exists()
        assert (b"staging image" if token == "mpio-v2" else b"mpio-v2") in attempt.stderr
    cases = {
        None: "AA identical",
        "sign": "AA mismatch at box 0 element 262144",
        "payload": "AA checksum mismatch",
        "index": "Invalid index",
        "identity": "identity or length mismatch",
        "gap": "Gap, overlap or overrun",
        "overlap": "Gap, overlap or overrun",
        "empty": "Unexpected type or shape",
        "type": "Unexpected type or shape",
        "truncated": "AA length mismatch",
    }
    for fault, message in cases.items():
        actual = write(second, reverse=fault is None, fault=fault)
        # Exercise the analysis reader on the same synthetic index, including
        # a valid reversed storage order. Payload and identity are separate.
        try:
            read_index(directory)
            valid = True
        except ValueError:
            valid = False
        if valid != (fault in (None, "sign", "payload", "identity")):
            raise ValueError(f"Unexpected index verdict for {fault}")
        compare(
            program, first, second, expected, actual, message, reject=fault is not None
        )
        print(f"mpio {fault or 'reordered'} passed")

    actual = write(second, reverse=True)
    # A user block at the expected offset alone is insufficient.
    with h5py.File(second, "r+") as archive:
        del archive.attrs["exaflow_mpio"]
    compare(
        program,
        first,
        second,
        expected,
        actual,
        "Checkpoint storage identity mismatch",
        reject=True,
    )
    print("missing MPIO marker rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    args = parser.parse_args()
    program = args.program.resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        check(program, Path(work))
