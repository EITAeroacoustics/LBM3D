"""Read V23 indexed records in analysis scripts without loading entire shards."""

from __future__ import annotations

import io
from itertools import groupby
from pathlib import Path
import struct

ENTRY = struct.Struct("=6Q")


def digest(data):
    value = 14695981039346656037
    for byte in data:
        value = (value ^ byte) * 1099511628211 & ((1 << 64) - 1)
    return value


class HdfBlock:
    def relative_to(self, path):
        return (self.parent / self.name).relative_to(path)

    def open(self, mode="r"):
        data = self.read_bytes()
        return io.BytesIO(data) if mode == "rb" else io.StringIO(data.decode())

    def __init__(self, file, key, index, row, size):
        self.file = file
        self.parent = file.parent
        self.name = f"Box_{index}"
        self.key = key
        number, reserved, self.offset, self.length, self.digest, checksum = (
            ENTRY.unpack(row)
        )
        if (
            number != index + 1
            or reserved
            or not self.length
            or checksum != digest(row[:40])
            or self.offset + self.length > size
        ):
            raise ValueError(f"Invalid block index in {file}")

    def read_bytes(self, *, checksum=digest):
        import h5py

        with h5py.File(self.file) as archive:
            return self.read_record(archive[self.key], checksum)

    def read_record(self, values, checksum):
        width = values.dtype.itemsize
        if self.offset % width or self.length % width:
            raise ValueError("Unaligned archive range")
        data = values[
            self.offset // width : (self.offset + self.length) // width
        ].tobytes()
        if checksum(data) != self.digest:
            raise ValueError(f"Checksum mismatch in {self.file}")
        return data


def blocks(directory: Path):
    case = (directory / "Identity").exists()
    if case or (directory / "State.h5").exists():
        import h5py

        file = directory / ("Blocks.h5" if case else "State.h5")
        key = "Records" if case else "AA"
        with h5py.File(file) as archive:
            rows = archive["Index"][:].reshape((-1, 6))
            size = archive[key].nbytes
            return [
                HdfBlock(file, key, i, row.tobytes(), size)
                for i, row in enumerate(rows)
            ]

    if any((directory / name).exists() for name in ("Index", "Blocks.h5")) or any(
        directory.glob("Data_*")
    ):
        raise ValueError(f"Unsupported or incomplete archive in {directory}")
    # Isolated unit fixtures represent decoded blocks as individual files.
    return sorted(directory.glob("Box_*"))


def archives(package: Path):
    for directory in sorted(
        {
            item.parent
            for name in ("Index", "Blocks.h5", "State.h5", "Data_*")
            for item in package.rglob(name)
        }
    ):
        marker = directory / "Identity"
        if marker.exists() and marker.read_text().split()[1] == "Values":
            continue
        yield from blocks(directory)


def checked_records(package: Path, *, checksum=digest):
    """Read in directory and box-ID order, opening each payload file once."""
    import h5py

    for (file, key), records in groupby(
        archives(package), key=lambda block: (block.file, block.key)
    ):
        with h5py.File(file) as archive:
            values = archive[key]
            for block in records:
                yield block.relative_to(package), block.read_record(values, checksum)
