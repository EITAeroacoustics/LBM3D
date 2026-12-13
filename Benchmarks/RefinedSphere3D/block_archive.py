"""Read V20 indexed records in analysis scripts without loading entire shards."""

from __future__ import annotations

import io
from pathlib import Path
import struct

ENTRY = struct.Struct("=6Q")


def digest(data):
    value = 14695981039346656037
    for byte in data:
        value = (value ^ byte) * 1099511628211 & ((1 << 64) - 1)
    return value


class Block:
    def __init__(self, directory: Path, index: int):
        self.parent = directory
        self.name = f"Box_{index}"
        with (directory / "Index").open("rb") as stream:
            stream.seek(index * ENTRY.size)
            raw = stream.read(ENTRY.size)
        if len(raw) != ENTRY.size:
            raise ValueError(f"Truncated index in {directory}")
        key, file, self.offset, self.length, self.digest, checksum = ENTRY.unpack(raw)
        if checksum != digest(raw[:40]) or key != index + 1 or not self.length:
            raise ValueError(f"Invalid block index in {directory}")
        self.file = directory / f"Data_{file:05d}"
        if self.offset + self.length > self.file.stat().st_size:
            raise ValueError(f"Truncated block in {self.file}")

    def relative_to(self, path):
        return (self.parent / self.name).relative_to(path)

    def read_bytes(self):
        with self.file.open("rb") as stream:
            stream.seek(self.offset)
            data = stream.read(self.length)
        if len(data) != self.length:
            raise ValueError(f"Short read in {self.file}")
        if digest(data) != self.digest:
            raise ValueError(f"Checksum mismatch in {self.file}")
        return data

    def open(self, mode="r"):
        data = self.read_bytes()
        return io.BytesIO(data) if mode == "rb" else io.StringIO(data.decode())


class HdfBlock(Block):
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

    def read_bytes(self):
        import h5py

        with h5py.File(self.file) as archive:
            values = archive[self.key]
            width = values.dtype.itemsize
            if self.offset % width or self.length % width:
                raise ValueError("Unaligned archive range")
            data = values[
                self.offset // width : (self.offset + self.length) // width
            ].tobytes()
        if digest(data) != self.digest:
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

    index = directory / "Index"
    if not index.exists():
        # Isolated unit fixtures represent decoded blocks as individual files.
        return sorted(directory.glob("Box_*"))
    size = index.stat().st_size
    if size % ENTRY.size:
        raise ValueError(f"Truncated index in {directory}")
    return [Block(directory, i) for i in range(size // ENTRY.size)]


def archives(package: Path):
    for directory in sorted(
        {
            item.parent
            for name in ("Index", "Blocks.h5", "State.h5")
            for item in package.rglob(name)
        }
    ):
        marker = directory / "Identity"
        if marker.exists() and marker.read_text().split()[1] == "Values":
            continue
        yield from blocks(directory)
