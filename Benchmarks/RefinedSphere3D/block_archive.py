"""Read V24 indexed records in analysis scripts without loading entire shards."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import runpy
from functools import lru_cache


@lru_cache(maxsize=1)
def subfiles():
    module = Path(__file__).resolve().parents[2] / "Postprocess/FWH/subfiles.py"
    return runpy.run_path(str(module))


def open_archive(path):
    return subfiles()["archive"](path)


ENTRY = struct.Struct("=6Q")


def digest(data, value=14695981039346656037):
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
        with open_archive(self.file) as archive:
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


def _index(archive, file):
    """Verify physical coverage while preserving global box order for readers."""
    key = "AA" if file.name == "State.h5" else "Records"
    index, values = archive["Index"], archive[key]
    if (
        index.ndim != 1
        or index.dtype != "uint64"
        or index.size % 6
        or not 0 < index.size // 6 <= values.size
        or values.ndim != 1
        or values.dtype not in (("float32", "float64") if key == "AA" else ("uint8",))
    ):
        raise ValueError(f"Invalid index or payload layout in {file}")
    size = values.nbytes
    records = [
        HdfBlock(file, key, i, row.tobytes(), size)
        for i, row in enumerate(index[:].reshape((-1, 6)))
    ]
    cursor = 0
    for record in sorted(records, key=lambda block: block.offset):
        if record.offset != cursor or record.length % values.dtype.itemsize:
            raise ValueError(f"Gap, overlap or unaligned block in {file}")
        cursor += record.length
    if cursor != size:
        raise ValueError(f"Unindexed payload in {file}")
    return records


def _file(directory):
    if (directory / "Identity").exists():
        return directory / "Blocks.h5"
    if (directory / "State.h5").exists():
        return directory / "State.h5"
    if any((directory / name).exists() for name in ("Index", "Blocks.h5")) or any(
        directory.glob("Data_*")
    ):
        raise ValueError(f"Unsupported or incomplete archive in {directory}")
    return None


def blocks(directory: Path):
    file = _file(directory)
    if file is None:
        # Isolated unit fixtures represent decoded blocks as individual files.
        return sorted(directory.glob("Box_*"))
    with open_archive(file) as archive:
        return _index(archive, file)


def _directories(package):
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
        yield directory


def archives(package: Path):
    for directory in _directories(package):
        yield from blocks(directory)


def checked_records(package: Path, *, checksum=digest):
    """Read in directory and box-ID order, opening each payload file once."""
    for directory in _directories(package):
        with open_archive(_file(directory)) as archive:
            records = _index(archive, _file(directory))
            values = archive[records[0].key]
            for block in records:
                yield block.relative_to(package), block.read_record(values, checksum)
