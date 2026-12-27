"""Validate closed ExaFlow MPIO archives and export visualization copies."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile


def storage_driver(path):
    """Check the physical layout before opening HDF5. archive validates the marker."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular archive {path}")
    signature = b"\x89HDF\r\n\x1a\n"
    with path.open("rb") as stream:
        header = stream.read(520)
    if not header.startswith(signature) and header[512:] == signature:
        return "mpio"
    raise ValueError(f"Expected 512-byte MPIO user block in {path}")


@contextmanager
def archive(path, driver=None):
    import h5py

    actual = storage_driver(path)
    if driver is not None and actual != driver:
        raise ValueError(f"Unexpected storage driver {actual} for {path}")
    with h5py.File(path, "r") as data:
        key = "exaflow_mpio"
        marker = data.attrs.get_id(key) if key in data.attrs else None
        if (
            data.userblock_size != 512
            or marker is None
            or marker.get_space().get_simple_extent_type() != h5py.h5s.SCALAR
            or marker.get_type() != h5py.h5t.STD_U8LE
            or data.attrs[key] != 1
        ):
            raise ValueError(f"Invalid MPIO storage marker in {path}")
        yield data


def publish(directory, data, entry=None):
    """Link staged files without replacement. Publish the entry last."""
    target = directory / data.name
    os.link(data, target)
    if entry is None:
        return
    try:
        os.link(entry, directory / entry.name)
    except BaseException:
        # The target may have disappeared or been replaced since our link.
        try:
            if os.path.samestat(data.stat(), target.lstat()):
                target.unlink()
        except FileNotFoundError:
            pass
        raise


def export(path, directory):
    """Copy the validated archive before exposing any destination files."""
    with archive(path):
        pass
    directory.mkdir(parents=True, exist_ok=True)
    entry = path.with_suffix(".xdmf")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".fwh-") as tmp:

        def copy(source):
            target = Path(tmp) / source.name
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            return target

        data = copy(path)
        publish(directory, data, copy(entry) if entry.is_file() else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export(args.archive, args.directory)
