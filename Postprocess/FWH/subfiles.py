"""Bounded read-only view of a closed MPIO or Subfiling archive."""

import argparse
from contextlib import contextmanager
import io
from pathlib import Path
import shutil


class Stripes(io.RawIOBase):
    def __init__(self, path):
        super().__init__()
        self.source = None
        self.offset = 0
        self.index = None
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular stub {path}")
        prefix = f"{path.name}.subfile_{path.stat().st_ino}"
        config = path.with_name(prefix + ".config")
        if config.is_symlink():
            raise ValueError(f"Indirect configuration {config}")
        lines = config.read_text().splitlines()
        settings = {}
        for line in lines:
            key, _, value = line.partition("=")
            if key in ("stripe_size", "subfile_count"):
                if key in settings or not value.isascii() or not value.isdecimal():
                    raise ValueError(f"Invalid {key} in {config}")
                settings[key] = value
        if len(settings) != 2:
            raise ValueError(f"Incomplete stripe layout {config}")
        self.width = int(settings["stripe_size"])
        n = int(settings["subfile_count"])
        if self.width <= 0 or not 0 < n <= len(lines):
            raise ValueError(f"Invalid stripe layout {config}")
        self.stub = path
        self.config = config
        self.paths = []
        self.size = 0
        for i in range(n):
            name = f"{prefix}_{i + 1:0{len(str(n))}}_of_{n}"
            part = path.with_name(name)
            if name != lines[-n + i] or part.is_symlink() or not part.is_file():
                raise ValueError(f"Invalid subfile {part}")
            self.paths.append(part)
            length = part.stat().st_size
            if length:
                row, tail = divmod(length - 1, self.width)
                self.size = max(self.size, (row * n + i) * self.width + tail + 1)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        at = (0, self.offset, self.size)[whence] + offset
        if at < 0:
            raise ValueError("negative seek")
        self.offset = at
        return at

    def locate(self, offset):
        stripe, start = divmod(offset, self.width)
        row, index = divmod(stripe, len(self.paths))
        return self.paths[index], row * self.width + start

    def readinto(self, buf):
        view = memoryview(buf).cast("B")
        done = 0
        while done < len(view) and self.offset < self.size:
            stripe, start = divmod(self.offset, self.width)
            row, index = divmod(stripe, len(self.paths))
            if index != self.index:
                if self.source is not None:
                    self.source.close()
                self.source = self.paths[index].open("rb")
                self.index = index
            self.source.seek(row * self.width + start)
            count = min(len(view) - done, self.width - start, self.size - self.offset)
            got = self.source.readinto(view[done : done + count])
            if got < count:
                view[done + got : done + count] = bytes(count - got)
            done += count
            self.offset += count
        return done

    def close(self):
        if self.source is not None:
            self.source.close()
        super().close()


def storage_driver(path):
    """Recognize only the reserved user block, never a missing sidecar."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular archive {path}")
    signature = b"\x89HDF\r\n\x1a\n"
    with path.open("rb") as stream:
        header = stream.read(520)
    if not header.startswith(signature) and header[512:] == signature:
        return "mpio"
    return "subfiling"


@contextmanager
def archive(path, driver=None):
    import h5py

    actual = storage_driver(path)
    if driver is not None and actual != driver:
        raise ValueError(f"Unexpected storage driver {actual} for {path}")
    if actual == "mpio":
        with h5py.File(path, "r") as data:
            marker = data.attrs.get("exaflow_mpio")
            if (
                data.userblock_size != 512
                or getattr(marker, "shape", None) != ()
                or data.attrs.get_id("exaflow_mpio").get_type() != h5py.h5t.STD_U8LE
                or marker != 1
            ):
                raise ValueError(f"Invalid MPIO storage marker in {path}")
            data.subfiles = None
            yield data
        return
    with Stripes(path) as stream, h5py.File(stream, "r") as data:
        data.subfiles = stream
        yield data


def export(path, directory):
    """Export a visualization copy without changing the live stub or its inode."""
    directory.mkdir(parents=True, exist_ok=True)
    if storage_driver(path) == "mpio":
        with archive(path):
            pass
        source = path.open("rb")
    else:
        source = Stripes(path)
    with source as src, (directory / path.name).open("xb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)
    entry = path.with_suffix(".xdmf")
    if entry.is_file():
        with entry.open("rb") as src, (directory / entry.name).open("xb") as dst:
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export(args.archive, args.directory)
