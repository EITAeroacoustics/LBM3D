"""Fetch real dual-box arrays via both ParaView pipelines for CPU comparison."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_p2b_paraview import (
    Delete,
    Xdmf3ReaderT,
    XDMFReader,
    blocks,
    snapshot,
    require,
)  # noqa: E402


def read(path, reader):
    reader.UpdatePipelineInformation()
    times = list(reader.TimestepValues)
    require(times == [2.0, 4.0, 6.0, 8.0], (path, times))
    if hasattr(reader, "GridStatus"):
        reader.GridStatus = list(reader.GridStatus.Available)
    frames = []
    for index in (3, 0, 2, 1, 3):
        grids = blocks(reader, times[index])
        frames.append(
            [index, {name: snapshot(block) for name, (_, block) in grids.items()}]
        )
    Delete(reader)
    return frames


if __name__ == "__main__":
    entry = sys.argv[1]
    records = [
        read(entry, Xdmf3ReaderT(FileName=[entry])),
        read(entry, XDMFReader(FileNames=[entry])),
    ]
    Path(sys.argv[2]).write_text(json.dumps(records, allow_nan=False))
