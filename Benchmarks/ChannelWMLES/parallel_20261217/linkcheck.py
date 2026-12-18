"""Inspect receiver links after the production step using the isolated observer."""

import json
import tempfile
from pathlib import Path

import numpy as np
from channel_high_re_links import audit
from channel_high_re_mid_links import center

from matrix import root, run


def inspect(folder, step, n, shape):
    nx, ny, nz = shape
    state = np.full((2, nz, nx, 14), np.nan)
    counts = [0] * n
    for rank in range(n):
        with (folder / f"links-{step}-{rank}.bin").open("rb") as stream:
            while header := stream.read(8):
                size = int.from_bytes(header, "little")
                if not 0 < size <= nx * nz:
                    raise ValueError(size)
                rows = np.fromfile(stream, "<f8", 16 * size).reshape(16, size).T
                x, y, z = rows[:, :3].astype(int).T
                if not (
                    np.all((y == 0) | (y == ny - 1))
                    and np.all((x >= 0) & (x < nx) & (z >= 0) & (z < nz))
                ):
                    raise ValueError("Bad coordinates")
                state[y // (ny - 1), z, x, 0] = rank
                state[y // (ny - 1), z, x, 1:] = rows[:, 3:]
                counts[rank] += size
    if sum(counts) != 2 * nx * nz or not np.isfinite(state).all():
        raise ValueError("Missing or duplicated receiver")
    state[..., 2:4] = center(state[..., 2:4])
    return dict(audit(state), wall_cells=counts)


report = {}
for layout in ("main", "slab", "odd", "thin", "remote"):
    shape = (420, 70, 105) if layout == "main" else (60, 10, 15)
    for n in [1, 2] if layout == "main" else [2]:
        key = f"{layout}{n}"
        with tempfile.TemporaryDirectory(dir=root) as temp:
            folder = Path(temp)
            (folder / "channel").symlink_to(root / layout / "channel")
            steps = 9 if layout == "main" else 2
            run(folder, "audit/exaflow", n, key, steps, wall=True, trace=n == 2)
            rows = [inspect(folder, t, n, shape) for t in range(1, steps + 1)]
            if key == "main2" and [r["digest"] for r in rows] != [
                r["digest"] for r in report["main1"]
            ]:
                raise ValueError("Rank-dependent receiver state")
            report[key] = rows
            Path("links.json").write_text(json.dumps(report, indent=2) + "\n")
            print(key, rows[0], flush=True)

for key in ("thin2", "odd2", "remote2"):
    if [r["digest"] for r in report[key]] != [r["digest"] for r in report["slab2"]]:
        raise ValueError(key)
