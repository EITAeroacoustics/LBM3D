"""Sample layer-4 streamwise and spanwise grid-scale modes at two-time cadence."""

import sys
import json
from pathlib import Path
import numpy as np
import h5py
from channel_cospectrum import geometry
from channel_production import fields
from channel_parallel import digest


def measure(field):
    a = field - field.mean()
    density = np.abs(np.fft.fft2(a, norm="forward")) ** 2
    total = float(a.var())
    if not np.isfinite(total) or not np.isclose(total, density.sum(), atol=1e-24):
        raise ValueError(total)
    result = {"variance": total}
    for axis, k in ((1, 210), (1, 209), (0, 52)):
        band = np.take(density, [k] if k == 210 else [k, -k], axis).sum()
        result[str(k)] = dict(
            rms=np.sqrt(band), fraction=band / total if total else None
        )
    return result


def run(folder, end):
    result = {}
    start = (end - 10) * 8750
    frames = {}
    with (folder / f"t{end}.log").open() as stream:
        for line in stream:
            if line.startswith("PLANAR_PROFILE "):
                r = fields(line)
                if int(r["step"]) % 17500 == 0 and int(r["j"]) in (3, 66):
                    frames[int(r["step"]), int(r["j"])] = r
    for side, j in (("low", 3), ("high", 66)):
        records = {}
        with h5py.File(folder / f"{side}{end}.h5") as f:
            for t in range(start, end * 8750 + 1, 17500):
                g = f[f"Step_{t}"]
                order = geometry(f[f"Step_{start}"], j, 35)
                v = g["velocity"][:][order].reshape(105, 420, 3)
                rho = g["rho"][:][order].reshape(105, 420)
                records[t] = {}
                for label, a in (("rho", rho), ("u", v[:, :, 0]), ("w", v[:, :, 2])):
                    if abs(a.mean() - float(frames[t, j][label])) > 1e-12:
                        raise ValueError("profile")
                    records[t][label] = measure(a)
        result[side] = records
    result["state"] = digest(folder, end * 8750)
    (folder / f"modes{end}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    for case in ("long", "reverse"):
        run(Path(case), int(sys.argv[1]))
