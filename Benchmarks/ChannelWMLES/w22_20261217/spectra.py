"""Audit separate coordinate bands on both wall sampling planes."""

import json
from pathlib import Path
import h5py
import numpy as np
from channel_production import fields


def bands(a):
    d = a - a.mean()
    power = abs(np.fft.fft2(d, norm="forward")) ** 2
    np.testing.assert_allclose(power.sum(), d.var(), rtol=1e-10, atol=0)
    assert d.var() > 0
    result = {}
    for axis, label in enumerate(("z", "x")):
        n = a.shape[axis]
        for k in (n // 2, n // 2 - 1):
            indices = sorted({k, n - k})
            result[f"{label}{k}"] = (
                100 * np.take(power, indices, axis).sum() / power.sum()
            )
    return result


def report(name, step):
    h, nx, j = (48, 288, 6) if name.startswith("h") else (35, 420, 3)
    nz = 3 * h
    frames = [
        fields(line)
        for line in Path(name + ".log").read_text().splitlines()
        if line.startswith("PLANAR_PROFILE ")
    ]
    assert len(frames) == 2 * h and all(int(row["step"]) == step for row in frames)
    result = {}
    for side, y in (("low", j), ("high", 2 * h - 1 - j)):
        (row,) = [r for r in frames if int(r["j"]) == y]
        with h5py.File(name + side + ".h5") as f:
            g = f[f"Step_{step}"]
            links = g["connectivity"][:].reshape(-1, 6)
            assert np.all(links[:, :2] == [3, 4]) and np.all(g["fluid_valid"][:] == 1)
            centers = g["points"][:][links[:, 2:]].mean(axis=1) * h - 0.5
            indices = np.rint(centers).astype(int)
            np.testing.assert_allclose(indices, centers, atol=1e-10, rtol=0)
            x, wall, z = indices.T
            assert np.all(wall == y) and np.all((x >= 0) & (x < nx))
            order = np.argsort(z * nx + x)
            np.testing.assert_array_equal((z * nx + x)[order], np.arange(nx * nz))
            arrays = np.column_stack((g["rho"][:], g["velocity"][:]))[order]
            for k, a in zip(("rho", "u", "v", "w"), arrays.T):
                np.testing.assert_allclose(a.mean(), float(row[k]), atol=1e-12, rtol=0)
                result[side + "_" + k] = bands(a.reshape(nz, nx))
    return result


if __name__ == "__main__":
    results = {
        name: report(name, step)
        for name, step in [
            ("h120", 1440000),
            ("h170", 2040000),
            ("long", 2450000),
            ("reverse", 2450000),
        ]
    }
    for name, r in results.items():
        print(
            name,
            [
                max(max(r[side + "_" + k].values()) for side in ("low", "high"))
                for k in ("rho", "u", "v", "w")
            ],
        )
    Path("bands_percent.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
