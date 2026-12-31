"""Compare AA contents by global box. Replay one full step from odd AA."""

import sys
from pathlib import Path

import h5py
import numpy as np
import reference as r

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Tests/Core"))
from T19_mixed_boundary_package import CX, CY, CZ, OPPOSITE

c = np.array([CX, CY, CZ]).T
order = [list(map(tuple, c)).index(tuple(v)) for v in r.vel]


def pieces(folder, n):
    with h5py.File(Path(folder) / f"snap_{n}/AA_0/State.h5") as f:
        return {
            int(i): f["AA"][int(a) // 4 : (int(a) + int(b)) // 4]
            for i, _, a, b, _, _ in f["Index"][:].reshape(-1, 6)
        }


def read(folder, n):
    cells = np.empty((19, 48, 48, 32), "f4")
    tails = []
    data = pieces(folder, n)
    for idx in range(4):
        j = 32 * (idx % 2)
        k = 32 * (idx // 2)
        h = min(j + 32, 48)
        zstop = min(k + 32, 48)
        block = cells[:, k:zstop, j:h, :]
        val = data[idx + 1]
        block[:] = val[: block.size].reshape(block.shape)
        tails.append((j, h, k, zstop, val[block.size :]))
    if n % 2:
        f = np.array(
            [
                np.roll(cells[OPPOSITE[q]], v[::-1], axis=(0, 1, 2))
                for q, v in enumerate(c)
            ]
        )
        for j, h, k, zstop, tail in tails:
            pos = 0
            for q, (x, y, z) in enumerate(c):
                for face in [0, 31]:
                    if x == (1 if face == 0 else -1):
                        size = (zstop - k) * (h - j)
                        f[q, k:zstop, j:h, face] = tail[pos : pos + size].reshape(
                            zstop - k, h - j
                        )
                        pos += size
                        continue
                    if z:
                        f[q, k if z > 0 else zstop - 1, j:h, face] = tail[
                            pos : pos + h - j
                        ]
                        pos += h - j
                    if y:
                        a = k + (z > 0)
                        b = zstop - (z < 0)
                        f[q, a:b, j if y > 0 else h - 1, face] = tail[pos : pos + b - a]
                        pos += b - a
            assert pos == len(tail), (pos, len(tail))
    else:
        assert not any(len(t[-1]) for t in tails)
        f = cells
    return f[order].astype(float) + r.w[:, None, None, None]


def test(method):
    folder = Path(method) / "diag1"
    for n in (47, 48):
        if (folder.parent / "diag2").exists():
            a, b = pieces(folder, n), pieces(folder.parent / "diag2", n)
            assert a.keys() == b.keys() and all(
                a[k].tobytes() == b[k].tobytes() for k in a
            )
            assert (folder / "obs.csv").read_bytes() == (
                folder.parent / "diag2/obs.csv"
            ).read_bytes()
            print(method, n, "AA and probes bitwise identical")
        f = read(folder, n)
        data = np.loadtxt(folder / "obs.csv", skiprows=1, delimiter=",")
        z = data[data[:, 0] == n]
        i, j, k = z[:, 8:11].astype(int).T
        rho, u = r.moments(f[:, k, j, i])
        err = abs(np.column_stack([rho, u.T]) - z[:, 11:]).max()
        print(method, n, "AA decode vs probes", err)
        assert err < 1e-13
    compare_step(folder, 48, method)
    if (folder.parent / "ob1").exists():
        one = folder.parent / "ob1"
        two = folder.parent / "ob2"
        for n in (47, 48):
            a, b = pieces(one, n), pieces(two, n)
            assert len(a) == 4 and a.keys() == b.keys()
            assert all(a[k].tobytes() == b[k].tobytes() for k in a)
        assert (one / "obs.csv").read_bytes() == (two / "obs.csv").read_bytes()
        print(method, "oblique AA and probes bitwise identical")
        compare_step(one, 48, method)
    for sub in ("resume1", "resume2"):
        resume = folder.parent / sub
        if resume.exists():
            original = pieces(folder, 48)
            after = pieces(resume, 48)
            assert original.keys() == after.keys()
            assert all(original[k].tobytes() == after[k].tobytes() for k in original)
            probes = (folder / "obs.csv").read_bytes().splitlines()
            rows = (resume / "obs.csv").read_bytes().splitlines()
            assert len(rows) == 197 and rows[1:] == probes[-196:]
            print(method, sub, "AA and probes bitwise identical")
    every = folder.parent / "each"
    if (every / "snap_1").exists():
        assert (folder / "obs.csv").read_bytes() == (every / "obs.csv").read_bytes()
        for i in range(1, 49):
            compare_step(every, i, method)


def compare_step(folder, n, method):
    if n == 1:
        z, y, x = np.ogrid[:48, :48, :32]
        density = 1 + 1e-5 * np.exp(-0.5 * ((x - 26) / 2) ** 2) * np.cos(
            2 * np.pi * (2 * y + 4 * z) / 96
        )
        vel = np.zeros((3, *density.shape))
        vel[0] = 0.1
        f = r.quant(r.eq(density, vel))
    else:
        f = read(folder, n - 1)
    pred = r.predict(f)
    rho, u = r.moments(f)
    neq = f - r.eq(rho, u)
    pi = np.einsum("qi,qj,q...->ij...", r.vel, r.vel, neq)
    mag = np.sqrt(2 * (pi * pi).sum((0, 1)))
    t = (r.tau + np.sqrt(r.tau**2 + 18 * 0.16**2 * mag / rho)) / 2
    f = r.post_collision(f, f - neq / t, method)
    for q, v in enumerate(r.vel):
        f[q] = np.roll(f[q], v[::-1], axis=(0, 1, 2))
    r.plane(f, True, method)
    if method == "extra":
        f[r.vel[:, 0] < 0, :, :, -1] = pred
    else:
        r.plane(f, False, "outward" if method == "guard" else method)
    diff = abs(f - read(folder, n))
    print(
        method,
        n,
        "one-step max",
        diff.max(),
        "outlet",
        diff[..., 31].max(),
        "interior",
        diff[..., 1:31].max(),
    )
    assert diff.max() < 1.0e-7


if __name__ == "__main__":
    for method in sys.argv[1:]:
        test(method)
