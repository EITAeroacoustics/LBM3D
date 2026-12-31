"""Check for bulk amplification without either end plane."""

import argparse
import json
import multiprocessing

import linear as l
import numpy as np


def interior(u, ky, kz):
    # Read the three translation-invariant interior blocks on a 9-cell strip.
    a = l.symbol(9, u, 192, ky, kz, "base", False, nu=u * 0.00012).reshape(
        9, 19, 9, 19
    )[4]
    b = l.symbol(9, u, 192, ky, kz, "outward", False, nu=u * 0.00012).reshape(
        9, 19, 9, 19
    )[4]
    assert np.array_equal(a, b)
    k = np.arange(384)
    wave = np.exp(2j * np.pi / 384 * np.outer(k, np.arange(9) - 4))
    mat = np.einsum("ni,qir->nqr", wave, a)
    return mat


def periodic(u, ky, kz):
    mat = interior(u, ky, kz)
    values, vecs = np.linalg.eig(mat)
    i, j = np.unravel_index(abs(values).argmax(), values.shape)
    eig = values[i, j]
    v = vecs[i, :, j]
    error = np.linalg.norm(mat[i] @ v - eig * v)
    assert error < 1e-12
    print(u, ky, kz, i, np.log(abs(eig)), np.angle(eig), error)


def scan_wave(task):
    u, a, b = task
    # Sign reversals of the transverse components follow by reflection.
    # Negative axial frequencies have conjugate eigenvalues after reflecting
    # both transverse axes. Check this reduction on all 384 axial
    # frequencies for the selected modes below.
    mat = interior(u, a, b)[:193]
    rates = np.log(np.max(abs(np.linalg.eigvals(mat)), axis=1))
    i = int(rates.argmax())
    return a, b, i, float(rates[i]), int((rates > 1e-10).sum())


def channel(task):
    u, a, b, method = task
    m = l.symbol(
        384, u, 192, a, b, "base" if method == "cut" else method, nu=0.00012 * u
    )
    if method == "cut":
        m[:19] = m[-19:] = 0
    roots = np.linalg.eigvals(m)
    v = roots[abs(roots).argmax()]
    return [384, u, 192, a, b, method, float(np.log(abs(v))), float(abs(np.angle(v)))]


def sweep(workers):
    """Rank each speed by the periodic problem alone, then test its top three."""
    jobs = []
    with multiprocessing.Pool(workers) as pool:
        for u in (0.1, 0.05):
            rows = pool.map(
                scan_wave,
                [(u, i, j) for i in range(97) for j in range(i + 1)],
                chunksize=8,
            )
            assert len(rows) == 4753
            first = sorted(rows, key=lambda r: -r[3])[:3]
            for a, b, _, rate, _ in first:
                full = np.log(abs(np.linalg.eigvals(interior(u, a, b))).max())
                assert abs(full - rate) < 1e-11
                jobs.extend((u, a, b, m) for m in ("base", "mixed", "cut"))
            print(
                json.dumps(
                    dict(
                        U=u,
                        n=len(rows) * 193,
                        growth=sum(r[4] for r in rows),
                        top=first,
                    )
                ),
                flush=True,
            )
        for result in pool.imap(channel, jobs):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.sweep:
        sweep(args.workers)
        raise SystemExit
    for speed in (0.1, 0.05):
        for mode in ((61, 61), (64, 3), (1, 0), (2, 0), (4, 0), (8, 0)):
            periodic(speed, *mode)
