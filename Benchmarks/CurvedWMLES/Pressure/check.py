"""Independent local moment, time-level and Fourier Jacobian checks (FP64)."""

import linear as l
import numpy as np
import reference as r


def moment(rng):
    c = r.vel
    v = rng.standard_normal((3, 100000))
    v *= rng.random(v.shape[1]) * 0.3 / np.sqrt(3 * (v * v).sum(0))
    f = r.eq(np.ones(v.shape[1]), v)
    g = f * (1 + 0.05 * rng.uniform(-1, 1, size=f.shape))
    for outward in (True, False):
        err = abs(r.solve(f, outward) - v).max()
        z = r.solve(g, outward)
        h = (g - r.eq(np.ones(z.shape[1]), z)) * (c[:, 0, None] >= 0)
        mom = c.T @ h - z * h.sum(0)
        if outward:
            mom[1:] = c[c[:, 0] > 0, 1:].T @ h[c[:, 0] > 0] - z[1:] * h[
                c[:, 0] > 0
            ].sum(0)
        print("outward" if outward else "relative", err, abs(mom).max())
        assert max(err, abs(mom).max()) < 1e-13
    # Palabos known-link stress versus XLB completion followed by H2.
    x = c[:, 0]
    rho = np.ones(v.shape[1])
    u = np.zeros_like(v)
    u[0] = (1 + x) @ g - 1
    e = r.eq(rho, u)
    stress = np.einsum("qi,qj,q,qs->ijs", c, c, 1 + x, g - e)
    known = e + 4.5 * r.w[:, None] * np.einsum("qab,abs->qs", r.Q, stress)
    full = g.copy()
    full[x < 0] = (g[::-1] + e - e[::-1])[x < 0]
    stress = np.einsum("qi,qj,qs->ijs", c, c, full - e)
    via_xlb = e + 4.5 * r.w[:, None] * np.einsum("qab,abs->qs", r.Q, stress)
    print("regularized", abs(known - via_xlb).max())
    assert abs(known - via_xlb).max() < 1e-14
    assert abs(full.sum(0) - 1).max() < 1e-14


def transverse(rng):
    """Check the fused signed stencil against separate periodic averages."""
    z, y = np.ogrid[:17, :19]
    stationary = np.ones((17, 19))
    uniform = np.zeros((3, 17, 19))
    uniform[0] = 0.1
    kernel = np.array([1, 12, 51, 88, 51, 12, 1]) / 216
    residual = np.array([-1, -6, -15, 44, -15, -6, -1]) / 64
    assert abs(kernel.sum() - 1) < 1.0e-15
    assert abs(kernel @ (np.arange(-3, 4) ** 2) - 1) < 1.0e-15
    assert residual.sum() == 0

    def convolution(field, taps):
        return sum(
            a * b * np.roll(field, (i - 3, j - 3), axis=(0, 1))
            for i, a in enumerate(taps)
            for j, b in enumerate(taps)
        )

    for value in (0.95, 1.0, 1.05):
        h = r.eq(value * stationary, uniform) / value
        assert abs(r.corrected_velocity(h, h, "mixed") - uniform).max() < 1.0e-13
    for change in (np.sin(z), np.cos(y), rng.normal(size=(17, 19))):
        rho = stationary + 1.0e-3 * change
        h = r.eq(rho, uniform)
        h[l.x < 0] = np.nan
        cell = r.eq(2 - rho, uniform)
        normal = r.solve(h)[0]
        average = convolution(normal + (rho - 1) / np.sqrt(3), kernel)
        mixed = convolution(normal, residual)
        prediction = r.corrected_velocity(h, cell, "mixed")
        assert abs(prediction[0] - average - mixed).max() < 1.0e-13
        if change.size < stationary.size:
            assert abs(mixed).max() < 1.0e-14
        else:
            assert abs(mixed).max() > 1.0e-6
        f = r.eq(stationary, prediction)
        density, speed = r.moments(f)
        assert f.min() > 0 and abs(density - 1).max() < 1.0e-14
        assert abs(speed - prediction).max() < 1.0e-14
    print("transverse uniform, single-axis, mixed and fixed density OK")


def step(f, method):
    pred = r.predict(f)
    rho, u = r.moments(f)
    g = f + (r.eq(rho, u) - f) / r.tau
    for q, d in enumerate(r.vel):
        g[q] = np.roll(g[q], d[::-1], axis=(0, 1, 2))
    g[r.vel[:, 0] > 0, :, :, 0] = np.nan
    g[r.vel[:, 0] < 0, :, :, -1] = np.nan
    r.plane(g, True, method)
    if method == "extra":
        g[r.vel[:, 0] < 0, :, :, -1] = pred
    else:
        r.plane(g, False, method)
    assert np.isfinite(g).all()
    return g


def derivative(rng):
    assert np.array_equal(r.vel, l.c)
    shape = (8, 8, 9)
    u = np.zeros((3, *shape))
    u[0] = 0.1
    f = r.eq(np.ones(shape), u)
    p = rng.normal(size=19 * 9) + 1j * rng.normal(size=19 * 9)
    z, y = np.ogrid[:8, :8]
    wave = np.exp(2j * np.pi * (y + 2 * z) / 8)
    d = np.real(wave[None, :, :, None] * p.reshape(-1, 19).T[:, None, None, :])
    eps = 1.0e-7
    for model in l.MODELS + l.CHOICES:
        g = (step(f + eps * d, model) - step(f - eps * d, model)) / (2 * eps)
        mat = l.symbol(9, 0.1, 8, 1, 2, model, False)
        basis = np.kron(np.eye(9), l.T)
        assert (
            np.max(abs(basis @ l.symbol(9, 0.1, 8, 1, 2, model) @ basis.T.conj() - mat))
            < 1.0e-13
        )
        expected = np.real(
            wave[None, :, :, None] * (mat @ p).reshape(-1, 19).T[:, None, None, :]
        )
        err = abs(g - expected).max()
        print(model, err)
        assert err < 1.0e-7


if __name__ == "__main__":
    rng = np.random.default_rng(935)
    moment(rng)
    transverse(np.random.default_rng(1718))
    for known in (np.zeros((19, 1)), (l.x == 0)[:, None].astype(float)):
        try:
            r.solve(known)
        except ValueError:
            pass
        else:
            raise AssertionError("degenerate outlet was accepted")
    old = r.quant
    try:
        r.quant = lambda f: f
        derivative(rng)
    finally:
        r.quant = old
