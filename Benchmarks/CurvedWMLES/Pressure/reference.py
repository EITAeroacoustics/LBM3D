"""Independent, out-of-place BGK replay. Input is the oblique density packet in diag/."""

import itertools
import sys
from pathlib import Path

import numpy as np

vel = np.array([v for v in itertools.product(range(-1, 2), repeat=3) if v.count(0)])
w = np.array([1 / 3, 1 / 18, 1 / 36])[np.sum(vel**2, axis=1)]
cs2 = 1 / 3
Q = vel[:, :, None] * vel[:, None, :] - np.eye(3) * cs2
tau = 0.5 + 3 * 6e-6


def eq(rho, u):
    p = np.einsum("qa,a...->q...", vel, u)
    a = (u * u).sum(0)
    return (
        w.reshape((-1,) + (1,) * rho.ndim)
        * rho
        * (1 + 3 * p + 4.5 * p * p - 1.5 * a + 4.5 * p * (p * p - a))
    )


def quant(f):
    weights = w.reshape((-1,) + (1,) * (f.ndim - 1))
    return (f - weights).astype("f4").astype("f8") + weights


def post_collision(f, after, method):
    """Optional FP32 storage compensation, for the unforced packet only."""
    h = quant(after)
    if method.endswith("fix") or method == "stockrest":
        i = np.flatnonzero(np.all(vel == 0, axis=1)).item()
        weights = w[:, None, None, None]
        before = (f - weights).astype("f4").astype(float)
        rounded = (h - weights).astype("f4").astype(float)
        rounded[i] = 0
        h[i] = w[i] + (before.sum(0) - rounded.sum(0)).astype("f4").astype(float)
    return h


def moments(f):
    rho = f.sum(0)
    return rho, np.einsum("qa,q...->a...", vel, f) / rho


def solve(f, outward=True):
    c = vel

    known = c[:, 0] >= 0
    m = f[known].sum(0)
    a, b, d = np.einsum("qa,q...->a...", c[known], f[known])
    if outward:
        b, d = np.einsum("qa,q...->a...", c[c[:, 0] > 0, 1:], f[c[:, 0] > 0])
    p = m - 1 / 3
    r = a - 1 / 6
    t = a if outward else m
    coef = -0.25 if outward else 0.25
    if not (np.all(p > 0) and np.all(t > 0)):
        raise ValueError("invalid known density or hemisphere mass")
    u, v, z = r / p, b / t, d / t
    for i in range(9):
        if not (np.all(t + coef * z * z > 0) and np.all(t + coef * v * v > 0)):
            raise ValueError("invalid transverse projection")
        g = u * (p + 0.5 * u * u) - r
        if (
            max(
                abs(g).max(),
                abs(v * (t + coef * z * z) - b).max(),
                abs(z * (t + coef * v * v) - d).max(),
            )
            <= 64 * np.finfo(float).eps
        ):
            return np.array([u, v, z])
        if i == 8:
            break
        u -= g / (p + 1.5 * u * u)
        v = b / (t + coef * z * z)
        if not np.all(t + coef * v * v > 0):
            raise ValueError("invalid transverse update")
        z = d / (t + coef * v * v)
    raise ValueError("root")


def corrected_velocity(h, cell, kind):
    """Outlet velocity for prescribed unit density. Axes are z, y."""
    u = solve(h)
    ri, ui = moments(cell)
    if kind in ("narrow", "short", "unit", "mixed", "smooth", "coarse"):
        gain = 1 / 3 if kind == "coarse" else 1 / np.sqrt(3)
        if kind == "mixed":
            residual = u[0].copy()
            for axis in (0, 1):
                average = residual
                for _ in range(3):
                    average = (
                        np.roll(average, -1, axis)
                        + 2 * average
                        + np.roll(average, 1, axis)
                    ) / 4
                residual -= average
        u[0] -= gain * (ri - 1)
        # Direct stencil, independent of the Fourier symbol and GPU weights.
        for _ in range(
            {"narrow": 1, "short": 2, "unit": 3, "mixed": 3, "smooth": 4, "coarse": 4}[
                kind
            ]
        ):
            for axis in (0, 1):
                u[0] = (np.roll(u[0], -1, axis) + 4 * u[0] + np.roll(u[0], 1, axis)) / 6
        if kind == "mixed":
            u[0] += residual
    elif kind in ("joint", "third"):
        m0 = h[vel[:, 0] == 0].sum(0)
        u[0] += ui[0] * (ui[0] + m0 - 2 / 3 + ui[0] ** 2 - u[0])
        u[0] -= (1 / 6 if kind == "third" else ui[0]) * (ri - 1)
    elif kind == "rest":
        i = np.flatnonzero(np.all(vel == 0, axis=1)).item()
        estimate = 3 * cell[i] + 1.5 * ri * (ui * ui).sum(0)
        u[0] -= ui[0] * (estimate - 1)
    elif kind == "flux":
        u[0] -= ui[0] * (ri - 1)
    else:
        raise ValueError(kind)
    return u


def plane(f, left, method):
    face = 0 if left else -1
    h = f[..., face].copy()
    s = vel[:, 0] * (-1 if left else 1)
    mass = h[s == 0].sum(0) + 2 * h[s == 1].sum(0)
    rho = mass / 0.9 if left else np.ones_like(mass)
    u = np.zeros((3, *mass.shape))
    u[0] = 0.1 if left else mass - 1
    e = eq(rho, u)
    if not left and method in ("relative", "outward"):
        f[..., face] = quant(eq(rho, solve(h, method == "outward")))
        return
    if not left and method.removesuffix("fix") in (
        "joint",
        "third",
        "narrow",
        "short",
        "unit",
        "mixed",
        "smooth",
        "coarse",
        "rest",
        "flux",
    ):
        u = corrected_velocity(h, f[..., -2], method.removesuffix("fix"))
        f[..., face] = quant(eq(rho, u))
        return
    if not left and method in ("base", "stockrest"):
        cell = f[..., -2]
        ri, ui = moments(cell)
        x, y, z = vel.T
        t = x == 0
        delta = h[t] - eq(rho, ui)[t]
        g = cell - eq(ri, ui)
        bulk = np.einsum("q,q...->...", (x * x + 0.5) * (y * y + z * z), g)
        ui[1:] += np.einsum("qa,q...->a...", vel[t, 1:], delta)
        ui[0] += delta.sum(0) - 0.2 * (ri - rho) - 0.5 * bulk
        f[..., face] = quant(eq(rho, ui))
        return
    if not left and method == "zou":
        h[s < 0] = (h[::-1] + e - e[::-1])[s < 0]
        f[..., face] = quant(h)
        return
    if left or method == "pal":
        # Reconstruct missing directions by bounce-back of the residual.
        r = h - e
        r[s < 0] = r[::-1][s < 0]
        stress = np.einsum("qi,qj,q...->ij...", vel, vel, r)
    else:
        assert method == "fd"
        a = moments(f[..., -2])[1]
        b = moments(f[..., -3])[1]
        grad = np.stack(
            [
                (3 * u - 4 * a + b) / 2,
                (np.roll(u, -1, axis=2) - np.roll(u, 1, axis=2)) / 2,
                (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / 2,
            ]
        )
        stress = -tau * rho * cs2 * (grad + grad.swapaxes(0, 1))
    f[..., face] = quant(
        e + 4.5 * w[:, None, None] * np.einsum("qab,ab...->q...", Q, stress)
    )


def predict(f):
    return quant((1 - 1 / np.sqrt(3)) * f[..., -1] + f[..., -2] / np.sqrt(3))[
        vel[:, 0] < 0
    ]


def replay(method, oblique=False):
    z, y, x = np.ogrid[:48, :48, :32]
    ky, kz, amp = (32, 32, 1e-4) if oblique else (2, 4, 1e-5)
    rho = 1 + amp * np.exp(-0.5 * ((x - 26) / 2) ** 2) * np.cos(
        2 * np.pi * (ky * y + kz * z) / 96
    )
    u = np.zeros((3, *rho.shape))
    u[0] = 0.1
    f = quant(eq(rho, u))
    points = list(
        itertools.product(
            [0, 29, 30, 31], [0, 1, 23, 24, 31, 32, 47], [0, 1, 23, 24, 31, 32, 47]
        )
    )
    i, j, k = np.array(points).T
    out = []
    for _ in range(48):
        pred = predict(f)
        rho, u = moments(f)
        h = eq(rho, u) - f
        pi = np.einsum("qi,qj,q...->ij...", vel, vel, h)
        mag = np.sqrt(2 * (pi * pi).sum((0, 1)))
        effective = (tau + np.sqrt(tau**2 + 18 * 0.16**2 * mag / rho)) / 2
        f = post_collision(f, f + h / effective, method)
        for q, d in enumerate(vel):
            f[q] = np.roll(f[q], d[::-1], axis=(0, 1, 2))
        f[vel[:, 0] > 0, :, :, 0] = np.nan
        f[vel[:, 0] < 0, :, :, -1] = np.nan
        plane(f, True, method)
        if method == "extra":
            f[vel[:, 0] < 0, :, :, -1] = pred
        else:
            plane(f, False, method)
        assert np.isfinite(f).all()
        rho, u = moments(f[:, k, j, i])
        out.append(np.column_stack([i, j, k, rho, u.T]))
    return np.array(out)


if __name__ == "__main__":
    method = sys.argv[1]
    oblique = sys.argv[2:3] == ["--oblique"]
    ref = replay(method, oblique)
    for folder in sys.argv[3 if oblique else 2 :]:
        data = np.loadtxt(Path(folder) / "obs.csv", delimiter=",", skiprows=1).reshape(
            48, -1, 15
        )
        assert np.all(data[:, :, 0] == np.arange(1, 49)[:, None])
        assert np.array_equal(data[:, :, 8:11], ref[:, :, :3])
        delta = np.abs(data[:, :, 11:] - ref[:, :, 3:])
        print(
            method,
            folder,
            "max per field",
            delta.max((0, 1)),
            "odd/even",
            delta[::2].max(),
            delta[1::2].max(),
        )
        assert delta.max() < 1e-7
