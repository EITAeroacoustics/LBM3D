"""D3Q19 consistency and counterexamples on a uniform periodic lattice.

No wall, forcing or sponge. Coordinates and viscosity are in lattice units.
Rates are ln of the spectral radius per step, not peak velocities.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectrum import B, C, W, entropy, linearize, polynomial, two_pass

AXES = np.eye(3)
IDENTITY = np.eye(19)
S = np.einsum("qa,qb->abq", C, C).reshape(9, 19)
H = 4.5 * W[:, None] * (S.T - AXES.ravel() / 3)
PAIRS = tuple(combinations(range(3), 2))


def eq2(u):
    x = C @ u
    return W * (1 + 3 * x + 4.5 * x**2 - 1.5 * (u @ u))


def corrected(u):
    f = two_pass(u)
    return f + H @ ((AXES / 3 + np.outer(u, u)).ravel() - S @ f)


def stress_covariance(f):
    """Covariance of cc after projecting out mass and momentum."""
    r = f[:, None] * B.T
    lift = (IDENTITY - r @ np.linalg.solve(B @ r, B)) @ (f[:, None] * S.T)
    return S @ lift, lift


def quadratic(u):
    """Get the exact degree-two coefficient of G(tu) without differencing.

    Express G as the Schur complement of the upper 4x4 block of the Gram
    matrix for [B,S]. Expand its linear system by matching powers of t.
    """
    z = C @ u
    fields = np.vstack((B, S))
    gram = [
        (fields * w) @ fields.T for w in (W, 3 * W * z, W * (4.5 * z**2 - 1.5 * u @ u))
    ]
    a, b, d = [m[:4, :4] for m in gram]
    x, y, z = [m[:4, 4:] for m in gram]
    x0 = np.linalg.solve(a, x)
    x1 = np.linalg.solve(a, y - b @ x0)
    x2 = np.linalg.solve(a, z - b @ x1 - d @ x0)
    return -4.5 * (gram[2][4:, 4:] - x.T @ x2 - y.T @ x1 - z.T @ x0)


def q2_increment(u, f, tau):
    _, lift = stress_covariance(f)
    e = quadratic(u)
    t = (tau - 0.5) / tau
    return (4.5 * t / tau) * lift @ (e + (2 - t) * (e @ e)) @ S


def mixed_fourth(i, j):
    x, y = C[:, i], C[:, j]
    return (C[:, 3 - i - j] == 0) * (1 - 1.5 * x * x) * (1 - 1.5 * y * y)


def six(name, u, tau, f, p, k):
    """Analytic Fourier symbol of the six-neighbor collision before streaming."""
    b = u @ u
    vel = C - u
    jac = 3 * p @ (W[:, None] * C)
    lift = (1 + 3 * C @ u)[:, None] * H - 9 * W[:, None] * np.einsum(
        "qa,b->qab", C, u
    ).reshape(19, 9)
    # Symmetric second differences, central gradient and mixed fourth moments.
    second = (-4 * np.sin(k / 2) ** 2)[:, None, None] * vel.T
    grad = np.sin(k)[:, None, None] * vel.T
    t = 0.75 if name == "H6E" else 0.4
    slope = np.einsum("ij,ijq->jq", t + (1 - t) * AXES, second) / 4
    local = (jac - 3 * f[:, None] * vel) @ slope
    skew = np.zeros((3, 3, 19))
    quartic = np.zeros_like(IDENTITY)
    force = np.zeros_like(IDENTITY)
    for i, j in PAIRS:
        m = 3 - i - j
        v = mixed_fourth(i, j)
        for a, c in ((i, j), (j, i)):
            d = second[a, c]
            normal = (2 * u[c] ** 2 - b + 3 * (1 - t) * u[m] ** 2) * u[c] / 20
            cross = (2 * u[m] ** 2 - b + 3 * (1 - t) * u[c] ** 2) * u[m] / 40
            shear = (-3 / 32) * (3 - 2 * t) * u[a] * (u[c] ** 2 - u[m] ** 2)
            skew[a, a] += normal * d
            skew[m, m] -= normal * d
            skew[a, c] += shear * d
            skew[c, a] += shear * d
            skew[m, c] += cross * d
            skew[c, m] += cross * d
            quartic += np.outer(v, (u[m] ** 2 / 8 - u[a] ** 2 / 5) * u[c] * d)
        force += (
            np.outer(v, np.trace(grad) - 1.5 * grad[m, m])
            * b**1.5
            / (25 if name == "H6E" else 48)
        )
    local += lift @ skew.reshape(9, 19) + quartic
    z = (IDENTITY - p) @ ((C @ np.sin(k))[:, None] * p)
    chi = S @ z - (grad + grad.transpose(1, 0, 2)).reshape(9, 19) / 3
    # Opposite velocities are in reverse order in spectrum.C.
    assert np.array_equal(C, -C[::-1])
    ghost = (15.5 * IDENTITY + 9.5 * IDENTITY[::-1]) if name == "H6E" else 4 * IDENTITY
    scale = 4.5 * b if name == "H6C" else 0.135
    beta = np.diag(scale * b * (b - u * u)).ravel()
    relax = b**1.5 * ghost @ (IDENTITY - lift @ S) + lift @ (beta[:, None] * S)
    rate = IDENTITY / tau + (1 - 1 / tau) * relax
    source = (1 - tau) * relax @ z + (tau - 0.5) * rate @ lift @ chi + force
    return IDENTITY - rate @ (IDENTITY - p - local) + 1j * source


EQUILIBRIA = {
    "EQ2": eq2,
    "EQ3": polynomial,
    "P2": two_pass,
    "Q2": two_pass,
    "direct": corrected,
    "H6C": corrected,
    "H6D": corrected,
    "H6E": corrected,
}


def operator(name, u, nu, k):
    f, p = linearize(EQUILIBRIA[name], u)
    tau = 0.5 + 3 * nu
    if name.startswith("H6"):
        a = six(name, u, tau, f, p, k)
    else:
        n = IDENTITY / tau
        if name == "Q2":
            n -= q2_increment(u, f, tau)
        a = IDENTITY - n @ (IDENTITY - p)
    np.testing.assert_allclose(B @ a, B, atol=2e-14, rtol=0)
    return np.exp(-1j * (C @ k))[:, None] * a


def pressure():
    for d in [[1, 0, 0], [1, 1, 1], [3, 2, 1]]:
        u = 0.1 * np.array(d) / np.linalg.norm(d)
        exact, _ = entropy(u)
        assert np.max(abs(exact - two_pass(u))) < 1.0e-12
        target = AXES / 3 + np.outer(u, u)
        for name, fun in EQUILIBRIA.items():
            f = fun(u)
            assert min(f) > 0
            np.testing.assert_allclose(B @ f, np.r_[1, u], atol=2e-15, rtol=0)
            diff = np.linalg.norm((S @ f).reshape(3, 3) - target)
            assert (diff > 1.0e-12) == (name in ("P2", "Q2"))
            if name in ("P2", "H6E"):
                print("pressure / q", d, name, diff / 0.005)


def transport(name, u, nu, n):
    """First order nonequilibrium plus the discrete half-step in primitive units."""
    f, p = linearize(EQUILIBRIA[name], u)
    e = p @ np.column_stack([W, 3 * W[:, None] * C])
    d = (IDENTITY - p) @ ((C @ n)[:, None] * e)
    a = operator(name, u, nu, np.zeros(3)).real
    source = np.zeros_like(a)
    if name.startswith("H6"):
        # The odd part is exactly linear in sin(k). No small-k subtraction.
        source = six(name, u, 0.5 + 3 * nu, f, p, np.arcsin(n)).imag
    h = np.linalg.solve(IDENTITY - a + p, d - source @ e)
    primitive = np.eye(4)
    primitive[1:, 0] = u
    stress = (S @ (h - 0.5 * d) @ primitive / nu).reshape(3, 3, 4)
    euler = np.linalg.solve(primitive, (B * (C @ n)) @ e @ primitive)
    return stress, euler


def axial():
    """Axis-aligned waves allow the two acoustic roots to be isolated exactly."""
    speed = 0.1
    u = np.array([speed, 0.0, 0.0])
    print("U=0.1, axial phase speeds, normalized sound and shear attenuation")
    for name in EQUILIBRIA:
        stress, euler = transport(name, u, 1.2e-5, AXES[0])
        speeds, modes = np.linalg.eig(euler[:2, :2])
        d = np.array([[0.0, 0.0], stress[0, 0, :2]])
        factors = np.diag(np.linalg.solve(modes, d @ modes))
        idx = np.argsort(speeds)
        shear = stress[0, 1, 2]
        print(
            name, np.round(speeds[idx], 8), np.round(factors[idx], 8), round(shear, 8)
        )
        if name.startswith("H6"):
            np.testing.assert_allclose(factors, 1, atol=1e-9, rtol=0)
            assert abs(shear - 1) < 1.0e-9
        elif name == "Q2":
            assert max(abs(factors - 1)) < 0.004 and abs(shear - 1) < 0.001
        elif name == "P2":
            assert max(abs(factors - 1)) > 0.04
    for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1], [3, 2, 1]):
        for name in ("H6C", "H6D", "H6E"):
            for n in AXES:
                v = 0.17 * np.asarray(d) / np.linalg.norm(d)
                stress, _ = transport(name, v, 3e-6, n)
                ideal = np.zeros_like(stress)
                for j in range(3):
                    ideal[:, :, 1 + j] = np.outer(n, AXES[j]) + np.outer(AXES[j], n)
                np.testing.assert_allclose(stress, ideal, atol=1.0e-9, rtol=0)


def main():
    pressure()
    axial()
    cases = [
        ("poly2", [0.17, 0, 0], 2.04e-5, [1 / 16, 1 / 16, 5 / 16]),
        ("critical", [0.17, 0, 0], 2.04e-5, [29 / 96, 67 / 192, 67 / 192]),
        ("halfpeak", [0.05, 0, 0], 6e-6, [73 / 256, 19 / 64, 7 / 24]),
        ("phase3", 0.17 * np.array([2, 2, 3]) / np.sqrt(17), 3e-6, [1 / 3, 1 / 3, 0]),
        (
            "oblique",
            0.15 * np.array([1, 1, -0.1]) / np.sqrt(2.01),
            3e-6,
            [-1 / 2094, -1 / 2094, 952 / 2094],
        ),
        (
            "triplet",
            0.17 * np.array([1, 0.05, 0.18]) / np.sqrt(1.0349),
            3e-6,
            [1 / 8, 3 / 32, 15 / 64],
        ),
    ]
    print("ln spectral radius per step", *EQUILIBRIA)
    for tag, u, nu, wave in cases:
        rates = {}
        for name in EQUILIBRIA:
            a = operator(name, np.asarray(u), nu, 2 * np.pi * np.array(wave))
            rates[name] = np.log(np.max(abs(np.linalg.eigvals(a))))
        print(tag, *(f"{r:+.9e}" for r in rates.values()))
        assert max(rates["P2"], rates["Q2"]) < 1e-10
        assert rates["H6E"] < 1.0e-10
        if tag == "critical":
            assert min(rates["EQ3"], rates["direct"]) > 1e-4
        if tag == "poly2":
            assert rates["EQ2"] > 0.01 and rates["EQ3"] < 0
        if tag == "oblique":
            assert rates["H6C"] > 3e-6 and rates["H6D"] < 0
        if tag == "triplet":
            assert abs(rates["H6D"] - 4.0956928305e-5) < 2e-13
            assert abs(rates["H6E"] + 5.010601585e-4) < 2e-13


if __name__ == "__main__":
    main()
