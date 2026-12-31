"""Small, CPU-only reproducer for the low-viscosity study.

Report log spectral radii per lattice step. No turbulence, forcing, walls
or explicit damping. For smooth Smagorinsky states the correction to the
collision is second order in the disturbance. See ../collision.md for
finite amplitudes and the limits of this comparison.
"""

from itertools import product

import numpy as np


C = np.array([q for q in product((-1, 0, 1), repeat=3) if np.dot(q, q) <= 2])
W = np.array([12, 2, 1])[(C * C).sum(axis=1)] / 36
B = np.vstack([np.ones(19), C.T])


def polynomial(u):
    x = C @ u
    return W * (1 + 3 * x + 4.5 * (x**2 + x**3) - (1.5 + 4.5 * x) * (u @ u))


def entropy(u):
    """Independent exponential family solve and weighted projection."""
    beta = 3 * u
    for _ in range(7):
        f = W * np.exp(C @ beta)
        f /= f.sum()
        v = f @ C
        beta -= np.linalg.solve((C.T * f) @ C - np.outer(v, v), v - u)
    np.testing.assert_allclose(B @ f, np.r_[1, u], atol=2e-15, rtol=0)
    p = (f[:, None] * B.T) @ np.linalg.solve((B * f) @ B.T, B)
    return f, p


def two_pass(u):
    a = np.full(3, 2.0)
    for _ in range(3):
        h = (np.sqrt(1 + (a * a - 1) * u**2) + a * u**2) / (1 - u**2)
        b = np.roll(h, 1)
        c = np.roll(h, 2)
        a = 2 + (b - 1) * (c - 1) / (1 + b + c)
    z9 = 3 + h.sum() + h @ b
    s = u * z9 / (1 + b + c)
    return 9 * W / z9 * np.prod(1 + abs(C) * (h - 1) + C * s, axis=1)


def linearize(function, u):
    f = function(u)
    jac = np.column_stack([function(u + 1e-24j * e).imag / 1e-24 for e in np.eye(3)])
    p = f[:, None] + jac @ (C.T - u[:, None])
    np.testing.assert_allclose(B @ p, B, atol=4e-15, rtol=0)
    return f, p


def collision(p, nu):
    return np.eye(19) + (p - np.eye(19)) / (0.5 + 3 * nu)


def bulk(u, k):
    nu = 0.00012 * np.linalg.norm(u)
    phase = np.exp(-2j * np.pi * (C @ k))
    f, p = linearize(polynomial, u)
    g, q = linearize(two_pass, u)
    exact, tangent = entropy(u)
    np.testing.assert_allclose(g, exact, atol=1e-11, rtol=0)
    np.testing.assert_allclose(q, tangent, atol=1e-9, rtol=0)
    assert np.min(g) > 0
    stress = C.T @ ((g - f)[:, None] * C)
    rates = []
    for proj in (p, q, tangent):
        matrix = phase[:, None] * collision(proj, nu)
        rates.append(np.log(np.max(abs(np.linalg.eigvals(matrix)))))
    return np.array(rates), stress


def short_channel(u, transverse, weighted, flux, *, paired=False):
    """Twelve planes, y,z periodic. Include both end planes and all 19 populations."""
    speed = np.array([u, 0.0, 0.0])
    if paired:
        assert weighted and flux
    f, p = linearize(two_pass if paired else polynomial, speed)
    jac = 3 * p @ (W[:, None] * C)
    normal = C[:, 0]
    outgoing = normal == 1
    tangent = normal == 0
    phase = np.exp(-2j * np.pi * (C[:, 1:] @ transverse) / 96)
    local = phase[:, None] * collision(p, 0.00006 * u)
    # Build streaming by acting on every basis vector at once.
    n = 12
    basis = np.eye(19 * n).reshape(n, 19, -1)
    streamed = np.zeros_like(basis, dtype=complex)
    for sign in (-1, 0, 1):
        target = np.arange(max(0, sign), min(n, n + sign))
        streamed[target] += ((normal == sign)[:, None] * local) @ basis[target - sign]
    if weighted:
        response = max(1, (n - 1) / 6) if paired else n
        weights = (normal == -1).astype(float) + response * tangent
        inlet = np.outer(f, weights / (weights @ f))
        # D3Q19 off-diagonal Hermite terms for the two axial shears.
        shear = normal[:, None] * C[:, 1:]
        arrived = -2 * C[:, 1:].T * (normal == -1)
        inlet += 9 * W[:, None] * (shear @ arrived)
        np.testing.assert_allclose(
            B @ inlet,
            np.outer(np.r_[1, speed], weights / (weights @ f)),
            rtol=0,
            atol=1e-15,
        )
    else:
        # Stress projection from the known half, with reverse links counted twice.
        r = np.outer(f, (1 - normal) / (1 - u))
        h = 4.5 * W[:, None] * ((C @ C.T) ** 2 - (C * C).sum(1)[None, :] / 3)
        inlet = r + (h * (1 - normal)) @ (np.eye(19) - r)
    streamed[0] = inlet @ streamed[0]
    if flux:
        read = B[[0, 2, 3]] * outgoing
        streamed[-1] = jac @ np.linalg.solve(read @ jac, read @ streamed[-1])
    else:
        # Linearization of moment_v2 including the inner residual.
        g = jac @ (B[[0, 2, 3]] * tangent)
        trace = (normal**2 + 0.5) * (C[:, 1:] ** 2).sum(1)
        h = (np.eye(19) - g) @ (p - f[:, None])
        h -= np.outer(jac[:, 0], 0.2 + 0.5 * trace @ (np.eye(19) - p))
        streamed[-1] = g @ streamed[-1] + h @ streamed[-2]
    return np.log(np.max(abs(np.linalg.eigvals(streamed.reshape(19 * n, -1)))))


def strong_shear():
    """One step at x_min. The neighbouring y rows have opposing velocity gradients."""
    u = 0.17
    f = polynomial(np.array([u, 0.0, 0.0]))
    x, y, z = C.T
    known = f.copy()
    for row, rho, velocity in (
        (2, 1.03, (0.001, 0.1725, 0.0)),
        (3, 1.00, (0.10, 0.0, 0.0)),
        (4, 0.97, (0.122, 0.122, 0.0)),
    ):
        assert np.linalg.norm(velocity) < np.sqrt(0.03)
        mask = (x == -1) & (3 - y == row)
        known[mask] = rho * polynomial(np.array(velocity))[mask]
    weight = 32 * (x == 0) + (x == -1)
    rho = (weight @ known) / (weight @ f)
    shear = -2 * known[x == -1] @ C[x == -1, 1:]
    delta = 9 * W * x * (y * shear[0] + z * shear[1])
    raw = rho * f + delta
    assert -6.87e-4 < raw.min() < -6.84e-4
    for dtype in (np.float32, np.float64):
        # Apply the same scale to both stresses. Test the decoded populations.
        margin = 8 * np.finfo(dtype).eps * W.min()
        bound = 4 * (rho * f.min() - margin)
        assert bound > 0
        for factor in (1, 1e4, 1e8):
            scale = bound / np.hypot(bound, factor * np.linalg.norm(shear))
            limited = rho * f + factor * scale * delta
            decoded = W + (limited - W).astype(dtype)
            assert decoded.min() > 0
            np.testing.assert_allclose(
                B @ decoded, rho * np.array([1, u, 0, 0]), rtol=0, atol=1e-8
            )
            if factor == 1:
                print(
                    "Strong shear, minimum f", dtype.__name__, raw.min(), decoded.min()
                )
                assert 0.00446 < decoded.min() < 0.00448


def axial_channel(u, n, response):
    """Exact three-group restriction to a transverse-uniform entropy channel."""
    root = np.sqrt(1 + 3 * u**2)
    pi = (2 * root - 1) / 3
    f = np.array([(pi - u) / 2, 1 - pi, (pi + u) / 2])
    derivative = np.array([-0.5 + u / root, -2 * u / root, 0.5 + u / root])
    velocity = np.array([-1, 0, 1])
    p = f[:, None] + np.outer(derivative, velocity - u)
    local = np.eye(3) + (p - np.eye(3)) / (0.5 + 3 * 0.00012 * u)
    projected = local @ np.eye(3 * n).reshape(n, 3, -1)
    advected = np.zeros_like(projected)
    advected[:-1, 0] = projected[1:, 0]
    advected[:, 1] = projected[:, 1]
    advected[1:, 2] = projected[:-1, 2]
    known = np.array([1, response, 0])
    advected[0] = np.outer(f, known @ advected[0] / (known @ f))
    advected[-1] = np.outer(derivative, advected[-1, 2] / derivative[2])
    return np.log(np.max(abs(np.linalg.eigvals(advected.reshape(3 * n, -1)))))


def startup_wave(entropy):
    """Estimate a single outgoing wave for a sudden start and fixed end density."""
    nodes, weights = np.polynomial.legendre.leggauss(16)

    def flux(u):
        if entropy:
            root = np.sqrt(1 + 3 * u**2)
            return (2 * root - 1) / 3, 2 * u / root
        return 1 / 3 + u**2, 2 * u

    def mismatch(u, target):
        # Compression ratio across the incident shock.
        p, _ = flux(u)
        p0 = 1 / 3
        r = (p + p0 + np.hypot(p - p0, 2 * u * np.sqrt(p0))) / (2 * (p - u**2))
        # Left-going rarefaction from density r to density 1.
        half = (target - u) / 2
        v = u + half * (1 + nodes)
        pi, dp = flux(v)
        slow = dp / 2 - np.sqrt(dp**2 / 4 + pi - v * dp)
        assert np.all(slow < 0)
        return half * (weights @ (1 / (v - slow))) - np.log(r)

    def solve(residual, lo, hi):
        assert residual(lo) < 0 < residual(hi)
        for _ in range(48):
            mid = (lo + hi) / 2
            if residual(mid) > 0:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    peak = np.sqrt(3) * solve(lambda v: mismatch(0.1, v), 0.1, 0.25)
    critical = solve(lambda u: -mismatch(u, 0.3 / np.sqrt(3)), 0.05, 0.12)
    print("Ideal first wave", "P2" if entropy else "EQ3", peak, critical)
    expected = (0.34780530, 0.08637877) if entropy else (0.34619438, 0.08664309)
    np.testing.assert_allclose([peak, critical], expected, rtol=0, atol=1e-8)


def storage_midpoints():
    """Exact dyadic rest targets at x=373, steps 5 and 1 in the two pulse tests."""
    for numerator, power in ((-21316111, 32), (-21377691, 34)):
        midpoint = numerator / 2**power
        # At these samples summing f first introduced one binary64 ulp at 1.
        direct = np.float32(midpoint)
        biased = np.float32(midpoint + 2**-52)
        assert np.nextafter(direct, np.float32(np.inf)) == biased
        assert (float(direct) + float(biased)) / 2 == midpoint
        assert direct.view(np.uint32) % 2 == 0


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    from replay import check

    check()
    print("U, direction, k, denominator, log radii (EQ3, two passes, Newton)")
    for u, direction, wave, period, growth in (
        (0.1, (1, 0, 0), (225, 244, 244), 768, True),
        (0.05, (1, 0, 0), (225, 244, 244), 768, False),
        # From the full 256 x 192 x 192 search. The worst pair changes at half speed.
        (0.05, (1, 0, 0), (219, 228, 224), 768, True),
        (0.04, (1, 0, 0), (219, 228, 224), 768, True),
        (0.025, (1, 0, 0), (219, 228, 224), 768, False),
        (0.05, (1, 0, 0), (53, 51, 51), 192, True),
        (0.05, (1, 0, 0), (277, 290, 290), 960, True),
        (0.17, (1, 0, 0), (58, 67, 67), 192, True),
        (0.1, (1, 1, 1), (1, 1, 31), 64, True),
        (0.1, (1, 1, 1), (1, 1, 32), 64, False),
    ):
        v = u * np.array(direction) / np.linalg.norm(direction)
        rates, stress = bulk(v, np.array(wave) / period)
        print(u, direction, wave, period, rates)
        assert (rates[0] > 1e-10) == growth and max(rates[1:]) < 1e-10
        if u == 0.1 and direction == (1, 0, 0):
            assert 7.38e-5 < -stress[0, 0] < 7.40e-5
    strong_shear()
    print("Short channel, U, transverse k, log radii (current, outlet only, pair)")
    for u, k in ((0.17, (4, 0)), (0.05, (48, 44)), (0.1, (2, 1))):
        rates = [
            short_channel(u, k, left, right)
            for left, right in ((False, False), (False, True), (True, True))
        ]
        print(u, k, rates)
        assert rates[-1] < 0
        assert rates[int(k == (2, 1))] > 1e-6
        paired = short_channel(u, k, True, True, paired=True)
        print("Paired entropy channel", u, k, paired)
        assert paired < 0
    storage_midpoints()
    for entropy in (False, True):
        startup_wave(entropy)
    unit = axial_channel(0.17, 32, 1)
    sixth = axial_channel(0.17, 32, 31 / 6)
    print("Axial density pulse, L=32, W=1 and W=31/6", unit, sixth)
    assert 1.31e-4 < unit < 1.33e-4 and sixth < 0


if __name__ == "__main__":
    main()
