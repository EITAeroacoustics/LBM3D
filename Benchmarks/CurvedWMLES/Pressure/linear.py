"""D3Q19 EQ3 linearization. Length includes endpoints. Set OPENBLAS_NUM_THREADS=1."""

import argparse
import itertools
import json
import multiprocessing

import numpy as np

c = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if v.count(0)], float)
x, y, z = c.T
w = np.array([1 / 3, 1 / 18, 1 / 36])[(c * c).sum(1).astype(int)]
eye = np.eye(19)
H = 4.5 * w[:, None] * ((c @ c.T) ** 2 - (c * c).sum(1)[None, :] / 3)
# Represent even transverse parity by real amplitudes, odd parity by imaginary ones.
T = np.zeros((19, 19), complex)
for i, v in enumerate(c):
    (j,) = np.where((c == v * [1, -1, -1]).all(1))[0]
    if j == i:
        T[i, i] = 1
    elif j > i:
        T[i, i] = T[j, i] = np.sqrt(0.5)
        T[i, j] = -1j * np.sqrt(0.5)
        T[j, j] = -T[i, j]


# For the matched axial flow study. These names do not change the original
# seven-model sweep or expose additional production boundary conditions.
FILTERS = {"narrow": 1, "short": 2, "unit": 3, "mixed": 3, "smooth": 4, "coarse": 4}
CHOICES = ("flux", "rest", "joint", "third", *FILTERS)


def symbol(length, speed, period, a, b, name, real=True, nu=None, cut=None):
    assert length >= 4
    k = 2 * np.pi * np.array([a, b]) / period
    tau = 0.5 + 3 * (nu if nu is not None else speed * 0.00006)
    v = np.array([speed, 0.0, 0.0])
    p = c @ v
    e = w * (1 + 3 * p + 4.5 * p * p - 1.5 * speed * speed)
    j = w[:, None] * (
        (3 + 9 * p + 13.5 * p * p - 4.5 * speed * speed)[:, None] * c
        - (3 + 9 * p)[:, None] * v
    )
    d = c.T - v[:, None]
    jac = e[:, None] + j @ d
    collision = eye + (jac - eye) / tau
    stream = np.exp(-1j * (c[:, 1:] @ k))[:, None] * collision
    left = np.outer(e, (1 - x) / (1 - speed))
    left += (H * (1 - x)) @ (eye - left)
    face = np.outer(j[:, 0], 1 + x)
    first = np.zeros_like(face)
    second = first.copy()
    if name == "base":
        face = j @ ((x == 0) * np.stack([np.ones(19), y, z]))
        q = (x * x + 0.5) * (y * y + z * z)
        first = (eye - face) @ j @ d - np.outer(j[:, 0], 0.2 + 0.5 * q @ (eye - jac))
    elif name == "zou":
        face[x < 0] += (eye - face)[::-1][x < 0]
        face[x >= 0] = eye[x >= 0]
    elif name == "extra":
        face = eye * (x >= 0)[:, None]
    elif name == "pal":
        face += (H * (1 + x)) @ (eye - face)
    elif name in ("fd", "first"):
        hermite = c[:, :, None] * c[:, None, :] - np.eye(3) / 3
        stress = -3 * tau * w[:, None, None] * hermite
        f0, f1, f2 = (1.5, -2, 0.5) if name == "fd" else (1, -1, 0)
        grad = stress @ np.r_[f0, 1j * np.sin(k)]
        face = np.outer(j[:, 0] + grad[:, 0], 1 + x)
        first = f1 * stress[:, 0, :] @ d
        second = f2 * stress[:, 0, :] @ d
    elif name in ("relative", "outward", *CHOICES):
        # At the uniform equilibrium the derivative of the test function
        # multiplies a zero residual. Differentiate only f - feq.
        test = d * (x >= 0)
        if name != "relative":
            test[1:] *= x
        velocity = np.linalg.solve(test @ j, test)
        if name in CHOICES:
            # Normal velocity correction. All velocity factors multiplying
            # a vanishing defect may be evaluated at the background speed.
            inner = np.zeros(19)
            if name in FILTERS:
                gain = 1 / 3 if name == "coarse" else 1 / np.sqrt(3)
                multiplier = np.prod((2 + np.cos(k)) / 3) ** FILTERS[name]
                # The separate mixed residual acts only on the raw solution.
                residual = 0
                if name == "mixed":
                    residual = np.prod(1 - ((1 + np.cos(k)) / 2) ** 3)
                velocity[0] *= multiplier + residual
                inner[:] = -gain * multiplier
            else:
                inner[:] = -(1 / 6 if name == "third" else speed)
                if name == "rest":
                    i = np.flatnonzero(np.all(c == 0, axis=1)).item()
                    inner -= 3 * speed * (eye - jac)[i]
                if name in ("joint", "third"):
                    velocity[0] += speed * ((x == 0) - velocity[0])
                    inner += speed * (1 + 2 * speed) * d[0]
            first = np.outer(j[:, 0], inner)
        face = j @ velocity
    else:
        raise ValueError(name)
    assert np.abs(face[:, x < 0]).max() < 1e-13 and np.abs(left[:, x > 0]).max() < 1e-13
    assert (
        name == "extra"
        or max(np.abs(matrix.sum(0)).max() for matrix in [face, first, second]) < 1e-13
    )

    def basis(matrix):
        if not real:
            return matrix
        mapped = T.T.conj() @ matrix @ T
        assert abs(mapped.imag).max() < 1e-13
        return mapped.real

    matrix = np.zeros((length, 19, length, 19), float if real else complex)
    for s in (-1, 0, 1):
        ix = np.arange(max(s, 0), min(length, length + s))
        matrix[ix, :, ix - s, :] = basis((x == s)[:, None] * stream)
    matrix = matrix.reshape(19 * length, -1)
    matrix[:19, :38] = basis(left) @ matrix[:19, :38]
    matrix[-19:, -76:] = sum(
        basis(r) @ matrix[-19 * (i + 1) : length * 19 - 19 * i, -76:]
        for i, r in enumerate((face, first, second))
    )
    if name == "extra":
        incoming = basis((x < 0)[:, None] * eye)
        matrix[-19:, -19:] += (1 - 1 / np.sqrt(3)) * incoming
        matrix[-19:, -38:-19] += incoming / np.sqrt(3)
    if cut == "in":
        matrix[:19] = 0
    elif cut == "out":
        matrix[-19:] = 0
    elif cut is not None:
        raise ValueError(cut)
    return matrix


def growth(row):
    matrix = symbol(*row, nu=row[1] * 0.00012 if row[2] == 192 else None)
    vals = np.linalg.eigvals(matrix)
    v = vals[abs(vals).argmax()]
    return [
        *row,
        float(np.log(abs(v))),
        float(abs(np.angle(v))),
        int((abs(vals) > 1 + 1e-10).sum()),
    ]


MODELS = ("zou", "extra", "base", "pal", "fd", "relative", "outward")
LONG = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (2, 1),
    (1, 1),
    (32, 2),
    (33, 2),
    (48, 0),
    (48, 44),
    (48, 48),
    (46, 46),
]
STRESS = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (2, 1),
    (4, 0),
    (1, 1),
    (2, 2),
    (48, 0),
    (32, 2),
    (33, 2),
    (48, 44),
    (48, 48),
    (32, 32),
    (48, 35),
    (40, 2),
    (48, 41),
]


def cases(label, models):
    modes = LONG
    lengths = [192]
    if label == "full":
        lengths = [37]
        modes = [(i, j) for i in range(49) for j in range(i + 1)]
    if label == "short":
        lengths = [12, 32, 37]
        modes = STRESS
    if label == "pulse":
        lengths = [16]
        modes = [(0, 0)]
    if label == "scale":
        lengths = [384]
        modes = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (4, 0),
            (4, 2),
            (8, 0),
            (61, 61),
            (64, 3),
            (96, 88),
            (96, 96),
        ]
    for length, u, k, m in itertools.product(lengths, [0.1, 0.05], modes, models):
        yield (length, u, 192 if label == "scale" else 96, *k, m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["short", "full", "long", "pulse", "scale"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--models", nargs="+", choices=MODELS + CHOICES + ("first",), default=MODELS
    )
    args = parser.parse_args()
    with multiprocessing.Pool(args.workers) as pool:
        for r in pool.imap(growth, cases(args.group, args.models)):
            print(json.dumps(r), flush=True)
