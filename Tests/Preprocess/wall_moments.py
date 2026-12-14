"""Facetwise necessary conditions for co-moving D3Q19 bounce-back."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

TOL = 1e-11


def defects(velocity, normal, weights):
    """Normalized first moment, symmetric cubic tensor and tangential second moment."""
    axes = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    tangent = np.cross(normal, axes)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    basis = np.stack([tangent, np.cross(normal, tangent)], axis=1)
    projected = basis @ velocity.T
    probability = weights / weights.sum(axis=1, keepdims=True)
    first = np.einsum("ni,nai->na", probability, projected)
    second = np.einsum("ni,nai,nbi->nab", probability, projected, projected)
    cubic = np.einsum(
        "ni,nai,nbi,nci->nabc", probability, projected, projected, projected
    )
    for axis in range(2):
        cubic[:, axis, axis, :] -= first / 3
        cubic[:, axis, :, axis] -= first / 3
        cubic[:, :, axis, axis] -= first / 3
    return first, cubic, second


def summarize(velocity, cells, normal, weights, flat):
    mass = weights.sum(axis=1)
    valid = mass > 0
    if not valid.any():
        raise ValueError("empty support")
    cells, normal, weights, mass = (x[valid] for x in (cells, normal, weights, mass))
    first, cubic, second = defects(velocity, normal, weights)
    linear = np.linalg.norm(first, axis=1)
    third = np.linalg.norm(cubic.reshape(len(mass), -1), axis=1)
    centered = second - first[:, :, None] * first[:, None, :]
    eig = np.linalg.eigvalsh(centered)
    if eig.min() < -TOL:
        raise AssertionError("negative covariance")
    worst = linear.argmax()
    result = dict(
        active=len(mass),
        empty=int((~valid).sum()),
        linear_bad=int((linear > TOL).sum()),
        cubic_bad=int((third > TOL).sum()),
        linear_mean=float(np.average(linear, weights=mass)),
        linear_max=float(linear[worst]),
        cubic_max=float(third.max()),
        worst_cell=cells[worst].astype(int).tolist(),
        lost_trace_fraction=float(
            np.average(linear**2, weights=mass)
            / np.average(np.trace(second, axis1=1, axis2=2), weights=mass)
        ),
        deficient=int((eig[:, 0] < TOL).sum()),
    )
    if flat:
        np.testing.assert_allclose(
            normal, np.broadcast_to(normal[0], normal.shape), atol=TOL, rtol=0
        )
        pooled = defects(velocity, normal[:1], weights.sum(axis=0, keepdims=True))
        result.update(
            pooled_linear=float(np.linalg.norm(pooled[0])),
            pooled_cubic=float(np.linalg.norm(pooled[1])),
        )
    return result


def audit(lines, shape):
    def rows(prefix):
        return np.array(
            [line.split()[1:] for line in lines if line.startswith(prefix + " ")],
            dtype=float,
        )

    lattice = rows("velocity")
    data = rows("support")
    if (
        lattice.shape != (19, 4)
        or data.ndim != 2
        or data.shape[1] != 44
        or not np.isfinite(data).all()
    ):
        raise ValueError("invalid wall support data")
    velocity, weights = lattice[:, :3], lattice[:, 3] / 36
    normal = data[:, 3:6]
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=TOL, rtol=0)
    if (data[:, 6:] < 0).any():
        raise AssertionError("negative volume")
    reference = np.maximum(normal @ velocity.T, 0) * weights
    first, cubic, _ = defects(velocity, normal, reference)
    if max(np.abs(first).max(), np.abs(cubic).max()) > TOL:
        raise AssertionError("ideal half-range identity")
    result = {}
    for policy, start in (("nearest", 6), ("split", 25)):
        metrics = summarize(
            velocity,
            data[:, :3],
            normal,
            data[:, start : start + 19] * weights,
            shape != "sphere",
        )
        if shape == "plane" and (metrics["linear_bad"] or metrics["cubic_bad"]):
            raise AssertionError(metrics)
        result[policy] = metrics
    if shape != "sphere":
        target = rows("target_error")
        if target.shape != (1, 3) or not np.isfinite(target).all():
            raise ValueError("missing target audit")
        active, raw, centered = target[0]
        if active <= 0 or raw > TOL or (shape == "plane" and centered > TOL):
            raise AssertionError(target)
        # Keep the inclined-plane counterexample visible. A changed support
        # policy may remove it, in which case revisit the baseline explicitly.
        if shape == "oblique" and centered <= TOL:
            raise AssertionError("expected a nonzero facet-centering defect")
        result["target"] = dict(
            active=int(active), raw=float(raw), centered=float(centered)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve(strict=True)
    cases = []
    for shape, shift in (
        ("plane", 0.083),
        ("oblique", 0.083),
        ("sphere", 0),
        ("sphere", 0.17),
    ):
        for n in (1, 2, 4):
            command = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                "1",
                str(binary),
                "test.moments=1",
                f"test.shape={shape}",
                f"test.shift={shift}",
                f"test.subdivisions={n}",
            ]
            run = subprocess.run(
                command,
                env={**os.environ, "OMP_NUM_THREADS": "2"},
                text=True,
                capture_output=True,
                timeout=180,
            )
            if run.returncode:
                raise RuntimeError(f"{command} {run.stdout[-500:]} {run.stderr[-500:]}")
            cases.append(
                dict(
                    shape=shape,
                    shift=shift,
                    n=n,
                    **audit(run.stdout.splitlines(), shape),
                )
            )
    print(
        json.dumps(
            dict(
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                cases=cases,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
