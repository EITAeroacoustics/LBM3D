"""Read V24 fluid geometry and EB2 wall snapshots."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from profiles import quantiles, read

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RefinedSphere3D"))
from T36_near_wall import read_fluid_cells  # noqa: E402


def geometry(package, diameter, rows):
    level, cells = read_fluid_cells(package)
    if level != 3 or not np.all(rows[:, -1] == 1):
        raise ValueError("Expected only cuts at the finest level")
    geom = np.asarray([cells[tuple(r[:3])] for r in rows])
    alpha = geom[:, 0] * (diameter / 12) ** 3
    if np.any((alpha <= 0) | (alpha > 1 + 1e-12)):
        raise ValueError("Invalid cut fraction")
    radial = geom[:, 1:] - 96
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    return alpha, radial


def statistics(rows, alpha, radial):
    velocity = rows[:, 6:9] / 0.1
    ux = velocity[:, 0]
    nx = radial[:, 0]
    un = (velocity * radial).sum(1)
    pressure = (rows[:, 5] - 1) / 0.015
    momentum = un * rows[:, 5]
    out = {
        "radial_momentum_rms": float(np.sqrt(np.average(momentum**2, weights=alpha))),
        "cp": quantiles(pressure),
        "cd_pressure_estimate": float(pressure @ rows[:, 4] / (np.pi * 36)),
    }
    front = (nx >= -0.9) & (nx <= -0.2)
    for name, idx in (("tiny", alpha < 0.01), ("other", alpha >= 0.01)):
        take = front & idx
        t = (ux[take] - nx[take] * un[take]) / np.sqrt(1 - nx[take] ** 2)
        w = alpha[take]
        out[name] = dict(
            cells=len(t),
            min_tangent_over_u=float(t.min()),
            min_density=float(rows[take, 5].min()),
            below_minus_one_percent=int((t < -0.01).sum()),
            reverse_fraction=float(w[t < 0].sum() / w.sum()),
        )
    return out, pressure, momentum


def measure(root, package, d, steps, compare=None):
    results = {}
    first = None
    for t in steps:
        rows = read(root.glob(f"wall.{t}.*"))
        if first is None:
            first = rows
            alpha, radial = geometry(package, d, rows)
        if not np.array_equal(first[:, :5], rows[:, :5]):
            raise ValueError("Wall geometry changed")
        report, cp, momentum = statistics(rows, alpha, radial)
        if compare:
            ref = read(compare.glob(f"wall.{t}.*"))
            if not np.array_equal(ref[:, :5], rows[:, :5]):
                raise ValueError("Mismatched control")
            _, p0, m0 = statistics(ref, alpha, radial)
            report.update(
                cp_delta_rms=float(np.sqrt(np.mean((cp - p0) ** 2))),
                radial_delta_rms=float(
                    np.sqrt(np.average((momentum - m0) ** 2, weights=alpha))
                ),
            )
        results[t] = report
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diameter", type=int, choices=[48, 72, 96])
    args = parser.parse_args()
    d = args.diameter
    root = Path(f"wall-d{d}")
    package = Path("wake-control" if d == 48 else f"buffer-d{d}") / "package"
    end = d * 250
    # Snapshots at t*=100, 125, 150, 175, 200 where the probe cadence permits.
    steps = [k * end // 8 for k in range(4, 9) if (k * end // 8) % 300 == 0]
    result = measure(root, package, d, steps)
    force = np.asarray(
        [
            list(map(float, line.split("force=")[1].split()[0].split(",")))
            for line in (root / "trace.log").read_text().splitlines()
            if line.startswith("REFINED_SURFEL_LOAD ")
        ]
    )
    if force.shape != (end, 3) or not np.isfinite(force).all():
        raise ValueError("Incomplete forces")
    for start in (100, 150):
        half = force[start * end // 200 : (start + 50) * end // 200] / (
            0.005 * 36 * np.pi
        )
        m = half.mean(0)
        a, b = np.split(half, 2)
        diff = b.mean(0) - a.mean(0)
        result[f"window_{start}_{start + 50}"] = dict(
            cd=float(m[0]),
            cl=float(np.linalg.norm(m[1:])),
            cd_relative_drift=float(abs(diff[0] / m[0])),
            lift_vector_drift=float(np.linalg.norm(diff[1:])),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
