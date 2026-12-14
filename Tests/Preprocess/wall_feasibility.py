"""One-step EB2 support study. No feedback, no saved event streams."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.linalg import qr
from scipy.optimize import linprog

TOL = 1e-10


def table(data, prefix, columns):
    rows = b"\n".join(
        row[len(prefix) :] for row in data.splitlines() if row.startswith(prefix)
    )
    return np.fromstring(rows, dtype=float, sep=" ").reshape(-1, columns)


class Support:
    def __init__(self, binary, n, shift):
        command = [
            str(binary),
            "test.support=1",
            "test.shape=sphere",
            f"test.subdivisions={n}",
            f"test.shift={shift}",
        ]
        data = subprocess.check_output(
            command, env={**os.environ, "OMP_NUM_THREADS": "2"}, timeout=240
        )
        (line,) = [row for row in data.splitlines() if row.startswith(b"events ")]
        self.n = n
        self.shift = shift
        summary = dict(pair.split("=") for pair in line.decode().split()[4:])
        lattice = table(data, b"direction ", 5).astype(int)
        slots = table(data, b"slot ", 9)
        if (
            len(slots) != int(summary["paths"])
            or len(slots) != int(summary["hits1"])
            or not np.array_equal(lattice[:, 0], np.arange(19))
        ):
            raise ValueError("incomplete or repeated paths")
        if (
            abs(slots[:, 5].sum() - float(summary["volume1"])) > TOL
            or not np.all(slots[:, 5:7] > 0)
            or not np.isfinite(slots).all()
        ):
            raise ValueError("invalid slot volumes or populations")
        self.width = 12 * n
        self.cell, self.step, self.corner, self.q, self.cuts = (
            slots[:, :5].astype(np.int32).T
        )
        self.incoming = slots[:, 6].copy()
        self.lower, self.upper = slots[:, 7:9].T
        self.volume = slots[:, 5]
        self.w = lattice[self.q, 4] / 36
        self.weight = self.volume * self.w
        if not np.array_equal((self.upper - self.lower) / n**3, self.volume):
            raise ValueError("label interval does not reproduce path")
        self.c = lattice[self.q, 1:4].astype(np.int32)
        self.vertex = self.coords(self.cell) + (
            (self.corner[:, None] >> np.arange(3, dtype=np.int32)) & 1
        )
        arm = (self.vertex + 0.5 * self.c) / n - [6.1 + shift, 6.2, 5.95]
        self.speed2 = arm[:, 1] ** 2 + arm[:, 2] ** 2
        self.beta = arm[:, 1] * self.c[:, 2] - arm[:, 2] * self.c[:, 1]
        self.node = self.cell * n + self.step
        phase = self.node * 8 + self.corner
        if len(np.unique(phase * 19 + self.q)) != len(self.q):
            raise ValueError("not a unique direction per cell, substep and phase")
        self.phases = len(np.unique(phase))
        self.order = np.argsort(self.node, kind="stable")
        keys, starts = np.unique(self.node[self.order], return_index=True)
        self.groups = dict(zip(keys, np.split(self.order, starts[1:])))

    def coords(self, cell):
        return np.stack(
            (cell // self.width**2, cell // self.width % self.width, cell % self.width),
            axis=-1,
        )

    def raw(self, omega):
        s = omega * self.beta
        return self.incoming - s * (6 + 9 * (s * s - omega**2 * self.speed2))

    def matrix(self, ix, mode="local"):
        # Local integer arms. The half step is parallel to c; it drops out
        # of the cross product. Common translation/scaling preserves equality.
        velocity = -self.c[ix]
        origin = self.coords(self.cell[ix[0]])
        torque = np.cross(self.vertex[ix] - origin, velocity)
        base = np.column_stack((np.ones(len(ix)), velocity, torque)).T
        if mode == "local":
            return base
        # Keep all directional totals, hence each outgoing target's mass
        # per q and the geometric cut shares. Test two nested constraints.
        rows = [base]
        for q in np.unique(self.q[ix]):
            same = self.q[ix] == q
            if np.ptp(self.cuts[ix][same]):
                raise ValueError("corner-dependent facet attribution")
            rows.append(same)
        if mode not in ("joint", "phase_mass"):
            raise ValueError(mode)
        for phase in np.unique(self.corner[ix]):
            rows.append(
                base[: 4 if mode == "joint" else 1] * (self.corner[ix] == phase)
            )
        return np.vstack(rows)


def integer_units(values):
    """Represent a finite binary64 vector in one common dyadic unit."""
    pairs = [float(x).as_integer_ratio() for x in values]
    denominator = max(d for _, d in pairs)
    return np.array(
        [n * (denominator // d) for n, d in pairs], dtype=object
    ), denominator


def certify(matrix, weight, raw, proposal, dual):
    """Bound eta by exact feasible primal and dual points for the FP64 inputs."""
    # QR only suggests a basis. Free columns keep the LP proposal.
    # Correct pivot masses in integers and recheck *all* original rows.
    rank = int(np.linalg.matrix_rank(matrix))
    pivots = qr(matrix * weight, pivoting=True, mode="r")[1][:rank]
    rows = qr(matrix[:, pivots].T, pivoting=True, mode="r")[1][:rank]
    block = matrix[rows][:, pivots]
    det = round(abs(np.linalg.det(block)))
    adjugate = np.rint(np.linalg.inv(block) * det).astype(np.int64).astype(object)
    exact = matrix.astype(np.int64).astype(object)
    if (
        not np.array_equal(exact, matrix)
        or det == 0
        or not np.array_equal(
            exact[rows][:, pivots] @ adjugate, det * np.eye(rank, dtype=int)
        )
    ):
        raise AssertionError("nonintegral matrix or singular basis")
    weights, wd = integer_units(weight)
    ratios, rd = integer_units(raw)
    candidate, cd = integer_units(proposal)
    unit = max(wd * rd, cd)
    signed = weights * ratios * (unit // (wd * rd))
    reference = weights * (unit // wd)
    original = candidate * (unit // cd)
    repair = adjugate @ (exact[rows] @ (signed - original))
    outgoing = original * det
    outgoing[pivots] += repair
    if np.any(exact @ (outgoing - signed * det)):
        raise AssertionError("inexact primal moments")
    coeff = dual.astype(np.int64).astype(object) @ exact
    if min(coeff) < 0 or max(coeff) == 0:
        raise AssertionError("invalid dual functional")
    lower = min(outgoing / (reference * det))
    upper = (coeff @ signed) / (coeff @ reference)
    if lower > upper:
        raise AssertionError("inverted bounds")
    return lower, upper, rank, max(abs(repair) / (reference[pivots] * det))


def solve(matrix, weight, raw):
    """Maximize the minimum outgoing mass divided by its own positive weight."""
    if not (np.all(weight > 0) and np.all(matrix[0] == 1.0)):
        raise ValueError("positive weights and total mass row required")
    scale = weight / weight.sum()
    moment = matrix @ (scale * raw)
    mean = matrix @ scale
    # The raw signed vector satisfies all equality rows, including dependent ones.
    result = linprog(
        np.r_[np.zeros(len(raw)), -1.0],
        A_eq=np.column_stack((matrix, mean)),
        b_eq=moment,
        bounds=[(0.0, None)] * len(raw) + [(None, None)],
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if not result.success:
        raise RuntimeError(result.message)
    mass = result.x[:-1] + result.x[-1] * scale
    residual = float(np.max(np.abs(matrix @ mass - moment)))
    # Recover a small integer separating functional. All rows are
    # integral; check the sign on every column before using the bound.
    direction = -result.eqlin.marginals
    direction /= np.max(np.abs(direction))
    for denominator in range(1, 257):
        dual = np.rint(direction * denominator)
        if np.max(np.abs(dual - direction * denominator)) > 1e-6:
            continue
        coefficients = dual @ matrix
        normalizer = coefficients @ scale
        if np.min(coefficients) >= 0 and normalizer > 0:
            break
    else:
        raise AssertionError(("uncertified dual", direction))
    lower, upper, rank, correction = certify(
        matrix, weight, raw, mass * weight.sum(), dual
    )
    if not residual < TOL:
        raise AssertionError((residual, upper, lower, dual))
    return dict(
        lower=lower,
        upper=upper,
        residual=residual,
        dual=dual.tolist(),
        rank=rank,
        correction=correction,
    )


def direction_cone(matrix, weight, raw):
    """All velocities coincide. Enumerate supporting lines of the torque polygon."""
    velocity = matrix[1:4, 0]
    if not np.all(matrix[1:4] == velocity[:, None]):
        raise ValueError("expected one direction")
    # Drop the dependent torque component using v dot (r cross v)=0.
    axis = np.flatnonzero(velocity)[0]
    rows = [0, *[k + 4 for k in range(3) if k != axis]]
    points = matrix[rows].astype(np.int64)
    if np.linalg.matrix_rank(points) < 3:
        return solve(matrix, weight, raw)
    i, j = np.triu_indices(len(weight), 1)
    normals = np.cross(points[:, i].T, points[:, j].T)
    normals = np.vstack((normals, -normals))
    coefficients = normals @ points
    keep = (np.min(coefficients, axis=1) >= 0) & (np.max(coefficients, axis=1) > 0)
    coeff = coefficients[keep].astype(object)
    weights, _ = integer_units(weight)
    ratios, rd = integer_units(raw)
    margins = (coeff @ (weights * ratios)) / ((coeff @ weights) * rd)
    index = int(np.argmin(margins))
    dual = np.zeros(7, dtype=int)
    dual[rows] = normals[keep][index]
    return dict(lower=margins[index], upper=margins[index], rank=3, dual=dual.tolist())


def status(result):
    if result["lower"] > TOL:
        return "positive"
    if result["upper"] < -TOL:
        return "infeasible"
    return "unresolved"


def summary(results):
    if not results:
        return None
    return {
        **{
            key: sum(status(row) == key for row in results)
            for key in ("positive", "infeasible", "unresolved")
        },
        "min_lower": min(row["lower"] for row in results),
        "min_upper": min(row["upper"] for row in results),
        "rank_range": [
            min(row["rank"] for row in results),
            max(row["rank"] for row in results),
        ],
        "max_gap": max(abs(row["upper"] - row["lower"]) for row in results),
        "max_residual": max(
            (row["residual"] for row in results if "residual" in row), default=None
        ),
        "max_normalized_correction": max(
            (row["correction"] for row in results if "correction" in row), default=None
        ),
    }


def triple(s, ix, raw):
    """A sufficient three-slot construction, on each label separately."""
    bad = ix[raw[ix] <= 0]
    if len(bad) != 1:
        return None
    i = bad[0]
    for j in ix:
        if i == j:
            continue
        for k in ix[np.all(2 * s.c[ix] == s.c[i] + s.c[j], axis=1)]:
            trio = np.array([i, j, k])
            if not (
                s.lower[trio].max() == s.lower[i] and s.upper[trio].min() == s.upper[i]
            ):
                continue
            # Perturb actual mass per unit of label, not f/w.
            values = s.w[trio] * raw[trio]
            lower = -values[0]
            upper = values[2] / 2
            if upper <= lower:
                continue
            change = np.array([1, 1, -2])
            if np.any(s.matrix(trio) @ change) or np.any(
                values + 0.5 * (lower + upper) * change <= 0
            ):
                raise AssertionError("invalid triple")
            return dict(
                q=s.q[trio].tolist(),
                cuts=s.cuts[trio].tolist(),
                volume=s.volume[trio].tolist(),
                raw=raw[trio].tolist(),
                interval=[float(lower / s.w[i]), float(upper / s.w[i])],
            )
    return None


def cycles(s, group, raw):
    """Seek disjoint four-entry witnesses, never consume a donor twice."""
    location = {(int(s.corner[i]), int(s.q[i])): i for i in group}
    options = []
    for i in group[raw[group] <= 0]:
        a, q = int(s.corner[i]), int(s.q[i])
        candidates = []
        for b in range(8):
            k = location.get((b, q))
            if k is None or raw[k] <= 0:
                continue
            for other in group[s.corner[group] == a]:
                p = int(s.q[other])
                j = location.get((b, p))
                if j is None or raw[other] <= 0 or raw[j] <= 0:
                    continue
                if np.any(np.cross(s.vertex[i] - s.vertex[k], s.c[i] - s.c[other])):
                    continue
                ix = np.array([i, j, k, other])
                mass = raw[ix] * s.weight[ix]
                if -mass[0] < min(mass[2:]):
                    candidates.append(ix)
        options.append(candidates)

    def match(level, used):
        if level == len(options):
            return []
        for ix in options[level]:
            if used.isdisjoint(ix):
                further = match(level + 1, used.union(ix))
                if further is not None:
                    return [ix, *further]
        return None

    found = match(0, set())
    if found is None:
        return None
    for ix in found:
        pattern = np.array([1, 1, -1, -1])
        if np.any(s.matrix(ix, "phase_mass") @ pattern):
            raise AssertionError("nonconservative cycle")
    return [
        dict(
            corner=s.corner[ix].tolist(),
            q=s.q[ix].tolist(),
            mass=(raw[ix] * s.weight[ix]).tolist(),
        )
        for ix in found
    ]


def inspect_case(s, omega):
    raw = s.raw(omega)
    bad = np.flatnonzero(raw <= 0)
    report = dict(
        omega=omega,
        max_ma=float(abs(omega) * np.sqrt(3 * s.speed2.max())),
        min_raw=float(raw.min()),
        failed=len(bad),
    )
    if not len(bad):
        return report
    results = {
        key: [] for key in ("corner", "direction", "joint", "phase_mass", "local")
    }
    count = 0
    cycle_nodes = 0
    cycle_paths = 0
    witnesses = {}
    worst = int(raw.argmin())
    for node in np.unique(s.node[bad]):
        group = s.groups[node]
        failed = group[raw[group] <= 0]
        matched = cycles(s, group, raw)
        if matched is not None:
            cycle_nodes += 1
            cycle_paths += len(matched)
        for mode, labels in (("corner", s.corner), ("direction", s.q)):
            for key in np.unique(labels[failed]):
                ix = group[labels[group] == key]
                check = direction_cone if mode == "direction" else solve
                cert = check(s.matrix(ix), s.weight[ix], raw[ix])
                results[mode].append(cert)
                if mode == "corner":
                    proof = triple(s, ix, raw)
                    if proof:
                        if status(cert) != "positive":
                            raise AssertionError(
                                "LP disagrees with constructive solution"
                            )
                        count += 1
                        if worst in ix:
                            witnesses["triple"] = dict(
                                cell=s.coords(s.cell[worst]).tolist(),
                                step=int(s.step[worst]),
                                corner=int(key),
                                **proof,
                            )
                if status(cert) == "infeasible" and mode not in witnesses:
                    if mode == "corner" and matched is not None:
                        witnesses["cycles"] = matched
                    witnesses[mode] = dict(
                        cell=s.coords(s.cell[ix[0]]).tolist(),
                        step=int(s.step[ix[0]]),
                        q=s.q[ix].tolist(),
                        corner=s.corner[ix].tolist(),
                        weight=s.weight[ix].tolist(),
                        raw=raw[ix].tolist(),
                        dual=cert["dual"],
                        upper=cert["upper"],
                    )
        for mode in ("joint", "phase_mass", "local"):
            results[mode].append(
                solve(s.matrix(group, mode), s.weight[group], raw[group])
            )
    report.update({key: summary(rows) for key, rows in results.items()})
    report.update(
        label_triples=count,
        cycle_nodes=cycle_nodes,
        cycle_paths=cycle_paths,
        failed_cuts=np.bincount(s.cuts[bad], minlength=4).tolist()[1:],
        witnesses=witnesses,
    )
    return report


def scan(binary, n, shift):
    s = Support(binary, n, shift)
    return dict(
        n=n,
        shift=shift,
        paths=len(s.q),
        nodes=len(s.groups),
        corners=s.phases,
        cases=[
            inspect_case(s, omega)
            for omega in (
                0.0,
                0.005,
                -0.005,
                0.03,
                -0.03,
                0.0335,
                -0.0335,
                0.035,
                -0.035,
            )
        ],
    )


def self_check():
    unit = np.ones(2)
    for matrix, raw, expected in [
        ([[1, 1], [1, 1]], [-1, 3], 1),
        ([[1, 1], [0, 1]], [-1, 3], -1),
        ([[1, 1]], [-1, 1], 0),
    ]:
        cert = solve(np.array(matrix), unit, np.array(raw))
        if max(abs(cert[key] - expected) for key in ("lower", "upper")) > TOL:
            raise AssertionError(cert)

    # A square of torque columns at fixed velocity, with one small
    # weight. The limiting edge has coefficients (1,1,0,0).
    square = np.array(
        [[1] * 4, [0] * 4, [0] * 4, [1] * 4, [0, 0, 1, 1], [0, -1, 0, -1], [0] * 4]
    )
    for ratio in (-3.0, -1.0, -0.5):
        cert = direction_cone(
            square,
            np.array([1.0e-17, 1.0e-17, 1.0, 1.0]),
            np.array([ratio, 1.0, 1.0, 1.0]),
        )
        if abs(cert["upper"] - (ratio + 1) / 2) > TOL:
            raise AssertionError(cert)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    self_check()
    rows = [
        scan(args.binary.resolve(), n, shift)
        for n in (1, 2, 4)
        for shift in (0.0, 0.17)
    ]
    print(
        json.dumps(
            dict(numpy=np.__version__, scipy=scipy.__version__, matrix=rows),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
