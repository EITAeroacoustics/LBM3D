"""Necessary local support tests for a manufactured wall-stress correction.

Each hit independently receives the same local equilibrium. This is a geometry
test, not the multihit operator. No synthetic population is fed to the solver.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


class PatchTorque:
    """Preserve each facet's impulse while matching torque over a small cube."""

    def __init__(self, cells, width, root, system, inverse, torque):
        # In sqrt(weight) coordinates the projection removes the four local
        # mass and momentum rows. Stack remaining torque maps horizontally.
        projector = np.eye(19) - inverse @ system
        moment = torque * root[:, None, :]
        projected = moment @ projector
        _, group = np.unique(cells // width, axis=0, return_inverse=True)
        group = group.reshape(-1)
        size = np.bincount(group)
        order = group.argsort(kind="stable")
        slot = np.empty_like(group)
        slot[order] = np.arange(len(group)) - np.repeat(size.cumsum() - size, size)
        blocks = np.zeros((len(size), size.max(), 3, 19))
        blocks[group, slot] = projected
        stacked = blocks.transpose(0, 2, 1, 3).reshape(len(size), 3, -1)
        u, s, vh = np.linalg.svd(stacked, full_matrices=False)
        # Reference the unprojected scale to avoid inverting roundoff in
        # groups with no available torque degrees of freedom.
        scale = np.sqrt(
            np.bincount(group, (moment**2).sum(axis=(1, 2)) + (root**2).sum(axis=1))
        )
        inv = np.divide(
            1.0, s, out=np.zeros_like(s), where=s > 1.0e-12 * scale[:, None]
        )
        right = (vh.transpose(0, 2, 1) * inv[:, None, :]) @ u.transpose(0, 2, 1)
        self.lift = root[:, :, None] * (
            projector @ right.reshape(len(size), -1, 19, 3)[group, slot]
        )
        self.group = group
        self.size = size
        self.bad = np.zeros(len(size), dtype=bool)
        self.negative = self.bad.copy()
        self.peak = 0.0
        self.excluded = self.bad.copy()
        self.positive = np.zeros(len(size), dtype=int)
        self.fraction = np.ones(len(size))
        self.residual = 0.0

    def check(self, matrix, change, rhs, incoming, volume):
        def total(values):
            sums = np.zeros((len(self.size), 3))
            np.add.at(sums, self.group, values)
            return sums

        torque = total(np.einsum("nij,nj->ni", matrix[:, 4:], change))
        corrected = change - np.einsum("nij,nj->ni", self.lift, torque[self.group])
        achieved = np.einsum("nij,nj->ni", matrix, corrected)
        # With per-facet impulses fixed, all centroid translations cancel
        # between the requested and achieved patch torques.
        scale = np.linalg.norm(rhs, axis=1)
        local = np.linalg.norm(achieved[:, :4] - rhs, axis=1) / np.maximum(
            scale, 1.0e-30
        )
        residual = np.linalg.norm(total(achieved[:, 4:]), axis=1) / np.maximum(
            np.bincount(self.group, scale), 1.0e-30
        )
        np.maximum.at(residual, self.group, local)
        self.peak = max(self.peak, float(residual.max()))
        self.bad |= residual > 1.0e-9
        np.logical_or.at(
            self.negative,
            self.group,
            np.any((volume > 0) & (incoming + corrected <= 0), axis=1),
        )

    def certify(self, matrix, rhs, incoming):
        """Exclude nonnegative masses by a separately checked dual inequality."""
        from scipy.optimize import linprog

        for group_id in np.flatnonzero(~self.excluded):
            selected = self.group == group_id
            face, direction = np.nonzero(incoming[selected] > 0)
            columns = matrix[selected][face, :, direction]
            count = int(self.size[group_id])
            system = np.zeros((4 * count + 3, len(face)))
            system[4 * face[:, None] + np.arange(4), np.arange(len(face))[:, None]] = (
                columns[:, :4]
            )
            system[-3:] = columns[:, 4:].T
            demand = system @ incoming[selected][face, direction]
            demand[:-3] += rhs[selected].ravel()
            # Maximize the guaranteed retained fraction a in f = w + a f_in,
            # w >= 0. Check the returned populations against the original rows.
            initial = incoming[selected][face, direction]
            target = rhs[selected]
            if not np.all(initial > 0) or not np.all(
                np.bincount(face, minlength=count)
            ):
                raise ValueError("incomplete manufactured input")
            # Work in units of 1e-4 of the reference cell mass.
            unit = 1.0e-4
            primal = linprog(
                np.r_[np.zeros(len(face)), -1.0],
                A_eq=np.column_stack([system, system @ initial / unit]),
                b_eq=demand / unit,
                method="highs",
                options={"primal_feasibility_tolerance": 1.0e-10},
            )
            if primal.success:
                returned = unit * primal.x[:-1] + primal.x[-1] * initial
                error = system @ (returned - initial)
                scales = np.linalg.norm(target, axis=1)
                relative = max(
                    np.max(
                        np.linalg.norm(error[:-3].reshape(count, 4) - target, axis=1)
                        / np.maximum(scales, 1.0e-30)
                    ),
                    np.linalg.norm(error[-3:]) / max(scales.sum(), 1.0e-30),
                )
                fraction = np.min(returned / initial)
                if relative <= 1.0e-9 and fraction > 1.0e-9:
                    self.positive[group_id] += 1
                    self.fraction[group_id] = min(self.fraction[group_id], fraction)
                    self.residual = max(self.residual, float(relative))
                    continue
            # Seek a separating row. Solver failure is inconclusive.
            opt = linprog(
                demand,
                A_ub=-system.T,
                b_ub=np.zeros(len(face)),
                bounds=(-1, 1),
                method="highs",
            )
            if not opt.success:
                continue
            lower = np.full(count, np.inf)
            np.minimum.at(lower, face, opt.x @ system)
            # Verify the bound directly, accounting for each facet mass.
            margin = lower @ demand[:-3:4] - opt.x @ demand
            if margin > 1.0e-9 * (1 + abs(opt.x) @ abs(demand)):
                self.excluded[group_id] = True

    def report(self):
        return dict(
            groups=len(self.size),
            singleton=int((self.size == 1).sum()),
            incompatible=int(self.bad.sum()),
            nonpositive=int((self.negative & ~self.bad).sum()),
            failed_facets=int(self.size[self.bad | self.negative].sum()),
            max_relative_residual=self.peak,
        )


def audit(lines, subdivisions, certify=False, link_center=False):
    def read(name):
        return np.array(
            [line.split()[1:] for line in lines if line.startswith(name + " ")],
            dtype=float,
        )

    lattice, support, arms = map(read, ("velocity", "support", "shear"))
    if (
        lattice.shape != (19, 4)
        or not len(support)
        or support.shape[1] != 44
        or arms.shape != (len(support), 115)
    ):
        raise ValueError("incomplete EB2 trace")
    for data in (lattice, support, arms):
        if not np.isfinite(data).all():
            raise ValueError("nonfinite trace")
    if np.any(arms[:, 0] <= 0) or np.any(support[:, 6:] < 0):
        raise ValueError("invalid area or event volume")
    c = lattice[:, :3]
    normal = support[:, 3:6]
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-11, rtol=0)
    axis = np.eye(3)[np.argmin(abs(normal), axis=1)]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    # u+=15 at u_tau=0.002, rho=1. The inverse is prescribed by
    # manufacturing y+=Y(15) using the same Spalding relation.
    friction = 0.002
    speed = 15 * friction
    result = {}
    for policy, start, offset in (("nearest", 6, 1), ("split", 25, 58)):
        volume = support[:, start : start + 19]
        weighted_arm = arms[:, offset : offset + 57].reshape(-1, 19, 3)
        arm = np.divide(
            weighted_arm,
            volume[:, :, None],
            out=np.zeros_like(weighted_arm),
            where=volume[:, :, None] > 0,
        )
        mass = volume * lattice[:, 3] / 36
        if link_center:
            # Shift only the normal coordinate of the requested wrench.
            # No trace, direction, density or shear magnitude changes.
            # Fit the normal position closest to the weighted lines of
            # action. Translation along each velocity leaves its moment fixed.
            normal_cross = np.cross(normal[:, None, :], c)
            direction_sq = (c * c).sum(axis=1)
            weights = np.divide(
                mass, direction_sq, out=np.zeros_like(mass), where=direction_sq > 0
            )

            def dot(a, b):
                return np.einsum("nq,nqd,nqd->n", weights, a, b)

            denominator = dot(normal_cross, normal_cross)
            if np.any(denominator <= 0):
                raise ValueError("links cannot locate a normal offset")
            offset_n = dot(np.cross(arm, c), normal_cross) / denominator
            arm -= (offset_n[:, None] * normal)[:, None, :]
            result[policy + "_max_normal_shift"] = float(np.max(np.abs(offset_n)))
        # Unknowns are changes to the integrated returning masses.
        # A row of ones preserves mass; -c sets all three momentum components.
        matrix = np.zeros((len(support), 7, 19))
        matrix[:, 0] = 1
        matrix[:, 1:4] = -c.T
        matrix[:, 4:] = np.cross(arm, -c).transpose(0, 2, 1)
        for count in (4, 7):
            empty = mass.sum(axis=1) == 0
            bad = np.zeros(len(support), dtype=bool)
            negative = bad.copy()
            impossible = bad.copy()
            arm_error = np.zeros(len(support))
            worst = np.zeros(len(support))
            root = np.sqrt(mass)
            system = matrix[:, :count] * root[:, None, :]
            inverse = np.linalg.pinv(system, rcond=1e-12)
            patches = {}
            if policy == "split" and count == 4:
                for width in (1, 2):
                    patches[width] = PatchTorque(
                        support[:, :3].astype(int),
                        width * subdivisions,
                        root,
                        system,
                        inverse,
                        matrix[:, 4:],
                    )
            # Each row z of the pseudo-inverse is a linear functional on
            # the constraints. For nonnegative returning masses its value
            # per unit total mass must be within the column extrema of z M.
            coefficients = inverse @ matrix[:, :count]
            lower = np.where(volume[:, None, :] > 0, coefficients, np.inf).min(axis=2)
            for direction in (tangent, np.cross(normal, tangent)):
                for sign in (-1, 1):
                    unit = sign * direction
                    cu = speed * (unit @ c.T)
                    incoming = mass * (
                        1
                        + 3 * cu
                        + 4.5 * cu**2
                        + 4.5 * cu**3
                        - 1.5 * speed**2
                        - 4.5 * speed**2 * cu
                    )
                    # Preserve the exact rest state by subtracting the static
                    # contribution. Remove the dynamic bounce-back tangent.
                    impulse = -2 * ((incoming - mass) @ c)
                    impulse -= normal * (impulse * normal).sum(axis=1)[:, None]
                    rhs = np.zeros((len(mass), count))
                    rhs[:, 1:4] = -(friction**2) * arms[:, :1] * unit - impulse
                    change = root * np.einsum("nij,nj->ni", inverse, rhs)
                    for patch in patches.values():
                        patch.check(matrix, change, rhs, incoming, volume)
                        if certify:
                            patch.certify(matrix, rhs, incoming)
                    residual = np.einsum("nij,nj->ni", matrix[:, :count], change) - rhs
                    relative = np.linalg.norm(residual, axis=1) / np.maximum(
                        np.linalg.norm(rhs, axis=1), 1e-30
                    )
                    bad |= relative > 1e-9
                    negative |= np.any((volume > 0) & (incoming + change <= 0), axis=1)
                    target = rhs + np.einsum("nij,nj->ni", matrix[:, :count], incoming)
                    value = np.einsum("nij,nj->ni", inverse, target)
                    bound = np.where(empty[:, None], 0, lower) * target[:, :1]
                    margin = (
                        1.0e-9 * (1 + abs(inverse) @ abs(target[:, :, None]))[:, :, 0]
                    )
                    impossible |= np.any(value < bound - margin, axis=1)
                    torque = np.einsum("nij,nj->ni", matrix[:, 4:], change)
                    arm_error = np.maximum(
                        arm_error,
                        np.linalg.norm(torque, axis=1)
                        / np.maximum(np.linalg.norm(rhs[:, 1:4], axis=1), 1.0e-30),
                    )
                    worst = np.maximum(worst, relative)
            result[f"{policy}_{count}"] = dict(
                facets=len(support),
                empty=int(empty.sum()),
                incompatible=int((bad & ~empty).sum()),
                nonpositive=int((negative & ~bad & ~empty).sum()),
                nonnegative_excluded=int((impossible & ~bad & ~empty).sum()),
                max_effective_arm=float(arm_error.max()),
                max_relative_residual=float(worst.max()),
                witness=support[worst.argmax(), :3].astype(int).tolist(),
            )
            for width, patch in patches.items():
                report = patch.report()
                if certify:
                    positive = patch.positive == 4
                    report["strictly_positive"] = int(positive.sum())
                    report["min_retained_fraction"] = (
                        float(patch.fraction[positive].min())
                        if positive.any()
                        else None
                    )
                    report["max_positive_relative_residual"] = patch.residual
                    report["nonnegative_excluded"] = int(
                        (patch.excluded & ~patch.bad).sum()
                    )
                result[f"split_cube_{width}"] = report
    return result


def main(binary):
    cases = []
    for shape, shift in (
        ("plane", 0.083),
        ("oblique", 0.083),
        ("sphere", 0),
        ("sphere", 0.17),
    ):
        for n in (1, 2, 4):
            output = subprocess.check_output(
                [
                    "mpirun",
                    "--bind-to",
                    "none",
                    "-np",
                    "1",
                    str(binary),
                    "test.shear=1",
                    f"test.shape={shape}",
                    f"test.shift={shift}",
                    f"test.subdivisions={n}",
                ],
                env=dict(os.environ, OMP_NUM_THREADS="2"),
                timeout=180,
                text=True,
            )
            stats = audit(output.splitlines(), n)
            if shape == "plane" and any(
                row["empty"] or row["incompatible"] or row["nonpositive"]
                for key, row in stats.items()
                if key.endswith("_4")
            ):
                raise AssertionError(stats)
            cases.append(dict(shape=shape, shift=shift, n=n, **stats))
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--certify-trace", type=int, metavar="SUBDIVISIONS")
    parser.add_argument("--link-center", action="store_true")
    args = parser.parse_args()
    if args.certify_trace is None:
        if args.link_center:
            parser.error("--link-center needs --certify-trace")
        main(args.input.resolve(strict=True))
    else:
        if args.certify_trace < 1:
            parser.error("positive subdivision count required")
        trace = args.input.read_bytes()
        lines = trace.decode().splitlines()
        (event,) = (line.split() for line in lines if line.startswith("events "))
        if int(event[2]) != args.certify_trace:
            raise ValueError("subdivision mismatch")
        print(
            json.dumps(
                dict(
                    shape=event[1],
                    shift=float(event[3]),
                    trace_sha256=hashlib.sha256(trace).hexdigest(),
                    subdivisions=args.certify_trace,
                    link_center=args.link_center,
                    **audit(lines, args.certify_trace, True, args.link_center),
                ),
                indent=2,
                allow_nan=False,
            )
        )
