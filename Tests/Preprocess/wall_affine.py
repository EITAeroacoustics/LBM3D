"""A02-7. Linearized Couette response of the actual EB2 transport routes."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

TOL = 1.0e-10
TAUS = (0.8, 1.0, 1.3)
GAMMA = 0.001


def table(data, name, width):
    prefix = b"affine_" + name + b" "
    rows = b"\n".join(
        line[len(prefix) :] for line in data.splitlines() if line.startswith(prefix)
    )
    result = np.fromstring(rows, dtype=float, sep=" ").reshape(-1, width)
    if not len(result) or not np.isfinite(result).all():
        raise ValueError(name)
    return result


def peak(values):
    return float(np.max(np.abs(values), initial=0.0))


def check(name, values):
    value = peak(values)
    if not np.isfinite(value) or value > TOL:
        raise AssertionError((name, value))
    return value


class Routes:
    def __init__(self, binary, shape, n, shift):
        data = subprocess.check_output(
            [
                str(binary),
                "test.affine=1",
                f"test.shape={shape}",
                f"test.subdivisions={n}",
                f"test.shift={shift}",
            ],
            timeout=240,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )
        hits, repeated, interior, identity, bound, peak_change, balance = table(
            data, b"balance", 7
        )[0]
        # Every path prefix is bounded, including the outermost cells. Use
        # |c.t|,|c.n| <= sqrt(2) and the largest tested |tau-1|.
        speed_bound = np.sqrt(2.0)
        minimum = 1 - 3 * GAMMA * speed_bound * (
            bound + max(abs(tau - 1.0) for tau in TAUS) * speed_bound
        )
        if minimum <= 0:
            raise AssertionError("inconclusive prefix bound")
        self.paths = dict(
            max_hits=int(hits),
            multiple=int(repeated),
            interior_multiple=int(interior),
            identity=check("path identity", identity),
            min_prefix_bound=float(minimum),
            peak_mass_change=float(peak_change),
            flux_error=check("open-link flux", balance),
        )
        if shape == "plane":
            check("axial mass", peak_change)
        self.bgk = check("BGK derivative", table(data, b"bgk", 1))
        directions = table(data, b"q", 5)
        cells = table(data, b"cell", 7)
        routes = table(data, b"route", 20)
        self.c = directions[:, 1:4]
        self.w = directions[:, 4] / 36
        check("direction order", directions[:, 0] - np.arange(19))
        normal = np.array([1.0, 0.0, 0.0] if shape == "plane" else [4.0, 2.0, -1.0])
        self.normal = normal / np.linalg.norm(normal)
        self.origin = np.array([6.25 + shift, 6.0, 6.0])
        tangent = np.array([0.0, 1.0, 0.0] if shape == "plane" else [1.0, -2.0, 0.0])
        tangent /= np.linalg.norm(tangent)
        self.tangents = np.stack((tangent, np.cross(self.normal, tangent)))
        self.cn = self.c @ self.normal
        self.ct = self.c @ self.tangents.T
        self.nt = self.cn[:, None] * self.ct

        # Gather all sources for every fluid target in the inner 4^3 box.
        self.xyz = cells[:, :3].astype(int)
        target = np.all((self.xyz >= 4) & (self.xyz < 8), axis=1)
        self.cells = np.flatnonzero(target)
        source_index = {tuple(row): i for i, row in enumerate(self.xyz)}
        dest_index = {tuple(row): i for i, row in enumerate(self.xyz[target])}
        self.src = np.array([source_index[tuple(row)] for row in routes[:, :3]])
        self.dst = np.array([dest_index[tuple(row)] for row in routes[:, 3:6]])
        self.q, self.v, self.hits = routes[:, 6:9].astype(int).T
        self.vol = routes[:, 9]
        self.hit = self.hits > 0
        self.sign = 1 - 2 * (self.hits % 2)
        self.contact = routes[:, 17]
        self.extrema = routes[:, 18:20]
        check("reversal", self.c[self.v] - self.sign[:, None] * self.c[self.q])
        check("route volume", self.vol - routes[:, 13])
        if not (
            np.all(self.vol > 0)
            and np.all(cells[:, 3] > 0)
            and len(source_index) == len(cells)
        ):
            raise ValueError("missing or invalid volume")
        self.fluid = cells[target, 3]
        self.x = cells[:, :3] + cells[:, 4:7] / cells[:, 3, None]
        self.distance = (self.x - self.origin) @ self.normal
        self.departure = (
            routes[:, :3] - self.origin
        ) @ self.normal * self.vol + routes[:, 10:13] @ self.normal
        arrival = (routes[:, 3:6] - self.origin) @ self.normal * self.vol + routes[
            :, 14:17
        ] @ self.normal
        self.closure = max(
            check("volume", self.gather(self.vol) - 1),
            *[
                check(
                    "arrival",
                    self.gather(routes[:, 14 + d])
                    - cells[target, 4 + d, None] / self.fluid[:, None],
                )
                for d in range(3)
            ],
        )
        self.telescoping = check(
            "ordered contacts",
            self.departure
            + self.cn[self.q] * self.vol
            - 2 * self.contact
            - self.sign * arrival,
        )
        # Integrated compact response. This uses only the arrival moment,
        # independent of the departure and of the recorded contact sequence.
        self.coefficient = 3 * (
            self.sign * arrival - (self.distance[self.src] + self.cn[self.q]) * self.vol
        )
        self.reflected = self.gather(self.vol * self.hit) > 0
        self.wall = np.any(self.reflected, axis=1)
        self.n = n
        self.shape = shape
        self.shift = shift

    def gather(self, integral):
        result = np.zeros((len(self.cells), 19))
        np.add.at(result, (self.dst, self.v), integral)
        return result / self.fluid[:, None]

    def response(self, tau, tangent, shear=True):
        # Manufactured pre-collision tangent, divided by rho*w*gamma.
        # The kernel only reads the measured *pre*-collision stress.
        ct = self.c @ tangent
        ell = self.distance if shear else np.ones(len(self.xyz))
        exact = 3 * (ell[:, None] * ct - tau * self.cn * ct * int(shear))
        weighted = exact * self.w
        equilibrium = weighted.sum(axis=1)[:, None] + 3 * (weighted @ self.c) @ self.c.T
        noneq = exact - equilibrium
        post = exact - noneq / tau
        gradient = (-3 / tau) * (noneq * self.w) @ self.nt @ self.tangents
        recovered = check("shear recovery", gradient - int(shear) * tangent)
        measured = (gradient[self.src] * self.c[self.q]).sum(axis=1)
        incoming = post[self.src, self.q] * self.vol
        reconstruction = (
            3 * measured * (self.departure - self.distance[self.src] * self.vol)
        )
        physical = -6 * (self.hits % 2) * ct[self.q] * self.vol * int(not shear)
        correction = -6 * measured * self.contact
        baseline = incoming + physical
        exact_target = exact[self.cells]
        combined = baseline + reconstruction + correction
        compact = baseline + self.coefficient * measured
        compact_error = max(
            check("compact integral", compact - combined),
            check("compact target", self.gather(compact) - exact_target),
        )
        closure = check("affine target", self.gather(combined) - exact_target)
        if not shear:
            return max(
                closure,
                compact_error,
                recovered,
                check("co-moving", self.gather(baseline) - exact_target),
            )

        # Every prefix includes its actual departure. Zero is also included
        # in the extrema, so the reported bound is conservative.
        speed = ct[self.q, None]
        prefix = 3 * speed * (self.extrema - (tau - 1) * self.cn[self.q, None])
        minimum = 1 - GAMMA * peak(prefix[self.hit])
        if minimum <= 0:
            raise AssertionError("nonpositive reflected prefix")
        values = {
            "constant": baseline,
            "reconstructed": baseline + reconstruction,
            "contact_only": baseline + correction,
            "reflected_only": baseline + correction + self.hit * reconstruction,
            "combined": combined,
        }
        errors = {k: self.gather(mass) - exact_target for k, mass in values.items()}
        result = dict(
            tau=tau,
            recovery=recovered,
            min_prefix_bound=minimum,
            closure=closure,
            compact_error=compact_error,
        )
        for key, err in errors.items():
            moments = err * self.w
            result[key] = dict(
                direction=peak(err),
                density=peak(moments.sum(axis=1)),
                momentum=peak(moments @ self.c),
                shear=peak(moments @ self.nt),
            )
        result["support"] = self.support_test(errors["constant"])
        if result["support"]["all_q"]["blocked"] == 0:
            raise AssertionError("no direct-only counterexample")
        if self.shape == "plane" and result["support"]["hydro_nt"]["blocked"] != 16:
            raise AssertionError("missing plane incompatibility")
        if self.shape == "plane":
            result["axis"] = self.axis_check(
                errors, ct, tau, incoming, reconstruction, correction
            )
        return result

    def axis_check(self, errors, ct, tau, incoming, reconstruction, correction):
        alpha = self.origin[0] - 6.0
        theta = (self.n * alpha) % 1.0
        cut = self.xyz[self.cells, 0] == 6
        direct = self.cn == 1
        if np.any(self.reflected[cut][:, direct]) or np.any(self.hits > 1):
            raise AssertionError("unexpected plane support")
        direct_error = errors["constant"][cut][:, direct]
        check("direct only", direct_error - 1.5 * (1 - alpha) * ct[direct])
        moment = errors["reconstructed"] * self.w
        factor = theta * (1 - theta) / (6 * self.n**2)
        expected = np.where(
            cut, -factor / alpha, np.where(self.xyz[self.cells, 0] == 5, factor, 0.0)
        )
        check("plane momentum", moment @ ct - expected)
        check("plane shear", moment @ (self.cn * ct) + expected)
        # A complete planar patch per column; normalize by its area (4x4).
        force = self.w[self.q] * ct[self.q] * self.hit / 16
        simple = float(force @ (2 * incoming))
        source = float(force @ (2 * (incoming + reconstruction)))
        full = float(force @ (2 * (incoming + reconstruction) + correction))
        target = -(tau - 0.5) / 3
        check("wall force", [source - target, full - target])
        raw = errors["constant"] * self.w
        j = float(np.mean(raw[cut] @ ct))
        stress = float(np.mean(raw[cut] @ (self.cn * ct)))
        check("unreachable combination", j + stress - (1 - alpha) / 6)
        if self.n == 1:
            check(
                "one-cell residual",
                [
                    j + (1 - alpha) / 12,
                    stress - (1 - alpha) / 4,
                    simple - target + alpha * (1 - alpha) / 6,
                ],
            )
        return dict(
            raw_j=j,
            raw_nt=stress,
            source_j=-float(factor / alpha),
            force_raw=simple,
            force_source=source,
            force_full=full,
        )

    def support_test(self, error):
        # A necessary test only. Even allow arbitrary signed changes of
        # every direction with reflected support, separately at each target.
        second = np.stack(
            [self.c[:, i] * self.c[:, j] for i in range(3) for j in range(i, 3)]
        )
        conserved = np.vstack((np.ones(19), self.c.T))
        tests = {
            "hydro": conserved,
            "hydro_nt": np.vstack((conserved, self.nt.T)),
            "ten": np.vstack((conserved, second)),
        }
        result = {}
        for name, basis in tests.items():
            gaps = []
            for row, mask in zip(error * self.w, self.reflected):
                matrix = basis[:, mask]
                goal = -basis @ row
                solution = np.linalg.lstsq(matrix, goal, rcond=None)[0]
                gaps.append(peak(matrix @ solution - goal))
            result[name] = dict(blocked=sum(x > TOL for x in gaps), max_gap=max(gaps))
        result["all_q"] = dict(
            blocked=int(
                np.sum(np.any((np.abs(error) > TOL) & ~self.reflected, axis=1))
            ),
            max_gap=peak(error[~self.reflected]),
        )
        return result

    def report(self):
        # The two columns represent a common shear over the planar fixture.
        response = np.stack(
            [self.gather(self.coefficient * t[self.q]) for t in self.ct.T], axis=-1
        )
        singular = np.linalg.svd(response.reshape(-1, 2), compute_uv=False)
        if singular[-1] < TOL:
            raise AssertionError("missing independent shear response")
        return dict(
            shear_singular_values=singular.tolist(),
            shape=self.shape,
            n=self.n,
            shift=self.shift,
            targets=len(self.cells),
            reflected_targets=int(self.wall.sum()),
            routes=len(self.q),
            repeated_routes=int((self.hits > 1).sum()),
            target_max_hits=int(self.hits.max()),
            paths=self.paths,
            geometry_error=self.closure,
            event_error=self.telescoping,
            bgk_error=self.bgk,
            translation=max(
                self.response(tau, t, False) for tau in TAUS for t in self.tangents
            ),
            cases=[
                dict(tangent=i, **self.response(tau, t))
                for i, t in enumerate(self.tangents)
                for tau in TAUS
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    grid = [
        (shape, n, shift)
        for shape in ("plane", "oblique")
        for n in (1, 2, 4)
        for shift in (0.083, 0.17)
    ]
    grid.extend([("plane", 1, 0.25), ("oblique", 4, 0.0)])
    matrix = [
        Routes(args.binary.resolve(), *parameters).report() for parameters in grid
    ]
    if not any(row["paths"]["max_hits"] >= 4 for row in matrix):
        raise AssertionError("missing repeated contacts")
    print(
        json.dumps(
            dict(gamma=GAMMA, numpy=np.__version__, matrix=matrix),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
