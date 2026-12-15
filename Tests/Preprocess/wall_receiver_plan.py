"""D48 sparse receiver ledger. No field interpolation or production state edits."""

import hashlib
import math

import numpy as np

from wall_response_audit import VELOCITY, WEIGHTS
from wall_d48 import H

OPPOSITE = np.array([0] + [q + (1 if q % 2 else -1) for q in range(1, 19)])


def records(folder, stem, ranks):
    for rank in range(ranks):
        with (folder / f"{stem}.{rank}").open() as stream:
            for line in stream:
                yield rank, line.split()


def key(fields):
    return tuple(map(int, fields[:3]))


def write_keys(path, keys):
    path.write_text("".join("%d %d %d\n" % cell for cell in keys))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite(values, count):
    data = tuple(map(float, values))
    check(len(data) == count and all(map(math.isfinite, data)), "Bad probe record")
    return data


class ReceiverPlan:
    """Keep the V23 order inside each center and sort incoming centers as on GPU."""

    def __init__(self, folder, ranks, cells):
        links, deposits, owners = {}, {}, {}
        for rank, row in records(folder, "links", ranks):
            a, b = key(row[1:]), key(row[4:])
            if row[0] == "L":
                check(a in cells and (a, b) not in links, "Bad receiver link")
                links[a, b] = finite(row[7:], 11)
                center = b
            else:
                check(row[0] == "D", "Unknown receiver plan record")
                q = int(row[7])
                check(1 <= q < 19, "Invalid incident direction")
                deposits.setdefault(a, []).append((b, q, *finite(row[8:], 5)))
                center = a
            check(owners.setdefault(center, rank) == rank, "Split center")
        check({r for r, c in links} == set(cells), "Missing receiver")
        check({c for r, c in links} == set(deposits), "Missing spin center")
        self.cells = cells
        self.centers = sorted(deposits)
        self.groups = sorted({d[0] for rows in deposits.values() for d in rows})
        gi = {g: i for i, g in enumerate(self.groups)}
        ci = {c: i for i, c in enumerate(self.centers)}
        ri = {c: i for i, c in enumerate(cells)}
        digest = hashlib.sha256()
        deps = {cell: set() for cell in cells}
        self.volume = {}
        for (r, c), row in sorted(links.items()):
            check(
                self.volume.setdefault(r, row[0]) == row[0] > 0 and row[1] >= 0,
                "Bad receiver volume or transfer bound",
            )
            deps[r].update(gi[d[0]] for d in deposits[c])
            digest.update(repr((r, c, row)).encode())
        self.dep = [np.array(sorted(deps[r])) for r in cells]
        self.direct = [
            np.array(sorted({gi[d[0]] for d in deposits.get(r, [])}), dtype=int)
            for r in cells
        ]
        self.link_r, self.link_c = np.array(
            [(ri[r], ci[c]) for r, c in sorted(links)]
        ).T
        matrix = np.array([links[k] for k in sorted(links)])
        self.norm = matrix[:, 1]
        self.transfer = matrix[:, 2:].reshape(-1, 3, 3)
        # Each center is evaluated once, including shared and cross-block spin links.
        points = []
        for c in self.centers:
            rows = deposits[c]
            check(len({d[:2] for d in rows}) == len(rows), "Duplicate deposition")
            check(
                [d[1] for d in rows] == sorted(d[1] for d in rows),
                "Unordered deposition",
            )
            digest.update(repr((c, rows)).encode())
            points.extend(
                (ci[c], gi[g], q, v, angular, *offset)
                for g, q, v, angular, *offset in rows
            )
        data = np.array(points)
        self.center, self.group, self.q = data[:, :3].astype(int).T
        self.share, self.angular = data[:, 3:5].T
        check(
            np.all(self.share > 0) and np.all(self.angular >= 0), "Bad deposit weights"
        )
        self.arm = np.cross(data[:, 5:], -VELOCITY[self.q])
        # Sum incoming-q segments, then fold in ascending incoming direction.
        self.segment = 19 * self.center + self.q
        self.local = np.array([ci.get(r, len(ci)) for r in cells])
        check(all(r not in ci or (r, r) in links for r in cells), "Missing self link")
        self.summary = dict(
            cells=len(cells),
            links=len(links),
            centers=len(ci),
            deposits=len(points),
            groups=len(gi),
            receiver_group_pairs=sum(map(len, self.dep)),
            sha256=digest.hexdigest(),
        )

    def directional(self, terms):
        return np.bincount(
            self.segment, weights=terms, minlength=19 * (len(self.centers) + 1)
        ).reshape(-1, 19)

    def apply(self, changes, *, split=False):
        direct = self.directional(changes * self.share)[self.local][:, OPPOSITE]
        spin = np.stack(
            [
                self.directional(changes * arm).cumsum(axis=1)[:, -1]
                for arm in self.arm.T
            ],
            axis=1,
        )
        force = np.zeros((len(self.cells), 3))
        own = np.zeros_like(force)
        for i, c, matrix in zip(self.link_r, self.link_c, self.transfer):
            for axis in range(3):
                term = matrix[axis] * spin[c, axis]
                force[i] += term
                if split and self.local[i] == c:
                    own[i] += term
        couple = (force @ VELOCITY.T) * (3 * WEIGHTS)
        if split:
            return direct, couple, (own @ VELOCITY.T) * (3 * WEIGHTS)
        return direct, couple

    def bound(self, incident):
        loss = self.directional(np.maximum(-incident, 0) * self.share)[self.local][
            :, OPPOSITE
        ]
        torque = self.directional(np.abs(incident) * self.angular).cumsum(axis=1)[:, -1]
        impulse = np.bincount(self.link_r, weights=self.norm * torque[self.link_c])
        return loss + impulse[:, None] * (
            3 * WEIGHTS * np.linalg.norm(VELOCITY, axis=1)
        )


def trace(folder, ranks, plan, steps):
    # Index by the CPU keys. Missing owners, duplicate MPI rows or missing
    # steps must not be interpreted as a zero contribution.
    projection = {}
    frames = {
        s: (
            np.full((len(plan.groups), 5), np.nan),
            np.full((len(plan.cells), 19, 4), np.nan),
        )
        for s in steps
    }
    for rank, fields in records(folder, "trace", ranks):
        tag = fields[0]
        a, b = map(int, fields[1:3])
        if tag == "P":
            check(
                0 <= a < len(plan.groups) and 1 <= b <= 18 and (a, b) not in projection,
                "Invalid response projection",
            )
            projection[a, b] = finite(fields[3:], 3)
            continue
        check(a in frames and tag in ("G", "R"), "Unexpected trace step or tag")
        data = frames[a][int(tag == "R")]
        check(0 <= b < len(data) and np.isnan(data[b]).all(), "Duplicate trace key")
        if tag == "G":
            data[b] = finite(fields[3:], 5)
        else:
            check(
                float(fields[3]) == plan.volume[plan.cells[b]],
                "Receiver volume mismatch",
            )
            data[b] = np.reshape(finite(fields[4:], 76), (19, 4))
    proj = np.array([projection[g, q] for g, q in zip(plan.group, plan.q)])
    for s, (roots, pop) in frames.items():
        check(np.isfinite(roots).all() and np.isfinite(pop).all(), "Incomplete trace")
        yield s, roots, pop, proj


def mach(mass):
    density = mass.sum(axis=1)
    check(
        np.all(density > 0) and np.isfinite(mass).all(), "Invalid reconstructed density"
    )
    return np.sqrt(3) * np.linalg.norm(mass @ VELOCITY, axis=1) / density


def replay(plan, step, roots, populations, projection):
    theta, alpha = roots[:, :2].T
    check(
        np.all((alpha > 0) & (alpha <= theta) & (theta <= 1)), "Invalid group factors"
    )
    rhs = roots[:, 2:]
    request = np.linalg.norm(rhs, axis=1)
    base, room, corrected, observed = populations.transpose(2, 0, 1)
    check(np.all(populations > 0), "Nonpositive receiver population or available mass")
    raw = np.einsum("ij,ij->i", projection, rhs[plan.group])
    incident = raw * theta[plan.group]
    final = raw * alpha[plan.group]
    cost = plan.bound(incident)
    ratio = cost / room
    worst = np.argmax(ratio, axis=1)
    cap = 1 / np.maximum(1, ratio.max(axis=1))
    direct, couple, own = plan.apply(final, split=True)
    applied = base + direct + couple
    first = (
        applied if np.array_equal(incident, final) else base + sum(plan.apply(incident))
    )
    free = first if np.array_equal(incident, raw) else base + sum(plan.apply(raw))
    volume = np.array([plan.volume[r] for r in plan.cells])
    error = np.abs(applied - corrected) / volume[:, None]
    check(
        np.allclose(
            applied / volume[:, None],
            corrected / volume[:, None],
            rtol=1e-11,
            atol=1e-14,
        ),
        "Signed deposition does not close",
    )
    speeds = {
        name: mach(data)
        for name, data in (
            ("base_ma", base),
            ("free_ma", free),
            ("incident_ma", first),
            ("direct_ma", base + direct),
            ("self_ma", base + direct + own),
            ("neighbor_ma", base + direct + (couple - own)),
            ("applied_ma", corrected),
            ("ma", observed),
        )
    }
    for i, cell in enumerate(plan.cells):
        idx = plan.dep[i]
        check(
            np.all(alpha[idx] <= theta[idx] * cap[i] + 1e-14),
            "Final factor exceeds the receiver bound",
        )
        q = int(worst[i])
        yield dict(
            fine=step,
            i=cell[0],
            j=cell[1],
            k=cell[2],
            volume_fraction=volume[i] / H**3,
            rho=observed[i].sum(),
            groups=len(idx),
            direct_groups=len(plan.direct[i]),
            incident=int((theta[idx] < 1).sum()),
            limited=int((alpha[idx] < 1).sum()),
            direct_limited=int((alpha[plan.direct[i]] < 1).sum()),
            requested=request[idx].sum(),
            withheld=(request[idx] * (1 - alpha[idx])).sum(),
            minimum=alpha[idx].min(),
            cap=cap[i],
            q=q,
            room=room[i, q],
            cost=cost[i, q],
            cost_ratio=ratio[i, q],
            min_free=free[i].min() / volume[i],
            min_f=observed[i].min(),
            closure=error[i].max(),
            **{k: v[i] for k, v in speeds.items()},
        )
