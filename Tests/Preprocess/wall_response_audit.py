"""Check which tangential impulses the packaged D3Q19 columns can realize."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct

import numpy as np
from wall_guard_package import blocks


VELOCITY = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
        (1, 1, 0),
        (-1, -1, 0),
        (1, -1, 0),
        (-1, 1, 0),
        (1, 0, 1),
        (-1, 0, -1),
        (1, 0, -1),
        (-1, 0, 1),
        (0, 1, 1),
        (0, -1, -1),
        (0, 1, -1),
        (0, -1, 1),
    ],
    dtype=float,
)


def column(cell, n, q, code):
    key = abs(code) - 1
    facet = tuple(n * c + (key // 24**d) % 24 - 8 for d, c in enumerate(cell))
    return facet, q if code > 0 else q + (1 if q % 2 else -1)


WEIGHTS = np.array([12] + [2] * 6 + [1] * 12) / 36


def first_step(dx):
    """Uniform example, nu=0.02, Cs=0.16. Gradients vanish at initialization."""

    def equilibrium(rho, u):
        cu = VELOCITY @ u
        return (
            WEIGHTS
            * rho
            * (1 + 3 * cu + 4.5 * cu**2 + 4.5 * cu**3 - (1.5 + 4.5 * cu) * (u @ u))
        )

    f = WEIGHTS + (equilibrium(1, np.array([0.02, 0, 0])) - WEIGHTS).astype(np.float32)
    rho = f.sum()
    u = f @ VELOCITY / rho
    nu = 0.02 / dx
    tau = 0.5 + 3 * nu
    pi = VELOCITY.T @ (f[:, None] * VELOCITY) - rho * (np.eye(3) / 3 + np.outer(u, u))
    effective = 0.5 * (
        tau + np.sqrt(tau**2 + 18 * 0.16**2 * np.sqrt(2) * np.linalg.norm(pi) / rho)
    )
    post = f - (f - equilibrium(rho, u)) / effective
    return rho, u, nu, post


def uniform_targets(facets, samples, dx):
    # Independent vectorized bisection of Spalding's law.
    rho, u, nu, post = first_step(dx)
    normals = np.array(list(facets.values()))
    area, distance = np.array([samples[key] for key in facets]).T
    tangent = u - (normals @ u)[:, None] * normals
    speed = np.linalg.norm(tangent, axis=1)
    re = speed * distance / nu
    lo = np.zeros_like(re)
    hi = np.sqrt(re)
    for _ in range(60):
        mid = (lo + hi) * 0.5
        x = 0.4 * mid
        y = mid + np.exp(-2.2) * (np.expm1(x) - x - 0.5 * x**2 - x**3 / 6)
        lo, hi = np.where(mid * y < re, mid, lo), np.where(mid * y < re, hi, mid)
    shear = rho * (speed / np.where(hi > 0, hi, 1)) ** 2
    target = -(area * shear / np.where(speed > 0, speed, 1))[:, None] * tangent
    return dict(zip(facets, target)), float(shear.sum()), post


def coupling(pairs, response, facets, rhs, operators):
    # Fold all previous contacts into the tangent-plane response. Solve
    # connected components separately. The reference uses 3-D projections.
    edges = defaultdict(set)
    matrices = defaultdict(lambda: np.zeros((3, 3)))
    for (early, late), volume in pairs.items():
        a = early[0]
        b, q = late
        edges[a].add(b)
        edges[b].add(a)
        c = VELOCITY[q]
        tangent = c - facets[b] * np.dot(facets[b], c)
        matrices[b, a] += 2 * volume * np.outer(tangent, response[early])
    # Independently check every column of each packaged inverse, including
    # repeated contacts with the same facet and additional uncoupled rows.
    residual = 0.0
    roots = {}
    for nodes, inverse in operators:
        for node in nodes:
            if node in roots:
                raise AssertionError(node)
            roots[node] = nodes[0]
        if inverse is None:
            if len(nodes) != 1 or nodes[0] in edges:
                raise AssertionError(nodes)
            continue
        identity = np.eye(len(nodes) * 3)
        system = identity.copy()
        for i, b in enumerate(nodes):
            for j, a in enumerate(nodes):
                if (b, a) in matrices:
                    system[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= matrices[b, a]
        diff = np.max(np.abs(system @ inverse - identity))
        if not diff <= 1.0e-10:
            raise AssertionError((nodes[0], diff))
        residual = max(residual, float(diff))
    if roots.keys() != facets.keys() or any(roots[a] != roots[b] for a, b in matrices):
        raise AssertionError("Missing or split wall operator")
    packed_error = residual
    peak = 0
    residual = 0
    worst = 1
    visited = set()
    for start in sorted(edges):
        if start in visited:
            continue
        nodes = [start]
        visited.add(start)
        for node in nodes:
            for item in sorted(edges[node] - visited):
                nodes.append(item)
                visited.add(item)
        peak = max(peak, len(nodes))
        if len(nodes) > 64:
            raise ValueError("Use a sparse reference solver for large components")
        system = np.eye(3 * len(nodes))
        for i, b in enumerate(nodes):
            for j, a in enumerate(nodes):
                if (b, a) in matrices:
                    system[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] -= matrices[b, a]
        solution = np.linalg.solve(
            system, np.concatenate([rhs[node] for node in nodes])
        )
        for node, impulse in zip(nodes, solution.reshape(-1, 3)):
            rhs[node] = impulse
        worst = max(worst, float(np.linalg.cond(system)))
        residual = max(
            residual,
            float(np.max(np.abs(system @ np.linalg.inv(system) - np.eye(len(system))))),
        )
    return dict(
        packaged_inverse_error=packed_error,
        pairs=len(pairs),
        affected=len(visited),
        largest=peak,
        condition=worst,
        inverse_error=residual,
    )


def uniform_response(
    facets, samples, deposits, couples, pairs, coefficients, dx, operators, fixture
):
    targets, stress, post = uniform_targets(facets, samples, dx)
    incident = Counter()
    rho = post.sum()
    for _, q, key, vol, _ in deposits:
        incident[key] += vol * (post[q] - rho * WEIGHTS[q])
    bounce = defaultdict(lambda: np.zeros(3))
    for (facet, q), mass in incident.items():
        bounce[facet] -= 2 * mass * VELOCITY[q]
    rhs = {
        f: targets[f] * dx**3 - bounce[f] + n * (n @ bounce[f])
        for f, n in facets.items()
    }
    if fixture is not None:
        fixture["rhs"] = rhs.copy()
    returns = coupling(pairs, coefficients, facets, rhs, operators)
    changes = {key: vector @ rhs[key[0]] for key, vector in coefficients.items()}
    for (earlier, later), volume in pairs.items():
        bounce[later[0]] -= 2 * volume * changes[earlier] * VELOCITY[later[1]]
    delivered = defaultdict(lambda: np.zeros(3))
    spin = defaultdict(lambda: np.zeros(3))
    mass = Counter()
    for cell, q, key, volume, arm in deposits:
        delta = changes[key]
        mass[key[0]] += volume * delta
        delivered[key[0]] -= volume * delta * VELOCITY[key[1]]
        spin[cell] += np.array(arm) * delta
    stress_error = 0.0
    normal_error = 0.0
    for f, n in facets.items():
        normal_error = max(normal_error, abs(float(delivered[f] @ n)))
        actual = bounce[f] + delivered[f]
        stress_error = max(
            stress_error,
            float(np.linalg.norm(actual - n * (n @ actual) - targets[f] * dx**3)),
        )
    force = np.zeros(3)
    for cell, links, _ in couples:
        for _, transfer, _ in links:
            force += spin[cell] @ transfer
    checks = (
        np.array(
            [
                max(abs(v) for v in mass.values()),
                normal_error,
                stress_error,
                np.linalg.norm(force),
            ]
        )
        / dx**3
    )
    if not np.isfinite(checks).all() or max(checks) > 1e-10:
        raise AssertionError(checks)
    return (
        changes,
        post,
        returns,
        dict(
            target=np.sum(list(targets.values()), axis=0).tolist(),
            stress_sum=stress,
            mass_error=checks[0],
            normal_error=checks[1],
            tangent_error=checks[2],
            couple_force_error=checks[3],
            max_change=max(abs(v) for v in changes.values()),
        ),
    )


def first_write(
    post,
    changes,
    deposits,
    couples,
    chain_rows,
    arrivals,
    receivers,
    labels,
    dx,
    centers,
    fixture,
):
    """Evaluate both conservative bounds and the physical destination mass."""

    def group(key):
        return labels.get(key[0], key[0])

    theta = {group(key): 1.0 for key in changes}
    eps = 1024 * np.finfo(float).eps
    reserve = 2 * np.finfo(np.float32).eps * WEIGHTS
    minimum = 1.0
    for cell, n, q, records in chain_rows:
        prefix = magnitude = 0.0
        parity = 0
        for record in records:
            first, second = abs(record) % 13825, abs(record) // 13825
            increments = []
            for code in (first, second):
                if not code:
                    continue
                key = column(cell, n, q, -code if parity else code)
                delta = changes[key]
                minimum = min(minimum, post[q] + prefix + delta)
                cost = eps * (magnitude + abs(delta)) - prefix - delta
                if cost > 0:
                    theta[group(key)] = min(
                        theta[group(key)], (post[q] * (1 - eps) - reserve[q]) / cost
                    )
                increments.append(delta)
            if record < 0:
                prefix = magnitude = 0.0
                parity = 0
            else:
                prefix += sum(increments) / len(increments)
                magnitude += sum(map(abs, increments)) / len(increments)
                parity = 1 - parity
    base = {dst: volume * post for dst, volume in receivers.items()}
    # The unresolved part of each slot is ordinary streaming of the
    # uniform population. Explicit reflected paths replace that contribution.
    for dst, q, out, volume in arrivals:
        if dst in base:
            base[dst][out] += volume * (post[q] - post[out])
    direct = defaultdict(lambda: np.zeros(19))
    torque = Counter()
    for cell, q, key, volume, arm in deposits:
        delta = changes[key] * theta[group(key)]
        direct[cell][q + (1 if q % 2 else -1)] += volume * max(0.0, -delta)
        torque[cell] += np.linalg.norm(arm) * abs(delta)
    influence = Counter()
    for cell, links, _ in couples:
        for dst, _, bound in links:
            influence[dst] += bound * torque[cell]
    caps = {}
    for dst, values in base.items():
        available = (1 - eps) * values - reserve * receivers[dst]
        cost = (
            direct[dst]
            + 3 * WEIGHTS * np.linalg.norm(VELOCITY, axis=1) * influence[dst]
        )
        if min(available) <= 0:
            raise AssertionError("Inadmissible baseline")
        caps[dst] = min(1.0, min(available[cost > 0] / cost[cost > 0], default=1.0))
    center_caps = {
        cell: min(caps[dst] for dst, _, _ in links) for cell, links, _ in couples
    }
    beta = dict.fromkeys(theta, 1.0)
    for cell, _, key, _, _ in deposits:
        beta[group(key)] = min(beta[group(key)], center_caps[cell])
    spin = defaultdict(lambda: np.zeros(3))
    addition = defaultdict(lambda: np.zeros(19))
    expected = np.zeros(3)
    for cell, q, key, volume, arm in deposits:
        delta = changes[key] * theta[group(key)] * beta[group(key)]
        addition[cell][q + (1 if q % 2 else -1)] += volume * delta
        expected -= VELOCITY[q] * volume * delta
        spin[cell] += arm * delta
    # Compare the contact moment with all destination impulses about a common point.
    origin = np.mean(list(centers.values()), axis=0)
    expected_moment = sum(
        np.cross(centers[cell] - origin, direct @ VELOCITY) + spin[cell]
        for cell, direct in addition.items()
    )
    for cell, links, _ in couples:
        for dst, transfer, _ in links:
            addition[dst] += 3 * WEIGHTS * (VELOCITY @ (spin[cell] @ transfer))
    min_readback = 1.0
    mass = 0.0
    momentum = np.zeros(3)
    moment = np.zeros(3)
    for dst, delta in addition.items():
        center = centers.get(dst, (np.array(dst) + 0.5) * dx)
        moment += np.cross(center - origin, delta @ VELOCITY)
        values = (base[dst] + delta) / receivers[dst]
        readback = WEIGHTS + (values - WEIGHTS).astype(np.float32)
        if not np.isfinite(readback).all() or min(readback) <= 0:
            raise AssertionError(dst)
        min_readback = min(min_readback, min(readback))
        mass += delta.sum()
        momentum += delta @ VELOCITY
    mass = abs(mass) / dx**3
    error = np.linalg.norm(momentum - expected) / dx**3
    moment_error = np.linalg.norm(moment - expected_moment) / dx**4
    if (
        not np.isfinite([mass, error, moment_error]).all()
        or max(mass, error, moment_error) > 1.0e-10
    ):
        raise AssertionError((mass, error, moment_error))
    if fixture is not None:
        fixture.update(
            post=post,
            changes=changes,
            volumes=receivers,
            base=base,
            expected={key: base[key] + addition[key] for key in base},
        )
    return dict(
        receivers=len(receivers),
        theta_min=min(theta.values()),
        beta_min=min(beta.values()),
        limited_groups=sum(int(theta[g] * beta[g] < 1.0) for g in theta),
        min_unlimited_prefix=minimum,
        min_readback=min_readback,
        mass_residual=mass,
        impulse_residual=error,
        moment_residual=moment_error,
    )


def audit(package, fixture=None):
    facets = {}
    chain_rows = []
    receivers = {}
    arrivals = []
    labels = {}
    samples = {}
    deposits = []
    volumes = defaultdict(Counter)
    centers = {}
    couples = []
    pairs = Counter()
    angular_error = 0.0
    operators = []
    projections = {}
    operator_bytes = 0
    signed_bytes = 0
    for block in blocks(package / "EB2"):
        data = block.read_bytes()
        pos = 0

        def read(fmt):
            nonlocal pos
            fields = struct.unpack_from("=" + fmt, data, pos)
            pos += struct.calcsize("=" + fmt)
            return fields

        def count():
            return read("Q")[0]

        magic, _, n, _ = read("Q3i")
        if magic != 0x4542325F56323005:
            raise ValueError("Expected a V23 wall sampling block")
        dx = np.array([read("2i2d")[-1] for _ in range(3)])
        for _ in range(count()):
            facet = read("3i")
            if facet in facets:
                raise ValueError(f"Duplicate facet {facet}")
            facets[facet] = np.array(read("3d"))
            samples[facet] = read("3d")[:2]
            pos += count_entries(data, pos)
        pos += count_entries(data, pos, struct.calcsize("=3i25d"))
        for _ in range(count()):
            source = read("3i")
            volume = read("d")[0]
            centers[source] = np.array(source) * dx + np.array(read("3d")) / volume
            for q in range(1, 19):
                routes = count()
                if routes:
                    pos += 80
                    for _ in range(routes):
                        dst = read("3i")
                        out, hits = read("2i")
                        part = read("12d")[0]
                        if hits:
                            arrivals.append((dst, q, out, part))
            for _ in range(count()):
                direction = read("i6d")[0]
                chain_rows.append((source, n, direction, read(f"{count()}i")))
        for _ in range(count()):
            cell = read("3i")
            signed_bytes += 8
            for _ in range(count()):
                q, code, volume, norm = read("2i2d")
                offset = read("3d")
                facet, incident = column(cell, n, q, code)
                volumes[facet][incident] += volume
                deposits.append(
                    (cell, q, (facet, incident), volume, np.cross(offset, -VELOCITY[q]))
                )
                angular_error = max(
                    angular_error,
                    abs(float(np.linalg.norm(np.cross(offset, -VELOCITY[q]))) - norm),
                )
                signed_bytes += 24
            links = []
            for _ in range(count()):
                dest = read("3i")
                volume, bound = read("2d")
                receivers[dest] = volume
                transfer = np.array(read("9d")).reshape(3, 3)
                if np.linalg.norm(transfer, ord=2) > bound * (1 + 1e-11):
                    raise AssertionError(
                        "Influence exceeds the norm used by the GPU guard"
                    )
                links.append((dest, transfer, bound))
                signed_bytes += 72
            couples.append((cell, links, dx))
            for _ in range(count()):
                q, a, b, volume = read("3id")
                pairs[column(cell, n, q, a), column(cell, n, q, b)] += volume
                signed_bytes += 20
        for _ in range(count()):
            member = read("3i")
            root = read("3i")
            if labels.setdefault(member, root) != root:
                raise AssertionError(member)
        begin = pos
        for _ in range(count()):
            nodes = []
            for _ in range(count()):
                facet = read("3i")
                nodes.append(facet)
                for _ in range(count()):
                    q, *vector = read("i3d")
                    if (facet, q) in projections:
                        raise AssertionError((facet, q))
                    projections[facet, q] = np.array(vector)
            size = count()
            inverse = (
                np.array(read(f"{size}d")).reshape(3 * len(nodes), -1) if size else None
            )
            operators.append((nodes, inverse))
        operator_bytes += pos - begin
    force_error = 0.0
    torque_error = 0.0
    for cell, links, dx in couples:
        force = np.zeros((3, 3))
        torque = np.zeros((3, 3))
        for dst, transfer, _ in links:
            center = centers.get(dst, (np.array(dst) + 0.5) * dx)
            force += transfer
            torque += np.cross(center - centers[cell], transfer)
        force_error = max(force_error, float(np.max(np.abs(force * dx))))
        torque_error = max(torque_error, float(np.max(np.abs(torque - np.eye(3)))))
    if facets.keys() != volumes.keys():
        raise AssertionError("Mismatch between EB2 sampling and incident facets")
    ranks = Counter()
    worst = 0
    peak = 0
    incomplete = []
    coefficients = {}
    raw_error = 0.0
    for facet, normal in facets.items():
        columns = volumes[facet]
        directions = sorted(columns)
        matrix = np.vstack([np.ones(len(columns)), -VELOCITY[directions].T])
        weights = np.sqrt([columns[q] * (2 if q <= 6 else 1) / 36 for q in directions])
        # A flat cut can have rank three yet support the entire tangent plane.
        target = np.vstack([np.zeros(3), np.eye(3) - np.outer(normal, normal)])
        weighted = matrix * weights
        response = np.linalg.pinv(weighted, rcond=1.0e-12) @ target
        # For tiny volume fractions a small right singular vector entry loses
        # relative accuracy. Evaluate W A^T U S^-2 U^T B directly, cancelling
        # volume analytically before comparing to the packaged QR solution.
        left, singular, _ = np.linalg.svd(weighted, full_matrices=False)
        keep = singular > singular[0] * 1.0e-12
        basis = left[:, keep] / singular[keep]
        direct = matrix.T @ basis @ (basis.T @ target)
        for i, q in enumerate(directions):
            coefficients[facet, q] = direct[i] * WEIGHTS[q]
            raw = weights[i] * response[i] / columns[q]
            raw_error = max(
                raw_error,
                float(np.max(np.abs(raw - projections[facet, q])) * dx[0] ** 3),
            )
        residual = float(np.max(np.abs(weighted @ response - target)))
        ranks[int(np.linalg.matrix_rank(weighted))] += 1
        worst = max(worst, residual)
        peak = max(peak, len(columns))
        if residual > 1.0e-10:
            incomplete.append((facet, residual, directions))
    if projections.keys() != coefficients.keys():
        raise AssertionError("Response directions differ from incident directions")
    keys = sorted(coefficients)
    expected = np.array([coefficients[k] for k in keys])
    packed = np.array([projections[k] for k in keys])
    scaled_error = np.max(np.abs(packed - expected) * dx[0] ** 3)
    if not scaled_error <= 1e-10:
        raise AssertionError(scaled_error)
    changes, post, returns, uniform = uniform_response(
        facets,
        samples,
        deposits,
        couples,
        pairs,
        coefficients,
        dx[0],
        operators,
        fixture,
    )
    if (
        not np.isfinite(
            [
                angular_error,
                force_error,
                torque_error,
                worst,
                returns["condition"],
                returns["inverse_error"],
            ]
        ).all()
        or max(
            angular_error, force_error, torque_error, worst, returns["inverse_error"]
        )
        > 1e-10
    ):
        raise AssertionError((angular_error, force_error, torque_error, worst, returns))
    return dict(
        uniform_example_before_limiting=uniform,
        first_write=first_write(
            post,
            changes,
            deposits,
            couples,
            chain_rows,
            arrivals,
            receivers,
            labels,
            dx[0],
            centers,
            fixture,
        ),
        operator_bytes=operator_bytes,
        directions=len(coefficients),
        stored_groups=len(operators),
        dense_groups=sum(inv is not None for _, inv in operators),
        projection_error=scaled_error,
        raw_pinv_error=raw_error,
        signed_bytes=signed_bytes,
        centers=len(couples),
        angular_error=angular_error,
        force_error=force_error,
        torque_error=torque_error,
        returns=returns,
        facets=len(facets),
        ranks=dict(ranks),
        max_columns=peak,
        worst_residual=worst,
        unresolved=len(incomplete),
        examples=incomplete[:4],
    )


def count_entries(data, pos, width=20):
    return 8 + struct.unpack_from("=Q", data, pos)[0] * width


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    print(json.dumps(audit(parser.parse_args().package), indent=2))
