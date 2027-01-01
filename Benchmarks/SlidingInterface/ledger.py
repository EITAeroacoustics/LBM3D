"""Independent FP64 cut-link replay, in lattice units, for rotation about x.

The ledger measures the change relative to ordinary streaming. One row per
receiving fluid cell, one packet per outgoing unit-volume cut link. The two
sides share one correction. No regular streaming, interpolation or AA storage
layout is assumed here.
"""

import math

import numpy as np

from . import frame


C = np.asarray(frame.DIRECTIONS, dtype=float)
W = np.asarray(frame.WEIGHTS)
OPPOSITE = np.array([frame.DIRECTIONS.index(tuple(-c)) for c in C])


def _rotate(v, phase):
    x, y, z = v.T
    cs, sn = np.cos(phase), np.sin(phase)
    return np.column_stack((x, cs * y - sn * z, sn * y + cs * z))


def _j(v):
    return np.column_stack((np.zeros(len(v)), -v[:, 2], v[:, 1]))


def _column(r, phase, omega, direction):
    """Linear coefficient of one population at the next pre-collision time."""
    w = omega[:, None]
    transverse = r.copy()
    transverse[:, 0] = 0
    h = C[direction] + 0.5 * w * w * transverse
    v = (h - w * _j(h)) / (1 + w * w) + w * _j(r)
    v[:, 0] = h[:, 0]
    position, velocity = _rotate(r, phase), _rotate(v, phase)
    return np.column_stack(
        (np.ones(len(r)), velocity, np.cross(position, velocity)[:, 0])
    )


def _positive(f):
    if not np.isfinite(f).all() or np.min(f) <= 0:
        raise ValueError("nonpositive or nonfinite physical population")


def correct(r, phase, omega, cell, q, sent, predicted):
    """Return all 19 physical arrivals. phase is the old angle per cell.

    q points from the receiver a to the virtual point b=a+c_q in that
    receiver's own frame. sent=f*_q(a), predicted includes ordinary arrivals
    and the predicted missing channel opposite(q) at a. No inputs are mutated.
    """
    if (
        not len(cell)
        or not np.array_equal(np.unique(cell), np.arange(len(r)))
        or len(np.unique(19 * cell + q)) != len(cell)
    ):
        raise ValueError("expected distinct cut links covering every target")
    _positive(predicted)
    _positive(sent)
    phi = phase + omega
    incoming = OPPOSITE[q]
    new = _column(r[cell], phi[cell], omega[cell], incoming)
    old = _column(r[cell] + C[q], phi[cell], omega[cell], q)
    f = predicted.copy()
    delta = new.T @ f[cell, incoming] - old.T @ sent
    dm = -delta[0] * W[incoming] / W[incoming].sum()
    f[cell, incoming] += dm
    _positive(f)
    # Reprice the momentum and torque carried by the mass correction.
    need = -delta - new.T @ dm
    force, torque = need[1:4], need[4]
    positions = _rotate(r, phi)
    center = positions.mean(axis=0)
    tangents = _j(positions - center)
    inertia = np.mean(np.sum(tangents**2, axis=1))
    if not np.isfinite(inertia) or inertia <= 0:
        raise ValueError("degenerate transverse moment arm")
    twist = (torque - np.cross(center, force)[0]) / inertia
    kick = (force + twist * tangents) / len(r)
    # A zero-mass increment converts to raw relative momentum via I+omega*J.
    local = _rotate(kick, -phi)
    f += 3 * W * ((local + omega[:, None] * _j(local)) @ C.T)
    _positive(f)
    return f


def _totals(r, phi, omega, f):
    """Recover the entire pre-collision state without using the ledger columns."""
    result = []
    for point, angle, spin, row in zip(r, phi, omega, f, strict=True):
        rho = math.fsum(row)
        u = frame._recover(rho, frame._momentum(row), point, spin, post=False)
        px, py, pz = rho * np.asarray(frame.absolute(u, point, angle, spin))
        _, y, z = frame.absolute(point, point, angle, 0.0)
        result.append((rho, px, py, pz, y * pz - z * py))
    return np.array([math.fsum(component) for component in zip(*result)])


def audit(r, phase, omega, cell, q, sent, predicted):
    """Report signed defects in mass, inertial px,py,pz and axial momentum arm."""
    f = correct(r, phase, omega, cell, q, sent, predicted)
    phi = phase + omega
    # Ordinary arrivals plus the removed packets at their virtual destinations.
    regular = predicted.copy()
    regular[cell, OPPOSITE[q]] = 0
    removed = np.zeros((len(q), 19))
    removed[np.arange(len(q)), q] = sent
    reference = _totals(r, phi, omega, regular) + _totals(
        r[cell] + C[q], phi[cell], omega[cell], removed
    )
    scale = np.full(5, math.fsum(sent))
    scale[-1] *= np.linalg.norm(r[:, 1:], axis=1).max()
    stored = (f - W).astype(np.float32).astype(float) + W
    _positive(stored)
    result = {}
    for key, state in (("raw", predicted), ("corrected", f), ("stored", stored)):
        residual = (_totals(r, phi, omega, state) - reference) / scale
        result[key] = residual.tolist()
        result[key + "_min"] = float(state.min())
    result["max_correction"] = float(np.max(np.abs(f - predicted)))
    result["max_storage_error"] = float(np.max(np.abs(f - stored)))
    return result
