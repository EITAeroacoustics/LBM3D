"""Subsonic rigid-wall FW-H in uniform flow, emission-time quadrature."""

from collections import deque
from time import perf_counter
import numpy as np
from .motion import RigidPose
from .job import window
from .replay import require


def check_sweep(motion, mesh, obs, c, stream, *, direct=False):
    # Conservative cylinder bounds the swept solid, including between frames.
    axis = np.asarray(motion["rotation_axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    transverse = np.linalg.norm(np.cross(stream, axis))
    if direct:
        require(
            transverse <= 32 * np.finfo(float).eps * np.linalg.norm(stream),
            "direct rotor spectrum requires axial reference.velocity; "
            "omit frequency.bins for inclined time-domain integration",
        )
    origin = np.array(motion["rotation_origin"])
    points = mesh["coordinates"] - origin
    z = points @ axis
    lower, upper = z.min(), z.max()
    radius = np.linalg.norm(np.cross(axis, points), axis=1).max()
    # Over a revolution the outer tip moves opposite to the crossflow once.
    # The same bound holds for both signs of v, hence 0 < dt_rec/dt_emit < 2.
    tip = abs(motion["angular_velocity"]) * radius
    mach = np.hypot(stream @ axis, tip + transverse) / c
    require(
        mach < 1,
        f"relative blade tip Mach must be < 1 (maximum={mach:.17g}, "
        f"radius={radius:.9g}, transverse speed={transverse:.9g}). "
        "Check shaft origin, speed units, radius and tunnel flow.",
    )
    for key, point in obs.items():
        v = point - origin
        axial = v @ axis
        require(
            axial < lower
            or axial > upper
            or np.linalg.norm(np.cross(axis, v)) > radius,
            f"observer {key} inside bounding cylinder of rotor sweep. Move the receiver outside the swept cylinder."
            + (f" ({obs.location(key)})" if hasattr(obs, "location") else ""),
        )


def panels(frame, names, stream, workspace=None):
    # Only the current emission uses these arrays. The arrival histories own
    # separate time and pressure vectors, never views of this workspace.
    if workspace is None:
        n = sum(len(frame.surfaces[name]["geometry"]["area"]) for name in names)
        workspace = np.empty((n, 3)), np.empty((n, 3)), np.empty(n), np.empty((n, 3))
    x, v, q, load = workspace
    poses = {}
    start = 0
    for name in names:
        s = frame.surfaces[name]
        region = s["attributes"]["region_id"]
        if region not in poses:
            poses[region] = RigidPose.at(frame.motions[region], frame.time)
        pose = poses[region]
        g = s["geometry"]
        part = slice(start, start + len(g["area"]))
        x[part], v[part] = pose.transform(g["centroid"])
        area = pose.rotate(g["normal"]) * g["area"][:, None] / (4 * np.pi)
        q[part] = frame.metadata["reference_density"] * np.sum(
            (v[part] - stream) * area, axis=1
        )
        np.multiply(
            frame.fields[name]["pressure_fluctuation"][:, None], area, out=load[part]
        )
        start = part.stop
    return workspace


def deposit(history, trace):
    # Four nonuniform arrival nodes. Own [node 1,node 2) exactly once.
    t, a, b = zip(*history)
    start = np.maximum(np.ceil(t[1]).astype(np.int64), 0)
    for j in (0, 1):
        slot = start + j
        valid = (slot < t[2]) & (slot < trace.shape[1])
        if not valid.any():
            continue
        indices = slot[valid]
        lo, hi = indices.min(), indices.max() + 1
        for i in range(4):
            weight = np.ones(len(slot))
            for k in range(4):
                if i != k:
                    weight *= (slot - t[k]) / (t[i] - t[k])
            for out, values in zip(trace, (a, b)):
                out[lo:hi] += np.bincount(indices - lo, (weight * values[i])[valid])


def propagation(rvec, mach):
    # Distorted distance, its gradient, travel length and travel-length gradient.
    if not mach.any():
        r = np.linalg.norm(rvec, axis=1)
        require(np.all(r > 0), "observer on rotor")
        h = rvec / r[:, None]
        return r, h, r, h
    beta2 = 1 - mach @ mach
    proj = rvec @ mach
    r2 = np.sum(rvec * rvec, axis=1)
    star = np.sqrt(proj**2 + beta2 * r2)
    require(np.all(star > 0), "observer on rotor")
    g = (beta2 * rvec + proj[:, None] * mach) / star[:, None]
    length = (star - proj) / beta2
    down = proj > 0
    length[down] = r2[down] / (star[down] + proj[down])
    h = (rvec - length[:, None] * mach) / star[:, None]
    return star, g, length, h


def integrate_walls(
    clock,
    names,
    obs,
    order,
    omega,
    first,
    dt,
    stream,
    *,
    split=False,
    individual=None,
    worker=None,
):
    count = first.metadata["committed_count"]
    c = first.metadata["sound_speed"]
    mach = stream / c
    # Keep disjoint panel slices only when those single-wall results were requested.
    cuts = [slice(None)]
    if split:
        sizes = [len(first.surfaces[n]["geometry"]["area"]) for n in names]
        offsets = np.cumsum([0, *sizes])
        cuts = [slice(i, j) for i, j in zip(offsets, offsets[1:])]
    shape = (len(cuts), len(obs))
    traces = np.zeros((*shape, 2, count + 3))
    histories = [[deque(maxlen=4) for _ in obs] for _ in cuts]
    spectrum = np.zeros((*shape, len(omega)), complex)
    origin = None
    local_bounds = [[0, 0] for _ in obs]
    stop = count + 3
    early = late = None
    begin = 0
    workspace = None
    while group := (yield):
        for f in group:
            before = perf_counter()
            workspace = panels(f, names, stream, workspace)
            x, v, q, effective = workspace
            clock["motion_s"] += perf_counter() - before
            if origin is None:
                origin = (
                    max(propagation(y - x, mach)[2].max() for y in obs.values()) / c
                )
            # Convected derivative of thickness and negative divergence of loading.
            effective -= q[:, None] * stream
            for j, y in enumerate(obs.values()):
                before = perf_counter()
                if worker is None:
                    star, g, length, h = propagation(y - x, mach)
                    d = 1 - np.sum(v * h, axis=1) / c
                    a = (q + np.sum(effective * h, axis=1) / c) / star
                    b = np.sum(effective * g, axis=1) / (star * star)
                else:
                    length, d, a, b = worker.rotor(y - x, mach, v, q, effective, c)
                clock["propagation_s"] += perf_counter() - before
                require(np.all(d > 0), "nonmonotone rotor arrival time")
                # dt_receiver = D dt_emission cancels the retarded Jacobian.
                for k, w in enumerate(omega):
                    values = (1j * w * a + b) * np.exp(-1j * w * (f.time + length / c))
                    for i, section in enumerate(cuts):
                        spectrum[i, j, k] += np.sum(values[section])
                t = f.row + (length / c - origin) / dt
                if f.row == 1:
                    value = int(np.ceil(t.max()))
                    local_bounds[j][0] = value
                    if early is None or value > begin:
                        early = j
                    begin = max(begin, value)
                if f.row == count - 2:
                    value = int(np.ceil(t.min()))
                    local_bounds[j][1] = value
                    if late is None or value < stop:
                        late = j
                    stop = min(stop, value)
                far, near = a / d, b / d
                for i, section in enumerate(cuts):
                    hist = histories[i][j]
                    if hist:
                        span = t[section] - hist[-1][0]
                        require(
                            np.all((span > 0) & (span <= 2)),
                            "invalid subsonic arrival interval",
                        )
                    hist.append((t[section], far[section], near[section]))
                    if len(hist) == 4:
                        deposit(hist, traces[i, j])
    width = order // 2
    check_interval(count, begin, stop, width, obs, early, late)
    if individual is not None:
        for key, (lo, hi) in zip(obs, local_bounds):
            individual[key] = window(first.time + origin, dt, lo + width, hi - width)
    idx = np.arange(begin + width, stop - width)
    coeff = (
        np.array([-1, 0, 1]) / (2 * dt)
        if order == 2
        else np.array([1, -8, 0, 8, -1]) / (12 * dt)
    )
    pressure = traces[:, :, 1, idx] + sum(
        v * traces[:, :, 0, idx + i - width] for i, v in enumerate(coeff)
    )
    require(
        np.isfinite(pressure).all() and np.isfinite(spectrum).all(),
        "nonfinite rotor pressure",
    )
    if not split:
        pressure, spectrum = pressure[0], spectrum[0]
    return (
        first.time + origin + dt * idx,
        pressure,
        omega / (2 * np.pi),
        2 * spectrum / count,
    )


def check_interval(count, begin, stop, width, obs, early, late):
    if count < 4 or begin + 2 * width >= stop:
        keys = list(obs)
        raise ValueError(
            f"no common rotating reception interval: observers {keys[early or 0]}, {keys[late or 0]}; short by {max(4 - count, begin + 2 * width - stop + 1)} samples at current bounds. Extend the recording or split distant observers into separate jobs."
        )


def reception_bounds(
    first, second, penultimate, names, obs, stream, dt, order, individual=None
):
    """Evaluate only the arrival bounds used by the rotating time-domain stencil."""
    count = first.metadata["committed_count"]
    c = first.metadata["sound_speed"]
    mach = stream / c

    def positions(frame):
        points = []
        for name in names:
            s = frame.surfaces[name]
            pose = RigidPose.at(frame.motions[s["attributes"]["region_id"]], frame.time)
            points.append(pose.transform(s["geometry"]["centroid"])[0])
        return np.concatenate(points)

    x = positions(first)
    origin = max(propagation(y - x, mach)[2].max() for y in obs.values()) / c
    local_bounds = [[0, 0] for _ in obs]
    begin, stop = 0, count + 3
    early = late = None
    for frame in (second, penultimate):
        x = positions(frame)
        for j, y in enumerate(obs.values()):
            t = frame.row + (propagation(y - x, mach)[2] / c - origin) / dt
            if frame.row == 1:
                value = int(np.ceil(t.max()))
                local_bounds[j][0] = value
                if early is None or value > begin:
                    early = j
                begin = max(begin, value)
            if frame.row == count - 2:
                value = int(np.ceil(t.min()))
                local_bounds[j][1] = value
                if late is None or value < stop:
                    late = j
                stop = min(stop, value)
    width = order // 2
    check_interval(count, begin, stop, width, obs, early, late)
    if individual is not None:
        for key, (lo, hi) in zip(obs, local_bounds):
            individual[key] = window(first.time + origin, dt, lo + width, hi - width)
    return origin, begin + width, stop - width
