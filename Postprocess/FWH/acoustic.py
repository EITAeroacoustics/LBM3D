"""Fixed and rotating surface 3-D pressure integration from a V2 XDMF entry."""

import argparse
import csv
import json
import hashlib
import math
import os
import signal
import sys
import tempfile
import xml.etree.ElementTree as ET
from contextlib import closing, ExitStack, suppress
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from collections import deque, Counter
from itertools import islice, chain
from pathlib import Path
import numpy as np
from . import job
from .replay import read_frames, read_timeline, require


def controls(path):
    return job.parse(path, job.available(), {})[0]


def ray(x, c, m, area):
    squared = m @ m
    beta = 1 - squared
    projection = x @ m
    r = (projection + np.sqrt(projection**2 + beta * np.sum(x * x, axis=1))) / beta
    require(np.all(r > 0), "observer on source")
    h = m + x / r[:, None]
    radial = h @ m
    factor = 1 / (1 - radial)
    a = area * factor**2 / (4 * np.pi * r)
    return r / c, h, a, (radial - squared) * factor


def fan_indices(g):
    ids = g["connectivity"].ravel()
    i = 0
    while i < len(ids):
        count = int(ids[i + 1])
        for j in range(2, count):
            yield ids[i + 2], ids[i + j + 1], ids[i + j + 2]
        i += count + 2


def outside(x, g, *, cache=None):
    # One cache per fixed surface. Only observers inside its bounds need fans.
    if cache is None:
        cache = {}
    points = g["coordinates"]
    if "bounds" not in cache:
        cache["bounds"] = points.min(axis=0), points.max(axis=0)
    lower, upper = cache["bounds"]
    require(np.any(lower < upper), "degenerate surface")
    if np.any((x < lower) | (x > upper)):
        return
    if "fans" not in cache:
        cache["fans"] = np.fromiter(fan_indices(g), dtype=(np.int64, 3))
    fans = cache["fans"]
    # Preserve the original oriented sum order, including for concave walls.
    angles = np.empty(len(fans))
    for start in range(0, len(fans), 4096):
        part = slice(start, start + 4096)
        v = points[fans[part]] - x
        length = np.linalg.norm(v, axis=2)
        require(np.all(length > 0), "observer at vertex")
        a, b, d = (v / length[:, :, None]).transpose(1, 0, 2)
        num = np.sum(a * np.cross(b, d), axis=1)
        den = 1 + np.sum(a * b + b * d + d * a, axis=1)
        require(
            not np.any((abs(num) < 1e-14) & (den <= 0)),
            "observer inside/on surface. Move the receiver outside the closed surface.",
        )
        angles[part] = np.arctan2(num, den)
    require(
        abs(angles.sum()) < 1e-6,
        "observer inside/on surface. Move the receiver outside the closed surface.",
    )


def triangle_batches(g):
    """Bound scratch storage for polygon fans, including non-quad solid walls."""
    indices = fan_indices(g)
    while batch := list(islice(indices, 4096)):
        yield g["coordinates"][batch]


def distance2(triangles, x):
    """Minimum squared distance to triangle interiors, edges or vertices."""

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm2 = dot(normal, normal)
    inside = norm2 > 0
    best = np.inf
    for p, q in ((a, b), (b, c), (c, a)):
        edge = q - p
        delta = x - p
        inside &= dot(np.cross(edge, delta), normal) >= 0
        size = dot(edge, edge)
        t = np.divide(dot(delta, edge), size, out=np.zeros_like(size), where=size > 0)
        diff = delta - np.clip(t, 0.0, 1.0)[:, None] * edge
        best = min(best, dot(diff, diff).min())
    if inside.any():
        height = dot(x - a, normal)[inside]
        best = min(best, (height**2 / norm2[inside]).min())
    return best


def observer_distances(first, names, obs, record):
    from .motion import RigidPose

    # Compare in the material frame of each selected surface at first emission.
    # The rotating sweep exclusion check is a separate full-revolution test.
    nearest = {tuple(x): (math.inf, None) for x in obs.values()}
    for name in names:
        s = first.surfaces[name]
        pose = RigidPose.at(first.motions[s["attributes"]["region_id"]], first.time)
        local = {
            x: pose.origin + (np.asarray(x) - pose.origin) @ pose.rotation
            for x in nearest
        }
        for triangles in triangle_batches(s["geometry"]):
            # The distance to each triangle's box is a lower bound. Any
            # actual vertex supplies an upper bound even in the first batch.
            boxes = len(triangles) >= 256
            if boxes:
                lo, hi = triangles.min(axis=1), triangles.max(axis=1)
                lower, upper = lo.min(axis=0), hi.max(axis=0)
            else:
                lower, upper = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
            for x, y in local.items():
                delta = np.maximum(np.maximum(lower - y, y - upper), 0.0)
                if delta @ delta >= nearest[x][0]:
                    continue
                candidates = triangles
                if boxes:
                    v = triangles[:, 0] - y
                    bound = min(nearest[x][0], np.einsum("ij,ij->i", v, v).min())
                    delta = np.maximum(np.maximum(lo - y, y - hi), 0.0)
                    # Only prune strict separation, allowing for roundoff.
                    keep = np.einsum("ij,ij->i", delta, delta) <= bound * (
                        1 + 16 * np.finfo(float).eps
                    )
                    if not keep.any():
                        continue
                    if not keep.all():
                        candidates = triangles[keep]
                d = distance2(candidates, y)
                if d < nearest[x][0]:
                    nearest[x] = (d, name)
    for key, x in obs.items():
        d, name = nearest[tuple(x)]
        require(math.isfinite(d), f"observer {key}: invalid distance")
        record["observers"][key].update(
            nearest_surface=name, first_frame_distance=math.sqrt(d)
        )
    record["distance_at_emission"] = float(first.time)


def window_tables(record, estimates, union, joint):
    result = {}
    for label, names in estimates.items():
        key = tuple(union if joint else names)
        if key not in result:
            group = f"group_{len(result) + 1}"
            table = {}
            result[key] = group, table
            record["observer_windows"][group] = table
        record["window_groups"][label] = result[key][0]
    record["workers_effective"] = min(record["workers_requested"], len(result))
    record["joint_window"] = joint
    return {key: table for key, (_, table) in result.items()}


def stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class InputPair:
    """Bind all passes to the same local files, including the final publish check."""

    def __init__(self):
        self.files = {}
        self.record = {}

    def identify(self, source, archive):
        current = {
            Path(source.name).absolute(): stamp(os.fstat(source.fileno())),
            Path(archive.filename).absolute(): stamp(
                os.fstat(archive.id.get_vfd_handle())
            ),
        }
        if self.files:
            require(self.files == current, f"input changed: {source.name}")
        else:
            self.files = current
        self.verify()

    def bind(self, source, archive, times, base_step):
        self.identify(source, archive)
        self.base_step = base_step
        require(len(times) >= 2, "insufficient frames")
        self.last = float(times[-1])

    def verify(self):
        for path, version in self.files.items():
            require(stamp(path.stat()) == version, f"input changed: {path}")

    def interval(self, first, second):
        if self.base_step is not None:
            dt = self.base_step * first.metadata["interval_steps"]
        else:
            # Keep the frozen short-window arithmetic only when the first
            # difference also reproduces the full span to roundoff.
            span = self.last - first.time
            steps = first.metadata["committed_count"] - 1
            dt = second.time - first.time
            if abs(span - steps * dt) > 8 * math.ulp(span):
                dt = span / steps
                # At a late start, subtracting two large times can amplify
                # phase error. Only use a zero epoch if the file supports it.
                stride = first.metadata["interval_steps"]
                last_step = first.step + steps * stride
                # Dividing a rounded timestamp by its step can land one
                # float away from the tick that generated the timestamps.
                estimate = self.last / last_step
                for tick in (
                    estimate,
                    math.nextafter(estimate, 0.0),
                    math.nextafter(estimate, math.inf),
                ):
                    if (
                        tick > 0
                        and first.step * tick == first.time
                        and second.step * tick == second.time
                        and last_step * tick == self.last
                    ):
                        dt = tick * stride
                        break
        require(math.isfinite(dt) and dt > 0, "invalid sampling interval")
        return dt


def uniform(frames, origin, dt):
    for frame in frames:
        elapsed = frame.row * dt
        tolerance = 16 * max(math.ulp(v) for v in (frame.time, origin, elapsed))
        require(
            tolerance < dt / 2 and abs(frame.time - origin - elapsed) <= tolerance,
            f"row {frame.row}: nonuniform sampling or insufficient time precision",
        )
        yield frame


def check_geometry(first, names, obs, stream, bins, *, checked=None):
    c = first.metadata["sound_speed"]
    for name in names:
        require(name in first.surfaces, f"unknown surface {name}")
    surfaces = [first.surfaces[n] for n in names]
    solid = surfaces[0]["attributes"]["surface_type"] == "solid"
    require(
        len(names) == 1
        or all(s["attributes"]["surface_type"] == "solid" for s in surfaces),
        "use one envelope or a group of solid surfaces per estimate. Put each envelope in a separate estimate",
    )
    rotating = False
    for surface, s in zip(names, surfaces):
        motion = first.motions[s["attributes"]["region_id"]]
        if checked is not None and surface in checked:
            rotating |= motion["motion_type"] != "fixed"
            continue
        if motion["motion_type"] == "fixed":
            cache = {}
            for key, x in obs.items():
                try:
                    outside(x, s["geometry"], cache=cache)
                except ValueError as exc:
                    raise ValueError(
                        f"surface {surface}, observer {key}: {exc}"
                        + (
                            f" ({obs.location(key)})"
                            if hasattr(obs, "location")
                            else ""
                        )
                    ) from exc
        else:
            from .rotating import check_sweep

            require(solid, "rotating permeable surfaces unsupported")
            try:
                check_sweep(
                    motion, s["geometry"], obs, c, stream, direct=bool(bins.size)
                )
            except ValueError as exc:
                raise ValueError(f"surface {surface}: {exc}") from exc
            rotating = True
        if checked is not None:
            checked.add(surface)
    return surfaces, solid, rotating


def fixed_bounds(rays, count, order, dt, obs, first_time, individual):
    start = min(t.min() for t, *_ in rays)
    width = order // 2
    end = count - width
    begin = width + int(np.ceil((max(t.max() for t, *_ in rays) - start) / dt))
    if begin >= end:
        limits = list(zip(obs, rays))
        near = min(limits, key=lambda item: item[1][0].min())[0]
        far = max(limits, key=lambda item: item[1][0].max())[0]
        raise ValueError(
            f"no common reception interval: observers {near}, {far}; missing {begin - end + 1} frames. Extend the recording or split distant observers."
        )
    if individual is not None:
        for key, (t, *_) in zip(obs, rays):
            lo = width + int(np.ceil((t.max() - start) / dt))
            hi = end + int(np.floor((t.min() - start) / dt))
            individual[key] = job.window(first_time + start, dt, lo, hi)
    return start, begin, end


def integrate(
    first,
    dt,
    names,
    obs,
    stream,
    order,
    bins,
    clock,
    *,
    split=False,
    individual=None,
    checked_geometry=None,
    worker=None,
):
    start_time = perf_counter()
    meta = first.metadata
    c = meta["sound_speed"]
    rho = meta["reference_density"]
    m = -stream / c
    require(m @ m < 1, "subsonic flow required")
    count = meta["committed_count"]
    require(
        np.all((bins > 0) & (bins <= (count - 1) // 2)),
        "positive DFT bins below Nyquist required",
    )
    omega = 2 * np.pi * bins / (dt * count)
    surfaces, solid, rotating = checked_geometry or check_geometry(
        first, names, obs, stream, bins
    )
    if rotating:
        from .rotating import integrate_walls

        clock["geometry_s"] += perf_counter() - start_time
        return (
            yield from integrate_walls(
                clock,
                names,
                obs,
                order,
                omega,
                first,
                dt,
                stream,
                split=split,
                individual=individual,
                worker=worker,
            )
        )

    def geometry(k):
        if len(surfaces) == 1:
            return surfaces[0]["geometry"][k]
        return np.concatenate([s["geometry"][k] for s in surfaces])

    n = geometry("normal")
    points = geometry("centroid")
    areas = geometry("area")
    ray_start = perf_counter()
    clock["geometry_s"] += ray_start - start_time
    rays = [ray(x - points, c, m, areas) for x in obs.values()]
    del points, areas
    start_time = perf_counter()
    clock["propagation_s"] += start_time - ray_start
    start, begin, end = fixed_bounds(
        rays, count, order, dt, obs, first.time, individual
    )
    width = order // 2
    if worker is not None:
        worker.fixed(rays, c, m, start, dt, end)
        if not len(bins):
            rays = ()
    else:
        trace = np.zeros((len(obs), end))
        # The accepted window bounds each offset below count. Account for
        # adding the emission row and the second interpolation slot as well.
        dtype = np.int32 if count <= np.iinfo(np.int32).max // 2 else np.int64
        delays = []
        for tau, *_ in rays:
            fraction = (tau - start) / dt
            index = fraction.astype(dtype)
            fraction -= index
            delays.append((index, fraction, int(index.max())))
    spectrum = np.zeros((len(obs), len(bins)), complex)
    history = deque(maxlen=order + 1)
    background_flux = None if solid else rho * (n @ stream)
    coeff = (
        np.array([-1, 0, 1]) / (2 * dt)
        if order == 2
        else np.array([1, -8, 0, 8, -1]) / (12 * dt)
    )
    clock["geometry_s"] += perf_counter() - start_time
    while batch := (yield):
        for frame in batch:
            row = frame.row

            def field(k):
                if len(names) == 1:
                    return frame.fields[names[0]][k]
                return np.concatenate([frame.fields[name][k] for name in names])

            # Reuse the expired source slot only after all observers consumed it.
            if len(history) == history.maxlen:
                q, force = history.popleft()
            else:
                q, force = np.zeros(len(n)), np.empty_like(n)
            np.multiply(field("pressure_fluctuation")[:, None], n, out=force)
            if not solid:
                u = field("velocity")
                flux = field("density") * np.sum(u * n, axis=1)
                np.subtract(flux, background_flux, out=q)
                force += flux[:, None] * (u - stream)
            history.append((q, force))
            ready = len(history) == order + 1
            if ready:
                dq = q if solid else sum(coef * z[0] for coef, z in zip(coeff, history))
                df = sum(coef * z[1] for coef, z in zip(coeff, history))
                qc, fc = history[width]
                if worker is not None:
                    worker.add(row - width, dq, df, qc, fc)
                else:
                    projection = fc @ m
            if len(bins):
                direct = force @ m
            for j, (tau, h, a, k) in enumerate(rays):
                if len(bins):
                    radial = np.sum(force * h, axis=1)
                    far = a * (q + radial / c)
                    near = a / (tau * c) * (c * k * q + (1 + k) * radial - direct)
                    for i, w in enumerate(omega):
                        spectrum[j, i] += np.sum(
                            (1j * w * far + near) * np.exp(-1j * w * (tau + frame.time))
                        )
                if ready and worker is None:
                    # Only the far term uses the derivative. Keep the same
                    # two ordered scatter passes for repeated receiver slots.
                    p = a * (dq + np.sum(df * h, axis=1) / c)
                    p += (
                        a
                        / (tau * c)
                        * (c * k * qc + (1 + k) * np.sum(fc * h, axis=1) - projection)
                    )
                    index, frac, maximum = delays[j]
                    slot = row - width + index
                    for dest, weights in ((slot, p * (1 - frac)), (slot + 1, p * frac)):
                        if row - width + maximum + 1 < end:
                            np.add.at(trace[j], dest, weights)
                        else:
                            keep = dest < end
                            np.add.at(trace[j], dest[keep], weights[keep])
    if worker is not None:
        trace = worker.trace()
    require(
        np.isfinite(trace).all() and np.isfinite(spectrum).all(), "nonfinite pressure"
    )
    return (
        first.time + start + dt * np.arange(begin, end),
        trace[:, begin:end],
        omega / (2 * np.pi),
        2 * spectrum / count,
    )


def solve(path, *, block_frames=None):
    pair = InputPair()
    yield from checked_results(
        job.plan(path, pair, job.available(), block_frames=block_frames), pair
    )


def checked_results(options, pair):
    with closing(estimates_from(options, pair)) as results:
        while True:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = next(results, None)
            if result is None:
                break
            pair.verify()
            pair.record["field_payload_checked"] = True
            label, _, (times, _, _, _) = result
            require(
                len(times) > 0 and np.isfinite(times).all(),
                f"{label}: invalid reception times",
            )
            pair.record["windows"][label] = dict(
                first=float(times[0]), last=float(times[-1]), samples=len(times)
            )
            yield result
    pair.verify()


def advance(item):
    """One task per independent window. Never send a frame reader to a worker."""
    (label, state), batch = item
    start = perf_counter()
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            state.send(batch)
    except StopIteration as done:
        require(batch == [] and done.value is not None, "incomplete integration")
        return perf_counter() - start, done.value
    except (ValueError, ArithmeticError, KeyError) as exc:
        raise ValueError(f"estimate {label}: {exc}") from exc
    return perf_counter() - start, None


def check_config(settings, pair):
    entry, estimates, obs, stream, order, _, bins = settings
    with closing(
        read_timeline(entry, on_open=pair.bind, identify=pair.identify)
    ) as frames:
        first, second = next(frames), next(frames)
        dt = pair.interval(first, second)
        penultimate = last = first
        for frame in uniform(chain((first, second), frames), first.time, dt):
            penultimate, last = last, frame
    pair.verify()
    count = first.metadata["committed_count"]
    pair.record.update(
        sample_interval=dt,
        first_emission=first.time,
        last_emission=last.time,
        field_payload_checked=False,
    )
    job.frequencies(pair.record, bins, dt, count, estimated=False)
    union, joint = job.grouping(estimates)
    observer_distances(first, union, obs, pair.record)
    joint = joint and all(
        first.motions[first.surfaces[n]["attributes"]["region_id"]]["motion_type"]
        == "uniform_rotation"
        for n in union
    )
    tables = window_tables(pair.record, estimates, union, joint)
    windows = {}
    checked = set()
    for label, names in estimates.items():
        key = tuple(union if joint else names)
        if key not in windows:
            surfaces, _, moving = check_geometry(
                first, key, obs, stream, bins, checked=checked
            )
            if moving:
                from .rotating import reception_bounds

                origin, begin, end = reception_bounds(
                    first, second, penultimate, key, obs, stream, dt, order, tables[key]
                )
            else:
                c = first.metadata["sound_speed"]
                points = np.concatenate([s["geometry"]["centroid"] for s in surfaces])
                areas = np.concatenate([s["geometry"]["area"] for s in surfaces])
                # Only the extrema are needed. Release each observer's
                # propagation vectors before constructing the next one.
                bounds = []
                for y in obs.values():
                    delay = ray(y - points, c, -stream / c, areas)[0]
                    bounds.append((np.array([delay.min(), delay.max()]),))
                origin, begin, end = fixed_bounds(
                    bounds, count, order, dt, obs, first.time, tables[key]
                )
            start = first.time + origin
            require(
                math.isfinite(start + dt * (end - 1)),
                f"{label}: invalid reception times",
            )
            windows[key] = dict(
                first=float(start + dt * begin),
                last=float(start + dt * (end - 1)),
                samples=end - begin,
            )
        pair.record["windows"][label] = windows[key]
    pair.verify()


def estimates_from(settings, pair):
    entry, estimates, obs, stream, order, block, bins = settings
    union, joint = job.grouping(estimates)
    pair.verify()
    labels = {}
    for name, names in estimates.items():
        labels.setdefault(tuple(names), name)
    metrics = dict(decoded_frames=0, batches=0, read_validate_s=0.0, integration_s=0.0)
    pair.record["performance"] = metrics
    with ExitStack() as stack:
        frames = stack.enter_context(
            closing(
                read_frames(
                    entry, on_open=pair.bind, identify=pair.identify, timing=metrics
                )
            )
        )
        try:
            start = perf_counter()
            first, second = next(frames), next(frames)
            dt = pair.interval(first, second)
            setup_start = perf_counter()
            metrics["read_validate_s"] += setup_start - start
            pair.record.update(
                sample_interval=dt,
                first_emission=first.time,
                last_emission=pair.last,
                integrity=first.integrity,
            )
            job.frequencies(
                pair.record,
                bins,
                dt,
                first.metadata["committed_count"],
                estimated=False,
            )
            observer_distances(first, union, obs, pair.record)
            source = uniform(chain((first, second), frames), first.time, dt)
            joint = joint and all(
                first.motions[first.surfaces[n]["attributes"]["region_id"]][
                    "motion_type"
                ]
                == "uniform_rotation"
                for n in union
            )
            if joint:
                labels = {tuple(union): "joint"}
            tables = window_tables(pair.record, estimates, union, joint)
            states = []
            clocks = []
            # All window processes coexist until the final batch, even with
            # one dispatch thread. Reserve before priming any integrator.
            devices = {}
            # Validate each surface once on the reader thread, before
            # workers start. The observers, flow and frequency mode are fixed.
            checked = set()
            for group, label in labels.items():
                try:
                    geometry = check_geometry(
                        first, group, obs, stream, bins, checked=checked
                    )
                except ValueError as exc:
                    raise ValueError(f"estimate {label}: {exc}") from exc
                clock = dict(
                    geometry_s=0.0, propagation_s=0.0, motion_s=0.0, worker_s=0.0
                )
                clocks.append(clock)
                worker = None
                if "amrex" in pair.record:
                    from .native import Worker

                    info = pair.record["amrex"]
                    worker = stack.enter_context(
                        Worker(info["executable"], devices, pair.native_windows[group])
                    )
                    info["backend"] = worker.backend
                state = integrate(
                    first,
                    dt,
                    group,
                    obs,
                    stream,
                    order,
                    bins,
                    clock,
                    split=joint,
                    individual=tables[group],
                    checked_geometry=geometry,
                    worker=worker,
                )
                states.append((label, stack.enter_context(closing(state))))
            workers = pair.record["workers_effective"]
            metrics.update(
                workers=workers,
                independent_windows=len(states),
                joint=joint,
                tasks=clocks,
            )
            dispatch = map
            if workers > 1:
                dispatch = stack.enter_context(
                    ThreadPoolExecutor(max_workers=workers)
                ).map
            metrics["setup_s"] = perf_counter() - setup_start
            # Prime once, then rendezvous after each bounded, read-only batch.
            batch = None
            while True:
                start = perf_counter()
                replies = list(dispatch(advance, ((state, batch) for state in states)))
                for clock, (seconds, _) in zip(clocks, replies):
                    clock["worker_s"] += seconds
                metrics["integration_s"] += perf_counter() - start
                if batch == []:
                    break
                start = perf_counter()
                batch = list(islice(source, block))
                metrics["read_validate_s"] += perf_counter() - start
                metrics["decoded_frames"] += len(batch)
                metrics["batches"] += int(bool(batch))
        except StopIteration as exc:
            raise ValueError(f"{entry}: insufficient frames") from exc
        except (ValueError, KeyError, ArithmeticError, ET.ParseError) as exc:
            raise ValueError(
                f"{entry}: replay/integration surfaces {union}: {exc}"
            ) from exc
    metrics["field_bytes"] = (
        40 * sum(pair.record["surface_panels"].values()) * metrics["decoded_frames"]
    )
    results = {group: result for group, (_, result) in zip(labels, replies)}
    del replies
    if joint:
        t, pressures, frequencies, spectra = results[tuple(union)]
        index = {n: i for i, n in enumerate(union)}
    uses = Counter(tuple(g) for g in estimates.values())
    for label, group in estimates.items():
        if joint:
            indices = [index[n] for n in sorted(group)]
            pressure = sum(pressures[i] for i in indices)
            spectrum = sum(spectra[i] for i in indices)
            require(
                np.isfinite(pressure).all() and np.isfinite(spectrum).all(),
                "nonfinite joint pressure",
            )
            yield label, list(obs), (t, pressure, frequencies, spectrum)
        else:
            key = tuple(group)
            uses[key] -= 1
            yield label, list(obs), results[key] if uses[key] else results.pop(key)


class CsvStream:
    """Hash the exact UTF-8 output without a second pass over the file."""

    def __init__(self, out):
        self.out = out
        self.digest = hashlib.sha256()

    def write(self, text):
        self.digest.update(text.encode("utf-8"))
        return self.out.write(text)


def write_results(out, results):
    seconds = 0.0
    writer = csv.writer(out)
    writer.writerow(["estimate", "id", "domain", "time_or_frequency", "real", "imag"])
    for name, ids, (t, p, f, z) in results:
        tick = perf_counter()
        for i, key in enumerate(ids):
            writer.writerows((name, key, "time", x, y, 0) for x, y in zip(t, p[i]))
            writer.writerows(
                (name, key, "frequency", x, y.real, y.imag) for x, y in zip(f, z[i])
            )

        seconds += perf_counter() - tick
    return seconds


def sync(out):
    out.flush()
    os.fsync(out.fileno())
    return os.fstat(out.fileno()).st_size


def publish(inputs, target, *, limit=None, workers=1, block_frames=None, amrex=None):
    start = perf_counter()
    pair = InputPair()
    options = job.plan(
        inputs,
        pair,
        job.available() if limit is None else limit,
        target,
        workers=workers,
        block_frames=block_frames,
        amrex=amrex,
    )
    report = job.report_path(target)
    with tempfile.TemporaryDirectory(prefix=".fwh-", dir=target.parent) as folder:
        staged = Path(folder) / "result.csv"
        details = Path(folder) / "record.json"
        with staged.open("x", encoding="utf-8", newline="") as out:
            with closing(checked_results(options, pair)) as results:
                stream = CsvStream(out)
                writing = write_results(stream, results)
            tick = perf_counter()
            size = sync(out)
            stats = pair.record["performance"]
            stats["csv_sync_s"] = writing + perf_counter() - tick
            stats["through_csv_sync_s"] = perf_counter() - start
            stats["overhead_s"] = (
                stats["through_csv_sync_s"]
                - stats["setup_s"]
                - stats["read_validate_s"]
                - stats["integration_s"]
                - stats["csv_sync_s"]
            )
        require(
            0 < size <= pair.record["csv_bound_bytes"]
            and staged.stat().st_size == size,
            "invalid staged CSV size",
        )
        pair.record.update(
            csv_bytes=size, csv_sha256=stream.digest.hexdigest(), status="complete"
        )
        with details.open("x", encoding="utf-8") as out:
            json.dump(pair.record, out, allow_nan=False)
            length = sync(out)
        require(
            length == details.stat().st_size
            and length <= pair.record["report_bound_bytes"],
            "invalid report size",
        )
        pair.verify()
        # The CSV is the commit point. Never remove a competing writer's file.
        try:
            os.link(details, report)
            pair.verify()
            os.link(staged, target)
        except BaseException:
            if same_file(details, report) and not same_file(staged, target):
                report.unlink()
            raise


def same_file(staged, target):
    try:
        return os.path.samestat(staged.stat(), target.lstat())
    except FileNotFoundError:
        return False


def terminal_report(record):
    """Keep stdout stable for scripts and keep terminal output bounded."""
    if not sys.stderr or not sys.stderr.isatty():
        return
    velocity = " ".join(f"{v:.7g}" for v in record["reference_velocity"])
    print(
        f"FW-H {record['status']} | {len(record['estimates'])} estimates | "
        f"{record['observer_count']} observers | {record['metadata']['committed_count']} source frames\n"
        f"  reference.velocity = {velocity} | time.order = {record['time_order']} | "
        f"{len(record['frequency_bins'])} direct frequency bins\n"
        f"  Peak estimate {record['peak_estimate_bytes'] / job.MIB:.2f} MiB | "
        f"output budget {record['disk_required_bytes'] / job.MIB:.2f} MiB | "
        f"{record['block_frames']} frames per batch",
        file=sys.stderr,
    )
    grid = record["frequency_grid"]
    print(
        f"  Job directory {record['job_directory']} | input {record['input']} | observer file {record['observer_file']}",
        file=sys.stderr,
    )
    print(
        f"  DFT resolution {grid['resolution']:.9g} | Nyquist {grid['nyquist']:.9g} ({grid['source']})",
        file=sys.stderr,
    )
    for key, data in islice(record["observers"].items(), 5):
        if "nearest_surface" in data:
            print(
                f"  Observer {key!r}: first-frame distance {data['first_frame_distance']:.9g} to {data['nearest_surface']}",
                file=sys.stderr,
            )
    for index, value in islice(
        zip(record["frequency_bins"], record["frequency_values"]), 8
    ):
        print(
            f"  bin {index} = {value:.9g} cycles per archive time unit", file=sys.stderr
        )
    if not record["output"]:
        print(
            "  Output directory unchecked. Include a new CSV path to check it.",
            file=sys.stderr,
        )
    if record["status"] == "estimate-only":
        print(
            "  Next: run --check-config for geometry, timeline and reception checks.",
            file=sys.stderr,
        )
    else:
        print(
            f"  Sample interval {record['sample_interval']:.9g} | fields checked only during execution",
            file=sys.stderr,
        )
    for label, window in islice(record["windows"].items(), 5):
        print(
            f"  {label!r}: reception [{window['first']:.9g}, {window['last']:.9g}], "
            f"{window['samples']} samples",
            file=sys.stderr,
        )
    if len(record["windows"]) > 5:
        print("  See windows in the JSON record for all estimates.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        prog="fwh",
        description="Compute pressure at fixed receivers in tunnel coordinates.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Workflow (job inputs relative to the job directory, CLI output relative to the launch directory)
  fwh --estimate job.inputs pressure.csv
  fwh --check-config job.inputs pressure.csv
  fwh job.inputs pressure.csv

Required in job.inputs
  input.file = fwh.xdmf
  observer.file = observers.csv
  reference.velocity = 0 0 0
  estimate.surfaces = wall

List archived names for separate results. For a joint result add
estimate.total.surfaces = fore aft (total is a unique result label).
CSV header: id,x,y,z.
Set reference.velocity = Ux Uy Uz in archive units (0 0 0 for a still medium).
For rotating walls omit frequency.bins and analyse the received time signal.""",
    )
    parser.add_argument("inputs", help="acoustic job file")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="new CSV path, also checks space during preflight",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-config",
        action="store_true",
        help="check geometry, timing and reception windows without field replay or integration",
    )
    mode.add_argument(
        "--estimate",
        action="store_true",
        help="estimate resources and check surface selection and time endpoints",
    )
    parser.add_argument(
        "--memory-mib", type=int, help="lower automatic process budget (MiB)"
    )
    parser.add_argument(
        "--debug", action="store_true", help="show diagnostic traceback"
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="independent estimate workers (default 1)",
    )
    parser.add_argument(
        "--block-frames", type=int, help="override automatic frame batch (1..64)"
    )
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--numpy", action="store_true", help="use the independent NumPy reference"
    )
    backend.add_argument(
        "--amrex",
        type=Path,
        metavar="EXECUTABLE",
        help="override the installed or adjacent AMReX worker (NumPy if absent)",
    )
    args = parser.parse_args()
    if not (args.estimate or args.check_config or args.output):
        parser.error("specify a new output, --estimate or --check-config")
    limit = job.available()
    if args.memory_mib is not None:
        if args.memory_mib <= 0:
            parser.error("--memory-mib must be positive")
        limit = min(limit, args.memory_mib * job.MIB)
    try:
        if not args.numpy and args.amrex is None:
            # Only trust the installation or module directory, never the job or PATH.
            args.amrex = globals().get("_installed_worker")
            if args.amrex is None:
                folder = globals().get("_worker_dir", Path(__file__).resolve().parent)
                candidate = folder / "exaflow_fwh_kernels"
                with suppress(FileNotFoundError):
                    candidate.lstat()  # A dangling link must fail in job.plan.
                    args.amrex = candidate
        if args.estimate or args.check_config:
            pair = InputPair()
            options = job.plan(
                args.inputs,
                pair,
                limit,
                args.output,
                workers=args.workers,
                block_frames=args.block_frames,
                amrex=args.amrex,
            )
            if args.check_config:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    check_config(options, pair)
                count = len(options[1])
                pair.record["status"] = "configuration-checked"
            else:
                pair.record["status"] = "estimate-only"
            print(json.dumps(pair.record, allow_nan=False), flush=True)
            with suppress(OSError, UnicodeError):
                terminal_report(pair.record)
            if args.check_config:
                print("CONFIG_OK", count, "estimates")
        else:
            publish(
                args.inputs,
                args.output,
                limit=limit,
                workers=args.workers,
                block_frames=args.block_frames,
                amrex=args.amrex,
            )
            # A disconnected terminal must not turn successful publication into failure.
            with suppress(OSError, UnicodeError):
                if sys.stderr and sys.stderr.isatty():
                    print(
                        f"Published {args.output} and {job.report_path(args.output)}",
                        file=sys.stderr,
                    )
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        csv.Error,
        ArithmeticError,
        ET.ParseError,
        MemoryError,
        RuntimeError,
    ) as exc:
        if args.debug:
            raise
        status = 2
        if isinstance(exc, MemoryError):
            status = 3
        elif isinstance(exc, OSError) and not isinstance(exc, FileExistsError):
            status = 4
        context = f"{args.inputs} -> {args.output}" if args.output else args.inputs
        parser.exit(status, f"{context}: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    main()
