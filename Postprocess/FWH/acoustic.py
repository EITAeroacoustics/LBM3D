"""Fixed and rotating surface 3-D pressure integration from a V1 XDMF entry."""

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
from .replay import read_frames, require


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


def outside(x, g):
    # Oriented solid angle of the actual polygon fans, including concavities.
    p = g["coordinates"] - x
    require(np.any(p.min(axis=0) < p.max(axis=0)), "degenerate surface")
    if np.any((p.min(axis=0) > 0) | (p.max(axis=0) < 0)):
        return
    triangles = []
    ids = g["connectivity"].ravel()
    i = 0
    while i < len(ids):
        n = int(ids[i + 1])
        triangles.extend(
            (ids[i + 2], ids[i + j + 1], ids[i + j + 2]) for j in range(2, n)
        )
        i += n + 2
    v = p[triangles]
    length = np.linalg.norm(v, axis=2)
    require(np.all(length > 0), "observer at vertex")
    a, b, d = (v / length[:, :, None]).transpose(1, 0, 2)
    num = np.sum(a * np.cross(b, d), axis=1)
    den = 1 + np.sum(a * b + b * d + d * a, axis=1)
    require(
        not np.any((abs(num) < 1e-14) & (den <= 0))
        and abs(np.arctan2(num, den).sum()) < 1e-6,
        "observer inside/on surface. Move the receiver outside the closed surface.",
    )


def stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class InputPair:
    """Bind all passes to the same local files, including the final publish check."""

    def __init__(self):
        self.files = {}
        self.record = {}

    def identify(self, source, archive):
        for path, fd in (
            (source.name, source.fileno()),
            (archive.filename, archive.id.get_vfd_handle()),
        ):
            path = Path(path).absolute()
            version = stamp(os.fstat(fd))
            require(
                self.files.setdefault(path, version) == version
                and len(self.files) <= 2,
                f"input changed: {path}",
            )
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
                tick = self.last / last_step
                if (
                    tick > 0
                    and first.step * tick == first.time
                    and second.step * tick == second.time
                    and last_step * tick == self.last
                ):
                    dt = tick * stride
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


def integrate(first, dt, names, obs, stream, order, bins, clock, *, split=False):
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
        if motion["motion_type"] == "fixed":
            for key, x in obs.items():
                try:
                    outside(x, s["geometry"])
                except ValueError as exc:
                    raise ValueError(
                        f"surface {surface}, observer {key}: {exc}"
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
            )
        )

    def geometry(k):
        return np.concatenate([s["geometry"][k] for s in surfaces])

    n = geometry("normal")
    ray_start = perf_counter()
    rays = []
    for x in obs.values():
        delay, h, a, k = ray(x - geometry("centroid"), c, m, geometry("area"))
        rays.append((delay, h, a, k))
    clock["propagation_s"] += perf_counter() - ray_start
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
    trace = np.zeros((len(obs), count))
    spectrum = np.zeros((len(obs), len(bins)), complex)
    history = deque(maxlen=order + 1)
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
                return np.concatenate([frame.fields[name][k] for name in names])

            force = field("pressure_fluctuation")[:, None] * n
            q = np.zeros(len(n))
            if not solid:
                u = field("velocity")
                flux = field("density") * np.sum(u * n, axis=1)
                q = flux - rho * (n @ stream)
                force += flux[:, None] * (u - stream)
            history.append((q, force))
            ready = len(history) == order + 1
            if ready:
                dq, df = (
                    sum(coef * z[j] for coef, z in zip(coeff, history))
                    for j in range(2)
                )
                qc, fc = history[width]
            for j, (tau, h, a, k) in enumerate(rays):

                def terms(mass, load):
                    radial = np.sum(load * h, axis=1)
                    return a * (mass + radial / c), a / (tau * c) * (
                        c * k * mass + (1 + k) * radial - load @ m
                    )

                if len(bins):
                    far, near = terms(q, force)
                    for i, w in enumerate(omega):
                        spectrum[j, i] += np.sum(
                            (1j * w * far + near) * np.exp(-1j * w * (tau + frame.time))
                        )
                if ready:
                    p = terms(dq, df)[0] + terms(qc, fc)[1]
                    lag = (tau - start) / dt
                    index = lag.astype(int)
                    frac = lag - index
                    slot = row - width + index
                    for dest, weights in ((slot, p * (1 - frac)), (slot + 1, p * frac)):
                        keep = dest < end
                        np.add.at(trace[j], dest[keep], weights[keep])
    require(
        np.isfinite(trace).all() and np.isfinite(spectrum).all(), "nonfinite pressure"
    )
    return (
        first.time + start + dt * np.arange(begin, end),
        trace[:, begin:end],
        omega / (2 * np.pi),
        2 * spectrum / count,
    )


def solve(path):
    pair = InputPair()
    yield from checked_results(job.plan(path, pair, job.available()), pair)


def checked_results(options, pair):
    with closing(estimates_from(options, pair)) as results:
        while True:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = next(results, None)
            if result is None:
                break
            pair.verify()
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


def estimates_from(settings, pair):
    entry, estimates, obs, stream, order, block, bins = settings
    union = sorted({n for group in estimates.values() for n in group})
    singles = {g[0] for g in estimates.values() if len(g) == 1}
    joint = (
        len(union) > 1
        and len(singles) == len(union)
        and any(len(g) == len(union) for g in estimates.values())
    )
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
            pair.record.update(
                sample_interval=dt,
                first_emission=first.time,
                last_emission=pair.last,
                integrity=first.integrity,
            )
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
            states = []
            clocks = []
            for group, label in labels.items():
                clock = dict(
                    geometry_s=0.0, propagation_s=0.0, motion_s=0.0, worker_s=0.0
                )
                clocks.append(clock)
                state = integrate(
                    first, dt, group, obs, stream, order, bins, clock, split=joint
                )
                states.append((label, stack.enter_context(closing(state))))
            workers = min(pair.record["workers_requested"], len(states))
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
            metrics["read_validate_s"] += perf_counter() - start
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


def publish(inputs, target, *, limit=None, workers=1):
    start = perf_counter()
    pair = InputPair()
    options = job.plan(
        inputs,
        pair,
        job.available() if limit is None else limit,
        target,
        workers=workers,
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
    velocity = " ".join(f"{v:.7g}" for v in record["flow_velocity"])
    source = (
        "default, still medium"
        if record["flow_velocity_source"] == "default"
        else "input"
    )
    print(
        f"FW-H {record['status']} | {len(record['estimates'])} estimates | "
        f"{record['observer_count']} observers | {record['metadata']['committed_count']} source frames\n"
        f"  flow.velocity = {velocity} ({source}) | time.order = {record['time_order']} | "
        f"{len(record['frequency_bins'])} direct frequency bins\n"
        f"  Peak estimate {record['peak_estimate_bytes'] / job.MIB:.2f} MiB | "
        f"output budget {record['disk_required_bytes'] / job.MIB:.2f} MiB | "
        f"{record['block_frames']} frames per batch",
        file=sys.stderr,
    )
    if record["flow_velocity_source"] == "default":
        print(
            "  For a wind tunnel with flow, set flow.velocity explicitly.",
            file=sys.stderr,
        )
    if not record["output"]:
        print(
            "  Output directory unchecked. Include a new CSV path to check it.",
            file=sys.stderr,
        )
    if record["status"] == "estimate-only":
        print(
            "  Next: run --check-config for full replay and integration.",
            file=sys.stderr,
        )
    else:
        print(
            f"  Sample interval {record['sample_interval']:.9g} | no files published",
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
        epilog="""Workflow (relative paths start in the current directory)
  fwh --estimate job.inputs pressure.csv
  fwh --check-config job.inputs pressure.csv
  fwh job.inputs pressure.csv

Required in job.inputs
  input.file = fwh.xdmf
  observer.file = observers.csv
  estimate.total.surfaces = wall

Replace wall with an archived surface name. CSV header: id,x,y,z.
Set flow.velocity = Ux Uy Uz in archive units (default: 0 0 0).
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
        help="replay and integrate without publishing (prints CONFIG_OK on success)",
    )
    mode.add_argument(
        "--estimate",
        action="store_true",
        help="estimate resources from headers only, without checking the full time series",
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
    args = parser.parse_args()
    if not (args.estimate or args.check_config or args.output):
        parser.error("specify a new output, --estimate or --check-config")
    limit = job.available()
    if args.memory_mib is not None:
        if args.memory_mib <= 0:
            parser.error("--memory-mib must be positive")
        limit = min(limit, args.memory_mib * job.MIB)
    try:
        if args.estimate or args.check_config:
            pair = InputPair()
            options = job.plan(
                args.inputs, pair, limit, args.output, workers=args.workers
            )
            if args.check_config:
                count = sum(1 for _ in checked_results(options, pair))
                pair.record["status"] = "validated"
            else:
                pair.record["status"] = "estimate-only"
            print(json.dumps(pair.record, allow_nan=False), flush=True)
            with suppress(OSError, UnicodeError):
                terminal_report(pair.record)
            if args.check_config:
                print("CONFIG_OK", count, "estimates")
        else:
            publish(args.inputs, args.output, limit=limit, workers=args.workers)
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
