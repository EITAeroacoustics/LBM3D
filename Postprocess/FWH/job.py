"""CPU acoustic job controls, shape-only resource planning and run record."""

import csv
import hashlib
import json
import math
import os
from itertools import islice
from pathlib import Path
import shutil
import stat
import sys

import h5py
import numpy as np

from .replay import child, dataset, open_pair, require

MIB = 1 << 20
BASE = 96 * MIB
LINE = 65536


class BudgetError(MemoryError):
    """A forecast exceeded available resources before allocation."""


def available():
    """Leave operating headroom and respect enclosing cgroup v2 limits."""
    free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free = int(line.split()[1]) * 1024
        root = Path("/sys/fs/cgroup")
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if not line.startswith("0::/"):
                continue
            group = root / line[4:]
            while group.is_relative_to(root):
                if (group / "memory.max").exists():
                    limit = (group / "memory.max").read_text().strip()
                    if limit != "max":
                        free = min(
                            free,
                            max(
                                0,
                                int(limit)
                                - int((group / "memory.current").read_text()),
                            ),
                        )
                group = group.parent
    except (OSError, ValueError):
        pass
    return free * 3 // 4


def guard(terms, limit):
    needed = sum(terms.values())
    if needed > limit:
        raise BudgetError(
            f"memory required={needed} limit={limit} bytes; largest={max(terms, key=terms.get)}; {terms}"
        )
    return needed


def lines(path, kind, digest):
    require(path.is_file(), f"{kind} {path}: expected regular file")
    with path.open("rb") as source:
        number = 0
        while True:
            raw = source.readline(LINE + 1)
            if not raw:
                break
            number += 1
            where = f"{kind} {path}:{number}"
            require(len(raw) <= LINE, f"{where}: line exceeds {LINE} bytes")
            digest.update(raw)
            try:
                line = raw.decode("utf-8-sig" if number == 1 else "utf-8").rstrip(
                    "\r\n"
                )
            except UnicodeError as exc:
                raise ValueError(f"{where}: invalid UTF-8") from exc
            require(
                not any(ord(c) < 32 and c != "\t" for c in line),
                f"{where}: control character",
            )
            yield where, line


def parse(path, limit, record):
    path = Path(path)
    digest = hashlib.sha256()
    data = {}
    estimates = {}
    locations = {}
    config_bytes = 0
    guard(dict(runtime=BASE), limit)
    for where, line in lines(path, "config", digest):
        config_bytes += len(line.encode()) + 1
        guard(dict(runtime=BASE, config=config_bytes * 64), limit)
        require(config_bytes <= MIB, f"{where}: configuration exceeds 1 MiB")
        key, sep, value = map(str.strip, line.partition("#")[0].partition("="))
        if not key and not sep:
            continue
        require(
            key and sep and value and key not in locations,
            f"{where}: invalid or duplicate {line[:120]!r}. Use one nonempty key = value per line. Omit unused settings.",
        )
        label = f"{where}: {key}={value[:100]!r}"
        locations[key] = label
        parts = key.split(".")
        if len(parts) == 3 and parts[0] == "estimate" and parts[2] == "surfaces":
            name = parts[1]
            require(
                name
                and len(name.encode()) <= 255
                and not any(c.isspace() or c in "/\\" for c in name),
                f"{label}: use a nonempty estimate name without spaces or path separators (max 255 UTF-8 bytes)",
            )
            names = value.split()
            require(
                len(set(names)) == len(names), f"{label}: list each surface only once"
            )
            estimates[name] = names
        else:
            if key == "observer.positions":
                raise ValueError(
                    f"{label}: unknown option. Use observer.file = observers.csv with header id,x,y,z"
                )
            if key.startswith("surface_sampling."):
                raise ValueError(
                    f"{label}: unknown option in an acoustic job. Configure sampling in the flow case."
                )
            require(
                key
                in (
                    "input.file",
                    "observer.file",
                    "flow.velocity",
                    "time.order",
                    "block.frames",
                    "frequency.bins",
                ),
                f"{label}: unknown option",
            )
            data[key] = value
    require(
        estimates, f"{path}: require estimate.<name>.surfaces = <archived surface name>"
    )
    for key in ("input.file", "observer.file"):
        require(
            key in data,
            f"{path}: missing {key}. Specify a path relative to {Path.cwd()} or an absolute path.",
        )

    def integer(key, value):
        require(
            len(value) <= 19
            and value.isascii()
            and value.isdecimal()
            and 0 < int(value) < 2**63,
            f"{locations.get(key, key)}: expected positive int64, got {value[:60]!r}",
        )
        return int(value)

    order = integer("time.order", data.get("time.order", "2"))
    block = integer("block.frames", data.get("block.frames", "4"))
    require(order in (2, 4), f"{locations.get('time.order')}: expected 2 or 4")
    require(block <= 64, f"{locations.get('block.frames')}: expected 1..64")
    bins = [
        integer("frequency.bins", s) for s in data.get("frequency.bins", "").split()
    ]
    require(
        len(set(bins)) == len(bins),
        f"{locations.get('frequency.bins')}: duplicate bin. List each positive bin index once.",
    )

    def number(value, where):
        try:
            x = float(value)
        except ValueError as exc:
            raise ValueError(f"{where}: invalid number {value[:60]!r}") from exc
        require(math.isfinite(x), f"{where}: nonfinite {value[:60]!r}")
        return x

    velocity = data.get("flow.velocity", "0 0 0").split()
    require(
        len(velocity) == 3,
        f"{locations.get('flow.velocity')}: expected three components Ux Uy Uz in tunnel coordinates",
    )
    stream = np.array([number(v, locations.get("flow.velocity")) for v in velocity])
    mic = Path(data["observer.file"])
    obs = {}
    identity = hashlib.sha256()
    rows = lines(mic, "observer.file", identity)
    header = next(rows, None)
    try:
        require(
            header
            and next(csv.reader([header[1]], strict=True)) == ["id", "x", "y", "z"],
            f"{mic}:1: expected id,x,y,z. Use a comma-separated header in this exact order.",
        )
    except csv.Error as exc:
        raise ValueError(f"{mic}:1: {exc}") from exc
    inputs = config_bytes * 64
    for where, line in rows:
        try:
            row = next(csv.reader([line], strict=True))
        except csv.Error as exc:
            raise ValueError(f"{where}: {exc}") from exc
        require(len(row) == 4, f"{where}: expected id,x,y,z")
        name = row[0].strip()
        require(
            name
            and len(name.encode()) <= 1024
            and name not in obs
            and name.isprintable(),
            f"{where}: invalid or duplicate id {name[:60]!r} (1..1024 UTF-8 bytes)",
        )
        inputs += 1024 + 8 * len(name.encode())
        guard(dict(runtime=BASE, inputs=inputs), limit)
        obs[name] = np.array(
            [number(v, f"{where}:{k} id={name}") for k, v in zip("xyz", row[1:])]
        )
    require(obs, f"{mic}: empty observer.file")
    entry = Path(data["input.file"])
    record.update(
        config=str(path.absolute()),
        config_sha256=digest.hexdigest(),
        observer_file=str(mic.absolute()),
        observer_sha256=identity.hexdigest(),
        observer_count=len(obs),
        input=str(entry.absolute()),
        estimates=estimates,
        flow_velocity=stream.tolist(),
        flow_velocity_source="input" if "flow.velocity" in data else "default",
        time_order=order,
        frequency_bins=bins,
        block_requested=data.get("block.frames", "auto"),
    )
    return (
        (entry, estimates, obs, stream, order, block, np.array(bins, dtype=np.int64)),
        locations,
        inputs,
    )


def csv_size(estimates, obs, count, bins):
    # Each row has two escaped text fields, domain, three numeric fields,
    # separators and CRLF. Bound each binary64 decimal representation by 32.
    def width(key):
        return len(key.encode()) + key.count('"') + 2

    return 128 + (count + bins) * (
        len(obs) * sum(map(width, estimates))
        + len(estimates) * sum(map(width, obs))
        + 128 * len(estimates) * len(obs)
    )


def report_path(target):
    return target.with_name(target.name + ".json")


def space(target, required):
    for path in (target, report_path(target)):
        if os.path.lexists(path):
            raise FileExistsError(
                f"output already exists: {path}. Choose a new CSV name for both files."
            )
    parent = target.parent
    if (
        not parent.is_dir()
        or not os.access(parent, os.W_OK | os.X_OK)
        or not parent.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    ):
        raise PermissionError(f"output directory not writable: {parent}")
    if len(os.fsencode(report_path(target).name)) > os.pathconf(parent, "PC_NAME_MAX"):
        raise OSError(f"output filename too long: {target}")
    free = shutil.disk_usage(parent).free
    if required > free:
        raise BudgetError(f"disk {parent}: required={required} available={free} bytes")
    return free


def plan(path, pair, limit, target=None, *, workers=1):
    require(1 <= workers <= 4, "expected 1..4 workers")
    record = pair.record
    options, locations, inputs = parse(path, limit, record)
    entry, estimates, obs, stream, order, block, bins = options
    require(
        entry.is_file(),
        f"{locations['input.file']}: expected regular XDMF at {entry.absolute()}. Keep the matching H5 beside it.",
    )
    with open_pair(entry) as (source, file, _, _, info, meta):
        pair.identify(source, file)
        count = meta["committed_count"]
        require(count >= 2, "insufficient frames")
        require(
            np.all(bins <= (count - 1) // 2),
            f"{locations.get('frequency.bins')}: positive DFT bins below Nyquist required (max {(count - 1) // 2})",
        )
        require(
            math.hypot(*stream) < meta["sound_speed"],
            f"{locations.get('flow.velocity', 'flow.velocity')}: subsonic flow required. Speed {math.hypot(*stream):.9g} must be below sound speed {meta['sound_speed']:.9g} in archive units.",
        )
        clock = child(file, "Time")
        dataset(clock, "time", (count,))
        dataset(clock, "step", (count,), "<i8")
        surfaces = child(file, "Surfaces")
        require(len(surfaces) > 0, "empty Surfaces")
        sizes = {}
        terms = dict(
            runtime=BASE,
            controls=inputs,
            metadata=65536 * (len(surfaces) + len(child(file, "Regions"))),
        )
        guard(terms, limit)
        topology = 0
        for name in surfaces:
            g = child(child(surfaces, name), "Geometry")
            sizes[name] = len(dataset(g, "surfel_id", (None,), "<u8"))
            topology += 128 * len(dataset(g, "coordinates", (None, 3))) + 512 * len(
                dataset(g, "connectivity", (None,), "<i8")
            )
        for name, names in estimates.items():
            for surface in names:
                if surface not in sizes:
                    available_names = ", ".join(s[:80] for s in islice(sizes, 8))
                    if len(sizes) > 8:
                        available_names += ", ..."
                    raise ValueError(
                        f"{locations['estimate.' + name + '.surfaces']}: unknown surface {surface!r}. "
                        f"Use an archived surface name ({available_names}), not a body ID."
                    )
        n = sum(sizes.values())
        active = {s for names in estimates.values() for s in names}
        groups = set(map(tuple, estimates.values()))
        selected = sum(sizes[s] for g in groups for s in g)
        windows = max(len(groups), len(active))
        terms["worker_stacks"] = (
            8 * MIB * min(workers, len(groups))
            if workers > 1 and len(groups) > 1
            else 0
        )
        # All surfaces are decoded. Cover old/new batches, per-observer
        # propagation/history, joint wall slices and one prior output.
        terms.update(
            geometry=topology + 512 * n,
            workspace=2048 * selected,
            rays_history=192 * selected * len(obs),
            traces_spectra=128
            * (count + 3 + len(bins))
            * (len(obs) + 1)
            * (windows + 1),
            histories=4096 * len(obs) * windows,
        )
        while True:
            terms["frame_batches"] = (2 * block + 4) * (40 * n + 4096 * len(sizes))
            if (
                sum(terms.values()) <= limit
                or block == 1
                or "block.frames" in locations
            ):
                break
            block -= 1
        peak = guard(terms, limit)
        record.update(
            schema="FWH-acoustic-run-1",
            module_sha256={
                name: hashlib.sha256(
                    Path(__file__).with_name(name).read_bytes()
                ).hexdigest()
                for name in (
                    "acoustic.py",
                    "job.py",
                    "replay.py",
                    "motion.py",
                    "rotating.py",
                )
            },
            cwd=str(Path.cwd()),
            runtime=dict(
                python=sys.version.split()[0],
                numpy=np.__version__,
                h5py=h5py.__version__,
                hdf5=h5py.version.hdf5_version,
            ),
            metadata=meta,
            declared_integrity=info.get("Integrity", "structure-only"),
            surface_panels=sizes,
            files={str(k): v for k, v in pair.files.items()},
            workers_requested=workers,
            block_frames=block,
            memory_limit_bytes=limit,
            peak_estimate_bytes=peak,
            memory_terms=terms,
            spectrum="full record, 2/N, exp(-i omega t), positive bins below Nyquist",
            windows={},
            output=str(target.absolute()) if target else None,
        )
        csv_bytes = csv_size(estimates, obs, count, len(bins))
        report_bytes = (
            len(json.dumps(record).encode())
            + MIB
            + sum(1024 + 12 * len(k.encode()) for k in estimates)
        )
        record.update(
            csv_bound_bytes=csv_bytes,
            report_bound_bytes=report_bytes,
            disk_required_bytes=csv_bytes + report_bytes + MIB,
        )
        if target:
            record["disk_available_bytes"] = space(
                target, record["disk_required_bytes"]
            )
    pair.verify()
    return entry, estimates, obs, stream, order, block, bins
