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

from .replay import child, dataset, open_pair, require, read_motions, attributes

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


class Observers(dict):
    """Keep CSV locations alongside the insertion-ordered coordinate map."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.rows = {}

    def location(self, key):
        return f"{self.path}:{self.rows[key]} xyz={self[key].tolist()}"


def input_path(folder, raw, where, warnings):
    # Preserve the user-facing entry directory for adjacent XDMF/H5 pairs.
    supplied = Path(raw)
    path = folder / supplied
    require(
        path.is_file(),
        f"{where}: expected regular file at {path}. Relative input paths start in the job directory {folder}, not the launch directory.",
    )
    if (
        not supplied.is_absolute()
        and supplied.is_file()
        and not path.samefile(supplied)
    ):
        warnings.append(
            f"{where}: using {path}; ignoring same-named file {supplied.absolute()}"
        )
    return path


def window(start, dt, lo, hi):
    return dict(
        first=float(start + dt * lo),
        last=float(start + dt * (hi - 1)),
        samples=int(hi - lo),
    )


def frequencies(record, bins, dt, count, *, estimated):
    span = dt * count
    require(math.isfinite(span) and span > 0, "invalid DFT duration")
    # Match the conversion from angular frequency in the pressure CSV.
    values = (2 * np.pi * bins / span) / (2 * np.pi)
    require(
        np.isfinite(values).all()
        and math.isfinite(1 / span)
        and math.isfinite(0.5 / dt),
        "invalid frequency scale",
    )
    record.update(
        frequency_values=values.tolist(),
        frequency_grid=dict(
            source="endpoints" if estimated else "verified_timeline",
            units="cycles per archive time unit",
            frames=count,
            dt=dt,
            period=span,
            resolution=1 / span,
            nyquist=0.5 / dt,
            max_bin=(count - 1) // 2,
            mapping=[
                dict(bin=int(k), frequency=float(v)) for k, v in zip(bins, values)
            ],
        ),
    )


def parse(path, limit, record, *, block_frames=None):
    path = Path(path).absolute()
    warnings = []
    digest = hashlib.sha256()
    data = {}
    estimates = {}
    estimate_keys = {}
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
        separate = key == "estimate.surfaces"
        if separate or (
            len(parts) == 3 and parts[0] == "estimate" and parts[2] == "surfaces"
        ):
            names = value.split()
            require(
                len(set(names)) == len(names), f"{label}: list each surface only once"
            )
            for name in names if separate else [parts[1]]:
                require(
                    name
                    and len(name.encode()) <= 255
                    and not any(c.isspace() or c in "/\\" for c in name),
                    f"{label}: use a nonempty estimate name without spaces or path separators (max 255 UTF-8 bytes)",
                )
                if name in estimates:
                    previous = locations[estimate_keys[name]]
                    raise ValueError(
                        f"{label}: result name conflict {name!r} with {previous}. Rename the explicit result or remove the repeated single surface."
                    )
                estimates[name] = [name] if separate else names
                estimate_keys[name] = key
        else:
            if key == "flow.velocity":
                raise ValueError(
                    f"{label}: renamed to reference.velocity. Specify Ux Uy Uz in archive units."
                )
            if key == "block.frames":
                raise ValueError(
                    f"{label}: remove block.frames for automatic batching, or use --block-frames 1..64"
                )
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
                    "reference.velocity",
                    "time.order",
                    "frequency.bins",
                ),
                f"{label}: unknown option",
            )
            data[key] = value
    require(
        estimates,
        f"{path}: require estimate.surfaces = <archived surface names> or estimate.<name>.surfaces for a named result",
    )
    for key in ("input.file", "observer.file"):
        require(
            key in data,
            f"{path}: missing {key}. Specify a path relative to {path.parent} or an absolute path.",
        )

    require(
        "reference.velocity" in data,
        f"{path}: missing reference.velocity = Ux Uy Uz. Use 0 0 0 only for a still medium.",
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
    block = 4 if block_frames is None else block_frames
    require(order in (2, 4), f"{locations.get('time.order')}: expected 2 or 4")
    require(
        isinstance(block, int) and 1 <= block <= 64, "--block-frames: expected 1..64"
    )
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

    velocity = data["reference.velocity"].split()
    require(
        len(velocity) == 3,
        f"{locations.get('reference.velocity')}: expected three components Ux Uy Uz in tunnel coordinates",
    )
    stream = np.array(
        [number(v, locations.get("reference.velocity")) for v in velocity]
    )
    mic = input_path(
        path.parent, data["observer.file"], locations["observer.file"], warnings
    )
    obs = Observers(mic)
    coordinates = {}
    details = {}
    duplicates = 0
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
    for row_number, (where, line) in enumerate(rows, 2):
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
        inputs += 3072 + 32 * len(name.encode())
        guard(dict(runtime=BASE, inputs=inputs), limit)
        obs[name] = np.array(
            [number(v, f"{where}:{k} id={name}") for k, v in zip("xyz", row[1:])]
        )
        obs.rows[name] = row_number
        xyz = tuple(obs[name])
        prior = coordinates.setdefault(xyz, name)
        details[name] = dict(line=row_number, xyz=obs[name].tolist())
        if prior != name:
            duplicates += 1
            details[name]["duplicate_of_line"] = obs.rows[prior]
            if duplicates <= 5:
                warnings.append(
                    f"{where}: observer {name!r} duplicates coordinates of {prior!r} on line {obs.rows[prior]}. Both IDs retained."
                )
    require(obs, f"{mic}: empty observer.file")
    if duplicates > 5:
        warnings.append(
            f"{duplicates} duplicate positions; see observers for all CSV rows"
        )
    entry = input_path(
        path.parent, data["input.file"], locations["input.file"], warnings
    )
    record.update(
        config=str(path),
        job_directory=str(path.parent),
        estimate_keys=estimate_keys,
        requested_paths={k: data[k] for k in ("input.file", "observer.file")},
        warnings=warnings,
        observers=details,
        duplicate_positions=duplicates,
        observer_windows={},
        window_groups={},
        config_sha256=digest.hexdigest(),
        observer_file=str(mic.absolute()),
        observer_sha256=identity.hexdigest(),
        observer_count=len(obs),
        input=str(entry.absolute()),
        estimates=estimates,
        reference_velocity=stream.tolist(),
        reference_velocity_source="input",
        time_order=order,
        time_order_source="input" if "time.order" in data else "default",
        frequency_bins=bins,
        block_requested=block_frames if block_frames is not None else "auto",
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


def grouping(estimates):
    union = sorted({n for group in estimates.values() for n in group})
    singles = {g[0] for g in estimates.values() if len(g) == 1}
    joint = (
        len(union) > 1
        and len(singles) == len(union)
        and any(len(g) == len(union) for g in estimates.values())
    )
    return union, joint


def plan(path, pair, limit, target=None, *, workers=1, block_frames=None, amrex=None):
    require(1 <= workers <= 4, "expected 1..4 workers")
    record = pair.record
    options, locations, inputs = parse(path, limit, record, block_frames=block_frames)
    entry, estimates, obs, stream, order, block, bins = options
    require(
        entry.is_file(),
        f"{locations['input.file']}: expected regular XDMF at {entry.absolute()}. Keep the matching H5 beside it.",
    )
    with open_pair(entry) as (source, file, filename, _, info, meta):
        pair.identify(source, file)
        count = meta["committed_count"]
        require(count >= 2, "insufficient frames")
        require(
            np.all(bins <= (count - 1) // 2),
            f"{locations.get('frequency.bins')}: positive DFT bins below Nyquist required (max {(count - 1) // 2})",
        )
        require(
            math.hypot(*stream) < meta["sound_speed"],
            f"{locations.get('reference.velocity', 'reference.velocity')}: subsonic flow required. Speed {math.hypot(*stream):.9g} must be below sound speed {meta['sound_speed']:.9g} in archive units.",
        )
        clock = child(file, "Time")
        times = dataset(clock, "time", (count,))
        span = float(times[-1]) - float(times[0])
        require(math.isfinite(span) and span > 0, "invalid sampling span")
        record["estimated_interval"] = span / (count - 1)
        frequencies(record, bins, record["estimated_interval"], count, estimated=True)
        record["archive"] = str(entry.with_name(filename).absolute())
        record["output_report"] = (
            str(report_path(target).absolute()) if target else None
        )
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
                        f"{locations[record['estimate_keys'][name]]}: unknown surface {surface!r}. "
                        f"Use an archived surface name ({available_names})."
                    )
        motions = read_motions(child(file, "Regions"))
        kinds = {}
        for name in surfaces:
            group = child(surfaces, name)
            attr = attributes(group, ("surface_type", "region_id"))
            region = attr["region_id"]
            body = attr["surface_type"]
            require(
                region in motions and body in ("solid", "permeable"),
                f"{group.name}: invalid type or region",
            )
            require(
                child(group, "Motion").id == file["Regions"][region]["Motion"].id,
                f"{group.name}: inconsistent motion link",
            )
            rotating = motions[region]["motion_type"] != "fixed"
            require(
                not rotating or body == "solid",
                f"{group.name}: rotating permeable surfaces unsupported",
            )
            kinds[name] = (body, rotating)
        for label, names in estimates.items():
            where = locations[record["estimate_keys"][label]]
            require(
                len(names) == 1 or all(kinds[s][0] == "solid" for s in names),
                f"{where}: use one envelope or a group of solid surfaces per estimate",
            )
            for name in names:
                if kinds[name][1] and bins.size:
                    raise ValueError(
                        f"{locations['frequency.bins']}: rotating wall {name} in {label} is time-domain only. Omit frequency.bins or split fixed and rotating jobs."
                    )
        record["surface_types"] = {
            s: ("rotating solid" if moving else kind)
            for s, (kind, moving) in kinds.items()
        }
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
            diagnostics=1024 * len(bins)
            + sum(2048 + 32 * len(k.encode()) for k in obs) * len(groups)
            + 128 * min(n, 4096) * 8,
        )
        if amrex is not None:
            executable = Path(amrex).resolve(strict=True)
            require(
                executable.is_file() and os.access(executable, os.X_OK),
                f"not an executable AMReX worker: {executable}",
            )
            # Each distinct window retains a process through the last batch.
            # Include native array storage in the host estimate even on CUDA.
            union, joint = grouping(estimates)
            joint = joint and all(kinds[s][1] for s in union)
            windows_native = [union] if joint else groups
            native_bytes = 0
            for group in windows_native:
                panels = sum(sizes[s] for s in group)
                if any(kinds[s][1] for s in group):
                    native_bytes += 112 * panels
                else:
                    native_bytes += (72 * panels + 8 * count) * len(obs) + 64 * panels
            terms["native_arrays"] = native_bytes
            # Planning does not run the executable. Budget the larger runtime
            # (CUDA host context) plus the 1 MiB transfer window for either build.
            terms["native_runtime"] = 641 * MIB * len(windows_native)
            guard(terms, limit)
            digest = hashlib.sha256()
            with executable.open("rb") as binary:
                for chunk in iter(lambda: binary.read(MIB), b""):
                    digest.update(chunk)
            record["amrex"] = dict(executable=str(executable), sha256=digest.hexdigest())
        while True:
            terms["frame_batches"] = (2 * block + 4) * (40 * n + 4096 * len(sizes))
            if sum(terms.values()) <= limit or block == 1 or block_frames is not None:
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
                    "subfiles.py",
                    "motion.py",
                    "native.py",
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
            field_payload_checked=False,
            declared_integrity=info["Integrity"],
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
            + sum(2048 + 24 * len(k.encode()) for k in estimates)
            + sum(256 + len(json.dumps(k)) for k in obs) * len(groups)
            + len(obs) * (256 + max(len(json.dumps(k)) for k in active))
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
    for message in record["warnings"]:
        if sys.stderr:
            print(f"FW-H warning: {message}", file=sys.stderr)
    return entry, estimates, obs, stream, order, block, bins
