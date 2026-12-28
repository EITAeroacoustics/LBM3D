"""Standalone CPU replay of EXAFLOW_FWH_V2. Input is the XDMF entry only."""

import argparse
import runpy
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
import struct
from time import perf_counter
import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

_mpio = runpy.run_path(str(Path(__file__).with_name("mpio.py")))
open_archive = _mpio["archive"]
storage_driver = _mpio["storage_driver"]

FORMAT = "EXAFLOW_FWH_V2"
PRODUCER = "exaflow-0.2.0"
DYNAMIC = ("density", "velocity", "pressure_fluctuation")
STATIC = ("surfel_id", "centroid", "normal", "area")
VECTORS = {"centroid", "normal", "velocity"}


MIB = 1 << 20
BASE = 96 * MIB
POLYGON_BATCH = 8192
MAX_POLYGON_VERTICES = 12
ROW_BATCH = 65536


class BudgetError(MemoryError):
    """A forecast exceeded available resources before allocation."""


def available():
    """Leave operating headroom and respect enclosing cgroup v2 limits."""
    pages = os.sysconf_names.get("SC_AVPHYS_PAGES", "SC_PHYS_PAGES")
    free = os.sysconf(pages) * os.sysconf("SC_PAGE_SIZE")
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


@dataclass(frozen=True)
class Frame:
    """Arrays are owned by the caller. Treat shared reference data as read-only."""

    row: int
    step: int
    time: float
    segment_start: bool
    metadata: dict
    motions: dict
    surfaces: dict
    fields: dict
    integrity: str
    field_digest: int = 0


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def single(node, tag):
    items = node.findall(tag)
    require(len(items) == 1, f"{node.tag}: expected one {tag}")
    return items[0]


def information(node):
    result = {}
    for item in node.findall("Information"):
        key = item.attrib["Name"]
        require(key not in result, f"duplicate Information {key}")
        result[key] = item.attrib["Value"]
    return result


def xml_stream(entry):
    """Keep only the current spatial collection and the small domain header."""
    stack = []
    started = False
    domain_seen = False
    for event, node in ET.iterparse(entry, events=("start", "end")):
        if event == "start":
            stack.append(node)
            if len(stack) == 1:
                require(
                    node.tag == "Xdmf" and node.get("Version") == "3.0",
                    "expected Xdmf 3.0",
                )
            elif len(stack) == 2:
                require(node.tag == "Domain" and not domain_seen, "expected one Domain")
                domain_seen = True
            elif len(stack) == 3 and node.tag != "Grid":
                require(
                    node.tag == "Information" and not started,
                    "unexpected Domain element",
                )
            elif len(stack) == 3 and node.tag == "Grid":
                require(
                    not started
                    and node.get("GridType") == "Collection"
                    and node.get("CollectionType") == "Temporal",
                    "expected one temporal grid",
                )
                started = True
                yield information(stack[1])
            elif len(stack) == 4 and stack[-2].tag == "Grid":
                require(
                    node.tag == "Grid"
                    and node.get("GridType") == "Collection"
                    and node.get("CollectionType") == "Spatial",
                    "expected spatial grid",
                )
        else:
            if len(stack) == 4 and stack[-2].tag == "Grid":
                yield node
                stack[-2].remove(node)
            stack.pop()
    require(started, "missing temporal grid")


def child(parent, name, kind=h5py.Group):
    # A valid pair never needs external files, virtual datasets or soft links.
    path = f"{parent.name.rstrip('/')}/{name}"
    require(
        name not in ("", ".", "..")
        and "/" not in name
        and isinstance(parent.get(name, getlink=True), h5py.HardLink),
        f"{path}: missing or indirect link",
    )
    obj = parent[name]
    require(isinstance(obj, kind), f"{path}: wrong object type")
    if kind is h5py.Dataset:
        require(not obj.is_virtual and not obj.external, f"{path}: external storage")
    return obj


def dataset(group, name, shape, dtype="<f8"):
    ds = child(group, name, h5py.Dataset)
    require(
        ds.dtype == np.dtype(dtype)
        and len(ds.shape) == len(shape)
        and all(a is None or a == b for a, b in zip(shape, ds.shape)),
        f"{ds.name}: expected {dtype} {shape}, got {ds.dtype} {ds.shape}",
    )
    return ds


def attributes(group, strings=(), integers=(), scalars=(), vectors=()):
    result = {}
    for key in (*strings, *integers, *scalars, *vectors):
        label = f"{group.name}@{key}"
        require(key in group.attrs, f"missing {label}")
        value = group.attrs[key]
        if key in strings:
            require(isinstance(value, str), f"{label}: expected text")
            result[key] = value
        else:
            array = np.asarray(value)
            require(
                array.dtype == np.dtype("<i8" if key in integers else "<f8")
                and array.shape == ((3,) if key in vectors else ())
                and np.isfinite(array).all(),
                f"{label}: bad type, shape or nonfinite",
            )
            result[key] = array.tolist()
    return result


def header(file, info):
    meta = attributes(
        child(file, "Metadata"),
        (
            "format",
            "solver_version",
            "units",
            "geometry_frame",
            "velocity_frame",
            "pressure_definition",
            "stress",
        ),
        ("start_step", "end_step", "interval_steps", "complete", "committed_count"),
        (
            "reference_density",
            "reference_pressure",
            "pressure_density_factor",
            "sound_speed",
        ),
    )
    for key, value in dict(
        format=FORMAT,
        geometry_frame="inertial_zero_phase",
        velocity_frame="inertial_absolute",
        pressure_definition="p-p0",
        stress="pressure_only",
        units="dimensionless",
        complete=1,
    ).items():
        require(meta[key] == value, f"/Metadata@{key}: expected {value}")
    for key in (
        "reference_density",
        "sound_speed",
        "pressure_density_factor",
        "interval_steps",
        "committed_count",
    ):
        require(meta[key] > 0, f"/Metadata@{key}: expected positive value")
    require(
        info["Format"] == FORMAT
        and info["GeometryFrame"] == meta["geometry_frame"]
        and info["VelocityFrame"] == meta["velocity_frame"]
        and info["CommittedCount"] == str(meta["committed_count"]),
        "Domain: conflicting format, frames or committed count",
    )
    return meta


def read_motions(regions):
    motions = {}
    for name in sorted(regions):
        group = child(regions, name)
        motion = child(group, "Motion")
        values = attributes(motion, ("motion_type",))
        if values["motion_type"] == "uniform_rotation":
            values.update(
                attributes(
                    motion,
                    scalars=("angular_velocity", "initial_angle", "reference_time"),
                    vectors=("rotation_origin", "rotation_axis"),
                )
            )
            require(
                abs(np.linalg.norm(values["rotation_axis"]) - 1) <= 1e-12,
                f"{motion.name}: non-unit axis",
            )
        else:
            require(values["motion_type"] == "fixed", f"{motion.name}: unknown motion")
        motions[name] = values
    return motions


def surface_shapes(groups):
    """Inspect the three independent V2 extents without reading payloads."""
    for name in groups:
        g = child(child(groups, name), "Geometry")
        yield (
            name,
            len(dataset(g, "surfel_id", (None,), "<u8")),
            len(dataset(g, "coordinates", (None, 3))),
            len(dataset(g, "connectivity", (None,), "<i8")),
        )


def geometry_budget(groups, portable):
    """All decoded geometry stays live. Validate one surface at a time."""
    shapes = {}
    storage = scratch = 0
    for name, n, vertices, indices in surface_shapes(groups):
        shapes[name] = n, vertices, indices
        # Static attributes plus ordered solid cell/subcell identifiers.
        ordered = "surfel_cell" in groups[name]["Geometry"]
        storage += (96 if ordered else 64) * n + 24 * vertices + 8 * indices
        scratch = max(scratch, 128 * n)  # identity sorting and validation
        if ordered:
            batch = min(n, POLYGON_BATCH)
            active = min(vertices, MAX_POLYGON_VERTICES * batch)
            # Counts, offsets, indices span the surface. For one batch allow
            # 16 doubles per vertex for triangle vectors, weights, products
            # and cross-product workspace, 32 per face for moments and checks.
            scratch = max(scratch, 8 * (3 * n + 16 * active + 32 * batch))
        # Portable fixtures hash one additional array and its byte copy.
        if portable:
            scratch = max(scratch, 2 * max(24 * vertices, 8 * indices))
    return shapes, storage, scratch


def check_replay(file, frames):
    """Plan one streaming reader, excluding frames retained by its caller."""
    groups = child(file, "Surfaces")
    terms = dict(
        runtime=BASE,
        metadata=65536 * (len(groups) + len(child(file, "Regions"))),
    )
    limit = available()
    guard(terms, limit)
    portable = file["Metadata"].attrs.get("integrity") == PORTABLE
    shapes, storage, scratch = geometry_budget(groups, portable)
    # The previous field frame can still be live when the next one is read.
    if frames:
        panels = sum(shape[0] for shape in shapes.values())
        largest = max((shape[0] for shape in shapes.values()), default=0)
        # The previous expected pressure may survive into the next digest.
        # A column view can retain the old packed block while rows() creates
        # the next. Allow three U64 vectors for elementwise digest operations.
        packed = 40 * min(largest, 2 * ROW_BATCH)
        digest = 8 * largest + packed + 24 * min(largest, ROW_BATCH)
        fields = min(frames, 2) * 40 * panels + max(64 * largest, digest)
        scratch = max(scratch, fields)
    terms.update(geometry=storage, validation=scratch)
    return guard(terms, limit)


def read_array(group, name, shape, dtype="<f8"):
    ds = dataset(group, name, shape, dtype)
    data = ds[:]
    require(np.isfinite(data).all(), f"{ds.name}: nonfinite")
    return data


def check_polygons(group, result, offsets, counts):
    # Integrate signed triangle moments about each loop's local origin.
    points = result["coordinates"]
    for size in np.unique(counts):
        indices = np.flatnonzero(counts == size)
        for first in range(0, len(indices), POLYGON_BATCH):
            i = indices[first : first + POLYGON_BATCH]
            loop = points[offsets[i, None] + np.arange(size)]
            origin = loop.mean(axis=1)
            a = loop - origin[:, None]
            del loop
            b = np.roll(a, -1, axis=1)
            weight = (np.cross(a, b) * result["normal"][i, None]).sum(axis=2)
            twice = weight.sum(axis=1)
            require(
                np.all(twice > 0)
                and np.allclose(twice, 2 * result["area"][i], rtol=1e-10, atol=0),
                f"{group.name}: winding or projected area",
            )
            center = origin + (weight[:, :, None] * (a + b)).sum(axis=1) / (
                3 * twice[:, None]
            )
            require(
                np.allclose(center, result["centroid"][i], rtol=1e-12, atol=1e-13),
                f"{group.name}: inconsistent centroid",
            )
            # Do not retain a batch or its index view into the next iteration.
            del i, origin, a, b, weight, twice, center


def geometry(group, ordered=False):
    require(
        set(group)
        == set(STATIC)
        | {"coordinates", "connectivity"}
        | ({"surfel_cell", "subcell_id"} if ordered else set()),
        f"{group.name}: bad geometry arrays",
    )
    ids = read_array(group, "surfel_id", (None,), "<u8")
    n = len(ids)
    require(
        n > 0 and np.array_equal(ids, np.arange(n, dtype=np.uint64)),
        f"{group.name}: invalid surfel_id order",
    )
    points = read_array(group, "coordinates", (None, 3))
    stream = read_array(group, "connectivity", (None,), "<i8")
    counts = np.empty(n, dtype=np.int64) if ordered else None
    cursor = 0
    for index in range(n):
        label = f"{group.name}/connectivity cell {index}"
        require(cursor + 2 <= len(stream) and stream[cursor] == 3, label)
        count = int(stream[cursor + 1])
        cursor += 2
        loop = stream[cursor : cursor + count]
        require(
            count >= 3
            and len(loop) == count
            and loop.min() >= 0
            and loop.max() < len(points)
            and len(set(loop)) == count,
            label,
        )
        if ordered:
            begin = cursor - 2 * (index + 1)
            require(
                count <= MAX_POLYGON_VERTICES
                and np.array_equal(loop, np.arange(begin, begin + count)),
                label,
            )
            counts[index] = count
        cursor += count
    require(cursor == len(stream), f"{group.name}: extra connectivity")
    result = dict(surfel_id=ids, coordinates=points, connectivity=stream)
    for key in STATIC[1:]:
        result[key] = read_array(group, key, (n, 3) if key in VECTORS else (n,))
    require(
        (result["area"] > 0).all()
        and np.all(np.abs(np.linalg.norm(result["normal"], axis=1) - 1) <= 1e-12),
        f"{group.name}: invalid area or unit normal",
    )
    if ordered:
        cells = result["surfel_cell"] = read_array(group, "surfel_cell", (n, 3), "<i8")
        sub = result["subcell_id"] = read_array(group, "subcell_id", (n,), "<u8")
        order = np.lexsort((sub, *cells.T))
        # P4/P5 store the original signed AMReX indices as I64. The writer
        # checks domain membership. The archive does not carry grid bounds.
        index_limits = np.iinfo(np.int32)
        require(
            cells.min() >= index_limits.min
            and cells.max() <= index_limits.max
            and np.array_equal(order, ids)
            and len(np.unique(sub)) == n,
            f"{group.name}: invalid solid identity or order",
        )
        require(counts.sum() == len(points), f"{group.name}: unused vertices")
        del order
        check_polygons(group, result, np.cumsum(counts) - counts, counts)
    return result


def read_surfaces(groups, regions, motions, ordered=False):
    surfaces = {}
    bodies = set()
    for name in sorted(groups):
        group = child(groups, name)
        attrs = attributes(
            group,
            ("surface_id", "surface_type", "region_id", "body_id", "normal_convention"),
            ("ordering_version",),
        )
        region = attrs["region_id"]
        body = attrs["body_id"]
        require(
            attrs["surface_id"] == name
            and attrs["ordering_version"] == (2 if ordered and body else 1)
            and attrs["normal_convention"] == "outward",
            f"{group.name}: invalid identity, order or normal",
        )
        require(
            attrs["surface_type"] == ("solid" if body else "permeable")
            and (not body or body not in bodies),
            f"{group.name}: invalid body binding",
        )
        bodies.add(body)
        require(
            region in motions
            and child(group, "Motion").id == regions[region]["Motion"].id,
            f"{group.name}: inconsistent motion link to {region}",
        )
        surfaces[name] = dict(
            attributes=attrs,
            geometry=geometry(child(group, "Geometry"), ordered and bool(body)),
        )
    require(surfaces, "empty Surfaces")
    return surfaces


def validate_grid(grid, filename, surface, row):
    attrs = surface["attributes"]
    name = attrs["surface_id"]
    region = attrs["region_id"]
    base = f"{filename}:/Surfaces/{name}"
    require(
        grid.get("GridType") == "Uniform"
        and information(grid)
        == dict(
            Surface=base,
            SurfaceType=attrs["surface_type"],
            BodyId=attrs["body_id"],
            RegionId=region,
            Motion=f"{filename}:/Regions/{region}/Motion",
        ),
        f"{name}: inconsistent XML binding",
    )
    geo = surface["geometry"]
    topology = single(grid, "Topology")
    xyz = single(grid, "Geometry")
    require(
        topology.get("TopologyType") == "Mixed"
        and int(topology.get("NumberOfElements")) == len(geo["area"])
        and xyz.get("GeometryType") == "XYZ",
        f"{name}: geometry or topology mismatch",
    )
    nodes = {"connectivity": topology, "coordinates": xyz}
    for node in grid.findall("Attribute"):
        key = node.attrib["Name"]
        kind = "Vector" if key in VECTORS else "Scalar"
        require(
            key not in nodes
            and node.get("AttributeType") == kind
            and node.get("Center") == "Cell",
            f"{name}: invalid Attribute {key}",
        )
        nodes[key] = node
    require(
        set(nodes) == (set(geo) - {"surfel_cell", "subcell_id"}) | set(DYNAMIC),
        f"{name}: unexpected field list",
    )
    for key, node in nodes.items():
        item = single(node, "DataItem")
        if key in DYNAMIC:
            subpath = f"Fields/{row:08d}"
            n = len(geo["area"])
            shape = (n, 3) if key in VECTORS else (n,)
            number = "Float"
        else:
            subpath = "Geometry"
            shape = geo[key].shape
            number = "Float" if geo[key].dtype.kind == "f" else "Int"
        path = f"{base}/{subpath}/{key}"
        require(
            not len(item)
            and item.get("Format") == "HDF"
            and item.get("NumberType") == number
            and item.get("Precision") == "8"
            and tuple(map(int, item.attrib["Dimensions"].split())) == shape
            and (item.text or "").strip() == path,
            f"invalid DataItem for {path}",
        )


def frame_fields(grid, filename, surfaces, groups, row, *, timeline=False):
    nodes = {}
    for node in grid.findall("Grid"):
        name = node.attrib["Name"]
        require(name not in nodes, f"duplicate grid {name}")
        nodes[name] = node
    require(nodes.keys() == surfaces.keys(), "XML and HDF5 surface sets differ")
    fields = {}
    for name, surface in surfaces.items():
        n = len(surface["geometry"]["area"])
        validate_grid(nodes[name], filename, surface, row)
        if timeline:
            continue
        group = child(child(groups[name], "Fields"), f"{row:08d}")
        require(set(group) == set(DYNAMIC), f"{group.name}: bad field list")
        fields[name] = {
            key: read_array(group, key, (n, 3) if key in VECTORS else (n,))
            for key in DYNAMIC
        }
        require(
            (fields[name]["density"] > 0).all(), f"{group.name}: nonpositive density"
        )
    return fields


INTEGRITY = "P3_ROWS_1"
PORTABLE = "PORTABLE_ROWS_1"
ORDERED_PROFILE = "P4_ROWS_2"
ROTOR_PROFILE = "P5_ROWS_1"
ORDERED = (ORDERED_PROFILE, ROTOR_PROFILE)
MASK = (1 << 64) - 1
PRIME = 1099511628211


def digest(data, seed=14695981039346656037):
    for byte in data:
        seed = ((seed ^ byte) * PRIME) & MASK
    return seed


def rows(key, values, *columns):
    """Match the distributed writer. Return checkpoint and mixed content digests."""
    seed = digest(key.encode())
    raw = mixed = 0
    for first in range(0, len(values), ROW_BATCH):
        # Keep row numbers global and interleave only the current field block.
        part = slice(first, first + ROW_BATCH)
        if columns:
            block = np.column_stack([a[part] for a in (values, *columns)])
        else:
            block = np.ascontiguousarray(values[part])
        octets = block.view(np.uint8).reshape(len(block), -1)
        h = np.arange(first, first + len(block), dtype=np.uint64) + np.uint64(seed)
        for column in octets.T:
            h ^= column
            h *= np.uint64(PRIME)
        raw ^= int(np.bitwise_xor.reduce(h))
        h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
        mixed ^= int(np.bitwise_xor.reduce(h ^ (h >> 31)))
    return raw, mixed


def unsigned(group, key):
    label = f"{group.name}@{key}"
    require(key in group.attrs, f"missing {label}")
    value = np.asarray(group.attrs[key])
    require(value.dtype == np.dtype("<u8") and value.shape == (), f"invalid {label}")
    return int(value)


def portable_context(file):
    """Bind manufactured examples to their metadata, motion and polygon tables."""
    h = hashlib.sha256()

    def add(data):
        h.update(struct.pack("<Q", len(data)))
        h.update(data)

    def attributes(group):
        add(group.name.encode())
        for key, value in sorted(group.attrs.items()):
            add(key.encode())
            add(
                value.encode()
                if isinstance(value, str)
                else np.asarray(value, dtype="<f8").tobytes()
            )

    attributes(file["Metadata"])
    for name in sorted(file["Regions"]):
        attributes(file["Regions"][name]["Motion"])
    for name in sorted(file["Surfaces"]):
        group = file["Surfaces"][name]
        attributes(group)
        for key, data in sorted(group["Geometry"].items()):
            add(key.encode())
            add(data[...].tobytes())
    return int.from_bytes(h.digest()[:8], "little")


def integrity_context(file, info, meta, motions, surfaces):
    group = file["Metadata"]
    if info["Integrity"] == PORTABLE:
        return portable_context(file), None
    solid = any(s["attributes"]["body_id"] for s in surfaces.values())
    profile = info["Integrity"]
    require(
        profile in ORDERED if solid else profile == INTEGRITY,
        "inconsistent integrity profile",
    )
    signature = unsigned(group, "sampling_signature")
    require(
        info.get("SamplingSignature") == str(signature), "sampling signature mismatch"
    )
    extra = attributes(group, integers=("surface_count",), scalars=("time_step",))
    dt = extra["time_step"]
    require(
        dt > 0 and extra["surface_count"] == len(surfaces),
        "invalid time step or surface count",
    )
    if profile == ROTOR_PROFILE:
        require(
            set(motions) == {s["attributes"]["region_id"] for s in surfaces.values()},
            "invalid rotor set",
        )
        for surface in surfaces.values():
            a = surface["attributes"]
            name = a["region_id"]
            m = motions[name]
            require(
                name.startswith("rotor_")
                and name[6:].isascii()
                and name[6:].isdigit()
                and name[6] != "0"
                and name == a["region_id"] == a["body_id"]
                and m["motion_type"] == "uniform_rotation"
                and np.array_equal(m["rotation_axis"], [1.0, 0.0, 0.0])
                and m["reference_time"] == 0.0,
                f"{name}: invalid rotor motion",
            )
    else:
        require(motions == {"fixed": {"motion_type": "fixed"}}, "invalid fixed motion")
    require(
        meta["reference_density"] == 1
        and meta["reference_pressure"] == meta["pressure_density_factor"] == 1 / 3
        and meta["sound_speed"] == np.sqrt(1 / 3),
        "invalid reference quantities",
    )
    interval = meta["interval_steps"]
    begin = meta["start_step"]
    require(
        begin > 0
        and meta["end_step"]
        == ((begin - 1) // interval + meta["committed_count"]) * interval,
        "invalid sampling window",
    )
    context = digest(
        struct.pack("<dqqq", dt, begin, interval, len(surfaces)), signature
    )
    for name, surface in surfaces.items():
        body = surface["attributes"]["body_id"]
        geo = file["Surfaces"][name]["Geometry"]
        value = context ^ (digest(("solid " + body).encode()) if body else 0)
        if profile == ROTOR_PROFILE:
            m = motions[body]
            value ^= digest(
                ("rotation " + body).encode()
                + struct.pack(
                    "<9d",
                    *m["rotation_origin"],
                    *m["rotation_axis"],
                    m["angular_velocity"],
                    m["initial_angle"],
                    m["reference_time"],
                )
            )
        for key, array in surface["geometry"].items():
            if key == "connectivity" and not body:
                require(
                    len(array) == 6 * len(surface["geometry"]["area"]),
                    f"{name}: expected box connectivity",
                )
                array = array.reshape(-1, 6)
            value ^= rows(f"{geo.name}/{key}", array)[1]
        require(value == unsigned(geo, "checksum"), f"{geo.name} checksum mismatch")
    return context, dt


def verify_fields(groups, fields, row, step, time, start, profile):
    context, dt = profile
    require(dt is None or time == step * dt, "time step mismatch")
    stamp = digest(struct.pack("<qdQ", step, time, int(start)), context)
    result = 0
    for name, values in fields.items():
        group = groups[name]["Fields"][f"{row:08d}"]
        raw, mixed = rows(group.name, *(values[key] for key in DYNAMIC))
        require(
            (mixed ^ stamp) == unsigned(group, "checksum"),
            f"{group.name} checksum mismatch",
        )
        result ^= raw
    return result


@contextmanager
def open_pair(entry):
    """Validate the adjacent file locators and header before reading arrays."""
    entry = Path(entry)
    require(entry.suffix.lower() == ".xdmf", "expected an XDMF entry")
    with entry.open("rb") as source:
        stream = xml_stream(source)
        info = next(stream)
        filename, sep, path = info["Metadata"].partition(":")
        require(
            sep
            and path == "/Metadata"
            and Path(filename).name == filename
            and filename.endswith(".h5")
            and "\\" not in filename
            and info["TimeIndex"] == filename + ":/Time",
            "invalid Metadata or TimeIndex locator",
        )
        archive = entry.parent / filename
        require(not archive.is_symlink(), "expected adjacent HDF5 file")
        # Only manufactured offline examples use a portable read-only image.
        # A failed production archive check must never select this path.
        example = info.get("Storage") == "PortableExample"
        with h5py.File(archive, "r") if example else open_archive(archive) as file:
            meta = header(file, info)
            if not example:
                require(meta["solver_version"] == PRODUCER, "unexpected solver_version")
            profile = info.get("Integrity")
            attrs = file["Metadata"].attrs
            require(profile and "integrity" in attrs, "missing integrity declaration")
            require(
                profile == attrs["integrity"]
                and (
                    (
                        profile == PORTABLE
                        and attrs["solver_version"] == "P2-A-synthetic"
                    )
                    if example
                    else profile in (INTEGRITY, *ORDERED)
                ),
                "unknown or inconsistent integrity profile",
            )
            yield source, file, filename, stream, info, meta


def read_frames(entry, *, on_open=None, identify=None, timing=None):
    """Yield committed frames in time order. Exhaust the iterator to validate the tail."""
    yield from _frames(
        entry, on_open=on_open, identify=identify, timing=timing, timeline=False
    )


def read_timeline(entry, *, on_open, identify):
    """Read static geometry and the entire XML/time axis, never the field payload."""
    yield from _frames(
        entry, on_open=on_open, identify=identify, timing=None, timeline=True
    )


def _frames(entry, *, on_open, identify, timing, timeline):
    with open_pair(entry) as (source, file, filename, stream, info, meta):
        if identify is not None:
            identify(source, file)
        count = meta["committed_count"]
        clock = child(file, "Time")
        steps = dataset(clock, "step", (count,), "<i8")
        times = dataset(clock, "time", (count,))
        segments = dataset(clock, "segment_start", (None,), "<i8")
        require(len(segments) > 0 and segments[0] == 0, "invalid first segment")
        segment = 0
        check_replay(file, 0 if timeline else count)
        regions = child(file, "Regions")
        motions = read_motions(regions)
        groups = child(file, "Surfaces")
        surfaces = read_surfaces(
            groups, regions, motions, info.get("Integrity") in ORDERED
        )
        profile = integrity_context(file, info, meta, motions, surfaces)
        if on_open is not None:
            # Borrow handles only for this call. Replay itself accepts irregular times.
            on_open(source, file, times, profile[1])
        for name in surfaces:
            require(
                len(child(groups[name], "Fields")) == count,
                f"{name}: field count differs from committed_count",
            )
        last_time = -np.inf
        last_step = 0
        for row in range(count):
            try:
                grid = next(stream, None)
                require(grid is not None, "missing XML frame")
                if row % 4096 == 0:
                    block_steps = steps[row : row + 4096]
                    block_times = times[row : row + 4096]
                step = int(block_steps[row % 4096])
                time = float(block_times[row % 4096])
                interval = meta["interval_steps"]
                require(
                    last_step < step
                    and meta["start_step"] <= step <= meta["end_step"]
                    and step % interval == 0
                    and (row == 0 or step - last_step == interval),
                    "invalid step or missing sample",
                )
                require(
                    np.isfinite(time)
                    and time > last_time
                    and time == float(single(grid, "Time").attrib["Value"]),
                    "invalid or inconsistent time",
                )
                start = segment < len(segments) and segments[segment] == row
                if start:
                    segment += 1
                    require(
                        segment == len(segments) or row < segments[segment] < count,
                        "invalid segment_start",
                    )
                fields = frame_fields(
                    grid, filename, surfaces, groups, row, timeline=timeline
                )
                if timeline:
                    yield Frame(
                        row,
                        step,
                        time,
                        bool(start),
                        meta,
                        motions,
                        surfaces,
                        {},
                        "timeline-only",
                        0,
                    )
                    last_step, last_time = step, time
                    continue
                if timing is not None:
                    started = perf_counter()
                raw = verify_fields(groups, fields, row, step, time, start, profile)
                for name, values in fields.items():
                    p = values["pressure_fluctuation"]
                    expected = (values["density"] - meta["reference_density"]) * meta[
                        "pressure_density_factor"
                    ]
                    invalid = np.flatnonzero(
                        np.abs(p - expected)
                        > 32 * np.finfo(float).eps * np.maximum(1, np.abs(p))
                    )
                    if invalid.size:
                        raise ValueError(
                            f"{name}: pressure-density mismatch at surfel {invalid[0]}"
                        )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ValueError(f"row {row}: {exc}") from exc
            if timing is not None:
                timing["field_validation_s"] = (
                    timing.get("field_validation_s", 0.0) + perf_counter() - started
                )
            yield Frame(
                row,
                step,
                time,
                bool(start),
                meta,
                motions,
                surfaces,
                fields,
                info["Integrity"],
                raw,
            )
            last_step, last_time = step, time
        require(next(stream, None) is None, "extra XML frame beyond committed_count")


def summarize(entry, *, report=False):
    """Hash logical content, independent of filenames and declaration order."""
    digest = hashlib.sha256()

    def update(value):
        digest.update(
            json.dumps(
                value, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            + b"\n"
        )

    def arrays(mapping):
        for name, data in sorted(mapping.items()):
            update((name, data.shape, data.dtype.str))
            digest.update(memoryview(data).cast("B"))

    result = {}
    for frame in read_frames(entry):
        if frame.row == 0:
            update(frame.metadata)
            update(frame.motions)
            result = dict(
                metadata=frame.metadata,
                motions=frame.motions,
                surfaces={},
                first_step=frame.step,
                first_time=frame.time,
                samples=0,
            )
            for name, surface in frame.surfaces.items():
                update(surface["attributes"])
                arrays(surface["geometry"])
                result["surfaces"][name] = dict(
                    **surface["attributes"], cells=len(surface["geometry"]["area"])
                )
        update((frame.row, frame.step, frame.time, frame.segment_start))
        for name, values in frame.fields.items():
            update(name)
            arrays(values)
            result["samples"] += len(values["density"])
        result.update(last_step=frame.step, last_time=frame.time)
    if report:
        print("Integrity:", frame.integrity, file=sys.stderr)
    result["sha256"] = digest.hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                summarize(args.entry, report=True),
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
            )
        )
    except (
        MemoryError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ET.ParseError,
        RuntimeError,
    ) as error:
        parser.exit(1, f"{args.entry}: {error}\n")
