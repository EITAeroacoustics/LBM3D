"""Standalone reader for an LBM3D FW-H V1/V2/V3 segment and authorized ancestors (NumPy and h5py)."""

import argparse
import math
import re
from pathlib import Path

import h5py
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def string(obj, key):
    value = obj.attrs[key]
    dtype = obj.attrs.get_id(key).dtype
    require(
        isinstance(value, bytes)
        and value
        and len(value) == dtype.itemsize
        and not value.endswith(b" "),
        key,
    )
    return value.decode("utf-8")


def number(obj, key, dtype="<i8", shape=()):
    attr = obj.attrs.get_id(key)
    require(attr.shape == shape and attr.dtype.str == dtype, key)
    value = obj.attrs[key]
    require(np.isfinite(value).all(), key)
    return value if shape else value.item()


def dataset(obj, key, dtype, shape):
    data = obj[key]
    require(
        data.dtype.str == dtype
        and data.shape == shape
        and not data.id.get_create_plist().get_nfilters(),
        data.name,
    )
    return data


MASK = (1 << 64) - 1
LIMIT = 1 << 53


def fingerprint(data, seed):
    for byte in data:
        seed = ((seed ^ byte) * 1099511628211) & MASK
    return seed


def anchor(path):
    result = 0
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            block = stream.read(1 << 20)
            if not block:
                return result
            result ^= fingerprint(block, offset)


def mix(value):
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def rows_digest(frame, first, data):
    # uint64 wraps exactly like the shared C++ wire contract.
    keys = np.arange(first, first + len(data), dtype=np.uint64)
    keys = mix(keys + np.uint64(mix(frame)))
    for component in data.view("<u8").T:
        keys = mix(keys ^ component)
    return int(np.bitwise_xor.reduce(keys))


def check_integer(fields, key, path):
    # Python int() accepts underscores and Unicode digits, unlike the MPI reader.
    require(key in fields, f"{path} missing {key}")
    value = fields[key]
    require(re.fullmatch("[+-]?[0-9]+", value), f"{path} {key} invalid integer {value}")


def manifest(root):
    fields = {}
    path = Path(root) / "Complete"
    for index, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        key, sep, value = line.partition(" = ")
        require(
            sep
            and key
            and key not in fields
            and value
            and "#" not in line
            and key == key.strip()
            and value == value.strip(),
            f"{path}:{index} invalid or duplicate field {line}",
        )
        fields[key] = value
    require(
        fields["format"]
        in ("LBM3D_FWH_COMPLETE_V1", "LBM3D_FWH_COMPLETE_V2", "LBM3D_FWH_COMPLETE_V3"),
        "segment format",
    )
    names = fields["group_names"].split(" ")
    require(
        names == sorted(set(names))
        and all(re.fullmatch("[a-z][a-z0-9_]*", x) for x in names),
        "group names",
    )
    check_integer(fields, "stop_coarse_step", path)
    require(int(fields["stop_coarse_step"]) >= 0, "negative stop step")
    return fields


def geometry(face, level, first, version=1):
    kind = string(face, "type")
    require(
        kind in ("box", "cylinder", "sphere", "implicit")
        and string(face, "cut_scale") in ("cell", "half_cell"),
        "surface type",
    )

    def vector(key, n=3):
        return number(face, key, "<f8", (n,))

    if kind == "box":
        for side in ("lower", "upper"):
            require(
                np.array_equal(
                    vector("actual_" + side) - vector("requested_" + side),
                    vector("shift_" + side),
                ),
                side,
            )
    elif kind == "implicit":
        require(
            string(face, "expression")
            and string(face, "sign") == "positive_inside"
            and number(face, "search_explicit", "|u1") in (0, 1)
            and (vector("search_lower") < vector("search_upper")).all(),
            "implicit parameters",
        )
    else:
        vector("center")
        require(number(face, "radius", "<f8") > 0, "radius")
        if kind == "cylinder":
            require(
                string(face, "axis") in ("x", "y", "z")
                and number(face, "length", "<f8") > 0
                and np.array_equal(
                    vector("actual_caps", 2) - vector("requested_caps", 2),
                    vector("shift_caps", 2),
                ),
                "caps",
            )
    count = number(face, "surfel_count")
    require(
        0 < count <= LIMIT - first and number(face, "first_surfel") == first,
        "surface range",
    )
    vertices = len(face["vertex_id"])
    require(vertices * 24 < 1 << 63, "vertex byte count overflow")
    for key, size in [("vertex_id", vertices), ("surfel_id", count)]:
        ids = dataset(face, key, "<i8", (size,))[:]
        require((ids >= 0).all() and len(np.unique(ids)) == size, key)
    xyz = dataset(face, "vertices", "<f8", (vertices, 3))[:]
    centers = dataset(face, "centroid", "<f8", (count, 3))[:]
    area = dataset(face, "area", "<f8", (count,))[:]
    dataset(face, "cell", "<i8", (count, 3))
    levels = dataset(face, "level", "<i4", (count,))[:]
    cut = number(face, "cut_level") if version == 2 else level
    require(level <= cut < 31 and ((levels >= level) & (levels <= cut)).all(), "level")
    patches = dataset(face, "patch_id", "|u1", (count,))[:]
    require((patches <= {"box": 5, "cylinder": 2}.get(kind, 0)).all(), "patch id")
    offsets = dataset(face, "offsets", "<i8", (count + 1,))[:]
    require(
        offsets[0] == 0
        and (offsets >= 0).all()
        and (np.diff(offsets) >= 3).all()
        and int(offsets[-1]) * 24 < 1 << 63,
        "offsets",
    )
    links = dataset(face, "connectivity", "<i8", (int(offsets[-1]),))[:]
    require(
        (links >= 0).all()
        and (links < vertices).all()
        and len(np.unique(links)) == vertices,
        "vertex references",
    )
    following = np.roll(links, -1)
    following[offsets[1:] - 1] = links[offsets[:-1]]
    edges = np.column_stack([links, following])
    ordered = np.unique(edges, axis=0)
    require(
        len(ordered) == len(edges)
        and np.array_equal(ordered, np.unique(edges[:, ::-1], axis=0)),
        "unpaired edges",
    )
    origin = np.repeat(centers, np.diff(offsets), axis=0)
    vectors = (
        np.add.reduceat(
            np.cross(xyz[links] - origin, xyz[following] - origin), offsets[:-1], axis=0
        )
        * 0.5
    )
    require(
        np.isfinite(vectors).all()
        and np.isfinite(area).all()
        and (area > 0).all()
        and np.allclose(np.linalg.norm(vectors, axis=1), area, rtol=1e-10, atol=4e-13)
        and ((centers - centers[0]) * vectors).sum() > 0,
        "area or orientation",
    )
    return count


class _Segment:
    """Read one named group. Only the manifest authorizes part indices."""

    def __init__(self, root, name, fields):
        require(name in fields["group_names"].split(), name)
        self.path = Path(root) / name
        self.name = name
        self.run = fields["run_id"]
        self.version = 1 if fields["format"] == "LBM3D_FWH_COMPLETE_V1" else 2
        self.seal = (
            fields[f"{name}.seal"]
            if fields["format"] == "LBM3D_FWH_COMPLETE_V3"
            else "legacy"
        )
        require(
            self.seal == "legacy" or re.fullmatch("[0-9a-f]{16}", self.seal),
            "invalid seal",
        )

        def field(key):
            return fields[f"{name}.{key}"]

        self.token = {
            "run_id": self.run,
            "geometry_id": field("geometry_id"),
            "layout_id": field("layout_id"),
        }
        self.level = int(field("level"))
        require(0 <= self.level < 31, "invalid level")
        self.count = int(field("frame_count"))
        self.parts = int(field("part_count"))
        require(
            0 <= self.parts <= self.count and bool(self.parts) == bool(self.count),
            "part count",
        )
        self.spans = {}
        with h5py.File(self.path / "geometry.h5") as file:
            self.identity(file, "GEOMETRY")
            require(
                ("integrity_version" in file.attrs) == (self.seal != "legacy")
                and (self.seal == "legacy" or number(file, "integrity_version") == 1),
                "invalid integrity version",
            )
            for key, value in dict(
                group_name=name,
                units="dimensionless",
                frame="inertial",
                association="surfel_centroid",
                source="lbm3d",
            ).items():
                require(string(file, key) == value, key)
            self.dt = number(file, "level_dt", "<f8")
            require(
                self.dt > 0 and self.dt == number(file, "dt0", "<f8") / 2**self.level,
                "level dt",
            )
            self.density = number(file, "reference_density", "<f8")
            self.velocity = number(file, "reference_velocity", "<f8", (3,))
            sound = number(file, "sound_speed", "<f8")
            speed = math.hypot(*self.velocity)
            require(
                self.density > 0
                and abs(sound - 1 / np.sqrt(3)) < 1e-15
                and speed < sound,
                f"invalid reference group={name} run={self.run} reference_density={self.density} "
                f"reference_velocity magnitude={speed} requires positive density and "
                f"speed < sound_speed={sound} (expected 1/sqrt(3))",
            )
            self.start = number(file, "start_step")
            self.interval = number(file, "interval_steps")
            end = number(file, "end_step")
            require(
                self.start >= 0
                and self.interval > 0
                and (end == -1 or end >= self.start),
                "clock",
            )
            self.end = end
            self.stop = int(fields["stop_coarse_step"])
            require(
                0 <= self.stop <= (LIMIT >> self.level)
                and max(self.start, self.interval, end, self.count, self.parts)
                <= LIMIT,
                "step overflow",
            )
            self.origin = self.start
            self.sequence = self.start
            self.parent = None
            self.restart = -1
            if "restart_coarse_step" in file.attrs:
                self.restart = number(file, "restart_coarse_step")
                require(0 <= self.restart <= self.stop, "restart bounds")
                self.sequence = number(file, "sequence_first_step")
                self.start += (
                    max(
                        0,
                        1
                        + ((self.restart << self.level) - self.origin) // self.interval,
                    )
                    * self.interval
                )
            else:
                require("sequence_first_step" not in file.attrs, "unexpected sequence")
            require(
                0 <= self.sequence <= LIMIT and self.start <= LIMIT, "step overflow"
            )
            if "parent_run_id" in file.attrs:
                require(self.restart >= 0, "missing restart")
                parent_root = Path(root) / string(file, "parent_directory")
                parent_fields = dict(
                    format=fields["format"],
                    group_names=name,
                    run_id=string(file, "parent_run_id"),
                    stop_coarse_step=self.restart,
                )
                parent_fields[f"{name}.level"] = self.level
                for key in ("geometry_id", "layout_id"):
                    parent_fields[f"{name}.{key}"] = string(file, "parent_" + key)
                for key in ("frame_count", "part_count", "last_step"):
                    parent_fields[f"{name}.{key}"] = number(file, "parent_" + key)
                if self.seal != "legacy":
                    parent_fields[f"{name}.seal"] = string(file, "parent_seal")
                else:
                    parent_fields["format"] = f"LBM3D_FWH_COMPLETE_V{self.version}"
                self.parent = (parent_root, parent_fields)
            else:
                require(
                    self.sequence == self.start
                    and not any(key.startswith("parent_") for key in file.attrs),
                    "invalid sequence root",
                )
            stop = self.stop << self.level
            if end >= 0:
                stop = min(stop, end)
            require(
                self.count == max(0, 1 + (stop - self.start) // self.interval),
                "missing or extra frames",
            )
            if f"{name}.first_step" in fields:
                require(
                    int(field("first_step")) == (self.start if self.count else -1),
                    "manifest start",
                )
            require(
                int(field("last_step"))
                == (
                    self.start + (self.count - 1) * self.interval if self.count else -1
                ),
                "manifest end",
            )
            first = 0
            for label in string(file, "surface_names").split(" "):
                require(
                    re.fullmatch("[a-z][a-z0-9_]*", label) and label not in self.spans,
                    label,
                )
                count = geometry(
                    file["surfaces"][label], self.level, first, self.version
                )
                self.spans[label] = slice(first, first + count)
                first += count
            self.rows = number(file, "surfel_count")
            require(
                self.rows == first <= LIMIT
                and set(file["surfaces"]) == set(self.spans),
                "geometry coverage",
            )

    def identity(self, file, kind):
        require(
            string(file, "format") == "LBM3D_FWH_" + kind
            and number(file, "layout_version") == self.version
            and number(file, "level") == self.level
            and string(file, "components") == "rho ux uy uz",
            "file header",
        )
        for key, value in self.token.items():
            require(
                re.fullmatch("[a-zA-Z0-9_-]+", value) and string(file, key) == value,
                key,
            )

    def frames(self, surface=None, *, structure=False):
        """Yield (absolute level step, time, [surface rows,4]) in file order."""
        span = slice(None) if surface is None else self.spans[surface]
        seen = 0
        chunks = (self.rows + 32767) // 32768
        width = (self.rows + chunks - 1) // chunks
        sealed = self.seal != "legacy"
        seal = anchor(self.path / "geometry.h5") if sealed else 0
        for part in range(self.parts):
            where = f"{self.run}/{self.name}/samples_{part:06d}.h5"
            with h5py.File(self.path / f"samples_{part:06d}.h5") as file:
                self.identity(file, "SAMPLES")
                n = number(file, "frame_count")
                require(
                    0 < n <= self.count - seen
                    and n * self.rows * 32 < 1 << 63
                    and number(file, "part_index") == part
                    and set(file) == {"samples", "level_step", "time"},
                    "part metadata",
                )
                steps = dataset(file, "level_step", "<i8", (n,))
                times = dataset(file, "time", "<f8", (n,))
                samples = dataset(file, "samples", "<f8", (n, self.rows, 4))
                require(
                    samples.chunks == (1, width, 4)
                    and samples.maxshape == (None, self.rows, 4)
                    and steps.maxshape == (n,)
                    and times.maxshape == (n,),
                    "storage layout",
                )
                axis = 0
                sums = {
                    label: 0
                    for label in self.spans
                    if surface is None or label == surface
                }
                for i in range(n):
                    step = self.start + seen * self.interval
                    require(
                        steps[i] == step and times[i] == step * self.dt,
                        f"time axis {where}",
                    )
                    if sealed:
                        axis ^= mix(mix(mix(i) ^ step) ^ int(times[i].view("<u8")))
                    if structure:
                        seen += 1
                        continue
                    frame = samples[i, span, :]
                    if sealed:
                        for label in sums:
                            rows = self.spans[label]
                            sums[label] ^= rows_digest(
                                i, rows.start, frame[rows] if surface is None else frame
                            )
                    require(
                        np.isfinite(frame).all() and (frame[:, 0] > 0).all(),
                        f"nonphysical sample {where}",
                    )
                    seen += 1
                    yield step, step * self.dt, frame
                if sealed:
                    words = string(file, "integrity")
                    require(
                        len(words) == 16 * (1 + len(self.spans))
                        and words[:16] == f"{axis:016x}",
                        f"axis checksum mismatch {where}",
                    )
                    seal = fingerprint(words.encode("ascii"), mix(mix(seal ^ part) ^ n))
                    require(
                        string(file, "prefix_seal") == f"{seal:016x}",
                        f"geometry or volume seal mismatch {where}",
                    )
                    if not structure:
                        for j, label in enumerate(self.spans, 1):
                            if label in sums:
                                require(
                                    words[16 * j : 16 * j + 16]
                                    == f"{sums[label]:016x}",
                                    f"sample checksum mismatch {where} {label}",
                                )
        require(seen == self.count, "frame count")
        require(
            not sealed or self.seal == f"{seal:016x}",
            f"geometry or volume seal mismatch {self.run}/{self.name}",
        )


class Series(_Segment):
    """Complete leaf plus exactly the prefixes authorized by its parent links.

    count and parts describe the leaf. frames() returns the entire sequence,
    with all ancestors reordered to the leaf geometry.
    """

    def __init__(self, root, name):
        fields = manifest(root)
        for key in ("level", "part_count", "frame_count", "first_step", "last_step"):
            check_integer(fields, f"{name}.{key}", Path(root) / "Complete")
        super().__init__(root, name, fields)
        require(
            fields["format"] != "LBM3D_FWH_COMPLETE_V3" or self.seal != "legacy",
            "missing V3 leaf seal",
        )
        self.segments = [self]
        runs = {self.run}
        child = self
        while child.parent:
            directory, fields = child.parent
            require(fields["run_id"] not in runs, "cycle in parent chain")
            parent = _Segment(directory, name, fields)
            require(
                parent.token["geometry_id"] == self.token["geometry_id"]
                and list(parent.spans.items()) == list(self.spans.items())
                and parent.sequence == self.sequence
                and parent.origin == self.origin
                and parent.dt == self.dt
                and parent.interval == self.interval
                and parent.density == self.density
                and np.array_equal(parent.velocity, self.velocity)
                and (child.end < 0 or 0 <= parent.end <= child.end),
                "incompatible parent",
            )
            runs.add(parent.run)
            self.segments.append(parent)
            child = parent
        self.segments.reverse()
        self.total = 0
        for segment in self.segments:
            self.total += segment.count
            stop = segment.stop << self.level
            if self.end >= 0:
                stop = min(stop, self.end)
            require(
                self.total == max(0, 1 + (stop - self.sequence) // self.interval),
                "missing historical frames",
            )

    def verify(self, *, structure=False):
        """Exhaust every authorized volume. Legacy content lacks a trusted digest."""
        for segment in self.segments:
            if segment is not self:
                self.permutation(segment, None)
            for _ in _Segment.frames(segment, structure=structure):
                pass

    def permutation(self, segment, surface):
        with (
            h5py.File(self.path / "geometry.h5") as leaf,
            h5py.File(segment.path / "geometry.h5") as old,
        ):
            indices = []
            for name, span in self.spans.items():
                if surface is not None and surface != name:
                    continue
                target = leaf["surfaces"][name]
                source = old["surfaces"][name]
                ids = source["surfel_id"][:]
                ordered = np.argsort(ids)
                wanted = target["surfel_id"][:]
                require(
                    np.array_equal(ids[ordered], np.sort(wanted)), "stable IDs differ"
                )
                rows = ordered[np.searchsorted(ids[ordered], wanted)]
                for key in ("centroid", "area", "cell", "patch_id"):
                    require(
                        np.array_equal(source[key][:][rows], target[key][:]),
                        "geometry differs",
                    )
                indices.append(rows + (span.start if surface is None else 0))
            return np.concatenate(indices)

    def frames(self, surface=None):
        if surface is not None:
            require(surface in self.spans, "unknown surface")
        for segment in self.segments:
            order = None if segment is self else self.permutation(segment, surface)
            for step, time, values in _Segment.frames(segment, surface):
                yield step, time, values if order is None else values[order]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--structure", action="store_true")
    args = parser.parse_args()
    branch = None
    for group in manifest(args.directory)["group_names"].split():
        series = Series(args.directory, group)
        links = [
            (segment.run, segment.restart, segment.stop) for segment in series.segments
        ]
        require(branch is None or links == branch, "conflicting group branches")
        branch = links
        series.verify(structure=args.structure)
        print(
            "mode=structure" if args.structure else "mode=full",
            "legacy_missing_digest"
            if any(item.seal == "legacy" for item in series.segments)
            else "sealed",
        )
        print(
            group,
            "level",
            series.level,
            "rows",
            series.rows,
            "parts",
            series.parts,
            "frames",
            series.count,
            "sequence_frames",
            series.total,
        )
