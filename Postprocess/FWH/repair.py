"""Recover only a checkpoint-authorized sealed prefix into a fresh file pair."""

import argparse
from math import exp, isfinite, prod
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np

if __package__:
    from . import replay
    from .mpio import publish
else:
    import replay
    from mpio import publish

require = replay.require
CLOCK_CHUNK = 1024


def eb_model(model, levels):
    # Match ModelOptions::AppendIdentity through the refinement marker. PGE
    # alone adds the logarithmic law and transition, before any sponge policy.
    prefix, _, identity = model.partition(b" smagorinsky=")
    if not 2 <= levels <= 17 or b" wall=" in prefix or b" turbulence=" in prefix:
        return False
    match = re.fullmatch(
        rb"v1 cs=(?P<cs>\S+) closure=v1 filter_width_ratio=(?P<width>\S+)"
        rb" wall=eb_wmles=v1 geometry=eb2_v25 reconstruction=j_v1"
        rb" sample=connected_v1 height=(?P<height>\S+) law=(?P<law>spalding|pge)"
        rb" inner_kappa=(?P<inner_kappa>\S+) inner_B=(?P<inner_B>\S+)"
        rb"(?: pge_kappa=(?P<pge_kappa>\S+) pge_B=(?P<pge_B>\S+) yplus=5,35)?"
        rb"(?: type_ii_tau=positive_molecular_v1)? coarse_fine=chen2006_v1",
        identity,
    )
    if not match or (match["law"] == b"pge") != (match["pge_kappa"] is not None):
        return False
    values = {}
    for key, token in match.groupdict().items():
        if key == "law" or token is None:
            continue
        if not re.fullmatch(rb"-?\d+(?:\.\d+)?(?:e[+-]\d+)?", token):
            return False
        value = values[key] = float(token)
        if not isfinite(value) or (not key.endswith("_B") and value <= 0):
            return False
    # Mirror PhysicsParameters.H and EbWallParameters.H. Both evaluation
    # orders of the squared LES coefficient must be representable.
    c = values["cs"] * values["width"]
    kappa = values["inner_kappa"]
    try:
        factor = exp(-kappa * values["inner_B"])
    except OverflowError:
        return False
    return (
        values["height"] <= 2
        and c * c > 0
        and isfinite(18 * c * c)
        and isfinite(18 * (c * c))
        and factor > 0
        and isfinite(kappa * factor)
        and isfinite(720 / kappa)
        and (match["law"] != b"pge" or isfinite(values["pge_kappa"] * values["pge_B"]))
    )


def authorization(checkpoint):
    header = (checkpoint / "Header").read_bytes()
    marker = (checkpoint / "Complete").read_bytes()
    magic = b"LBM3D_RESTART_HDF5_3 "
    require(
        header.startswith(magic)
        and marker == magic + str(replay.digest(header, 0)).encode() + b"\n",
        "invalid checkpoint marker",
    )
    first = header.partition(b"\n")[0].split()
    require(
        first[3:] == [b"mpio", b"storage=2"]
        and first[1].isdigit()
        and first[2].isdigit(),
        "invalid checkpoint header",
    )
    step = int(first[1])
    levels = int(first[2])
    lines = header.splitlines()
    require(0 < levels and 2 * levels + 1 < len(lines), "invalid checkpoint levels")
    model = lines[2 * levels + 1].split(b" static=", 1)[0]
    require(
        eb_model(model, levels)
        if b" wall=eb_wmles" in model
        else model.endswith(b" turbulence=laminar wall=resolved")
        or b" turbulence=laminar wall=resolved coarse_fine=" in model
        or (
            b" smagorinsky=v1 cs=" in model
            and b" closure=v1 filter_width_ratio=" in model
            and (
                b" wall=resolved" in model
                or (
                    b" wall=spalding=v1 kappa=" in model
                    and re.search(
                        rb" reflection=(same_cell|shifted_centered)_v1(?: |$)", model
                    )
                )
            )
        ),
        "missing current checkpoint model identity",
    )
    require(header.count(b"\nFWH_BOX ") == 1, "expected one FWH_BOX record")
    record = re.search(
        rb'\nFWH_BOX 1 (\d+) (\d+) (\d+) (\d+) "((?:[^"\\\r\n]|\\["\\])*)"\n\Z', header
    )
    require(record is not None, "unsupported checkpoint extension or trailing data")
    signature, count, segments, expected = map(int, record.groups()[:4])
    name = re.sub(rb'\\(["\\])', rb"\1", record[5])
    parent = Path(os.fsdecode(name))
    require(
        0 < segments <= count <= step and parent.is_absolute(),
        "empty or invalid authorized prefix",
    )
    require(
        parent.is_file() and not parent.is_symlink(),
        f"expected original regular file {parent}",
    )
    return parent, step, signature, count, segments, expected


def copy_attrs(source, dest):
    for key, value in source.attrs.items():
        dest.attrs[key] = value


def copy_arrays(src, dst, names):
    # Copy logical datasets only. Do not import links, virtual data or old tails.
    require(set(src) == set(names), f"{src.name}: unexpected arrays")
    for key in names:
        data = replay.child(src, key, h5py.Dataset)
        require(data.dtype.kind in "fiu" and data.ndim in (1, 2), data.name)
        result = dst.create_dataset(key, data.shape, dtype=data.dtype)
        for first in range(0, len(data), 65536):
            result[first : first + 65536] = data[first : first + 65536]


def prefix_end(src, step, signature, count):
    meta = replay.child(src, "Metadata")
    require(meta.attrs.get("format") == replay.FORMAT, "unexpected FW-H format")
    require(
        meta.attrs.get("solver_version") == replay.PRODUCER, "unexpected solver_version"
    )
    require(
        meta.attrs.get("integrity") in (replay.INTEGRITY, replay.ORDERED_PROFILE),
        "repair requires P3_ROWS_1 or ordered wall content checksums",
    )
    require(
        replay.unsigned(meta, "sampling_signature") == signature,
        "checkpoint configuration mismatch",
    )
    m = replay.attributes(
        meta,
        integers=(
            "start_step",
            "interval_steps",
            "end_step",
            "committed_count",
            "complete",
        ),
    )
    begin, interval = m["start_step"], m["interval_steps"]
    committed, end = m["committed_count"], m["end_step"]
    require(
        begin > 0 and interval > 0 and m["complete"] in (0, 1),
        "invalid schedule or complete",
    )
    first = (begin - 1) // interval
    require(
        committed >= count
        and end % interval == 0
        and end >= (first + committed) * interval
        and (not m["complete"] or end == (first + committed) * interval),
        "invalid parent commit",
    )
    last = (first + count) * interval
    require(
        last <= step and (count == committed or step < last + interval),
        "invalid authorized step",
    )
    return last


def prefix_bytes(src, count, segments):
    # Only the authorized rows are copied. V2 has five FP64 values per panel
    # per frame. Count geometry once per surface, never follow Motion aliases.
    chunks = sum((n + CLOCK_CHUNK - 1) // CLOCK_CHUNK for n in (count, count, segments))
    size = chunks * CLOCK_CHUNK * 8
    groups = replay.child(src, "Surfaces")
    for name in groups:
        geo = replay.child(replay.child(groups, name), "Geometry")
        size += 40 * count * len(replay.dataset(geo, "surfel_id", (None,), "<u8"))
        for key in geo:
            data = replay.child(geo, key, h5py.Dataset)
            size += prod(data.shape) * data.dtype.itemsize
    return size


def check_space(directory, stage, required):
    # Include the MPIO user block. Actual space depends on HDF5 metadata,
    # filesystem allocation and concurrent writers.
    required += 512
    free = shutil.disk_usage(directory).free
    require(
        free >= required,
        f"insufficient disk space for {stage} in {directory}: "
        f"estimated={required} available={free} bytes",
    )


def copy_prefix(src, dst, last, count, segments):
    meta = replay.child(src, "Metadata")
    out = dst.create_group("Metadata")
    copy_attrs(meta, out)
    for key, value in (("committed_count", count), ("end_step", last), ("complete", 1)):
        out.attrs.modify(key, np.int64(value))
    clock = replay.child(src, "Time")
    target = dst.create_group("Time")
    for key, n in (("step", count), ("time", count), ("segment_start", segments)):
        data = replay.dataset(clock, key, (None,), "<f8" if key == "time" else "<i8")
        require(len(data) >= n, f"short {key}")
        axis = target.create_dataset(
            key, (n,), dtype=data.dtype, maxshape=(None,), chunks=(CLOCK_CHUNK,)
        )
        for i in range(0, n, 65536):
            stop = min(i + 65536, n)
            axis[i:stop] = data[i:stop]
    regions = replay.child(src, "Regions")
    for region in regions:
        motion = replay.child(replay.child(regions, region), "Motion")
        copy_attrs(motion, dst.create_group(f"Regions/{region}/Motion"))
    groups = replay.child(src, "Surfaces")
    dst.create_group("Surfaces")
    for name in groups:
        group = replay.child(groups, name)
        region = group.attrs["region_id"]
        require(region in regions.keys() and "/" not in region, "invalid region")
        motion = regions[region]["Motion"]
        require(
            replay.child(group, "Motion").id == motion.id,
            f"{name}: inconsistent motion",
        )
        surface = dst["Surfaces"].create_group(name)
        copy_attrs(group, surface)
        surface["Motion"] = dst[f"Regions/{region}/Motion"]
        geo = replay.child(group, "Geometry")
        result = surface.create_group("Geometry")
        copy_attrs(geo, result)
        extra = ("surfel_cell", "subcell_id") if group.attrs["body_id"] else ()
        copy_arrays(
            geo, result, (*replay.STATIC, "coordinates", "connectivity", *extra)
        )
        fields = replay.child(group, "Fields")
        frames = surface.create_group("Fields")
        for row in range(count):
            frame = replay.child(fields, f"{row:08d}")
            result = frames.create_group(f"{row:08d}")
            copy_attrs(frame, result)
            copy_arrays(frame, result, replay.DYNAMIC)


def write_entry(file, entry):
    filename = entry.with_suffix(".h5").name
    meta = file["Metadata"].attrs

    def info(node, **items):
        for key, value in items.items():
            ET.SubElement(node, "Information", Name=key, Value=str(value))

    def item(node, data):
        element = ET.SubElement(
            node,
            "DataItem",
            Dimensions=" ".join(map(str, data.shape)),
            Format="HDF",
            NumberType="Float" if data.dtype.kind == "f" else "Int",
            Precision="8",
        )
        element.text = filename + ":" + data.name

    with entry.open("xb") as out:
        domain = ET.Element("Domain")
        info(
            domain,
            Format=replay.FORMAT,
            Integrity=meta["integrity"],
            SamplingSignature=meta["sampling_signature"],
            Metadata=filename + ":/Metadata",
            TimeIndex=filename + ":/Time",
            GeometryFrame=meta["geometry_frame"],
            VelocityFrame=meta["velocity_frame"],
            CommittedCount=meta["committed_count"],
        )
        out.write(b'<Xdmf Version="3.0"><Domain>')
        for node in domain:
            out.write(ET.tostring(node))
        out.write(b'<Grid Name="FWH" GridType="Collection" CollectionType="Temporal">')
        times = file["Time/time"]
        for row in range(len(times)):
            frame = ET.Element(
                "Grid",
                Name=f"frame_{row}",
                GridType="Collection",
                CollectionType="Spatial",
            )
            ET.SubElement(frame, "Time", Value=format(times[row], ".17g"))
            for name, surface in file["Surfaces"].items():
                grid = ET.SubElement(frame, "Grid", Name=name, GridType="Uniform")
                info(
                    grid,
                    Surface=filename + ":" + surface.name,
                    SurfaceType=surface.attrs["surface_type"],
                    BodyId=surface.attrs["body_id"],
                    RegionId=surface.attrs["region_id"],
                    Motion=filename
                    + ":/Regions/"
                    + surface.attrs["region_id"]
                    + "/Motion",
                )
                geo = surface["Geometry"]
                item(
                    ET.SubElement(
                        grid,
                        "Topology",
                        TopologyType="Mixed",
                        NumberOfElements=str(len(geo["area"])),
                    ),
                    geo["connectivity"],
                )
                item(
                    ET.SubElement(grid, "Geometry", GeometryType="XYZ"),
                    geo["coordinates"],
                )
                for key in (*replay.STATIC, *replay.DYNAMIC):
                    group = (
                        geo if key in replay.STATIC else surface["Fields"][f"{row:08d}"]
                    )
                    item(
                        ET.SubElement(
                            grid,
                            "Attribute",
                            Name=key,
                            Center="Cell",
                            AttributeType="Vector"
                            if key in replay.VECTORS
                            else "Scalar",
                        ),
                        group[key],
                    )
            out.write(ET.tostring(frame))
        out.write(b"</Grid></Domain></Xdmf>")


def repair(checkpoint, prefix, driver="mpio"):
    require(driver == "mpio", "invalid output driver")
    parent, step, signature, count, segments, expected = authorization(checkpoint)
    require(
        re.fullmatch(r"[a-zA-Z0-9_.-]+", prefix.name)
        and prefix.name not in (".", ".."),
        "invalid output basename",
    )
    h5 = prefix.parent / (prefix.name + ".h5")
    xml = prefix.parent / (prefix.name + ".xdmf")
    for path in (xml, h5):
        require(not os.path.lexists(path), f"output exists: {path}")
    pack = shutil.which("exaflow_fwh_pack")
    require(
        pack is not None,
        "exaflow_fwh_pack not found or not executable. Add the matching ExaFlow "
        "CPU installation's bin directory to PATH.",
    )
    with tempfile.TemporaryDirectory(dir=prefix.parent, prefix=".fwh-") as tmp:
        data = Path(tmp) / h5.name
        entry = Path(tmp) / xml.name
        scratch = Path(tmp) / "image"
        with replay.open_archive(parent) as src:
            last = prefix_end(src, step, signature, count)
            # The final verification will replay this authorized prefix.
            replay.check_replay(src, count)
            # The private image and MPIO copy coexist on the output filesystem.
            # Publication uses hard links, so it needs no third copy.
            check_space(
                prefix.parent, "repair staging", 2 * prefix_bytes(src, count, segments)
            )
            with h5py.File(scratch, "x") as dst:
                copy_prefix(src, dst, last, count, segments)
                write_entry(dst, entry)
                checksum = 0
                if dst["Metadata"].attrs["integrity"] == replay.ORDERED_PROFILE:
                    for name in sorted(dst["Surfaces"]):
                        seal = replay.unsigned(
                            dst["Surfaces"][name]["Geometry"], "checksum"
                        )
                        checksum = replay.digest(struct.pack("<Q", seal), checksum)
        # The image (including metadata) and XML now occupy real space.
        check_space(prefix.parent, "MPIO repack", scratch.stat().st_size)
        # Keep the repaired archive private until its frame digests match.
        subprocess.run([pack, scratch, data, "mpio-v2"], check=True)
        require(replay.storage_driver(data) == driver, "unexpected repair driver")
        scratch.unlink()
        starts = 0
        for frame in replay.read_frames(entry):
            require(
                frame.integrity in (replay.INTEGRITY, replay.ORDERED_PROFILE),
                "missing integrity",
            )
            checksum ^= frame.field_digest
            if frame.segment_start:
                checksum ^= replay.digest(f"segment {starts} {frame.row}".encode())
                starts += 1
        require(
            starts == segments and checksum == expected,
            "authorized prefix checksum mismatch",
        )
        publish(prefix.parent, data, entry)
    return xml


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="new prefix in an existing directory"
    )
    parser.add_argument(
        "--hdf5-driver",
        choices=("mpio",),
        default="mpio",
        help="storage for the new pair only (default: mpio)",
    )
    args = parser.parse_args()
    try:
        print(repair(args.checkpoint, args.output, args.hdf5_driver))
    except (
        subprocess.CalledProcessError,
        MemoryError,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        TypeError,
        ET.ParseError,
    ) as error:
        parser.exit(1, f"FW-H repair: {error}\n")
