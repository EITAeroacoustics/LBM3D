"""Recover only a checkpoint-authorized sealed stationary prefix into a fresh file pair."""

import argparse
import os
from pathlib import Path
import re
import struct
import tempfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np

if __package__:
    from . import replay as v1
else:
    import replay as v1

require = v1.require


def authorization(checkpoint):
    header = (checkpoint / "Header").read_bytes()
    marker = (checkpoint / "Complete").read_bytes()
    magic = b"LBM3D_RESTART_HDF5_2 "
    require(
        header.startswith(magic)
        and marker == magic + str(v1.digest(header, 0)).encode() + b"\n",
        "invalid checkpoint marker",
    )
    first = header.partition(b"\n")[0].split()
    require(
        len(first) == 4 and first[1].isdigit() and first[2].isdigit(),
        "invalid checkpoint header",
    )
    step = int(first[1])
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
        data = v1.child(src, key, h5py.Dataset)
        require(data.dtype.kind in "fiu" and data.ndim in (1, 2), data.name)
        result = dst.create_dataset(key, data.shape, dtype=data.dtype)
        for first in range(0, len(data), 65536):
            result[first : first + 65536] = data[first : first + 65536]


def copy_prefix(src, dst, step, signature, count, segments):
    meta = v1.child(src, "Metadata")
    require(
        meta.attrs.get("integrity") in (v1.INTEGRITY, v1.ORDERED_PROFILE),
        "repair requires P3_ROWS_1 or P4_ROWS_2 content checksums",
    )
    require(
        v1.unsigned(meta, "sampling_signature") == signature,
        "checkpoint configuration mismatch",
    )
    m = v1.attributes(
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
    out = dst.create_group("Metadata")
    copy_attrs(meta, out)
    for key, value in (("committed_count", count), ("end_step", last), ("complete", 1)):
        out.attrs.modify(key, np.int64(value))
    clock = v1.child(src, "Time")
    target = dst.create_group("Time")
    for key, n in (("step", count), ("time", count), ("segment_start", segments)):
        data = v1.dataset(clock, key, (None,), "<f8" if key == "time" else "<i8")
        require(len(data) >= n, f"short {key}")
        axis = target.create_dataset(
            key, (n,), dtype=data.dtype, maxshape=(None,), chunks=(1024,)
        )
        for i in range(0, n, 65536):
            stop = min(i + 65536, n)
            axis[i:stop] = data[i:stop]
    regions = v1.child(src, "Regions")
    require(set(regions) == {"fixed"}, "expected fixed region")
    motion = v1.child(v1.child(regions, "fixed"), "Motion")
    copy_attrs(motion, dst.create_group("Regions/fixed/Motion"))
    groups = v1.child(src, "Surfaces")
    dst.create_group("Surfaces")
    for name in groups:
        group = v1.child(groups, name)
        require(
            v1.child(group, "Motion").id == motion.id, f"{name}: inconsistent motion"
        )
        surface = dst["Surfaces"].create_group(name)
        copy_attrs(group, surface)
        surface["Motion"] = dst["Regions/fixed/Motion"]
        geo = v1.child(group, "Geometry")
        result = surface.create_group("Geometry")
        copy_attrs(geo, result)
        extra = ("surfel_cell", "subcell_id") if group.attrs["body_id"] else ()
        copy_arrays(geo, result, (*v1.STATIC, "coordinates", "connectivity", *extra))
        fields = v1.child(group, "Fields")
        frames = surface.create_group("Fields")
        for row in range(count):
            frame = v1.child(fields, f"{row:08d}")
            result = frames.create_group(f"{row:08d}")
            copy_attrs(frame, result)
            copy_arrays(frame, result, v1.DYNAMIC)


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
            Format=v1.FORMAT,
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
                    RegionId="fixed",
                    Motion=filename + ":/Regions/fixed/Motion",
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
                for key in (*v1.STATIC, *v1.DYNAMIC):
                    group = geo if key in v1.STATIC else surface["Fields"][f"{row:08d}"]
                    item(
                        ET.SubElement(
                            grid,
                            "Attribute",
                            Name=key,
                            Center="Cell",
                            AttributeType="Vector" if key in v1.VECTORS else "Scalar",
                        ),
                        group[key],
                    )
            out.write(ET.tostring(frame))
        out.write(b"</Grid></Domain></Xdmf>")


def repair(checkpoint, prefix):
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
    with tempfile.TemporaryDirectory(dir=prefix.parent, prefix=".fwh-") as tmp:
        data = Path(tmp) / h5.name
        entry = Path(tmp) / xml.name
        with h5py.File(parent, "r") as src, h5py.File(data, "x") as dst:
            copy_prefix(src, dst, step, signature, count, segments)
            write_entry(dst, entry)
            checksum = 0
            if dst["Metadata"].attrs["integrity"] == v1.ORDERED_PROFILE:
                for name in sorted(dst["Surfaces"]):
                    seal = v1.unsigned(dst["Surfaces"][name]["Geometry"], "checksum")
                    checksum = v1.digest(struct.pack("<Q", seal), checksum)
        starts = 0
        for frame in v1.read_frames(entry):
            require(
                frame.integrity in (v1.INTEGRITY, v1.ORDERED_PROFILE),
                "missing integrity",
            )
            checksum ^= frame.field_digest
            if frame.segment_start:
                checksum ^= v1.digest(f"segment {starts} {frame.row}".encode())
                starts += 1
        require(
            starts == segments and checksum == expected,
            "authorized prefix checksum mismatch",
        )
        # Link without replacing concurrent outputs. Publish the entry last.
        os.link(data, h5)
        try:
            os.link(entry, xml)
        except BaseException:
            if h5.exists() and not h5.is_symlink() and data.samefile(h5):
                h5.unlink()
            raise
    return xml


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, required=True, help="new prefix in an existing directory"
    )
    args = parser.parse_args()
    try:
        print(repair(args.checkpoint, args.output))
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        TypeError,
        ET.ParseError,
    ) as error:
        parser.exit(1, f"FW-H repair: {error}\n")
