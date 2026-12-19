"""Recover only a checkpoint-authorized sealed prefix into a fresh file pair."""

import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np

if __package__:
    from . import replay as v1
else:
    import replay as v1

require = v1.require


def si_authorization(prefix):
    # Only the SI catalog knows how many extra counts each rotor needs.
    # Check every supplied count here, without requiring a solver installation.
    lines = prefix.split(b"\n")
    require(len(lines) >= 5 and not lines[-1], "incomplete SI checkpoint header")
    signature = re.fullmatch(rb"LBM3D_SI_HDF5_1 ([0-9]{1,20})", lines[0])
    require(signature and int(signature[1]) <= v1.MASK, "invalid SI signature")
    clock = re.fullmatch(
        rb"subfiling ([0-9]{1,10}) (-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
        lines[1],
    )
    require(clock is not None, "invalid SI checkpoint header")
    step, mass = int(clock[1]), float(clock[2])
    require(
        0 < step < 2**31 and np.isfinite(mass) and mass > 0, "invalid SI clock or mass"
    )
    ids = []
    for line in lines[2:-1]:
        fields = line.split(b" ")
        require(
            len(fields) >= 2
            and re.fullmatch(rb"-1|0|[1-9][0-9]{0,9}", fields[0])
            and fields[1].isdigit()
            and len(fields[1]) <= 20
            and int(fields[1]) <= v1.MASK,
            "invalid SI domain or identity",
        )
        region = int(fields[0])
        require(
            region < 2**31 and (not ids or region > ids[-1]), "invalid SI domain order"
        )
        ids.append(region)
        for value in fields[2:]:
            require(
                region > 0
                and value.isdigit()
                and len(value) <= 10
                and int(value) < 2**31
                and int(value) % 19 == 0,
                f"invalid SI extra state count in domain {region}",
            )
    require(0 in ids and ids[-1] > 0, "invalid SI domains")
    return step, {f"rotor_{i}" for i in ids if i > 0}


def authorization(checkpoint):
    rotors = None
    header = (checkpoint / "Header").read_bytes()
    marker = (checkpoint / "Complete").read_bytes()
    magic = b"LBM3D_RESTART_HDF5_2 "
    if header.startswith(b"LBM3D_SI_HDF5_1 "):
        require(
            marker == str(v1.digest(header)).encode() + b"\n",
            "invalid SI checkpoint marker",
        )
        step, rotors = si_authorization(header.partition(b"FWH_BOX ")[0])
    else:
        require(
            header.startswith(magic)
            and marker == magic + str(v1.digest(header, 0)).encode() + b"\n",
            "invalid checkpoint marker",
        )
        first = header.partition(b"\n")[0].split()
        require(
            len(first) == 4
            and first[1].isdigit()
            and first[2].isdigit()
            and first[3] == b"subfiling",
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
    return parent, step, signature, count, segments, expected, rotors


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
        meta.attrs.get("integrity") in (v1.INTEGRITY, *v1.ORDERED),
        "repair requires P3_ROWS_1 or ordered wall content checksums",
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
    for region in regions:
        motion = v1.child(v1.child(regions, region), "Motion")
        copy_attrs(motion, dst.create_group(f"Regions/{region}/Motion"))
    groups = v1.child(src, "Surfaces")
    dst.create_group("Surfaces")
    for name in groups:
        group = v1.child(groups, name)
        region = group.attrs["region_id"]
        require(region in regions.keys() and "/" not in region, "invalid region")
        motion = regions[region]["Motion"]
        require(
            v1.child(group, "Motion").id == motion.id, f"{name}: inconsistent motion"
        )
        surface = dst["Surfaces"].create_group(name)
        copy_attrs(group, surface)
        surface["Motion"] = dst[f"Regions/{region}/Motion"]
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
    parent, step, signature, count, segments, expected, rotors = authorization(
        checkpoint
    )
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
        scratch = Path(tmp) / "image"
        with v1.open_archive(parent) as src, h5py.File(scratch, "x") as dst:
            profile = v1.child(src, "Metadata").attrs.get("integrity")
            require(
                (profile == v1.ROTOR_PROFILE) == (rotors is not None),
                "SI checkpoint and rotor archive profile mismatch",
            )
            if rotors is not None:
                missing = set(v1.child(src, "Regions")) - rotors
                require(
                    not missing, f"rotor missing from SI checkpoint: {sorted(missing)}"
                )
            copy_prefix(src, dst, step, signature, count, segments)
            write_entry(dst, entry)
            checksum = 0
            if dst["Metadata"].attrs["integrity"] in v1.ORDERED:
                for name in sorted(dst["Surfaces"]):
                    seal = v1.unsigned(dst["Surfaces"][name]["Geometry"], "checksum")
                    checksum = v1.digest(struct.pack("<Q", seal), checksum)
        subprocess.run(["exaflow_fwh_pack", scratch, data], check=True)
        scratch.unlink()
        starts = 0
        for frame in v1.read_frames(entry):
            require(
                frame.integrity in (v1.INTEGRITY, *v1.ORDERED),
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
        with v1.Stripes(data) as stripes:
            config = stripes.config
            members = [*stripes.paths, config, data, entry]
        config.write_text(
            config.read_text().replace(
                str(data.parent.resolve()), str(h5.parent.resolve())
            )
        )
        linked = []
        try:
            for source in members:
                target = prefix.parent / source.name
                os.link(source, target)
                linked.append((source, target))
        except BaseException:
            for source, target in reversed(linked):
                if (
                    target.exists()
                    and not target.is_symlink()
                    and source.samefile(target)
                ):
                    target.unlink()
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
        subprocess.CalledProcessError,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        TypeError,
        ET.ParseError,
    ) as error:
        parser.exit(1, f"FW-H repair: {error}\n")
