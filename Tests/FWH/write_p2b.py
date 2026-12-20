"""P2-B only: write the four-surface manufactured fixture, never solver data."""

import argparse
import runpy
import struct
import json
from math import sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from check_p2a import polygon

SOURCE = Path(__file__).with_name("reference") / "dual_rotor.json"
FORMAT = "EXAFLOW_FWH_V1"
FIELDS = {"density": 0, "velocity": slice(1, 4), "pressure_fluctuation": 4}


def geometry(group, mesh):
    vertices = mesh["vertices"]
    elements = sorted(mesh["elements"], key=lambda e: e["surfel_id"])
    stream = []
    metrics = []
    for entry in elements:
        loop = entry["vertices"]
        stream.extend([3, len(loop), *loop])
        metrics.append(polygon([vertices[i] for i in loop]))
    group.create_dataset("coordinates", data=vertices, dtype="<f8")
    group.create_dataset("connectivity", data=stream, dtype="<i8")
    group.create_dataset(
        "surfel_id", data=[e["surfel_id"] for e in elements], dtype="<u8"
    )
    for name, values in zip(("centroid", "normal", "area"), zip(*metrics), strict=True):
        group.create_dataset(name, data=values, dtype="<f8")


def time_axis(group, name, values):
    # The logical series is extendible. The chunk length is specific to this fixture.
    group.create_dataset(
        name,
        data=values,
        maxshape=(None, *values.shape[1:]),
        chunks=(2, *values.shape[1:]),
    )


def write_h5(file, data):
    frames = data["frames"]
    metadata = file.create_group("Metadata").attrs
    metadata.update(
        format=FORMAT,
        solver_version="P2-A-synthetic",
        units="dimensionless",
        geometry_frame="inertial_zero_phase",
        velocity_frame="inertial_absolute",
        reference_density=1.0,
        reference_pressure=1 / 3,
        sound_speed=sqrt(1 / 3),
        pressure_density_factor=1 / 3,
        pressure_definition="p-p0",
        stress="pressure_only",
        start_step=2,
        end_step=8,
        interval_steps=2,
        committed_count=len(frames),
    )
    clock = file.create_group("Time")
    for key, dtype in (("step", "<i8"), ("time", "<f8")):
        time_axis(clock, key, np.array([f[key] for f in frames], dtype=dtype))
    clock.create_dataset("segment_start", data=[0], dtype="<i8", maxshape=(None,))
    for region, item in data["regions"].items():
        motion = file.create_group(f"Regions/{region}/Motion")
        motion.attrs["motion_type"] = (
            "fixed" if region == "fixed" else "uniform_rotation"
        )
        if region != "fixed":
            for key, source in (
                ("rotation_origin", "origin"),
                ("rotation_axis", "axis"),
                ("angular_velocity", "omega"),
                ("initial_angle", "angle"),
                ("reference_time", "reference_time"),
            ):
                motion.attrs.create(key, item[source], dtype="<f8")
    for name, mesh in data["surfaces"].items():
        surface = file.create_group(f"Surfaces/{name}")
        surface.attrs.update(
            surface_id=name,
            body_id=mesh["body"],
            region_id=mesh["region"],
            surface_type="solid" if mesh["body"] else "permeable",
            normal_convention="outward",
            ordering_version=1,
        )
        surface["Motion"] = file[f"Regions/{mesh['region']}/Motion"]
        geometry(surface.create_group("Geometry"), mesh)
        fields = surface.create_group("Fields")
        for index, frame in enumerate(frames):
            row = fields.create_group(f"{index:08d}")
            values = np.array(frame["fields"][name], dtype="<f8")
            for key, component in FIELDS.items():
                row.create_dataset(key, data=values[:, component])
    metadata["complete"] = 1


def info(parent, key, value):
    ET.SubElement(parent, "Information", Name=key, Value=value)


def dims(shape):
    return " ".join(map(str, shape))


def array(parent, dataset):
    shape = dataset.shape
    # ParaView 5.10 narrows XDMF UInt/8 to uint32. Stable row IDs fit Int/8.
    kind = "Float" if dataset.dtype.kind == "f" else "Int"
    node = ET.SubElement(
        parent,
        "DataItem",
        Dimensions=dims(shape),
        Format="HDF",
        NumberType=kind,
        Precision="8",
    )
    node.text = f"fwh.h5:{dataset.name}"


def xdmf(file):
    codec = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "Postprocess/FWH/replay.py")
    )
    file["Metadata"].attrs["integrity"] = codec["PORTABLE"]
    context = codec["portable_context"](file)
    starts = set(file["Time/segment_start"][:])
    for row, (step, time) in enumerate(zip(file["Time/step"], file["Time/time"])):
        stamp = codec["digest"](
            struct.pack("<qdQ", step, time, int(row in starts)), context
        )
        for surface in file["Surfaces"].values():
            group = surface["Fields"][f"{row:08d}"]
            values = np.column_stack([group[key][:] for key in codec["DYNAMIC"]])
            group.attrs["checksum"] = np.uint64(codec["rows"](group.name, values)[1] ^ stamp)
    root = ET.Element("Xdmf", Version="3.0")
    domain = ET.SubElement(root, "Domain")
    for key, value in (
        ("Format", FORMAT),
        ("Storage", "PortableExample"),
        ("Integrity", codec["PORTABLE"]),
        ("Metadata", "fwh.h5:/Metadata"),
        ("TimeIndex", "fwh.h5:/Time"),
        ("GeometryFrame", "inertial_zero_phase"),
        ("VelocityFrame", "inertial_absolute"),
    ):
        info(domain, key, value)
    info(domain, "CommittedCount", str(file["Metadata"].attrs["committed_count"]))
    series_grid = ET.SubElement(
        domain, "Grid", Name="FWH", GridType="Collection", CollectionType="Temporal"
    )
    for index, time in enumerate(file["Time/time"]):
        frame = ET.SubElement(
            series_grid,
            "Grid",
            Name=f"frame_{index}",
            GridType="Collection",
            CollectionType="Spatial",
        )
        ET.SubElement(frame, "Time", Value=str(float(time)))
        for name, surface in file["Surfaces"].items():
            grid = ET.SubElement(frame, "Grid", Name=name, GridType="Uniform")
            region = surface.attrs["region_id"]
            info(grid, "Surface", "fwh.h5:" + surface.name)
            info(grid, "SurfaceType", surface.attrs["surface_type"])
            info(grid, "BodyId", surface.attrs["body_id"])
            info(grid, "RegionId", region)
            info(grid, "Motion", f"fwh.h5:/Regions/{region}/Motion")
            geo = surface["Geometry"]
            topology = ET.SubElement(
                grid,
                "Topology",
                TopologyType="Mixed",
                NumberOfElements=str(len(geo["area"])),
            )
            array(topology, geo["connectivity"])
            array(
                ET.SubElement(grid, "Geometry", GeometryType="XYZ"), geo["coordinates"]
            )
            for field in ("surfel_id", "centroid", "normal", "area", *FIELDS):
                kind = (
                    "Vector"
                    if field in ("centroid", "normal", "velocity")
                    else "Scalar"
                )
                attr = ET.SubElement(
                    grid, "Attribute", Name=field, AttributeType=kind, Center="Cell"
                )
                if field in FIELDS:
                    array(attr, surface[f"Fields/{index:08d}/{field}"])
                else:
                    array(attr, geo[field])
    ET.indent(root)
    return ET.ElementTree(root)


def write_pair(folder):
    data = json.loads(SOURCE.read_text())
    folder.mkdir()
    with h5py.File(folder / "fwh.h5", "x") as file:
        write_h5(file, data)
        tree = xdmf(file)
    tree.write(folder / "fwh.xdmf", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    write_pair(parser.parse_args().folder)
