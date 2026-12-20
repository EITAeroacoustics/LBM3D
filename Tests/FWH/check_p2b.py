"""Check the P2-B layout and replay both the distributed sample and a fresh pair."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from p2a_reference import analytic_faces
from write_p2b import write_pair

HERE = Path(__file__).resolve().parent
FIELDS = ("density", "velocity", "pressure_fluctuation")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def xml_info(node):
    return {i.attrib["Name"]: i.attrib["Value"] for i in node.findall("Information")}


def check_grid(grid, surface, row):
    attrs = surface.attrs
    require(grid.attrib["Name"] == attrs["surface_id"], surface.name)
    require(
        xml_info(grid)
        == {
            "Surface": "fwh.h5:" + surface.name,
            "BodyId": attrs["body_id"],
            "RegionId": attrs["region_id"],
            "Motion": f"fwh.h5:/Regions/{attrs['region_id']}/Motion",
            "SurfaceType": attrs["surface_type"],
        },
        grid.attrib,
    )
    geo = surface["Geometry"]
    topology = grid.find("Topology")
    require(
        topology.get("TopologyType") == "Mixed"
        and int(topology.get("NumberOfElements")) == len(geo["area"]),
        surface.name,
    )
    expected = {"connectivity": topology, "coordinates": grid.find("Geometry")}
    for attr in grid.findall("Attribute"):
        name = attr.attrib["Name"]
        kind = "Vector" if name in ("velocity", "normal", "centroid") else "Scalar"
        require(
            name not in expected
            and attr.get("Center") == "Cell"
            and attr.get("AttributeType") == kind,
            name,
        )
        expected[name] = attr
    require(set(expected) == set(geo) | set(FIELDS), grid.attrib)
    for name, node in expected.items():
        array = node.find("DataItem")
        dataset = surface["Fields"][row][name] if name in FIELDS else geo[name]
        require(
            array.text == "fwh.h5:" + dataset.name and array.get("Format") == "HDF",
            dataset.name,
        )
        require(
            tuple(map(int, array.attrib["Dimensions"].split())) == dataset.shape,
            dataset.name,
        )
        kind = "Int" if name in ("connectivity", "surfel_id") else "Float"
        require(
            array.attrib["NumberType"] == kind and array.attrib["Precision"] == "8",
            dataset.name,
        )


def check_surface(surface, mesh, regions, frames):
    region = mesh["region"]
    attrs = surface.attrs
    require(
        attrs["region_id"] == region
        and attrs["body_id"] == mesh["body"]
        and attrs["surface_type"] == ("solid" if mesh["body"] else "permeable")
        and attrs["normal_convention"] == "outward"
        and attrs["ordering_version"] == 1
        and attrs.get_id("ordering_version").dtype == np.dtype("<i8"),
        surface.name,
    )
    require(
        isinstance(surface.get("Motion", getlink=True), h5py.HardLink)
        and surface["Motion"].id == regions[region]["Motion"].id,
        surface.name,
    )
    geo = surface["Geometry"]
    require(
        set(geo)
        == {"centroid", "normal", "area", "surfel_id", "coordinates", "connectivity"},
        geo.name,
    )
    stream = []
    for element in mesh["elements"]:
        loop = element["vertices"]
        stream.extend((3, len(loop), *loop))
    np.testing.assert_array_equal(geo["connectivity"][:], stream)
    np.testing.assert_array_equal(geo["coordinates"][:], mesh["vertices"])
    np.testing.assert_array_equal(geo["surfel_id"][:], np.arange(len(mesh["elements"])))
    geometry = [
        (c, n, a)
        for name, _, _, c, n, a in analytic_faces(False)
        if name == attrs["surface_id"]
    ]
    for key, values in zip(("centroid", "normal", "area"), zip(*geometry), strict=True):
        np.testing.assert_allclose(geo[key][:], values, atol=1e-12, rtol=0)
    for name, ds in geo.items():
        dtype = {"connectivity": "<i8", "surfel_id": "<u8"}.get(name, "<f8")
        require(ds.dtype == np.dtype(dtype), ds.name)
    rows = surface["Fields"]
    require(set(rows) == {f"{i:08d}" for i in range(len(frames))}, rows.name)
    total = 0
    for i, frame in enumerate(frames):
        group = rows[f"{i:08d}"]
        require(set(group) == set(FIELDS), group.name)
        values = np.asarray(frame["fields"][attrs["surface_id"]])
        for name, ref in zip(
            FIELDS, (values[:, 0], values[:, 1:4], values[:, 4]), strict=True
        ):
            ds = group[name]
            require(ds.dtype == np.dtype("<f8") and ds.shape == ref.shape, ds.name)
            np.testing.assert_array_equal(ds[:], ref)
            total += ds.nbytes
    return total


def verify(entry):
    source = json.loads((HERE / "reference/dual_rotor.json").read_text())
    root = ET.parse(entry).getroot()
    require(root.tag == "Xdmf" and root.get("Version") == "3.0", entry)
    domain = root.find("Domain")
    require(
        xml_info(domain)
        == {
            "Format": "EXAFLOW_FWH_V1",
            "Storage": "PortableExample",
            "Integrity": "PORTABLE_ROWS_1",
            "Metadata": "fwh.h5:/Metadata",
            "TimeIndex": "fwh.h5:/Time",
            "GeometryFrame": "inertial_zero_phase",
            "VelocityFrame": "inertial_absolute",
            "CommittedCount": "4",
        },
        entry,
    )
    with h5py.File(entry.with_suffix(".h5"), "r") as file:
        require(set(file) == {"Metadata", "Time", "Regions", "Surfaces"}, list(file))
        meta = file["Metadata"].attrs
        for key, value in {
            "format": "EXAFLOW_FWH_V1",
            "solver_version": "P2-A-synthetic",
            "geometry_frame": "inertial_zero_phase",
            "velocity_frame": "inertial_absolute",
            "units": "dimensionless",
            "reference_density": 1.0,
            "reference_pressure": 1 / 3,
            "pressure_definition": "p-p0",
            "pressure_density_factor": 1 / 3,
            "sound_speed": (1 / 3) ** 0.5,
            "stress": "pressure_only",
            "start_step": 2,
            "end_step": 8,
            "interval_steps": 2,
            "complete": 1,
            "committed_count": 4,
        }.items():
            require(meta[key] == value, key)
            dtype = meta.get_id(key).dtype
            if isinstance(value, str):
                require(h5py.check_string_dtype(dtype).encoding == "utf-8", key)
            else:
                require(
                    dtype == np.dtype("<i8" if isinstance(value, int) else "<f8"), key
                )
        for key, ref in {
            "step": [2, 4, 6, 8],
            "time": [0.5, 1.0, 1.5, 2.0],
            "segment_start": [0],
        }.items():
            ds = file["Time"][key]
            require(ds.dtype == np.dtype("<f8" if key == "time" else "<i8"), key)
            require(ds.maxshape == (None,), key)
            np.testing.assert_array_equal(ds[:], ref)
        regions = file["Regions"]
        require(set(regions) == set(source["regions"]), list(regions))
        for region, expected in source["regions"].items():
            motion = regions[region]["Motion"].attrs
            if region == "fixed":
                require(motion["motion_type"] == "fixed", region)
                continue
            require(motion["motion_type"] == "uniform_rotation", region)
            for key, ref in zip(
                (
                    "rotation_origin",
                    "rotation_axis",
                    "angular_velocity",
                    "initial_angle",
                    "reference_time",
                ),
                ("origin", "axis", "omega", "angle", "reference_time"),
                strict=True,
            ):
                require(motion.get_id(key).dtype == np.dtype("<f8"), key)
                np.testing.assert_array_equal(motion[key], expected[ref])
        surfaces = file["Surfaces"]
        require(set(surfaces) == set(source["surfaces"]), list(surfaces))
        total = sum(
            check_surface(surfaces[name], mesh, regions, source["frames"])
            for name, mesh in source["surfaces"].items()
        )
        require(total == 3840, total)
        timeline = domain.find("Grid")
        require(timeline.get("CollectionType") == "Temporal", entry)
        for i, (frame, t) in enumerate(
            zip(timeline.findall("Grid"), file["Time/time"][:], strict=True)
        ):
            require(
                frame.get("CollectionType") == "Spatial"
                and float(frame.find("Time").get("Value")) == t,
                i,
            )
            grids = frame.findall("Grid")
            require(
                len(grids) == 4 and {g.get("Name") for g in grids} == set(surfaces), i
            )
            for grid in grids:
                check_grid(grid, surfaces[grid.attrib["Name"]], f"{i:08d}")
    print(
        "PASS P2-B XML + HDF5: 4 surfaces, 3 motions, 4 frames, 3840 field bytes",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pvpython",
        required=True,
        help="ParaView pvpython executable or environment wrapper",
    )
    args = parser.parse_args()
    pv = shutil.which(args.pvpython)
    if not pv:
        parser.error("pvpython is required for acceptance")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "unrelated"
        work.mkdir()
        for label in ("sample", "generated"):
            print("PAIR", label, flush=True)
            folder = root / label
            if label == "generated":
                write_pair(folder)
                folder = folder.rename(root / "relocated")
            else:
                shutil.copytree(HERE / "sample", folder)
            require(
                {p.name for p in folder.iterdir()} == {"fwh.xdmf", "fwh.h5"}, folder
            )
            entry = folder / "fwh.xdmf"
            verify(entry)
            for mode in ("xdmf3", "xdmf2"):
                result = subprocess.run(
                    [
                        Path(pv).resolve(),
                        HERE / "read_p2b_paraview.py",
                        entry,
                        "--reader",
                        mode,
                    ],
                    cwd=work,
                    check=True,
                    timeout=90,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                print(result.stdout, end="", flush=True)
                lines = result.stdout.splitlines()
                expected = [
                    f"{mode} {frame} {frame / 2} {name} {count} full+selected PASS"
                    for frame in (4, 1, 3, 2, 4)
                    for name, count in (
                        ("envelope", 6),
                        ("wall", 6),
                        ("front_blades", 4),
                        ("rear_blades", 8),
                    )
                ]
                actual = [
                    line.rsplit(" ", 2)[0]
                    for line in lines
                    if "full+selected PASS" in line
                ]
                require(
                    actual == expected
                    and any(
                        line.startswith(f"PASS {mode} ParaView ") for line in lines
                    ),
                    (mode, "incomplete ParaView readback", actual),
                )


if __name__ == "__main__":
    main()
