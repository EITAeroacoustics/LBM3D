"""Read the isolated FW-H design fixture with Python, numpy and h5py."""

import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def verify_identity(file, kind, token):
    attrs = file.attrs
    check(text(attrs["format"]) == f"LBM3D_FWH_{kind}", "wrong format")
    check(int(attrs["layout_version"]) == 1, "wrong file version")
    check(text(attrs["components"]) == "rho ux uy uz", "wrong component order")
    for key in ("run_id", "geometry_id", "layout_id", "level"):
        check(text(attrs[key]) == token[key], f"wrong {key}")


def check_geometry(group):
    for field, dtype in {
        "vertices": "<f8",
        "vertex_id": "<i8",
        "offsets": "<i8",
        "connectivity": "<i8",
        "centroid": "<f8",
        "area": "<f8",
        "surfel_id": "<i8",
        "level": "<i4",
        "cell": "<i8",
        "patch_id": "|u1",
    }.items():
        check(group[field].dtype.str == dtype, f"wrong {field} type")
    xyz = group["vertices"][:]
    attrs = group.attrs
    check(text(attrs["cut_scale"]) == "cell", "wrong cut scale")
    for side, bound in (("lower", xyz.min(axis=0)), ("upper", xyz.max(axis=0))):
        shift = bound - attrs["requested_" + side]
        check(np.array_equal(bound, attrs["actual_" + side]), "wrong actual position")
        check(np.array_equal(shift, attrs["shift_" + side]), "wrong shift")
        check(
            np.all(np.abs(shift) <= 0.125) and np.all(bound * 4 % 1 == 0),
            "wrong alignment",
        )
    check(text(attrs["type"]) == "box", "unexpected shape")
    points = group["centroid"][:]
    count = len(points)
    offsets = group["offsets"][:]
    ids = group["connectivity"][:]
    check(count == group.attrs["surfel_count"], "wrong surfel count")
    check(len(np.unique(group["surfel_id"][:])) == count, "duplicate surfel ID")
    check(len(np.unique(group["vertex_id"][:])) == len(xyz), "duplicate vertex ID")
    check(np.all((0 <= ids) & (ids < len(xyz))), "bad connectivity")
    check(
        len(offsets) == count + 1 and offsets[0] == 0 and offsets[-1] == len(ids),
        "wrong polygon offsets",
    )
    # The demo contains rectangular quads only.
    check(np.all(np.diff(offsets) == 4), "unexpected non-quad in demo")
    quads = ids.reshape(-1, 4)
    edges = Counter(
        (i, j) for face in quads.tolist() for i, j in zip(face, face[1:] + face[:1])
    )
    check(
        all(n == 1 and edges[j, i] == 1 for (i, j), n in edges.items()),
        "open surface or bad winding",
    )
    check(len(xyz) - len(edges) // 2 + count == 2, "wrong Euler characteristic")
    polys = xyz[quads]
    check(np.array_equal(polys.mean(axis=1), points), "wrong centroid")
    edges_local = polys - points[:, None, :]
    area_vector = (
        np.cross(edges_local, np.roll(edges_local, -1, axis=1)).sum(axis=1) * 0.5
    )
    check(
        np.array_equal(np.linalg.norm(area_vector, axis=1), group["area"][:]),
        "wrong area",
    )
    patch = group["patch_id"][:].astype(int)
    check(
        np.array_equal(
            area_vector, 0.0625 * np.eye(3)[patch // 2] * (patch % 2 * 2 - 1)[:, None]
        ),
        "inward normal or wrong patch",
    )
    check(np.all(group["level"][:] == 2), "mixed levels")
    check(
        np.all(np.abs(points * 4 - (group["cell"][:] + 0.5)) <= 0.5),
        "wrong parent cell",
    )
    # The fixture's L2 patch spans [28,44) x [20,32) x [20,32).
    lower = np.array([28, 20, 20]) * 4
    upper = np.array([44, 32, 32]) * 4
    check(np.all((xyz * 4 > lower) & (xyz * 4 < upper)), "surface outside L2")
    check(
        np.all(np.floor(points * 4 - 0.5) >= lower)
        and np.all(np.ceil(points * 4 - 0.5) < upper),
        "off-level interpolation support",
    )
    return points, group["surfel_id"][:]


def read_parts(folder, token, surfaces, total, dt):
    times = []
    for index in range(int(token["part_count"])):
        with h5py.File(folder / f"samples_{index:06d}.h5", "r") as file:
            verify_identity(file, "SAMPLES", token)
            check(index == file.attrs["part_index"], "wrong part index")
            for field, dtype in (
                ("level_step", "<i8"),
                ("time", "<f8"),
                ("samples", "<f8"),
            ):
                check(file[field].dtype.str == dtype, f"wrong {field} type")
            steps = file["level_step"][:]
            n = len(steps)
            check(n == file.attrs["frame_count"] and n > 0, "bad frame count")
            check(file["samples"].shape == (n, total, 4), "bad field shape")
            check(np.array_equal(file["time"][:], dt * steps), "wrong physical time")
            for t, step in enumerate(steps):
                times.append(int(step))
                for name, (span, centers, _) in surfaces.items():
                    # Read one surface and one frame at a time.
                    fields = file["samples"][t, span, :]
                    x, y, z = centers.T
                    wanted = np.column_stack(
                        (
                            1 + (step + x + 2 * y + 3 * z) / 1048576,
                            0.02 + x / 65536,
                            (y - 32) / 65536,
                            (z - 32) / 65536,
                        )
                    )
                    check(
                        fields.dtype.str == "<f8"
                        and fields.tobytes() == wanted.tobytes(),
                        f"wrong field at step {step} on surface {name}",
                    )
    return times


def read_demo(folder):
    marker = (folder / "Complete").read_text(encoding="utf-8")
    token = dict(line.split(" = ", 1) for line in marker.splitlines())
    check(token["format"] == "LBM3D_FWH_COMPLETE_V1", "bad completion record")
    check(token["group_names"] == "wake", "bad group")
    token.update({k[5:]: v for k, v in token.items() if k.startswith("wake.")})
    folder = folder / "wake"
    with h5py.File(folder / "geometry.h5", "r") as geo:
        check(text(geo.attrs["group_name"]) == "wake", "wrong group")
        verify_identity(geo, "GEOMETRY", token)
        check(text(geo.attrs["source"]) == "analytic_fixture", "expected the fixture")
        names = text(geo.attrs["surface_names"]).split()
        check(names == ["near", "far"], "wrong surface order")
        for key, expected in {
            "units": "dimensionless",
            "frame": "inertial",
            "association": "surfel_centroid",
        }.items():
            check(text(geo.attrs[key]) == expected, f"wrong {key}")
        check(
            geo.attrs["reference_density"] == 1
            and np.array_equal(geo.attrs["reference_velocity"], [0.02, 0, 0])
            and np.isclose(geo.attrs["sound_speed"], 3**-0.5),
            "wrong reference",
        )
        surfaces = {}
        restart = "parent_run_id" in geo.attrs
        if restart:
            check(
                text(geo.attrs["parent_directory"]) == "../sound-01",
                "wrong parent path",
            )
            for key, expected in {
                "parent_run_id": "demo01",
                "parent_geometry_id": "boxes01",
                "parent_layout_id": "rows01",
                "parent_part_count": 1,
                "parent_frame_count": 3,
                "parent_last_step": 104,
                "restart_coarse_step": 26,
                "sequence_first_step": 102,
            }.items():
                check(text(geo.attrs[key]) == str(expected), f"wrong {key}")
        total = 0
        for name in names:
            part = geo["surfaces"][name]
            begin = int(part.attrs["first_surfel"])
            check(begin == total, "gap or overlap between surfaces")
            centers, stable_ids = check_geometry(part)
            total += len(centers)
            surfaces[name] = (slice(begin, total), centers, stable_ids)
            print(f"{name}  {len(centers)} surfels  {len(part['vertices'])} vertices")
        check(total == geo.attrs["surfel_count"], "surface count mismatch")
        start, end, interval = (
            int(geo.attrs[k]) for k in ("start_step", "end_step", "interval_steps")
        )
        level = int(geo.attrs["level"])
        dt = float(geo.attrs["level_dt"])
        check(
            level == 2 and dt == float(geo.attrs["dt0"]) / 2**level, "wrong level clock"
        )
        check(interval >= 1, "bad interval")
    if restart:
        parent_folder = folder.parent.parent / "sound-01" / "wake"
        prefix = dict(
            run_id="demo01",
            geometry_id="boxes01",
            layout_id="rows01",
            level="2",
            part_count="1",
        )
        parent_surfaces = {}
        start = 105
        with h5py.File(parent_folder / "geometry.h5", "r") as parent:
            verify_identity(parent, "GEOMETRY", prefix)
            for name, (span, points, ids) in surfaces.items():
                old = parent["surfaces"][name]
                check(old.attrs["first_surfel"] == span.start, "wrong parent row start")
                parent_surfaces[name] = (span, *check_geometry(old))
                check(
                    np.array_equal(
                        old["centroid"][:][np.argsort(old["surfel_id"][:])],
                        points[np.argsort(ids)],
                    ),
                    "ID remapping failed",
                )
        check(
            read_parts(parent_folder, prefix, parent_surfaces, total, dt)
            == [102, 103, 104],
            "bad authorized prefix",
        )

    times = read_parts(folder, token, surfaces, total, dt)
    check(
        times
        == list(
            range(
                start, min(end, int(token["stop_coarse_step"]) * 2**level) + 1, interval
            )
        ),
        "missing, duplicate or off-clock frame",
    )
    check(len(times) == int(token["frame_count"]), "total frame count mismatch")
    check(
        (times[0] if times else -1) == int(token["first_step"])
        and (times[-1] if times else -1) == int(token["last_step"]),
        "time bounds mismatch",
    )
    print(f"PASS  steps {times}  {total * 4 * len(times)} FP64 values verified")


if __name__ == "__main__":
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "sound-01"
    )
    read_demo(root)
