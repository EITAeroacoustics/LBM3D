"""Motion checks through real V1 archives, with independent +x component oracles."""

import hashlib
from itertools import combinations
import json
from math import dist, pi
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_p2a import polygon
from check_p2c import permute
from p2a_fixture import fixture, relative_input
from p2a_reference import analytic_faces, expected, pose
from write_p2b import write_h5, xdmf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from Postprocess.FWH.motion import RigidPose, moving_surfaces  # noqa: E402
from Postprocess.FWH.replay import read_frames  # noqa: E402

TOL = 1e-12


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


class Errors:
    def __init__(self):
        self.worst = {}
        self.flow_error = {}

    def check(self, region, where, key, actual, ref):
        actual = np.asarray(actual)
        ref = np.asarray(ref)
        require(actual.shape == ref.shape, (where, key, actual.shape, ref.shape))
        error = np.abs(actual - ref) / np.maximum(1, np.abs(ref))
        value = float(error.max())
        require(value <= TOL, (region, where, key, value, actual, ref))
        if key == "absolute_velocity":
            case = where[0]
            self.flow_error[case] = max(self.flow_error.get(case, 0.0), value)
        group = self.worst.setdefault(region, {})
        if key not in group or value > group[key][0]:
            group[key] = [value, *where, int(error.argmax())]


def write_case(folder, data, flow, relative):
    folder.mkdir()
    with h5py.File(folder / "fwh.h5", "w") as file:
        write_h5(file, data)
        if flow is not None:
            # Test-only input adapter. Convert relative flow once before publication.
            for row, frame in enumerate(data["frames"]):
                for name, mesh in data["surfaces"].items():
                    region = mesh["region"]
                    group = file["Surfaces"][name]
                    centers = group["Geometry/centroid"][:]
                    velocity = np.broadcast_to(flow, centers.shape)
                    if relative:
                        source = data["regions"][region]
                        local = np.array(
                            [
                                relative_input(point, source, frame["time"], flow)
                                for point in centers
                            ]
                        )
                        state = RigidPose.at(dict(group["Motion"].attrs), frame["time"])
                        _, wall = state.transform(centers)
                        velocity = state.rotate(local) + wall
                    group[f"Fields/{row:08d}/velocity"][:] = velocity
                    frame["fields"][name] = [
                        (rho, *v, p)
                        for (rho, _, _, _, p), v in zip(
                            frame["fields"][name], velocity, strict=True
                        )
                    ]
        tree = xdmf(file)
    entry = folder / "fwh.xdmf"
    tree.write(entry, encoding="utf-8", xml_declaration=True)
    return entry


def anchors(frame, errors, case):
    if frame.step != 4:
        return
    for region, x, sign, speed, period in (
        ("front", 2, 1, -pi / 2, 4),
        ("rear", 6, -1, -pi, 2),
    ):
        motion = frame.motions[region]
        state = RigidPose.at(motion, frame.time)
        point = np.array([x, 4.0, 4.0])
        location = (case, frame.step, region + "_blades", "vertex 2")

        def check(key, value, ref):
            errors.check(region, location, key, value, ref)

        position, wall = state.transform(point)
        check("hand_position", position, [x, 3, 4 + sign])
        check("hand_normal", state.rotate(np.array([0.0, 1.0, 0.0])), [0, 0, sign])
        check("hand_wall", wall, [0, speed, 0])
        axis_point = np.array([x + 1.0, 3.0, 4.0])
        axis_pos, axis_wall = state.transform(axis_point)
        check("axis_position", axis_pos, axis_point)
        check("axis_wall", axis_wall, np.zeros(3))
        vertices = frame.surfaces[region + "_blades"]["geometry"]["coordinates"]
        start = motion["reference_time"]
        before = RigidPose.at(motion, start)
        after = RigidPose.at(motion, start + period)
        for i, vertex in enumerate(vertices):
            location = (case, int(4 * period), region + "_blades", f"vertex {i}")
            for key, current, original in zip(
                ("period_position", "period_wall"),
                after.transform(vertex),
                before.transform(vertex),
                strict=True,
            ):
                check(key, current, original)
        if region == "rear":
            location = (case, frame.step, "rear_blades", "vertex 2")
            stopped = RigidPose.at(dict(motion, angular_velocity=0.0), frame.time)
            pos, wall = stopped.transform(point)
            check("stopped_phase", pos, [6, 3, 5])
            check("stopped_wall", wall, np.zeros(3))


def check_surface(case, frame, name, surface, mesh, records, errors, flow, elapsed):
    region = mesh["region"]

    def check(index, key, value, ref):
        errors.check(region, (case, frame.step, name, index), key, value, ref)

    points = mesh["vertices"]
    require(len(points) == len(surface.coordinates), (case, name))
    for i, vertex in enumerate(points):
        position, _, wall = pose(name, elapsed, vertex, (0, 0, 0))
        check(f"vertex {i}", "vertex", surface.coordinates[i], position)
        check(f"vertex {i}", "vertex_wall", surface.vertex_velocity[i], wall)
    for i, j in combinations(range(len(points)), 2):
        check(
            f"vertices {i}/{j}",
            "distance",
            dist(surface.coordinates[i], surface.coordinates[j]),
            dist(points[i], points[j]),
        )
    for i, element in enumerate(mesh["elements"]):
        ref = records[name, frame.step, i]
        for key in ("centroid", "normal", "area", "wall_velocity"):
            check(i, key, getattr(surface, key)[i], ref[key])
        check(i, "unit_normal", np.linalg.norm(surface.normal[i]), 1.0)
        check(
            i,
            "normal_velocity",
            surface.normal_velocity[i],
            np.dot(ref["wall_velocity"], ref["normal"]),
        )
        check(
            i,
            "absolute_velocity",
            surface.velocity[i],
            flow if flow is not None else ref["fields"][1:4],
        )
        # Cross-check actual winding and area using the transformed polygon itself.
        center, normal, area = polygon(
            [surface.coordinates[j] for j in element["vertices"]]
        )
        check(i, "polygon_centroid", center, surface.centroid[i])
        check(i, "polygon_area", area, surface.area[i])
        check(i, "outward", normal, ref["normal"])
    require(
        surface.velocity.tobytes() == frame.fields[name]["velocity"].tobytes(),
        (case, name, "changed inertial velocity"),
    )


def verify(entry, data, case, errors, shift=0.0, flow=None):
    hub = "hub" in data["surfaces"]
    records = {(r["surface"], r["step"], r["surfel_id"]): r for r in expected(hub)}
    digest = hashlib.sha256()
    samples = 0
    for frame, source in zip(read_frames(entry), data["frames"], strict=True):
        require(
            frame.step == source["step"] and frame.time == frame.step / 4 + shift, case
        )
        if case != "offset":
            anchors(frame, errors, case)
        else:
            # Different time origins on the same step defeat inference from step/4.
            for name, _, i, center, normal, _ in analytic_faces(False):
                region = data["surfaces"][name]["region"]
                elapsed = source["time"] - data["regions"][region]["reference_time"]
                point, direction, wall = pose(name, elapsed, center, normal)
                records[name, frame.step, i].update(
                    centroid=point, normal=direction, wall_velocity=wall
                )
        moved = dict(moving_surfaces(frame))
        require(moved.keys() == data["surfaces"].keys(), case)
        for name, surface in moved.items():
            mesh = data["surfaces"][name]
            geo = frame.surfaces[name]["geometry"]
            np.testing.assert_array_equal(geo["coordinates"], mesh["vertices"])
            np.testing.assert_array_equal(
                geo["surfel_id"], np.arange(len(mesh["elements"]))
            )
            elapsed = source["time"] - data["regions"][mesh["region"]]["reference_time"]
            check_surface(
                case, frame, name, surface, mesh, records, errors, flow, elapsed
            )
            digest.update(name.encode())
            for array in vars(surface).values():
                digest.update(array.tobytes())
            fields = frame.fields[name]
            values = np.column_stack(
                (fields["density"], fields["velocity"], fields["pressure_fluctuation"])
            )
            require(
                values.tobytes()
                == np.array(source["fields"][name], dtype="<f8").tobytes(),
                (case, name, frame.step, "archive fields"),
            )
            samples += len(values)
    require(samples == len(records), case)
    print("PASS", case, samples, "samples", samples * 40, "bytes", digest.hexdigest())
    return digest.digest()


def main():
    errors = Errors()
    baseline = verify(HERE / "sample/fwh.xdmf", fixture(), "sample", errors)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "pair"
        for case, hub, shift in (
            ("permuted", False, 0.0),
            ("shifted", False, 10.0),
            ("hub", True, 0.0),
            ("offset", False, 10.0),
        ):
            data = fixture(hub, shift)
            if case == "offset":
                data["regions"]["front"]["reference_time"] = 9.875
                data["regions"]["rear"]["reference_time"] = 10.25
            entry = write_case(folder, data, None, False)
            if case == "permuted":
                permute(entry, "combined")
            result = verify(entry, data, case, errors, shift)
            if case in ("permuted", "shifted"):
                require(result == baseline, (case, "motion changed"))
            if case == "offset":
                require(result != baseline, "ignored regional clocks")
            shutil.rmtree(folder)
        for label, flow in (
            ("rest", (0.0, 0.0, 0.0)),
            ("uniform", (0.125, -0.0625, 0.03125)),
        ):
            for relative in (False, True):
                case = label + ("_relative" if relative else "_absolute")
                data = fixture(shift=10.0)
                entry = write_case(folder, data, flow, relative)
                verify(entry, data, case, errors, 10.0, flow)
                shutil.rmtree(folder)
    print(json.dumps(errors.flow_error, sort_keys=True, allow_nan=False))
    print(json.dumps(errors.worst, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
