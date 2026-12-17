"""Check hand-built double-rotor data against independent analytical values."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from math import cos, dist, hypot, isfinite, pi, sin
from pathlib import Path

from p2a_fixture import fixture, relative_input
from p2a_reference import expected, pose

TOL = 1e-12
FLOW = (0.03125, -0.0625, 0.09375)
REFERENCE = Path(__file__).with_name("reference")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def scale(a, factor):
    return tuple(x * factor for x in a)


def sub(a, b):
    return add(a, scale(b, -1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def rotate(vector, motion, time):
    axis = motion["axis"]
    theta = motion["angle"] + motion["omega"] * (time - motion["reference_time"])
    # Rodrigues formula for the independently evaluated global-axis input.
    return add(
        add(scale(vector, cos(theta)), scale(cross(axis, vector), sin(theta))),
        scale(axis, (1 - cos(theta)) * dot(axis, vector)),
    )


def transform(point, motion, time):
    delta = rotate(sub(point, motion["origin"]), motion, time)
    return add(motion["origin"], delta), scale(
        cross(motion["axis"], delta), motion["omega"]
    )


def polygon(points):
    # Independent triangle fan. Preserve the sign of the input vertex loop.
    area_vector = (0, 0, 0)
    moment = (0, 0, 0)
    area = 0
    a = points[0]
    for b, c in zip(points[1:-1], points[2:], strict=True):
        vector = scale(cross(sub(b, a), sub(c, a)), 0.5)
        weight = hypot(*vector)
        area_vector = add(area_vector, vector)
        area += weight
        moment = add(moment, scale(add(add(a, b), c), weight / 3))
    require(area > 0, "nonpositive area")
    return scale(moment, 1 / area), scale(area_vector, 1 / area), area


class Errors:
    def __init__(self):
        self.worst = {}
        self.regions = {}

    def compare(self, where, label, value, target):
        for axis, (a, b) in enumerate(zip(value, target, strict=True)):
            error = abs(a - b) / max(1, abs(b))
            require(isfinite(error) and error <= TOL, (where, label, axis, a, b))
            if label not in self.worst or error > self.worst[label][0]:
                self.worst[label] = (error, where, axis)
            if isinstance(where, tuple):
                region = {
                    "front_blades": "front",
                    "rear_blades": "rear",
                    "hub": "front",
                }.get(where[0], "fixed")
                if region not in self.regions or error > self.regions[region][0]:
                    self.regions[region] = (error, label, where, axis)


def verify(data, errors, hub=False, shift=0):
    reference = {(r["surface"], r["surfel_id"], r["step"]): r for r in expected(hub)}
    frames = data["frames"]
    require(
        [(r["step"], r["time"]) for r in frames]
        == [(k, k / 4 + shift) for k in (2, 4, 6, 8)],
        "clock",
    )
    binding = {
        "envelope": ("", "fixed"),
        "wall": ("block", "fixed"),
        "front_blades": ("prop_front", "front"),
        "rear_blades": ("prop_rear", "rear"),
    }
    if hub:
        binding["hub"] = ("front_hub", "front")
    require(set(data["surfaces"]) == set(binding), "surfaces")
    require(set(data["regions"]) == {"fixed", "front", "rear"}, "regions")
    for frame in frames:
        require(set(frame["fields"]) == set(binding), "field surfaces")
        for name, values in frame["fields"].items():
            require(
                len(values) == len(data["surfaces"][name]["elements"]), (name, "rows")
            )
    payload = {}
    for name, mesh in data["surfaces"].items():
        require((mesh["body"], mesh["region"]) == binding[name], name)
        motion = data["regions"][mesh["region"]]
        require(
            motion["reference_time"] == shift and tuple(motion["axis"]) == (1, 0, 0),
            name,
        )
        vertices = mesh["vertices"]
        edges = Counter()
        for element in mesh["elements"]:
            index = element["surfel_id"]
            loop = element["vertices"]
            require(
                len(set(loop)) == len(loop)
                and all(0 <= v < len(vertices) for v in loop),
                name,
            )
            edges.update(zip(loop, loop[1:] + loop[:1]))
            points = [vertices[j] for j in loop]
            center, normal, area = polygon(points)
            for frame in frames:
                k, t = frame["step"], frame["time"]
                key = (name, index, k)
                require(key in reference, key)
                ref = reference.pop(key)
                values = tuple(frame["fields"][name][index])
                require(values == tuple(ref["fields"]), (key, "fields"))
                payload[key] = values
                moved = []
                for point in points:
                    position, wall = transform(point, motion, t)
                    target, _, velocity = pose(name, k / 4, point, normal)
                    errors.compare(key, "vertex", position, target)
                    errors.compare(key, "vertex_wall", wall, velocity)
                    moved.append(position)
                for i, a in enumerate(points):
                    for j in range(i):
                        errors.compare(
                            key,
                            "distance",
                            [dist(moved[i], moved[j])],
                            [dist(a, points[j])],
                        )
                centroid, direction, weight = polygon(moved)
                position, wall = transform(center, motion, t)
                errors.compare(key, "centroid", centroid, ref["centroid"])
                errors.compare(key, "position", position, ref["centroid"])
                errors.compare(key, "normal", direction, ref["normal"])
                errors.compare(key, "unit_normal", [hypot(*direction)], [1])
                errors.compare(key, "area", [area, weight], [ref["area"]] * 2)
                errors.compare(key, "wall", wall, ref["wall_velocity"])
                errors.compare(
                    key,
                    "wall_normal",
                    [dot(direction, wall)],
                    [dot(ref["normal"], ref["wall_velocity"])],
                )
                for flow in ((0, 0, 0), FLOW):
                    relative = relative_input(center, motion, t, flow)
                    absolute = add(rotate(relative, motion, t), wall)
                    errors.compare(key, "absolute", absolute, flow)
        require(
            edges
            and set(edges.values()) == {1}
            and all(edges[b, a] == 1 for a, b in edges),
            name,
        )
    require(not reference, "missing rows")
    return payload


def anchors(data, errors):
    for name, x, sign, speed, period in (
        ("front", 2, 1, -pi / 2, 4),
        ("rear", 6, -1, -pi, 2),
    ):
        motion = data["regions"][name]
        point = (x, 4, 4)
        pos, wall = transform(point, motion, 1)
        errors.compare(name, "R01/R02", pos, (x, 3, 4 + sign))
        errors.compare(name, "R01/R02", wall, (0, speed, 0))
        errors.compare(name, "R01/R02", rotate((0, 1, 0), motion, 1), (0, 0, sign))
        errors.compare(
            name, "axis_position", transform((x + 1, 3, 4), motion, 1)[0], (x + 1, 3, 4)
        )
        errors.compare(name, "axis", transform((x + 1, 3, 4), motion, 1)[1], (0, 0, 0))
        errors.compare(
            name,
            "period",
            transform(point, motion, period)[0],
            transform(point, motion, 0)[0],
        )
    stopped = dict(data["regions"]["rear"], omega=0)
    pos, wall = transform((6, 4, 4), stopped, 2)
    errors.compare("rear", "stopped", pos, (6, 3, 5))
    errors.compare("rear", "stopped", wall, (0, 0, 0))


def render(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export",
        type=Path,
        help="write the P2-A inputs and analytical rows into a new directory",
    )
    args = parser.parse_args()
    data = fixture()
    errors = Errors()
    anchors(data, errors)
    baseline = verify(data, errors)
    reordered = deepcopy(data)
    for name in ("regions", "surfaces"):
        reordered[name] = dict(reversed(reordered[name].items()))
    for frame in reordered["frames"]:
        frame["fields"] = dict(reversed(frame["fields"].items()))
    for mesh in reordered["surfaces"].values():
        mesh["elements"].reverse()
    require(verify(reordered, errors) == baseline, "permutation")
    require(verify(fixture(shift=10), errors, shift=10) == baseline, "shift")
    augmented = verify(fixture(hub=True), errors, hub=True)
    require(len(baseline) == 96 and len(augmented) == 112, "rows")
    require(len(set(baseline.values())) == len(baseline), "field identity")
    require(all(augmented[k] == v for k, v in baseline.items()), "shared region")
    if args.export:
        args.export.mkdir()
        (args.export / "dual_rotor.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        (args.export / "analytic.jsonl").write_text(
            "".join(render(r) + "\n" for r in expected())
        )
    directory = args.export or REFERENCE
    saved = json.loads((directory / "dual_rotor.json").read_text())
    require(
        saved == json.loads(render(data)),
        "fixture differs from declared geometry or fields",
    )
    require(verify(saved, errors) == baseline, "fixture replay")
    rows = (directory / "analytic.jsonl").read_text().splitlines()
    for saved_row, target in zip(map(json.loads, rows), expected(), strict=True):
        key = (target["surface"], target["surfel_id"], target["step"])
        for name in ("surface", "surfel_id", "step", "time"):
            require(saved_row[name] == target[name], (key, name))
        require(tuple(saved_row["fields"]) == baseline[key], (key, "stored fields"))
        for name in ("centroid", "normal", "wall_velocity"):
            errors.compare(key, name, saved_row[name], target[name])
        errors.compare(key, "area", [saved_row["area"]], [target["area"]])
    print(
        json.dumps(dict(metrics=errors.worst, regions=errors.regions), sort_keys=True)
    )
    print(
        "PASS P2-A: 24 x 4 = 96 samples, 3840 bytes; with hub 28 x 4 = 112 samples, 4480 bytes"
    )


if __name__ == "__main__":
    main()
