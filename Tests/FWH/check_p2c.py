"""Verify isolated replay, independent declaration permutations and V2 failures."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from p2a_reference import analytic_faces
from write_p2b import xdmf

HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1] / "Postprocess/FWH/replay.py"
sys.path.insert(0, str(MODULE.parent))
from replay import open_archive, read_frames, summarize  # noqa: E402


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def compare(entry):
    source = json.loads((HERE / "reference/dual_rotor.json").read_text())
    records = [
        json.loads(line)
        for line in (HERE / "reference/analytic.jsonl").read_text().splitlines()
    ]
    expected = {(r["surface"], r["step"], r["surfel_id"]): r for r in records}
    require(len(expected) == len(records) == 96, "reference keys")
    worst = 0.0
    for row, (frame, sample) in enumerate(
        zip(read_frames(entry), source["frames"], strict=True)
    ):
        require(
            (frame.row, frame.step, frame.time, frame.segment_start)
            == (row, sample["step"], sample["time"], row == 0),
            row,
        )
        require(frame.motions.keys() == source["regions"].keys(), frame.motions)
        for region, ref in source["regions"].items():
            motion = (
                {"motion_type": "fixed"}
                if region == "fixed"
                else dict(
                    motion_type="uniform_rotation",
                    rotation_origin=ref["origin"],
                    rotation_axis=ref["axis"],
                    angular_velocity=ref["omega"],
                    initial_angle=ref["angle"],
                    reference_time=ref["reference_time"],
                )
            )
            require(frame.motions[region] == motion, region)
        require(
            frame.surfaces.keys() == frame.fields.keys() == source["surfaces"].keys(),
            row,
        )
        for name, mesh in source["surfaces"].items():
            surface = frame.surfaces[name]
            attrs = surface["attributes"]
            require(
                (attrs["surface_id"], attrs["region_id"], attrs["body_id"])
                == (name, mesh["region"], mesh["body"]),
                name,
            )
            geo = surface["geometry"]
            np.testing.assert_array_equal(geo["coordinates"], mesh["vertices"])
            stream = []
            for element in mesh["elements"]:
                loop = element["vertices"]
                stream.extend([3, len(loop), *loop])
            np.testing.assert_array_equal(geo["connectivity"], stream)
            np.testing.assert_array_equal(
                geo["surfel_id"], np.arange(len(mesh["elements"]))
            )
            fields = frame.fields[name]
            for i, identity in enumerate(geo["surfel_id"]):
                record = expected.pop((name, frame.step, int(identity)))
                require(record["time"] == frame.time, name)
                values = np.array(
                    [
                        fields["density"][i],
                        *fields["velocity"][i],
                        fields["pressure_fluctuation"][i],
                    ],
                    dtype="<f8",
                )
                require(
                    values.tobytes()
                    == np.asarray(record["fields"], dtype="<f8").tobytes(),
                    (row, name, i),
                )
        for name, _, i, center, normal, area in analytic_faces(False):
            for key, ref in (("centroid", center), ("normal", normal), ("area", area)):
                data = frame.surfaces[name]["geometry"][key][i]
                error = np.max(abs(data - ref) / np.maximum(1, np.abs(ref)))
                require(error <= 1e-12, (row, name, i, key, error))
                worst = max(worst, error)
    require(not expected, "unread reference samples")
    return worst


def permute(entry, mode):
    archive = entry.with_suffix(".h5")
    with h5py.File(archive, "r+") as file:
        for key, flag in (("Regions", "regions"), ("Surfaces", "surfaces")):
            if mode not in (flag, "combined"):
                continue
            # Relink within the same file to preserve the shared Motion objects.
            file.move(key, "original")
            old = file["original"]
            group = file.create_group(key, track_order=True)
            for name in reversed(list(old)):
                group[name] = old[name]
            del file["original"]
    with h5py.File(archive, "r") as file:
        for key, flag in (("Regions", "regions"), ("Surfaces", "surfaces")):
            require(
                list(file[key])
                == sorted(file[key], reverse=mode in (flag, "combined")),
                key,
            )
    if mode in ("xml", "combined"):
        tree = ET.parse(entry)
        for index, frame in enumerate(tree.findall("Domain/Grid/Grid")):
            nodes = frame.findall("Grid")
            offset = 1 + index % 3
            frame[:] = [frame.find("Time"), *nodes[offset:], *nodes[:offset]]
        tree.write(entry, encoding="utf-8", xml_declaration=True)
    if mode == "combined":
        archive.rename(archive.with_name("data renamed.h5"))
        entry.write_text(entry.read_text().replace("fwh.h5:", "data renamed.h5:"))


def negative_cases(entry):
    original = entry.read_text()
    archive = entry.with_suffix(".h5")
    for old, new, reason in (
        ("fwh.h5:/Metadata", "../fwh.h5:/Metadata", "locator"),
        ('Name="RegionId" Value="front"', 'Name="RegionId" Value="rear"', "binding"),
        ('Name="wall" GridType', 'Name="envelope" GridType', "duplicate grid"),
        ("Fields/00000003/velocity", "Fields/00000001/velocity", "row 3"),
        ('Time Value="1.5"', 'Time Value="1.4"', "row 2"),
        ("fwh.h5:/Time", "other.h5:/Time", "locator"),
    ):
        require(old in original, old)
        entry.write_text(original.replace(old, new, 1))
        reject(entry, reason)
    entry.write_text(original)
    for case, reason in (
        ("trailing", "field count"),
        ("missing", "bad field list"),
        ("complete", "complete"),
        ("time", "row 2"),
        ("segment", "segment"),
        ("motion", "motion link"),
        ("axis", "non-unit"),
        ("ids", "surfel_id"),
        ("topology", "connectivity"),
        ("shape", "velocity"),
        ("finite", "nonfinite"),
        ("pressure", "pressure-density mismatch"),
        ("link", "indirect link"),
    ):
        shutil.copyfile(HERE / "sample/fwh.h5", archive)
        with h5py.File(archive, "r+") as file:
            surface = file["Surfaces/front_blades"]
            fields = surface["Fields/00000003"]
            if case == "trailing":
                surface["Fields"].create_group("00000004")
            elif case == "pressure":
                fields["pressure_fluctuation"][0] += 1
                xdmf(file)  # Isolate the physical check from checksum rejection.
            elif case == "missing":
                del fields["pressure_fluctuation"]
            elif case == "complete":
                file["Metadata"].attrs.modify("complete", 0)
            elif case == "time":
                file["Time/step"][2] = 4
            elif case == "segment":
                file["Time/segment_start"][0] = 1
            elif case == "motion":
                del surface["Motion"]
                surface["Motion"] = file["Regions/rear/Motion"]
            elif case == "axis":
                surface["Motion"].attrs.modify("rotation_axis", [0.0, 0.0, 0.0])
            elif case == "ids":
                surface["Geometry/surfel_id"][1] = 0
            elif case == "topology":
                surface["Geometry/connectivity"][2] = -1
            elif case == "shape":
                del fields["velocity"]
                fields.create_dataset("velocity", shape=(4, 2), dtype="f8")
            elif case == "finite":
                fields["density"][0] = np.nan
            elif case == "link":
                del fields["density"]
                fields["density"] = h5py.ExternalLink("missing.h5", "/density")
        reject(entry, reason)
    shutil.copyfile(HERE / "sample/fwh.h5", archive)
    with h5py.File(archive, "r+") as file:
        file["Surfaces/rear_blades/Fields/00000003/velocity"][7, 2] += 1
    reject(entry, "checksum mismatch")


def reject(entry, reason):
    try:
        summarize(entry)
    except ValueError as exc:
        require(reason in str(exc), (reason, str(exc)))
        print("REJECT", exc)
    else:
        raise ValueError(f"accepted corruption: {reason}")


def storage_cases(root):
    # A production reader must check both the physical layout and exact
    # scalar marker. Portable fixtures remain restricted to example replay.
    for label, block, marker, reason in (
        ("valid", 512, np.uint8(2), None),
        ("plain", None, np.uint8(2), "user block"),
        ("wrong-offset", 1024, np.uint8(2), "user block"),
        ("missing", 512, None, "storage marker"),
        ("wrong-type", 512, np.int32(2), "storage marker"),
        ("wrong-shape", 512, np.array([2], dtype=np.uint8), "storage marker"),
        ("previous", 512, np.uint8(1), "storage marker"),
        ("wrong-value", 512, np.uint8(0), "storage marker"),
    ):
        path = root / f"{label}.h5"
        with h5py.File(path, "x", userblock_size=block) as data:
            if marker is not None:
                data.attrs["exaflow_mpio"] = marker
        try:
            with open_archive(path, "mpio"):
                pass
        except ValueError as exc:
            require(reason is not None and reason in str(exc), (label, str(exc)))
        else:
            require(reason is None, f"accepted invalid archive: {label}")


def main():
    baseline = summarize(HERE / "sample/fwh.xdmf")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage_cases(root)
        work = root / "unrelated"
        work.mkdir()
        script = Path(shutil.copyfile(MODULE, root / "replay.py"))
        shutil.copyfile(MODULE.with_name("mpio.py"), root / "mpio.py")
        for mode in ("relocated", "regions", "surfaces", "xml", "combined"):
            folder = root / "staging"
            shutil.copytree(HERE / "sample", folder)
            permute(folder / "fwh.xdmf", mode)
            entry = folder.rename(root / "moved pair") / "fwh.xdmf"
            require(len(list(entry.parent.iterdir())) == 2, mode)
            run = subprocess.run(
                [sys.executable, "-B", script, entry],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                cwd=work,
                capture_output=True,
                text=True,
                timeout=30,
            )
            require(run.returncode == 0, run.stderr)
            require(json.loads(run.stdout) == baseline, mode)
            print("PASS", mode, "96 samples, max geometry error", compare(entry))
            shutil.rmtree(entry.parent)
        negative_cases(
            Path(shutil.copytree(HERE / "sample", root / "bad")) / "fwh.xdmf"
        )
    print("PASS P2-C", baseline["sha256"])


if __name__ == "__main__":
    main()
