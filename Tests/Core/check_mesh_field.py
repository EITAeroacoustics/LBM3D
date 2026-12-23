"""Validate the two frames produced by lbm3d_mesh_field_contract."""

import runpy
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


open_archive = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "Postprocess/FWH/subfiles.py")
)["archive"]


def check(path):
    frames = ET.parse(path).findall("Domain/Grid/Grid")
    if len(frames) != 2:
        raise ValueError(f"Expected two mesh frames, got {len(frames)}")
    with open_archive(path.with_suffix(".h5")) as archive:
        for step, frame in enumerate(frames):
            if float(frame.find("Time").get("Value")) != step * 0.5:
                raise ValueError(f"Unexpected mesh time at step {step}")
            for name, center, source, values in [
                ("label", "Node", 0, [7, 8, 9]),
                ("pressure_delta", "Cell", step, [step + 0.25]),
                ("borrowed", "Cell", step, [step + 0.75]),
                ("rho", "Cell", step, [step + 1.0]),
                ("velocity", "Cell", step, [[2.0, -3.0, 4.0 + step]]),
            ]:
                field = frame.find(f"Attribute[@Name='{name}']")
                if field is None or field.get("Center") != center:
                    raise ValueError(f"Missing or misplaced {name} at step {step}")
                key = f"/Step_{source}/{name}"
                if (
                    field.findtext("DataItem")
                    != path.with_suffix(".h5").name + ":" + key
                ):
                    raise ValueError(f"Unexpected mesh reference for {key}")
                if archive[key][:].tolist() != values:
                    raise ValueError(f"Incorrect mesh values at {key}")
        if set(archive["Step_1"]) != {"pressure_delta", "borrowed", "rho", "velocity"}:
            raise ValueError("Unexpected fields in Step_1")
    print("MESH_FIELD_PASS")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
