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
    assert len(frames) == 2
    with open_archive(path.with_suffix(".h5")) as archive:
        for step, frame in enumerate(frames):
            assert float(frame.find("Time").get("Value")) == step * 0.5
            for name, center, source, values in [
                ("label", "Node", 0, [7, 8, 9]),
                ("pressure_delta", "Cell", step, [step + 0.25]),
            ]:
                field = frame.find(f"Attribute[@Name='{name}']")
                assert field.get("Center") == center
                key = f"/Step_{source}/{name}"
                assert (
                    field.find("DataItem").text
                    == path.with_suffix(".h5").name + ":" + key
                )
                assert archive[key][:].tolist() == values
        assert set(archive["Step_1"]) == {"pressure_delta"}
    print("MESH_FIELD_PASS")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
