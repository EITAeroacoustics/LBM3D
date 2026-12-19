"""Read-only trial checks shared by launch and offline review. No solver dependency."""

import json
import shutil

from plan import BOX, design, flow_keys, near, receivers, require, sha


MIB = 1024**2
REPLAY = {
    "listen": "../fwh.xdmf",
    "compare": "../resume/fwh.xdmf",
    "move": "../fwh.xdmf",
}


def observer_text(sheet, action):
    return receivers(sheet["receiver_radius"] * (1.1 if action == "move" else 1))


class TrialLog:
    """Read only requested record types, preserving file order within each type."""

    def __init__(self, path, *keys):
        self.path = path
        self.records = {key: [] for key in keys}
        with path.open() as stream:
            for line in stream:
                key, sep, fields = line.rstrip().partition(" ")
                if key == "#":
                    tag, sep, fields = fields.partition(" ")
                    key = "# " + tag
                if key == "# CONFIG_OK" and fields != "solve":
                    continue
                if not sep:
                    continue
                if key in self.records:
                    self.records[key].append(
                        dict(w.split("=", 1) for w in fields.split() if "=" in w)
                    )

    def single(self, key):
        records = self.records[key]
        require(len(records) == 1, f"expected one {key} in {self.path}")
        return records[0]


def verified(folder):
    sheet = json.loads((folder / "plan.json").read_text())
    require(
        sheet["inputs_sha256"].keys()
        == {
            "body.stl",
            "preprocess.inputs",
            "run.inputs",
            "observers.csv",
            "job.inputs",
        },
        "invalid input manifest",
    )
    for name, digest in sheet["inputs_sha256"].items():
        require(sha(folder / name) == digest, f"modified {name}, regenerate trial")
    for k, v in design(sheet["inputs"]).items():
        require(sheet[k] == v, f"inconsistent plan: {k}")
    return sheet


def budget(root, plan, *, reserve=False):
    check = TrialLog(
        root / "check.log",
        "# CONFIG_OK",
        "# model_level",
        "FWH_BOX",
        "FWH_SOLID",
        "FWH_WINDOW",
        "# storage",
    )
    pre = (root / "precheck.log").read_text()
    require(
        pre.splitlines().count("# CONFIG_OK preprocess levels=4") == 1
        and len(check.records["# CONFIG_OK"]) == 1,
        "preflight incomplete",
    )
    flow_keys(pre, plan["u"])
    models = check.records["# model_level"]
    require(len(models) == 4, "level count")
    for i, m in enumerate(models):
        require(
            int(m["level"]) == i
            and near(float(m["tau_molecular"]), plan["tau"][i])
            and near(float(m["h"]), 2.0**-i)
            and near(float(m["cs_delta_over_h"]), 0.1),
            "grid or LES mismatch",
        )
    b = check.single("FWH_BOX")
    for key, expected in zip(["lower_corner", "upper_corner"], BOX):
        require(
            tuple(map(float, b[key].split(","))) == expected, "box alignment changed"
        )
    solid = check.single("FWH_SOLID")
    window = check.single("FWH_WINDOW")
    panels = int(b["panels"])
    count = int(solid["total"])
    require(
        panels == plan["box_panels"]
        and count > 0
        and b["level"] == solid["level"] == "3",
        "invalid surface plan",
    )
    require(
        int(window["new_frames"]) == plan["frames"]
        and int(window["first_step"]) == plan["stride"]
        and int(window["last_step"]) == plan["steps"],
        "frame clock",
    )
    aa = int(check.single("# storage")["max_population_bytes"])
    size = int(window["archive_payload_bytes"])
    require(size >= (panels + count) * 40 * plan["frames"], "payload mismatch")
    # Reserve the reference, bridge, resumed and independent replay copies.
    disk = 4 * size + 6 * aa + 32 * MIB
    p = plan["inputs"]
    require(
        disk < p["disk_limit_mib"] * MIB
        and (not reserve or disk < shutil.disk_usage(root).free),
        "insufficient disk reservation",
    )
    require(0 < aa < p["gpu_limit_mib"] * MIB, "invalid AA size or GPU budget exceeded")
    return dict(
        aa_bytes=aa,
        archive_payload_bytes=size,
        disk_reservation=disk,
        solid=solid,
        box=b,
        levels=models,
    )
