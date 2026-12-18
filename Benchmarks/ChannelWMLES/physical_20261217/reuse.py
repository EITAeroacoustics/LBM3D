"""Read-only audit from a sibling of holdout and v32. Never edit restart identities."""

import hashlib
import json
from pathlib import Path
import channel_reuse


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


data = Path(channel_reuse.__file__).parent
mirror = data / "high_re_20261216/mirror"
old = Path("../holdout")
study = Path("../v32/mirrorstudy")
rev = study / "w21b"
report = {}
ref = read(data / "v31_holdout_20261216/run.json")
for step, name, key in [
    (1080000, "converted_1080000", "initial"),
    (1200000, "mature_1200000", "final"),
]:
    item = channel_reuse.archive(old / name, step, 48)
    if item["sha256"] != ref[key]["sha256"]:
        raise ValueError(name)
    report[name] = item
frozen = {
    line.split()[1]: line.split()[0]
    for line in (rev / "frozen.sha256").read_text().splitlines()
}
refs = [
    (study, "state_962500", read(mirror / "windows110.json")["research_only_sha256"]),
    (
        study / "mid_edge",
        "mid_1487500",
        read(mirror / "mid_edge/result.json")["sha256"],
    ),
    (rev, "mirror_1487500", frozen),
    (rev, "mid_2012500", read(rev / "result230.json")["sha256"]),
    (rev / "follow", "mid_2100000", read(rev / "follow/result240.json")["hashes"]),
]
for folder, name, expected in refs:
    if not (folder / name / "Complete").exists():
        raise ValueError(name)
    item = {}
    for part in ["Header", "AA_0/State.h5"]:
        key = name + "/" + part
        item[part] = digest(folder / key)
        if item[part] != expected[key]:
            raise ValueError(key)
    report[name] = item
for folder, name in [(old, k) for k in ("converted_1080000", "mature_1200000")] + [
    (p, k) for p, k, _ in refs
]:
    report[name]["model"] = (folder / name / "Header").read_text().splitlines()[3]
    if "reflection=shifted_centered_v1" in report[name]["model"]:
        raise ValueError(name)
print(json.dumps(report, indent=2))
