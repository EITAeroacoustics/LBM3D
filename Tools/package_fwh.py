"""Construct an independent CPU kit with generated fixed and rotating examples."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tests/FWH"))
import check_dual as dual  # noqa: E402
import check_p6 as fixed  # noqa: E402


def example(path, rotating):
    path.mkdir(parents=True)
    if rotating:
        dual.make(path, 10, 96)
        observers = dual.OBS
        singles = "fore aft"
    else:
        fixed.make(path, 6, 32, np.zeros(3))
        observers = {"down": [5, 0, 0], "up": [-5, 0, 0]}
        singles = "box"
    with (path / "observers.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "x", "y", "z"])
        writer.writerows((name, *xyz) for name, xyz in observers.items())
    (path / "job.inputs").write_text(
        "# Input paths start in the directory containing this job.\n"
        "# Each surface gets its own result under its archived name.\n"
        "input.file = fwh.xdmf\nobserver.file = observers.csv\n"
        f"estimate.surfaces = {singles}\n"
        + (
            "# Add the combined result under a unique label.\nestimate.pair.surfaces = fore aft\n"
            if rotating
            else ""
        )
        + "reference.velocity = 0 0 0\n"
        + ("" if rotating else "frequency.bins = 4 8\n")
    )


def build(output):
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        kit = Path(tmp) / "exaflow-fwh"
        lib = kit / "lib/Postprocess/FWH"
        lib.mkdir(parents=True)
        for name in (
            "acoustic",
            "job",
            "rotating",
            "replay",
            "motion",
            "native",
            "repair",
            "subfiles",
        ):
            shutil.copyfile(ROOT / f"Postprocess/FWH/{name}.py", lib / f"{name}.py")
        for source, name in [
            ("Tools/fwh_install.py", "install.py"),
            ("Docs/FWH-install.md", "INSTALL.md"),
            ("Docs/FWH.html", "manual.html"),
        ]:
            shutil.copyfile(ROOT / source, kit / name)
        for name in ("fixed", "rotor"):
            example(kit / "examples" / name, name == "rotor")
        files = {
            str(p.relative_to(kit)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(kit.rglob("*"))
            if p.is_file()
        }
        (kit / "manifest.json").write_text(
            json.dumps(
                dict(
                    name="exaflow-fwh",
                    version="1.0",
                    format="EXAFLOW_FWH_V1",
                    files=files,
                ),
                indent=2,
            )
        )
        archive = Path(tmp) / "kit.tgz"
        with (
            archive.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as tar,
        ):
            for p in sorted(kit.rglob("*")):
                if p.is_file():
                    item = tar.gettarinfo(str(p), str(p.relative_to(tmp)))
                    item.mtime = item.uid = item.gid = 0
                    item.uname = item.gname = ""
                    item.mode = 0o644
                    with p.open("rb") as f:
                        tar.addfile(item, f)
        output.hardlink_to(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", nargs="?", type=Path, default=Path("exaflow-fwh.tar.gz")
    )
    build(parser.parse_args().output)
