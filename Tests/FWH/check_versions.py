"""Exercise the V1/V2 science reader boundary without GPU or solver state."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import h5py
import numpy as np

from check_eitfwh import run
from check_geometry import check
from check_v1 import create_segment

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from read_fwh import Series  # noqa: E402


def verify(folder, post):
    for child in (False, True):
        create_segment(folder, child)
    leaf = folder / "sound-02"

    def analyze(name, error=None):
        (folder / "analysis").write_text(f"""post.module = eitfwh
input.directory = sound-02
input.group = wake
observer.file = observers.csv
eitfwh.domain = frequency
eitfwh.bins = 0 1 3
output.file = {name}.h5
""")
        run(
            folder,
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            2,
            post,
            "--check-config" if error else "--config",
            "analysis",
            error=error,
        )

    for root in folder.glob("sound-*"):
        with h5py.File(root / "wake/geometry.h5", "r+") as geo:
            geo.attrs["source"] = np.bytes_("lbm3d")
    # CSV is mandatory for all MPI modes, including archive verification.
    path = folder / "observers.csv"
    config = (
        "post.module = eitfwh\ninput.directory = sound-02\noutput.file = refused.h5\n"
    )
    for mode, extra, csv, reason in [
        ("--verify", "", "", "missing observer.file"),
        (
            "--check-config",
            "observer.file = observers.csv\ninput.batch_frames = wrong",
            "",
            "analysis:5 input.batch_frames invalid integer wrong",
        ),
        (
            "--config",
            "observer.file = observers.csv\neitfwh.domain = bogus",
            "",
            "analysis:5 invalid eitfwh.domain bogus",
        ),
        (
            "--check-config",
            "observer.file = observers.csv\ninvalid.key = 1",
            "",
            "analysis:5 unknown parameter invalid.key",
        ),
        ("--config", "observer.positions = 100 26 26", "", "use observer.file"),
        ("--check-config", "observer.file = absent.csv", "", "cannot read"),
        (
            "--verify",
            "observer.file = observers.csv",
            "id,x,y,z\n",
            "at least one observer",
        ),
        ("--config", "observer.file = observers.csv", "x,y,z,id\n", "expected header"),
        (
            "--check-config",
            "observer.file = observers.csv",
            "id,x,y,z\na,2,3\n",
            "expected id,x,y,z",
        ),
        (
            "--verify",
            "observer.file = observers.csv",
            "id,x,y,z\na,1,2,3\na,4,5,6",
            "duplicate observer id",
        ),
        (
            "--check-config",
            "observer.file = observers.csv",
            "id,x,y,z\na,nan,3,4",
            "axis=x",
        ),
    ]:
        path.write_text(csv)
        (folder / "analysis").write_text(config + extra + "\n")
        run(
            folder,
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            2,
            post,
            mode,
            "analysis",
            error=reason,
        )
        check(
            not (folder / "refused.h5").exists()
            and not (folder / "refused.h5.partial").exists(),
            reason,
        )
    path.write_text('\ufeffid,x,y,z\r\n"Z-02",100,26,26\r\nA_01,100,26,26\r\n')
    analyze("v1")
    before = list(Series(leaf, "wake").frames("near"))
    for root in (leaf, folder / "sound-01"):
        token = root / "Complete"
        token.write_text(token.read_text().replace("COMPLETE_V1", "COMPLETE_V2"))
        for path in (root / "wake").glob("*.h5"):
            with h5py.File(path, "r+") as h:
                h.attrs.modify("layout_version", 2)
                if "surfaces" in h:
                    for face in h["surfaces"].values():
                        face.attrs["cut_level"] = np.int64(3)
                        face["level"][:] = 2 + face["surfel_id"][:] % 2
        if root == leaf:
            analyze("mixed", "identity mismatch")
    analyze("v2")
    after = list(Series(leaf, "wake").frames("near"))
    check(len(before) == len(after) == 6, "missing frames")
    for a, b in zip(before, after):
        check(a[:2] == b[:2] and np.array_equal(a[2], b[2]), "changed source")
    with h5py.File(folder / "v1.h5") as a, h5py.File(folder / "v2.h5") as b:
        for face in ("near", "far"):
            for index, label in enumerate((b"Z-02", b"A_01")):
                for result in (a, b):
                    check(
                        result[f"{face}/{index}"].attrs["observer_id"] == label, label
                    )
            for key, value in a[face + "/0"].items():
                check(np.array_equal(value[:], b[face + "/0/" + key][:]), key)
    print("PASS V1 and V2 ID reorder, authorized prefixes, mixed version rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--post", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        verify(Path(work), args.post.resolve())
