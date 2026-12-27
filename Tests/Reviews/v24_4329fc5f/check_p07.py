"""Read-only comparison of the V24 P0.7 replay and the original V23 trials."""

import argparse
import json
from pathlib import Path
import sys

import h5py

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Tools/AcousticTunnel"))
from plan import require, run_config  # noqa: E402
from report import compare_data, diagnostics, open_archive  # noqa: E402
from trial import TrialLog, verified  # noqa: E402


def compare_state(current, history):
    # The current archive requires the MPIO marker. V23 predates it.
    count = 0
    for root in (current, history):
        require((root / "Complete").is_file(), f"incomplete checkpoint {root}")
    for level in range(4):
        path = Path(f"AA_{level}/State.h5")
        with open_archive(current / path) as a, h5py.File(history / path, "r") as b:
            for key in ("Index", "AA"):
                require(a[key].size > 0, f"empty {path} {key}")
                compare_data(a[key], b[key], f"{history} L{level} {key}")
            count += a["AA"].nbytes
    return count


def check(current, history, label):
    ref = HERE.parent / "tunnel_p0_20261219" / f"{label.lower()}.json"
    original = json.loads(ref.read_text())
    report = json.loads((current / "review.json").read_text())
    old, new = verified(history), verified(current)
    require(original["plan"] == old and report["plan"] == new, "plan mismatch")
    for root, version in ((history, 23), (current, 24)):
        marker = (root / "package/Complete").read_text().strip()
        require(marker == f"LBM3D_CASE_V{version}", f"case version {root}")
    driver = b"checkpoint.hdf5_driver = mpio"
    before = (history / "run.inputs").read_bytes()
    after = (current / "run.inputs").read_bytes()
    require(
        before.count(driver) == 1
        and after == run_config(new).encode()
        and before.replace(driver, b"checkpoint.hdf5_driver = auto") == after,
        "unexpected run.inputs change",
    )
    old["inputs_sha256"]["run.inputs"] = new["inputs_sha256"]["run.inputs"]
    require(old == new, "unexpected change outside the checkpoint driver")

    log = TrialLog(current / "solve.log", "LBM_COMPOSITE_EXTREMA", "LBM_OPEN_MASS")
    flow = diagnostics(current, new, True, log)
    require(flow["fine_coverage"], "run fine diagnostics on this V24 case")
    for key in ("composite", "L1", "L2", "L3"):
        require(
            flow[key] == original["flow"][key], f"inspect historical difference {key}"
        )
    print(label, json.dumps(flow))
    for step, target in ((29, "state_29"), (32, "state_32"), (32, "observed/state_32")):
        count = compare_state(current / f"state_{step}", history / target)
        print(label, target, count, "AA bytes and Index identical")

    files = ["loads.csv", "wall.csv", "wake.csv"]
    jobs = ["listen"]
    if label == "B":
        require(report["surfaces"]["segments"] == [0, 29, 30], "restart sequence")
        require(report["surfaces"]["matched_datasets"] == 208, "source datasets")
        jobs.extend(["compare", "move"])
    files.extend(
        f"{job}/{name}.csv" for job in jobs for name in ("pressure", "pressure_si")
    )
    for name in files:
        require((current / name).read_bytes() == (history / name).read_bytes(), name)
    print(label, len(files), "identical CSV files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    for case in "BD":
        check(args.run / case, args.history / case.lower(), case)
