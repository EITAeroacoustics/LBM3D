"""Two production surfaces, real checkpoint authorization and failed publication."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_p3 import CORE, SPEC, options, read_frames, run  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_pair(path, reference, starts):
    frames = list(read_frames(path))
    assert [f.step for f in frames] == [2, 4, 6, 8]
    assert [f.row for f in frames if f.segment_start] == starts
    for f, ref in zip(frames, reference, strict=True):
        assert set(f.fields) == {"envelope", "outer"}
        for name, fields in f.fields.items():
            for key, array in fields.items():
                assert array.tobytes() == ref.fields[name][key].tobytes()
            for key, array in f.surfaces[name]["geometry"].items():
                np.testing.assert_array_equal(
                    array, ref.surfaces[name]["geometry"][key]
                )
    return frames


def paraview(exe, entry, frames):
    output = entry.with_suffix(".json")
    subprocess.run(
        [exe, Path(__file__).with_name("read_p3_paraview.py"), entry, output],
        check=True,
        timeout=90,
    )
    readers = json.loads(output.read_text())
    assert len(readers) == 2
    for reader in readers:
        assert [r for r, _ in reader] == [3, 0, 2, 1, 3]
        for row, grids in reader:
            assert grids.keys() == frames[row].fields.keys()
            for name, data in grids.items():
                expected = {
                    **frames[row].surfaces[name]["geometry"],
                    **frames[row].fields[name],
                }
                # Solid identity columns are HDF5-only and have no XDMF attributes.
                for key in ("surfel_cell", "subcell_id"):
                    expected.pop(key, None)
                assert data.keys() == expected.keys()
                for key, value in data.items():
                    np.testing.assert_array_equal(value, expected[key])
    print(
        "PASS ParaView 2 readers x 5 frames x",
        len(frames[0].fields),
        "surfaces",
        flush=True,
    )


def check(args, root):
    run(args.preprocess, root, CORE["TGV"])
    base = CORE["BASE"].format(stop=8)
    save = CORE["SAVE"].format(checkpoint=3)
    inner = options(SPEC[:-1] + "2")
    outer = options("4 4 4 12 12 12 2 2", "outer", "")
    sample = inner + outer

    def job(name, extra="", ranks=1, control=sample, check=False, reason=None):
        w = root / name
        w.mkdir()
        (w / "package").symlink_to(root / "package")
        log = run(
            args.solver, w, base + extra + control, ranks, check=check, reject=reason
        )
        if check or reason:
            assert not list(w.glob("fwh.*"))
        return log

    job("original", save)
    parent = root / "original/fwh.h5"
    reference = list(read_frames(parent.with_suffix(".xdmf")))
    verify_pair(parent.with_suffix(".xdmf"), reference, [0])
    with h5py.File(parent, "r+") as data:
        for name in ("outer", "envelope"):
            for i in (2, 3):
                data[f"Surfaces/{name}/Fields/{i:08d}/velocity"][:, 0] += 1.0
        data["Metadata"].attrs.modify("complete", 0)
    # Mimic interruption after data commit and before XDMF publication.
    parent.with_suffix(".xdmf").unlink()
    before = digest(parent)
    restart = f"restart.path = {root}/original/state_3\n"
    job("preflight", restart, 2, check=True)
    log = job("resume", restart + save, 2, outer + inner)
    print(*[s for s in log.splitlines() if "FWH_RESTORE" in s], flush=True)
    assert "FWH_RESTORE frames=1 " in log
    entry = root / "resume/fwh.xdmf"
    frames = verify_pair(entry, reference, [0, 1])
    assert digest(parent) == before
    if args.pvpython:
        paraview(args.pvpython, entry, frames)
    job("second", f"restart.path = {root}/resume/state_6\n")
    verify_pair(root / "second/fwh.xdmf", reference, [0, 1, 3])
    assert before == digest(parent)
    print("PASS 1->2->1 steps 3 and 6, ignored altered tail, two boxes", flush=True)
    window = sample + "surface_sampling.start_step = 3\nsurface_sampling.end_step = 5\n"
    job("window", save, control=window)
    for start in (3, 6):
        job(
            f"window{start}", f"restart.path = {root}/window/state_{start}\n", 2, window
        )
        replay = list(read_frames(root / f"window{start}/fwh.xdmf"))
        assert [(x.step, x.segment_start) for x in replay] == [(4, True)]
        for key, array in replay[0].fields["outer"].items():
            np.testing.assert_array_equal(array, reference[1].fields["outer"][key])
    defaults = sample.replace("surface_sampling.interval_steps = 2\n", "")
    job("default", control=defaults, ranks=2)
    assert [f.step for f in read_frames(root / "default/fwh.xdmf")] == list(range(1, 9))
    job(
        "emptywindow",
        control=window.replace("end_step = 5", "end_step = 3"),
        check=True,
        reason="empty sampling window",
    )
    existing = root / "original"
    run(args.solver, existing, base + sample, check=True, reject="fwh")
    assert digest(parent) == before
    print(
        "PASS zero prefix, history-only continuation, default cadence and file protection",
        flush=True,
    )
    for name, control in (
        ("interval", sample.replace("steps = 2", "steps = 1")),
        ("moved", sample.replace("6.25", "6.26")),
        ("missing", ""),
    ):
        job(name, restart, control=control, check=True, reason="surface_sampling")
    job(
        "bad",
        control=sample.replace("spacing = 2", "spacing = 0"),
        check=True,
        reason="spacing",
    )
    job("overlap", "volume.output = fwh\n", check=True, reason="fwh")
    job("duplicate", control=sample + sample, check=True, reason="surface_sampling")
    with h5py.File(parent, "r+") as data:
        data["Surfaces/outer/Fields/00000000/velocity"][0, 1] += 0.001
    job("damaged", restart, 2, check=True, reason="checksum mismatch")
    parent.unlink()
    # Reject bad support on the second surface before scanning a missing parent.
    invalid = inner + options("0.1 6 6 5 8 8 1 2", "outer", "")
    job("support_first", restart, 2, invalid, check=True, reason="invalid L0 support")
    print("PASS reversed surface declarations and support before history", flush=True)
    job("lost", restart, check=True, reason="fwh.h5")
    print(
        "PASS rejected changed cadence, geometry, disabled, bad spacing, collision, duplicate, damage, missing parent",
        flush=True,
    )


def compare_baseline(args, root):
    run(args.preprocess, root, CORE["TGV"] + CORE["PATCH"])
    for name, exe, spec in [
        ("base", args.baseline, None),
        ("off", args.solver, None),
        ("both", args.solver, SPEC),
    ]:
        w = root / name
        w.mkdir()
        (w / "package").symlink_to(root / "package")
        inputs = (
            CORE["BASE"].format(stop=2)
            + CORE["SAVE"].format(checkpoint=2)
            + "plane.output = center\nplane.axis = y\nplane.position = 8\nvolume.output = volume\nseries.interval_steps = 1\n"
        )
        log = run(exe, w, inputs, 2, spec)
        print(
            name,
            *[s for s in log.splitlines() if "max space (MB) used" in s],
            sep="\n",
            flush=True,
        )
        if not spec:
            assert "FWH_" not in log and not list(w.glob("fwh.*"))
        for kind in ("volume", "center"):
            assert (root / "base" / f"{kind}.xdmf").read_bytes() == (
                w / f"{kind}.xdmf"
            ).read_bytes()
        for key in (
            "volume.h5",
            "center.h5",
            "state_2/AA_0/State.h5",
            "state_2/AA_1/State.h5",
        ):
            with h5py.File(root / "base" / key) as f, h5py.File(w / key) as g:

                def datasets(h):
                    out = {}

                    def visit(k, v):
                        if isinstance(v, h5py.Dataset):
                            out[k] = (v.dtype, v.shape, v[:].tobytes())

                    h.visititems(visit)
                    assert out
                    return out

                assert datasets(f) == datasets(g), key
        if not spec:
            for file in ("Header", "Complete"):
                assert (root / "base/state_2" / file).read_bytes() == (
                    w / "state_2" / file
                ).read_bytes()
    print(
        "PASS original vs disabled vs combined L1 plane/volume series, AA, disabled checkpoint header"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "pvpython"):
        parser.add_argument(
            "--" + key, type=lambda p: Path(p).resolve(), required=key != "pvpython"
        )
    if not __debug__:
        parser.error("enable assertions")
    parser.add_argument("--baseline", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        if args.baseline:
            compare_baseline(args, Path(temp))
        else:
            check(args, Path(temp))


if __name__ == "__main__":
    main()
