"""Build and verify the portable EXAFLOW_FWH_V1 handoff, or retest its contents."""

import argparse
from contextlib import closing
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = "EXAFLOW_FWH_V1-1.0.0"
DOCS = ("README.md", "PROTOCOL.md", "expected.json")
FILES = (
    "Postprocess/FWH/replay.py",
    "Postprocess/FWH/motion.py",
    *(
        "Tests/FWH/" + name
        for name in (
            "check_p2g.py",
            "check_p2e.py",
            "p2e_mpi.cpp",
            "check_p2d.py",
            "check_p2c.py",
            "read_p2b_paraview.py",
            "write_p2b.py",
            "check_p2a.py",
            "p2a_fixture.py",
            "p2a_reference.py",
            "sample/fwh.xdmf",
            "sample/fwh.h5",
            "reference/dual_rotor.json",
            "reference/analytic.jsonl",
        )
    ),
)
ORDER = (4, 1, 3, 2, 4)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(items):
    return "".join(f"{sha(items[key])}  {key}\n" for key in sorted(items)).encode()


def make_zip(path):
    items = {key: (ROOT / key).read_bytes() for key in FILES}
    items.update({key: (HERE / "v1" / key).read_bytes() for key in DOCS})
    items["SHA256SUMS"] = manifest(items)
    with ZipFile(path, "x") as archive:
        for key, data in sorted(items.items()):
            item = ZipInfo(key)
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, compress_type=ZIP_DEFLATED)


def check_manifest():
    items = {}
    for key in (*FILES, *DOCS):
        path = ROOT / key
        require(path.resolve() == path and path.is_file(), f"missing or linked {key}")
        items[key] = path.read_bytes()
    require(
        manifest(items) == (ROOT / "SHA256SUMS").read_bytes(), "SHA256SUMS mismatch"
    )
    print("PASS manifest", len(items), flush=True)


def command(argv, work, timeout=90, env=None):
    return subprocess.run(
        argv,
        cwd=work,
        check=True,
        timeout=timeout,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout


def compare(reader, entry, records):
    # Exercise the same nonsequential requests without caching the full CPU history.
    # The V1 iterator scans forward, so reopen it for each individual request.
    require(len(records) == len(ORDER) * 4, "incomplete ParaView records")
    for turn, number in enumerate(ORDER):
        with closing(reader(entry)) as frames:
            frame = next(islice(frames, number - 1, None))
        selection = records[turn * 4 : turn * 4 + 4]
        require({s["name"] for s in selection} == frame.surfaces.keys(), "surface set")
        for record in selection:
            name = record["name"]
            require(
                (record["frame"], record["time"]) == (frame.row + 1, frame.time),
                (name, number, "time"),
            )
            expected = {**frame.surfaces[name]["geometry"], **frame.fields[name]}
            require(
                record["arrays"].keys() == expected.keys(), (name, number, "arrays")
            )
            for key, values in expected.items():
                require(
                    values.tolist() == record["arrays"][key], (entry, name, number, key)
                )


def pair(label, entry, work, pv, expected, errors, prefix):
    import check_p2d as motion
    import check_p2e as mpi
    from p2a_fixture import fixture

    require({p.name for p in entry.parent.iterdir()} == {"fwh.xdmf", "fwh.h5"}, entry)
    before = mpi.digest(entry)
    result = json.loads(
        command([sys.executable, "-B", work.parent / "cpu/replay.py", entry], work)
    )
    if not prefix:
        require(result == expected, "sample summary differs from expected.json")
    else:
        # The segment boundary participates in the logical hash.
        require(result["sha256"] != expected["sha256"], "missing restart boundary")
        require({**result, "sha256": expected["sha256"]} == expected, label)
    mpi.verify(entry, prefix=prefix)
    pose_hash = motion.verify(entry, fixture(), label, errors)
    for mode in ("xdmf3", "xdmf2"):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "arrays.json"
            lines = command(
                [
                    pv,
                    HERE / "read_p2b_paraview.py",
                    entry,
                    "--reader",
                    mode,
                    "--records",
                    output,
                ],
                work,
            ).splitlines()
            version = [
                line for line in lines if line.startswith(f"PASS {mode} ParaView ")
            ]
            require(
                len(version) == 1 and output.is_file(),
                (label, mode, "missing real readback"),
            )
            compare(mpi.read_frames, entry, json.loads(output.read_text()))
            print(label, version[0], "20 full+selected grids match CPU", flush=True)
    require(mpi.digest(entry) == before, f"{label}: modified input pair")
    print("PASS pair", label, "logical", result["sha256"], flush=True)
    return pose_hash


def verify(pv, hdf5):
    check_manifest()
    import check_p2d as motion
    import check_p2e as mpi

    expected = json.loads((ROOT / "expected.json").read_text())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "empty cwd"
        work.mkdir()
        cpu = root / "cpu"
        cpu.mkdir()
        shutil.copyfile(ROOT / "Postprocess/FWH/replay.py", cpu / "replay.py")
        # Exercise the offset clocks, hub and absolute/relative inputs too.
        log = command([sys.executable, "-B", HERE / "check_p2d.py"], work)
        require(
            sum(s.startswith("PASS ") for s in log.splitlines()) == 9, "motion coverage"
        )
        print("PASS R01-R04", json.loads(log.splitlines()[-2]), flush=True)
        errors = motion.Errors()
        moved = shutil.copytree(HERE / "sample", root / "copy").rename(
            root / "relocated pair"
        )
        baseline = pair("sample", moved / "fwh.xdmf", work, pv, expected, errors, 0)
        exe = root / "p2e_mpi"
        mpi.build(exe, hdf5)
        for step, total in ((3, 1), (5, 4)):
            parent = mpi.run(
                exe, f"parent{step}", 2, total=total, stale=step == 5, save_step=step
            )
            mpi.verify(parent, total, stale=step == 5)
            ticket = json.loads((root / f"step{step}.json").read_text())
            label = f"resume{step}"
            child = mpi.run(exe, label, 4, parent, ticket)
            moved = child.parent.rename(root / f"relocated {step}") / child.name
            require(
                pair(label, moved, work, pv, expected, errors, step // 2) == baseline,
                label,
            )
        worst = max(
            item[0] for group in errors.worst.values() for item in group.values()
        )
        print("PASS R05 R06 max motion error", worst, flush=True)
    print("PASS P2-G", VERSION, flush=True)


def package(output, pv, hdf5):
    require(not output.exists() and output.suffix == ".zip", "choose a new .zip path")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "candidate.zip"
        make_zip(path)
        extracted = root / "standalone kit"
        with ZipFile(path) as archive:
            archive.extractall(extracted)
        work = root / "outside"
        work.mkdir()
        env = os.environ.copy()
        # Keep installed dependency paths, drop the project and implicit cwd entries.
        env["PYTHONPATH"] = os.pathsep.join(
            p
            for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if os.path.isabs(p) and not Path(p).resolve().is_relative_to(ROOT)
        )
        log = command(
            [
                sys.executable,
                "-B",
                extracted / "Tests/FWH/check_p2g.py",
                "--verify",
                "--pvpython",
                pv,
                "--hdf5",
                hdf5,
            ],
            work,
            300,
            env,
        )
        print(log, end="")
        require(
            log.splitlines()[-1] == "PASS P2-G " + VERSION,
            "incomplete delivery verification",
        )
        with output.open("xb") as dest:
            dest.write(path.read_bytes())
        print("ZIP SHA256", sha(output.read_bytes()), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--pvpython", required=True)
    parser.add_argument("--hdf5", required=True, type=Path)
    args = parser.parse_args()
    pv = shutil.which(args.pvpython)
    if not pv:
        parser.error("pvpython is required")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if args.verify:
        verify(Path(pv).resolve(), args.hdf5.resolve())
    else:
        package(args.output, Path(pv).resolve(), args.hdf5.resolve())


if __name__ == "__main__":
    main()
