"""Small fixed-package wall profile. Run on reserved GPUs, one rank per GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import time

import h5py
from check_p3 import archive_fixture, CORE, ROOT, options, read_frames, run

CONTROL = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 8
"""
LOWER = """surface_sampling.wall.type = solid
surface_sampling.wall.body = lower
"""
UPPER = """surface_sampling.top.type = solid
surface_sampling.top.body = upper
"""
BASE = """surface_sampling.output = fwh
surface_sampling.interval_steps = 1
"""
MODES = dict(
    off="",
    single=LOWER + BASE,
    dual=LOWER + UPPER + BASE,
    mixed=LOWER + UPPER + options("2 2 2 30 30 30 1"),
)


def archive(entry):
    # Hash decoded logical bytes, not HDF5 allocation addresses.
    assert [f.step for f in read_frames(entry)] == list(range(1, 9))
    data = entry.with_suffix(".h5")
    result = {}
    with archive_fixture(data) as h:
        for name in h["Surfaces"]:
            digest = hashlib.sha256()

            def visit(key, obj):
                if isinstance(obj, h5py.Dataset):
                    digest.update(repr((key, obj.shape, obj.dtype.str)).encode())
                    digest.update(obj[:].tobytes())

            h["Surfaces"][name].visititems(visit)
            result[name] = digest.hexdigest()
    return result, data.stat().st_size


def measure(solver, package, mode, ranks, folder, *, locality=False):
    folder.mkdir()
    (folder / "package").symlink_to(package)
    wrapper = folder / "timed"
    wrapper.write_text(
        '#!/bin/sh\nexec /usr/bin/time -f "FWH_RSS %M" '
        + shlex.quote(str(solver))
        + ' "$@"\n'
    )
    wrapper.chmod(0o700)
    devices = CORE["selected_devices"](os.environ, ranks)
    path = folder / "memory"
    with path.open("w") as out:
        probe = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                ",".join(devices),
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
            ],
            stdout=out,
        )
        try:
            start = time.monotonic()
            mapping = "run.mapping = locality_sfc\n" if locality else ""
            log = run(wrapper, folder, CONTROL + mapping + MODES[mode], ranks)
            if locality:
                assert "mapping=locality_sfc" in log
            elapsed = time.monotonic() - start
        finally:
            probe.terminate()
            probe.wait(timeout=10)
    mem = {d: [] for d in devices}
    for line in path.read_text().splitlines():
        d, m = line.split(",")
        mem[d].append(int(m))
    assert all(len(v) > 2 for v in mem.values())
    rss = [int(x) for x in re.findall(r"FWH_RSS (\d+)", log)]
    assert len(rss) == ranks, log[-1000:]
    record = dict(
        mode=mode,
        ranks=ranks,
        elapsed=elapsed,
        rss_kib=rss,
        gpu_mib={d: max(v) for d, v in mem.items()},
    )
    if mode == "off":
        assert not list(folder.glob("fwh.*"))
        return record
    for label in ("FWH_COST", "FWH_FINISH"):
        line = next(x for x in log.splitlines() if label in x)
        record.update(
            {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.eE+-]+)", line)}
        )
    assert record["frames"] == 8
    assert 0 <= record["cache_bytes_max"] <= 32 * 1024**2
    for label in (
        "sample",
        "total",
        "exchange",
        "reconstruct",
        "shell",
        "halo",
        "pack",
    ):
        assert 0 <= record[label + "_mean"] <= record[label + "_max"]
    record["facets"] = [int(x) for x in re.findall(r"local_facets=(\d+)", log)]
    assert len(record["facets"]) == ranks * (1 if mode == "single" else 2)
    record["hash"], record["bytes"] = archive(folder / "fwh.xdmf")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--locality",
        action="store_true",
        help="use locality_sfc with the same archive checks",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    reference = {}
    if args.reference:
        if args.reference.suffix == ".json":
            proof = json.loads(args.reference.read_text())["hash"]
            reference = dict(
                off={},
                single={"wall": proof["wall"]},
                dual={k: proof[k] for k in ("top", "wall")},
                mixed=proof,
            )
        else:
            for row in args.reference.read_text().splitlines():
                item = json.loads(row)
                value = item.get("hash", {})
                assert reference.setdefault(item["mode"], value) == value
        assert reference.keys() == MODES.keys()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w = root / "case"
        shutil.copytree(ROOT / "Examples/Assembly", w)
        inp = (
            (w / "preprocess.inputs")
            .read_text()
            .replace("subdivisions = 4", "subdivisions = 2")
        )
        run(args.preprocess.resolve(), w, inp)
        seen = {}
        for i in range(args.repeat):
            for mode in list(MODES)[:: (-1 if i % 2 else 1)]:
                with tempfile.TemporaryDirectory(dir=root) as sub:
                    record = measure(
                        args.solver.resolve(),
                        w / "package",
                        mode,
                        args.ranks,
                        Path(sub) / mode,
                        locality=args.locality,
                    )
                if reference:
                    assert reference[mode] == record.get("hash", {}), mode
                for name, value in record.get("hash", {}).items():
                    assert seen.setdefault(name, value) == value, name
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
