"""Measure true parent traffic on the R2 baseline or the R3 production build."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import h5py

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_p3 import CORE, options, run, read_frames  # noqa: E402


def instrument(args, root):
    obj = root / "traffic.o"
    subprocess.run(
        [
            "mpicxx",
            "-std=c++17",
            f"-I{args.hdf5}/include",
            "-c",
            HERE / "P3Traffic.cpp",
            "-o",
            obj,
        ],
        check=True,
        timeout=30,
    )
    link = shlex.split((args.build / "CMakeFiles/exaflow.dir/link.txt").read_text())
    exe = root / "measured"
    index = link.index("-o") + 1
    assert link[index] == "exaflow"
    link[index] = exe
    flags = [
        "-Wl,--wrap=" + name for name in ("H5Fopen", "H5Fclose", "H5Dopen2", "H5Dread")
    ]
    subprocess.run(
        [link[0], obj, *flags, *link[1:]], cwd=args.build, check=True, timeout=60
    )
    return exe


def control(n, prefix):
    text = ""
    for i in range(n):
        lo = 6 - i
        hi = 10 + i
        text += options(
            f"{lo} {lo} {lo} {hi} {hi} {hi} {hi - lo} 1",
            f"box{i}",
            prefix if not i else "",
        )
    return text


def logical(entry, count, split):
    digest = hashlib.sha256()
    starts = []
    seen = 0
    for frame in read_frames(entry):
        assert frame.step == seen + 1
        if frame.segment_start:
            starts.append(seen)
        if seen < count:
            digest.update(
                f"{frame.step} {frame.time.hex()} {frame.segment_start}".encode()
            )
            for name, fields in sorted(frame.fields.items()):
                digest.update(name.encode())
                for key, array in sorted(fields.items()):
                    digest.update(key.encode())
                    digest.update(array.tobytes())
        seen += 1
    assert starts == ([0, count] if split else [0]) and seen == count + int(split)
    return digest.hexdigest()


def measure(args, root, exe, n, count):
    def folder(path):
        path.mkdir()
        (path / "package").symlink_to(root / "package")
        return path

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        base = Path(tmp)
        parent = folder(base / "parent")
        run(
            args.build / "exaflow",
            parent,
            CORE["BASE"].format(stop=count)
            + CORE["SAVE"].format(checkpoint=count)
            + control(n, "history"),
        )
        source = parent / "history.h5"
        fingerprint = hashlib.sha256(source.read_bytes()).digest()
        expected = logical(source.with_suffix(".xdmf"), count, False)
        restart = f"restart.path = {parent}/state_{count}\n"
        inputs = CORE["BASE"].format(stop=count + 1) + restart + control(n, "next")
        for rep in range(args.repeat):
            work = folder(base / str(rep))
            log = run(exe, work, inputs, 2)
            samples = re.findall(
                r"P3_PARENT rank=(\d+) reads=(\d+) fields=(\d+) axes=(\d+) seconds=([\d.]+) rss_kib=(\d+)",
                log,
            )
            scans = 2 if args.r2 else 1
            axis = 2 * count + 1 if args.r2 else 2 * ((count + 255) // 256) + 1
            reads = axis + 6 * n + 3 * n * count
            elapsed = []
            for rank in ("0", "1"):
                own = [s for s in samples if s[0] == rank]
                assert len(own) == scans, log
                for row in own:
                    assert tuple(map(int, row[1:4])) == (reads, 3 * n * count, axis), (
                        row
                    )
                elapsed.append(sum(float(s[4]) for s in own))
            assert hashlib.sha256(source.read_bytes()).digest() == fingerprint
            assert logical(work / "next.xdmf", count, True) == expected
            with h5py.File(work / "next.h5") as data:
                assert data["Time/segment_start"][:].tolist() == [0, count]
            result = dict(
                version="R2" if args.r2 else "R3",
                surfaces=n,
                frames=count,
                repeat=rep + 1,
                reads=reads * scans,
                field_reads=3 * n * count * scans,
                axis_reads=axis * scans,
                parent_ms=round(1000 * max(elapsed), 4),
                rss_kib=max(int(s[5]) for s in samples),
                prefix_sha256=expected,
            )
            for key in (
                "validate",
                "copy",
                "agree",
                "integrity",
                "flush",
                "xml",
                "restore",
            ):
                m = re.search(r"\b" + key + r"_seconds_max=([0-9.e+-]+)", log)
                assert args.r2 or m, log
                result[key + "_ms"] = round(1000 * float(m[1]), 5) if m else ""
            print(
                "PASS",
                n,
                count,
                rep + 1,
                result["parent_ms"],
                result["rss_kib"],
                flush=True,
            )
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "hdf5", "preprocess", "output"):
        parser.add_argument(
            "--" + name, type=lambda p: Path(p).resolve(), required=True
        )
    parser.add_argument(
        "--r2", action="store_true", help="expect the older double scan"
    )
    parser.add_argument("--repeat", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("enable assertions and provide a new output path")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = instrument(args, root)
        run(args.preprocess, root, CORE["TGV"])
        results = []
        for n in (1, 3):
            for count in (8, 80, 256):
                results.extend(measure(args, root, exe, n, count))
        with args.output.open("x", newline="") as dest:
            writer = csv.DictWriter(
                dest, fieldnames=list(results[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
