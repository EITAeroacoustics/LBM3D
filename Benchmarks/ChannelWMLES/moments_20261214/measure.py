"""Alternate two WMLES builds on the same package and actual partition."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Tests/Preprocess"))
from wall_guard_timing import timed  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def compare(package, binaries, ranks, nu):
    report = dict(
        header_sha256=hashlib.sha256((package / "Header").read_bytes()).hexdigest(),
        binaries={
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in binaries.items()
        },
        nu=nu,
        cs=0.16,
        ranks={},
    )
    for count in ranks:
        samples = []
        for name in ("old", "new", "new", "old", "old", "new"):
            start = now()
            row = timed(binaries[name], package, count, 0.16, True, nu=nu)
            samples.append(dict(build=name, start=start, end=now(), **row))
            print(count, name, row["ms"], file=sys.stderr, flush=True)
        if len({x["layout"] for x in samples}) != 1:
            raise AssertionError("Different block mappings in timed runs")
        ms = {k: median(x["ms"] for x in samples if x["build"] == k) for k in binaries}
        report["ranks"][count] = dict(
            ms=ms,
            change_percent=100 * (ms["new"] / ms["old"] - 1),
            samples=samples,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument(
        "--ranks", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4]
    )
    parser.add_argument("--nu", type=float, default=0.02)
    args = parser.parse_args()
    paths = {k: getattr(args, k).resolve(strict=True) for k in ("old", "new")}
    print(
        json.dumps(
            compare(args.package.resolve(strict=True), paths, args.ranks, args.nu),
            indent=2,
        )
    )
