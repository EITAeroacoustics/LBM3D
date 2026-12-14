"""Rotate three builds against a single V20 package with identical mappings."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Tests/Preprocess"))
from wall_guard_timing import timed  # noqa: E402


def compare(package, binaries, counts, nu):
    report = {
        "nu": nu,
        "cs": 0.16,
        "header_sha256": hashlib.sha256((package / "Header").read_bytes()).hexdigest(),
        "binaries": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in binaries.items()
        },
        "ranks": {},
    }
    for ranks in counts:
        samples = {k: [] for k in binaries}
        order = list(binaries)
        for _ in range(len(order)):
            for name in order:
                record = timed(binaries[name], package, ranks, 0.16, True, nu=nu)
                samples[name].append(record)
                print(ranks, name, record["ms"], file=sys.stderr, flush=True)
            order = order[1:] + order[:1]
        if len({x["layout"] for runs in samples.values() for x in runs}) != 1:
            raise AssertionError("Partition mismatch")
        times = {k: median(x["ms"] for x in runs) for k, runs in samples.items()}
        report["ranks"][ranks] = {
            "samples": samples,
            "ms": times,
            "reduction_percent": 100 * (1 - times["sparse"] / times["old"]),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    for key in ("old", "direct", "sparse"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument(
        "--ranks", type=int, nargs="+", choices=(1, 2, 4), default=[1, 2, 4]
    )
    args = parser.parse_args()
    builds = {
        k: getattr(args, k).resolve(strict=True) for k in ("old", "direct", "sparse")
    }
    print(
        json.dumps(
            compare(args.package.resolve(strict=True), builds, args.ranks, args.nu),
            indent=2,
        )
    )
