"""Count participants in each V20 guard group using a solver mapping report."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Tests/Preprocess"))
from wall_response_audit import blocks, column  # noqa: E402

RADIX = 24**3 + 1


def decode(data):
    # Same signed contact codes as WallReturnGuard. Decode only the sampling,
    # guard and membership records needed to reconstruct the request plan.
    offset = 0

    def read(fmt):
        nonlocal offset
        row = struct.unpack_from("=" + fmt, data, offset)
        offset += struct.calcsize("=" + fmt)
        return row

    def count():
        return read("Q")[0]

    def skip(fmt):
        nonlocal offset
        length = count()
        offset += length * struct.calcsize("=" + fmt)

    magic, level, n, box = read("Q3i")
    if magic != 0x4542325F56323005:
        raise ValueError("Expected V20 wall sampling")
    for _ in range(3):
        read("2i2d")
    owned = set()
    for _ in range(count()):
        owned.add(read("3i6d")[:3])
        skip("3id")
    skip("3i25d")
    requested = set()
    for _ in range(count()):
        cell = read("3i4d")[:3]
        for _ in range(18):
            routes = count()
            if routes:
                offset += 80 + routes * struct.calcsize("=5i12d")
        for _ in range(count()):
            q = read("i6d")[0]
            for contact in read(f"{count()}i"):
                for code in divmod(abs(contact), RADIX):
                    if code:
                        requested.add(column(cell, n, q, code)[0])
    for _ in range(count()):
        read("3i")
        skip("2i5d")
        skip("3i11d")
        skip("3id")
    labels = {read("3i"): read("3i") for _ in range(count())}
    roots = {labels.get(facet, facet) for facet in requested}
    return level, box, owned, roots


def audit(package, log):
    pattern = (
        r"CASE_MAPPING level=(\d+) rank=(\d+) boxes=(\d+) cells=\d+ box_ids=([\d,]+)"
    )
    mapping = {}
    for level, rank, size, keys in re.findall(pattern, log):
        ids = list(map(int, keys.split(",")))
        if len(ids) != int(size):
            raise ValueError("Incomplete box list")
        for box in ids:
            key = int(level), box
            if key in mapping:
                raise ValueError("Duplicate box")
            mapping[key] = int(rank)
    owners = {}
    participants = defaultdict(set)
    for block in blocks(package / "EB2"):
        level, box, owned, roots = decode(block.read_bytes())
        rank = mapping[level, box]
        for facet in owned:
            if facet in owners:
                raise ValueError("Duplicate facet")
            owners[facet] = rank
        for root in roots:
            participants[root].add(rank)
    by_count = Counter()
    edges = Counter()
    for root, ranks in participants.items():
        owner = owners[root]
        ranks.add(owner)
        by_count[len(ranks)] += 1
        for rank in ranks - {owner}:
            edges[f"{rank}->{owner}"] += 1
    samples = re.findall(r"LBM_IBM_WALL_LIMIT step=\d+ fine_step=\d+ groups=(\d+)", log)
    if not samples or any(int(x) != len(participants) for x in samples):
        raise ValueError("Group count differs from production")
    return dict(
        facets=len(owners),
        groups=len(participants),
        groups_by_participant_count=by_count,
        requests_by_rank_pair=edges,
        bytes_per_reduction=sum(edges.values()) * 8,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.package, args.log.read_text()), indent=2))
