"""Audit per-rank V20 guard traffic independently of the C++ peer plan."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "review_20261214"))
from wall_participants import blocks, decode  # noqa: E402


def audit(package, log):
    pattern = (
        r"CASE_MAPPING level=(\d+) rank=(\d+) boxes=(\d+) cells=(\d+) box_ids=([\d,]+)"
    )
    mapping = {}
    loads = defaultdict(Counter)
    for level, rank, count, cells, ids in re.findall(pattern, log):
        if int(level) != 3:
            continue
        rank = int(rank)
        if rank in loads or len(ids.split(",")) != int(count):
            raise ValueError("Incomplete or repeated level 3 rank")
        loads[rank].update(boxes=int(count), cells=int(cells))
        for box in map(int, ids.split(",")):
            if box in mapping:
                raise ValueError("Duplicate box")
            mapping[box] = rank
    owners = {}
    sources = defaultdict(set)
    for block in blocks(package / "EB2"):
        level, box, facets, roots = decode(block.read_bytes())
        if level != 3:
            raise ValueError("Expected a four-level package")
        rank = mapping[box]
        loads[rank].update(facets=len(facets))
        for key in facets:
            if key in owners:
                raise ValueError("Duplicate owner")
            owners[key] = rank
        for key in roots:
            sources[key].add(rank)
    totals = re.findall(r"LBM_IBM_WALL_LIMIT step=\d+ fine_step=\d+ groups=(\d+)", log)
    if not totals or any(int(n) != len(sources) for n in totals):
        raise ValueError("Group count differs from production")
    sizes = Counter()
    for key, ranks in sources.items():
        owner = owners[key]
        peers = ranks | {owner}
        size = len(peers)
        sizes[size] += 1
        for rank in peers:
            old = size - 1 if rank == owner else 1
            outgoing = size - 1 if rank in ranks else 0
            incoming = len(ranks - {rank})
            loads[rank].update(
                groups=1,
                shared=int(size > 1),
                source_groups=int(rank in ranks),
                owner_only=int(rank not in ranks),
                old_send=old,
                planned_send=outgoing if size <= 4 else old,
                planned_recv=incoming if size <= 4 else old,
            )
    if sum(r["planned_send"] - r["planned_recv"] for r in loads.values()):
        raise ValueError("Inconsistent group graph")
    return dict(participant_counts=sizes, ranks=dict(sorted(loads.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.package, args.log.read_text()), indent=2))
