"""Summarize one log.resource_usage run offline, without extra MPI barriers.

Each row is one phase, level and step. Sums of rank high-water marks are
upper bounds, not simultaneous peaks. Device usage is a board snapshot.
Pool, FAB and workspace counters overlap and must never be added together.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(lines, ranks):
    if ranks < 1:
        raise ValueError("invalid rank count")
    groups = defaultdict(dict)
    # Multiple samplers may share a level. Their registration order is
    # collective, while lines from different ranks may be interleaved.
    ordinal = Counter()
    defaults = {
        "LBM_STORAGE": "resident",
        "LBM_LAYOUT": "layout",
        "FWH_QUEUE": "write",
        "FWH_BATCH": "sampling",
    }
    for line in lines:
        if not line.startswith(
            (
                "LBM_RESOURCE ",
                "LBM_CHECKPOINT_BUFFER ",
                "LBM_LAYOUT ",
                "LBM_STORAGE rank=",
                "FWH_BUFFER ",
                "FWH_QUEUE ",
                "FWH_BATCH ",
            )
        ):
            continue
        name, *items = line.split()
        fields = dict(item.split("=", 1) for item in items)
        rank = int(fields.pop("rank"))
        phase = defaults[name] if name in defaults else fields.pop("phase")
        step = int(fields.pop("step", "-1"))
        level = int(fields.pop("level", "-1"))
        fields.pop("seconds", None)
        index = 0
        if name == "FWH_BATCH":
            index = ordinal[level, rank]
            ordinal[level, rank] += 1
        group = groups[name, phase, step, level, index]
        if not 0 <= rank < ranks or rank in group:
            raise ValueError(f"invalid or duplicate rank {rank} in {phase} step {step}")
        group[rank] = {
            k: int(v)
            for k, v in fields.items()
            if k == "bytes" or k.endswith(("_bytes", "_kib"))
        }
    if not groups:
        raise ValueError("no resource records")
    result = []
    for (name, phase, step, level, index), group in groups.items():
        if len(group) != ranks or not all(group.values()):
            raise ValueError(f"incomplete {phase} step {step} level {level}")
        row = {}
        for key in sorted(set().union(*group.values())):
            values = {r: v[key] for r, v in group.items() if key in v}
            if len(values) != ranks or min(values.values()) < 0:
                raise ValueError(f"incomplete or negative {key} in {phase}")
            peak = max(values.values())
            row[key] = dict(
                max_rank=min(r for r, v in values.items() if v == peak),
                maximum=peak,
                rank_sum=sum(values.values()),
            )
        result.append(
            dict(
                record=name,
                phase=phase,
                step=step,
                level=level,
                index=index,
                metrics=row,
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        print(json.dumps(summarize(stream, args.ranks), indent=2))
