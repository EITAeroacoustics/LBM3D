"""Summarize one log.resource_usage run offline, without extra MPI barriers.

Each row is one phase, level and step. Sums of rank high-water marks are
upper bounds, not simultaneous peaks. Device usage is a board snapshot.
With UUIDs, shared board snapshots are summarized by maximum per GPU.
Historical logs retain their raw rank sums, which can count a GPU more
than once. LBM_PAYLOAD covers identified arrays only. Its components,
pool, FAB and device counters overlap and must never be added together.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

BOARD_COUNTERS = {
    "device_used_bytes",
    "device_total_bytes",
    "sampled_peak_device_used_bytes",
}


def peak(values):
    maximum = max(values.values())
    return dict(
        max_rank=min(r for r, v in values.items() if v == maximum), maximum=maximum
    )


def summarize(lines, ranks):
    if ranks < 1:
        raise ValueError("invalid rank count")
    groups = defaultdict(dict)
    devices = {}
    # Multiple samplers may share a level. Their registration order is
    # collective, while lines from different ranks may be interleaved.
    ordinal = Counter()
    defaults = {
        "LBM_STORAGE": "resident",
        "LBM_LAYOUT": "layout",
        "FWH_BATCH": "sampling",
    }
    for line in lines:
        if not line.startswith(
            (
                "LBM_RESOURCE ",
                "LBM_PAYLOAD ",
                "LBM_OUTPUT_STORAGE ",
                "LBM_CHECKPOINT_BUFFER ",
                "LBM_LAYOUT ",
                "LBM_STORAGE rank=",
                "FWH_BUFFER ",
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
        window = None
        if name == "LBM_RESOURCE" and ("gpu_uuid" in fields or "window" in fields):
            device = fields.get("gpu_uuid")
            window = fields.get("window")
            if not device or window not in ("init", "run"):
                raise ValueError(f"incomplete GPU observation in {phase}")
            if devices.setdefault(rank, device) != device:
                raise ValueError(f"GPU changed for rank {rank}")
        elif name in ("LBM_PAYLOAD", "LBM_OUTPUT_STORAGE"):
            # Probe buffers are bound before initialization or restart completes.
            window = "init" if phase in ("initialize", "restore", "probes") else "run"
        index = 0
        if name == "FWH_BATCH":
            index = ordinal[level, rank]
            ordinal[level, rank] += 1
        group = groups[name, phase, step, level, index, window]
        if not 0 <= rank < ranks or rank in group:
            raise ValueError(f"invalid or duplicate rank {rank} in {phase} step {step}")
        group[rank] = {
            k: int(v)
            for k, v in fields.items()
            if k == "bytes" or k.endswith(("_bytes", "_kib"))
        }
    if not groups:
        raise ValueError("no resource records")
    if devices and len(devices) != ranks:
        raise ValueError("incomplete rank to GPU mapping")
    gpu_ranks = defaultdict(list)
    for rank, device in devices.items():
        gpu_ranks[device].append(rank)
    result = []
    for (name, phase, step, level, index, window), group in groups.items():
        if len(group) != ranks or not all(group.values()):
            raise ValueError(f"incomplete {phase} step {step} level {level}")
        row = {}
        for key in sorted(set().union(*group.values())):
            values = {r: v[key] for r, v in group.items() if key in v}
            if len(values) != ranks or min(values.values()) < 0:
                raise ValueError(f"incomplete or negative {key} in {phase}")
            metric = peak(values)
            if devices and window:
                metric["max_gpu_uuid"] = devices[metric["max_rank"]]
            if window and name == "LBM_RESOURCE" and key in BOARD_COUNTERS:
                metric["by_gpu"] = {
                    device: peak({rank: values[rank] for rank in owners})
                    for device, owners in gpu_ranks.items()
                }
            else:
                metric["rank_sum"] = sum(values.values())
            row[key] = metric
        entry = dict(
            record=name,
            phase=phase,
            step=step,
            level=level,
            index=index,
            metrics=row,
        )
        if window:
            entry["window"] = window
        result.append(entry)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        print(json.dumps(summarize(stream, args.ranks), indent=2))
