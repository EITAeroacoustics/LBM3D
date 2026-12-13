"""Check and summarize a 10+50 MPI profiling window without collecting any fields."""

import argparse
import json
import math
from pathlib import Path
import re
import statistics


def summarize(log: str, ranks: int, levels: int) -> list[dict]:
    if ranks < 1 or levels < 1:
        raise ValueError("positive rank and level counts required")
    rows = {}
    for line in log.splitlines():
        if "LBM_MPI_PROFILE " not in line:
            continue
        fields = line.split("LBM_MPI_PROFILE ", 1)[1].split()
        row = {
            key: float(value) for key, value in (item.split("=", 1) for item in fields)
        }
        key = (row["level"], row["rank"])
        if key in rows or not all(math.isfinite(v) and v >= 0 for v in row.values()):
            raise ValueError(f"invalid or duplicate profile row {key}")
        rows[key] = row
    if set(rows) != {(level, rank) for level in range(levels) for rank in range(ranks)}:
        raise ValueError(
            "profile must contain every requested level and rank exactly once"
        )
    result = []
    for level in range(levels):
        group = [rows[level, rank] for rank in range(ranks)]
        steps = 50 * 2**level
        for row in group:
            if (
                row["steps"] != steps
                or row["reverse_calls"] != steps // 2
                or row["halo_calls"] < steps
            ):
                raise ValueError(f"invalid AA or halo count at level {level}")
            if row["window_s"] <= 0 or row["level_s"] <= 0:
                raise ValueError("empty timing window")
            if (
                row["sample_d2h_bytes"] != row["sample_send_bytes"]
                or row["sample_h2d_bytes"] != row["sample_recv_bytes"]
                or row["route_d2h_bytes"] != row["route_send_bytes"]
                or row["route_h2d_bytes"] != row["route_recv_bytes"]
                or row["route_d2h_bytes"] > 8 * row["routes"]
            ):
                raise ValueError("inconsistent IBM staging counts")
        for send, recv in [
            ("parent_messages", "parent_recv_messages"),
            ("parent_send_bytes", "parent_recv_bytes"),
            ("interface_messages", "interface_recv_messages"),
            ("interface_send_bytes", "interface_recv_bytes"),
            ("send_messages", "recv_messages"),
            ("send_bytes", "recv_bytes"),
            ("sample_send_bytes", "sample_recv_bytes"),
            ("route_send_bytes", "route_recv_bytes"),
        ]:
            if sum(row[send] for row in group) != sum(row[recv] for row in group):
                raise ValueError(f"unbalanced {send} at level {level}")
        metrics = {}
        for field in group[0].keys() - {"level", "rank"}:
            values = [row[field] for row in group]
            mean = statistics.mean(values)
            metrics[field] = {
                "min": min(values),
                "mean": mean,
                "max": max(values),
                "max_over_mean": max(values) / mean if mean else None,
            }
        result.append(
            {
                "level": level,
                "ranks_without_boxes": sum(row["boxes"] == 0 for row in group),
                "ranks_without_sources": sum(row["sources"] == 0 for row in group),
                "metrics": metrics,
                "rows": group,
            }
        )
    return result


def staging_by_device(log: str, ranks: int) -> dict:
    """Join single-node, single-level Halo timings to the actual visible GPU."""
    rows = summarize(log, ranks, 1)[0]["rows"]
    devices = {}
    owners = set()
    all_ids = []
    for match in re.finditer(
        r"CASE_MAPPING rank=(\d+) device_id=0 visible_devices=(\d+) "
        r"boxes=(\d+) cells=(\d+) box_ids=([\d,]*) hardware=([^|\s]+)\|",
        log,
    ):
        rank, gpu, boxes, cells, ids, host = match.groups()
        rank = int(rank)
        if rank >= ranks or rank in owners or gpu in devices:
            raise ValueError("expected one rank per visible GPU")
        owners.add(rank)
        row = rows[rank]
        box_ids = sorted(map(int, ids.split(","))) if ids else []
        if (
            len(box_ids) != int(boxes)
            or row["boxes"] != int(boxes)
            or row["cells"] != int(cells)
        ):
            raise ValueError("mapping and profile disagree")
        all_ids.extend(box_ids)
        if "d2h_ms" not in row or "h2d_ms" not in row:
            raise ValueError("missing Halo staging times")
        devices[gpu] = {
            "host": host,
            "rank": rank,
            "box_ids": box_ids,
            **{
                key: row[key]
                for key in (
                    "boxes",
                    "cells",
                    "send_messages",
                    "recv_messages",
                    "send_bytes",
                    "recv_bytes",
                    "d2h_ms",
                    "h2d_ms",
                )
            },
        }
    if len(devices) != ranks or len({d["host"] for d in devices.values()}) != 1:
        raise ValueError(
            "need single-node mapping_detail with one visible GPU per rank"
        )
    if sorted(all_ids) != list(range(len(all_ids))):
        raise ValueError("missing or duplicate box IDs")
    return devices


def compare_staging(first: str, second: str, ranks: int) -> dict:
    """Require fixed rank partitions and equal traffic for the two GPU placements."""
    before, after = (staging_by_device(log, ranks) for log in (first, second))
    if before.keys() != after.keys() or all(
        before[g]["rank"] == after[g]["rank"] for g in before
    ):
        raise ValueError("expected a permutation of the same GPUs")
    reference = {d["rank"]: d for d in before.values()}
    for gpu, current in after.items():
        original = reference[current["rank"]]
        for key in (
            "host",
            "box_ids",
            "boxes",
            "cells",
            "send_messages",
            "recv_messages",
            "send_bytes",
            "recv_bytes",
        ):
            if original[key] != current[key] or (
                key != "box_ids" and before[gpu][key] != current[key]
            ):
                raise ValueError(f"workload mismatch for GPU {gpu}: {key}")
    return {gpu: [before[gpu], after[gpu]] for gpu in sorted(before)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--levels", type=int, default=1)
    parser.add_argument(
        "--compare-placement",
        type=Path,
        help="second single-level log with permuted GPU placement",
    )
    args = parser.parse_args()
    if args.compare_placement:
        if args.levels != 1:
            parser.error("--compare-placement requires a single level")
        result = compare_staging(
            args.log.read_text(), args.compare_placement.read_text(), args.ranks
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print(
        json.dumps(
            summarize(args.log.read_text(), args.ranks, args.levels),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
