"""Measure guard MPI sends and waits from the four per-rank Nsight traces.

For this build the guard has tag 1001. Verify tag and call order with CUDA
launches whenever changing the code, partition or input. Count the send size,
since Irecv records capacity even for zero-byte messages.
"""

import argparse
import json
from pathlib import Path
import sqlite3
from statistics import median

QUERY = """
SELECT start,end,value,tag,size FROM MPI_P2P_EVENTS JOIN StringIds ON textId=id
UNION ALL
SELECT start,end,value,0,0 FROM MPI_START_WAIT_EVENTS JOIN StringIds ON textId=id
ORDER BY start
"""
WALL_TAGS = {
    1000: "even_aa",
    1001: "guard",
    1002: "incident",
    1003: "response",
    1004: "sample",
}


def trace(path):
    batches = []
    pending = []
    totals = {stage: [0, 0, 0] for stage in WALL_TAGS.values()}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for start, end, name, tag, size in db.execute(QUERY):
            if name in ("MPI_Irecv", "MPI_Isend"):
                pending.append((tag, name, size))
                if tag in WALL_TAGS:
                    counts = totals[WALL_TAGS[tag]]
                    if name == "MPI_Isend":
                        counts[0] += 1
                        counts[1] += size
                    else:
                        counts[2] += 1
                continue
            if pending and name == "MPI_Waitall" and pending[0][0] == 1001:
                if not all(t == 1001 for t, _, _ in pending):
                    raise ValueError("Mixed MPI tags")
                sends = [b for _, op, b in pending if op == "MPI_Isend"]
                batches.append((sends, len(pending) - len(sends), end - start))
            # Nsight emits one entry per request for a single Waitall.
            pending.clear()
    return batches, totals


def report(paths, steps, original):
    names = ["return", "bound", "capacity", "spin", "torque"]
    if original:
        names.insert(1, "return_reply")
        names.insert(-1, "spin_reply")
    traces, totals = zip(*(trace(path) for path in paths))
    if not all(len(rank) == steps * len(names) for rank in traces):
        raise ValueError(f"Unexpected wait counts: {[len(rank) for rank in traces]}")
    stats = {}
    for index, name in enumerate(names):
        sizes = []
        waits = []
        for step in range(steps):
            rows = [rank[step * len(names) + index] for rank in traces]
            sends = [size for row in rows for size in row[0]]
            if len(sends) != sum(row[1] for row in rows):
                raise ValueError("Message counts differ")
            sizes.extend(sends)
            waits.append(max(row[2] for row in rows) / 1000)
        stats[name] = dict(
            messages=len(sizes),
            empty=sizes.count(0),
            bytes=sum(sizes),
            largest_bytes=max(sizes),
            median_rank_max_wait_us=median(waits),
        )
    by_rank = []
    for rank in traces:
        sends = [size for row in rank for size in row[0]]
        by_rank.append(
            dict(
                send_messages_per_step=len(sends) / steps,
                send_bytes_per_step=sum(sends) / steps,
                recv_messages_per_step=sum(row[1] for row in rank) / steps,
                wait_us_per_step=sum(row[2] for row in rank) / (1000 * steps),
            )
        )
    wall = {}
    for stage in WALL_TAGS.values():
        sent, payload, received = zip(*(row[stage] for row in totals))
        if not sum(sent) or sum(sent) != sum(received):
            raise ValueError(f"Inconsistent wall messages for {stage}")
        wall[stage] = dict(
            sends_per_step=sum(sent) / steps,
            bytes_per_step=sum(payload) / steps,
            bytes_per_step_by_rank=[size / steps for size in payload],
        )
    if (
        wall["guard"]["bytes_per_step"]
        != sum(x["bytes"] for x in stats.values()) / steps
    ):
        raise ValueError("Unclassified guard traffic")
    return dict(
        fine_steps=steps,
        rounds=len(names),
        messages_per_step=sum(x["messages"] for x in stats.values()) / steps,
        bytes_per_step=sum(x["bytes"] for x in stats.values()) / steps,
        stages=stats,
        by_rank=by_rank,
        wall=wall,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=4)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    print(json.dumps(report(args.paths, args.steps, args.original), indent=2))
