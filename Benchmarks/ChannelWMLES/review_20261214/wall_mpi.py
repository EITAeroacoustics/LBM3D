"""Summarize four Nsight Systems MPI traces for the 10-step NonconvexSTL run.

The five tags and group call counts are specific to this trace. Check them
against CUDA launch order before reusing on a different build or partition.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics
import sys

STAGES = {
    1004: ["sample"],
    1002: ["incident"],
    1003: ["response"],
    1001: [
        "return_reduce",
        "return_scatter",
        "torque_bound",
        "cap",
        "spin_reduce",
        "spin_scatter",
        "signed_torque",
    ],
    1000: ["even_aa"],
}
QUERY = """
SELECT start,end,value,tag,size FROM MPI_P2P_EVENTS JOIN StringIds ON textId=id
UNION ALL
SELECT start,end,value,0,0 FROM MPI_START_WAIT_EVENTS JOIN StringIds ON textId=id
ORDER BY start
"""


def trace(path):
    stats = defaultdict(list)
    counters = Counter()
    pending = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for start, end, name, tag, size in db.execute(QUERY):
            if name in ("MPI_Irecv", "MPI_Isend"):
                pending.append((tag, name, size))
                continue
            # One Waitall event per request, with the same interval.
            if name == "MPI_Waitall" and pending and pending[0][0] in STAGES:
                tag = pending[0][0]
                assert all(row[0] == tag for row in pending)
                stages = STAGES[tag]
                stage = stages[counters[tag] % len(stages)]
                counters[tag] += 1
                tx = [b for _, n, b in pending if n == "MPI_Isend"]
                rx = [b for _, n, b in pending if n == "MPI_Irecv"]
                stats[stage].append((len(tx), sum(tx), len(rx), sum(rx), end - start))
            pending.clear()
    assert counters == {
        k: len(v) * (40 if k == 1000 else 80) for k, v in STAGES.items()
    }
    return stats


def summarize(paths):
    assert len(paths) == 4
    ranks = [trace(path) for path in paths]
    report = {}
    for stage in ranks[0]:
        samples = [r[stage] for r in ranks]
        assert all(len({row[:4] for row in rank}) == 1 for rank in samples)
        sent, payload, received, incoming, _ = zip(*(rank[0] for rank in samples))
        assert sum(sent) == sum(received) and sum(payload) == sum(incoming)
        waits = [max(row[4] for row in group) / 1000 for group in zip(*samples)]
        report[stage] = dict(
            calls_per_rank=len(samples[0]),
            sends=sent,
            send_bytes=payload,
            recv_bytes=incoming,
            total_bytes_per_call=sum(payload),
            median_rank_max_wait_us=statistics.median(waits),
            p95_rank_max_wait_us=statistics.quantiles(waits, n=20, method="inclusive")[
                18
            ],
        )
    assert report["sample"]["total_bytes_per_call"] == 320 * 4 * 8
    return report


if __name__ == "__main__":
    print(json.dumps(summarize([Path(x) for x in sys.argv[1:]]), indent=2))
