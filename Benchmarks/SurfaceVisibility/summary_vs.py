"""Summarize one VS4 MPI invocation. Supply all rank stderr files, once each.

Counts are exact for the instrumented implementation. Every BuildTables call
gets its own seq. Times are inclusive, nested, instrumented rank-work. Exchange
is in Gather. IndexFans is in Patch. FitRows includes fitting and ray work.
AffineWeights samples ~1/16 fits. Each ray selects at most one of five clock
families (probability 1/256 each), so a timed parent excludes child clock calls.
Visible includes early endpoint returns. Walk starts after Segment and includes
the integer bounds, iteration, empty lookups, intervals and all cell payloads.
Lookup covers pointer lookup on every cell, including empty. Empty-cell time
alone cannot be separated. Interval covers the cell clipping arithmetic.
Fanloop includes indexing, self, guards, exclusions and indexed Blocks.
Box covers the fan AABB tests, slabs the padded slab intersection, dot the
dot-product guard, exact individual Blocks (including fallback). The guard
eligibility test is counted via disabled. Timings may include a branch or
counter. Compiler scheduling, timing overhead, interrupts and correlated
ray samples can dominate short operations. Do not add nested estimates.

Clock sensitivity uses per-rank back-to-back steady_clock reads. For each
stage the pooled sample mean less the sample-weighted median blank interval
is scaled to the exact number of operations. Bounds substitute the p95 and
minimum blank instead. Negative estimates are clipped at zero. They are not
confidence intervals or timings of the production binary. A positive count
without samples has no estimate. bytes_peak is the largest capacity of the
fan and start arrays of one patch on any rank, excluding allocator metadata.
"""

import argparse
import json
from pathlib import Path
import re

from profile_vs import COUNT, TIME

FULL = TIME[:7]
SAMPLED = dict(
    affine="fits",
    visible="rays",
    walk="segments",
    segment="segments",
    lookup="visited",
    interval="nonempty",
    fanloop="indexed_cells",
    box="aabb",
    slabs="slab",
    dot="guard",
    exact="blocks",
)
FIELDS = {
    "rank",
    "ranks",
    "native",
    "seq",
    "tick_min",
    "tick_p50",
    "tick_p95",
    *COUNT,
    *(f"{t}_{u}" for t in TIME for u in ("n", "ns")),
}
Q4 = {
    48: (576, 258, 173480, 7520368, 10838920, 7520368, 0, 1204319640),
    96: (64, 56, 694472, 28969336, 43326688, 28969336, 0, 4632485472),
}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def parse(text):
    lines = re.findall(r"VS4 (rank=[^\n]*?) VS4END", text)
    require(
        len(lines) == text.count("VS4 rank=") == text.count("VS4END"),
        "split VS4 records, use separate rank stderr files",
    )
    for line in lines:
        fields = line.split()
        r = {k: int(v) for k, v in (item.split("=") for item in fields)}
        require(
            r.keys() == FIELDS and len(fields) == len(r) and min(r.values()) >= 0, line
        )
        require(r["native"] <= 1 and r["seq"] > 0 and r["rank"] < r["ranks"], line)
        require(r["tick_min"] <= r["tick_p50"] <= r["tick_p95"], line)
        require(
            r["build_n"] == r["gather_n"] == r["exchange_n"] == r["index_n"] == 1,
            "incomplete BuildTables call",
        )
        require(r["fitrows_n"] == r["patch_n"] == r["patches"] <= r["tables"], line)
        require(r["indexed"] <= r["indexfans_n"] <= r["patches"], line)
        require(r["entries"] <= r["clear"] <= r["rays"] <= r["candidates"], line)
        require(r["invalid"] <= r["segments"] and r["hits"] <= r["blocks"], line)
        require(
            r["excluded"] <= r["guard"] and r["excluded"] <= r["skipped_tris"], line
        )
        r["nonempty"] = r["visited"] - r["empty"]
        r["original_tests"] = r["skipped_tris"] + r["blocks"]
        for name, parts in {
            "rays": "endpoint segments",
            "segments": "clear hits solid bare",
            "nonempty": "interval_out solid bare tested_cells",
            "tested_cells": "indexed_cells fallback",
            "fan_visits": "self disabled aabb",
            "aabb": "aabb_out slab",
            "guard": "aabb_out slab_out",
        }.items():
            require(
                r[name] == sum(r[k] for k in parts.split()),
                f"{name} accounting: {line}",
            )
        for stage, count in SAMPLED.items():
            require(r[stage + "_n"] <= r[count], f"{stage} oversampled")
        yield r


def estimate(rows, stage, count):
    samples = sum(r[stage + "_n"] for r in rows)
    elapsed = sum(r[stage + "_ns"] for r in rows)
    if not samples:
        return dict(events=count, samples=0, status="unsampled" if count else "absent")
    result = dict(events=count, samples=samples, raw_ns_each=elapsed / samples)
    for key, blank in (
        ("low", "tick_p95"),
        ("estimate", "tick_p50"),
        ("high", "tick_min"),
    ):
        correction = sum(r[stage + "_n"] * r[blank] for r in rows)
        result[key + "_ms"] = max(0, elapsed - correction) * count / samples / 1e6
    result["status"] = (
        "few_samples"
        if samples < 100
        else "clock_sensitive"
        if not result["low_ms"]
        else "sampled"
    )
    return result


def summarize(rows, ranks, d=None):
    require(rows and ranks > 0, "no profile")
    require(all(r["ranks"] == ranks for r in rows), "unexpected MPI size")
    groups = {}
    for r in rows:
        groups.setdefault(r["seq"], []).append(r)
    require(sorted(groups) == list(range(1, len(groups) + 1)), "missing build sequence")
    result = []
    for seq, group in sorted(groups.items()):
        require(
            sorted(r["rank"] for r in group) == list(range(ranks)),
            f"missing or duplicate ranks in seq={seq}",
        )
        native = group[0]["native"]
        require(all(r["native"] == native for r in group), "mixed native and runtime")
        counts = {
            k: (max if k == "bytes_peak" else sum)(r[k] for r in group)
            for k in [*COUNT, "nonempty", "original_tests"]
        }
        if d:
            keys = "tables patches rows entries rays clear hits original_tests".split()
            require(
                native
                and ranks == 4
                and len(groups) == 1
                and tuple(counts[k] for k in keys) == Q4[d],
                f"D{d} workload drift: {counts}",
            )
        clocks = {
            r["rank"]: [r[k] for k in ("tick_min", "tick_p50", "tick_p95")]
            for r in group
        }
        full = {}
        for name in FULL:
            values = [r[name + "_ns"] / 1e6 for r in group]
            full[name] = dict(
                sum_ms=sum(values),
                max_ms=max(values),
                max_rank=group[values.index(max(values))]["rank"],
            )
        sampled = {
            name: estimate(group, name, counts[key]) for name, key in SAMPLED.items()
        }
        result.append(
            dict(
                seq=seq,
                ranks=ranks,
                native=native,
                counts=counts,
                blank_ns_min_p50_p95=clocks,
                full=full,
                sampled=sampled,
            )
        )
    require(any(x["counts"]["rays"] for x in result), "no surface rays in invocation")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument(
        "--d", choices=Q4, type=int, help="require historical four-rank Q4 workload"
    )
    opts = parser.parse_args()
    rows = [r for file in opts.logs for r in parse(file.read_text(errors="replace"))]
    data = summarize(rows, opts.ranks, opts.d)
    print(
        json.dumps(
            dict(
                scope="instrumented rank-work only, nested phases overlap", builds=data
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
