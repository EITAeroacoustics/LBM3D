"""Predict scalar counts from V20 blocks and compare with MPI_Isend traces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Tests/Preprocess"))
from wall_response_audit import blocks, column  # noqa: E402


def decode(data):
    offset = 0

    def read(fmt):
        nonlocal offset
        fields = struct.unpack_from("=" + fmt, data, offset)
        offset += struct.calcsize("=" + fmt)
        return fields

    def count():
        return read("Q")[0]

    def skip(fmt):
        nonlocal offset
        size = count()
        offset += size * struct.calcsize("=" + fmt)

    magic, level, subdivisions, box = read("Q3i")
    if magic != 0x4542325F56323005 or level != 3:
        raise ValueError("Expected four levels and V20 wall sampling")
    for _ in range(3):
        read("2i2d")
    stencils = []
    for _ in range(count()):
        stencils.append(read("3i6d")[:3])
        skip("3id")
    return box, subdivisions, stencils, offset


def requests(data, offset, subdivisions, rank, owners, incident, response):
    def read(fmt):
        nonlocal offset
        fields = struct.unpack_from("=" + fmt, data, offset)
        offset += struct.calcsize("=" + fmt)
        return fields

    def count():
        return read("Q")[0]

    def skip(fmt):
        nonlocal offset
        size = count()
        offset += size * struct.calcsize("=" + fmt)

    skip("3i25d")
    for _ in range(count()):
        read("3i4d")
        for _ in range(18):
            routes = count()
            if routes:
                offset += 80 + routes * struct.calcsize("=5i12d")
        for _ in range(count()):
            read("i6d")
            skip("i")
    # Spin deposits are already distinct by signed facet and source/q.
    # Preserve each integral even when several use the same trace.
    for _ in range(count()):
        source = read("3i")
        fanout = Counter()
        for _ in range(count()):
            q, code = read("2i5d")[:2]
            facet, direction = column(source, subdivisions, q, code)
            peer = owners[facet]
            if peer != rank:
                fanout[peer, q] += 1
            response[rank][facet] |= 1 << direction
        for (peer, _), n in fanout.items():
            incident[rank][peer][n] += 1
        skip("3i11d")
        skip("3id")
    skip("6i")
    members = []
    for _ in range(count()):
        for _ in range(count()):
            members.append(read("3i"))
            skip("i3d")
        skip("d")
    for _ in range(count()):
        read("3i3d")
        skip("3i3d")
    read("Q")  # EB2 codec checksum, in addition to the archive checksum
    if offset != len(data):
        raise ValueError("Unexpected V20 block length")
    return members


def audit(package, log):
    mapping = {}
    pattern = r"CASE_MAPPING level=3 rank=(\d+) boxes=(\d+) cells=\d+ box_ids=([\d,]+)"
    for rank, n, indices in re.findall(pattern, log):
        if len(indices.split(",")) != int(n):
            raise ValueError("Incomplete box list")
        for box in map(int, indices.split(",")):
            if box in mapping:
                raise ValueError("Duplicate box")
            mapping[box] = int(rank)
    ranks = sorted(set(mapping.values()))
    if ranks != [0, 1, 2, 3]:
        raise ValueError("Expected four participating ranks")
    owners = {}
    for block in blocks(package / "EB2"):
        box, _, stencils, _ = decode(block.read_bytes())
        for facet in stencils:
            if facet in owners:
                raise ValueError("Duplicate stencil")
            owners[facet] = mapping[box]
    incident = [defaultdict(Counter) for _ in ranks]
    response = [defaultdict(int) for _ in ranks]
    residual = [Counter() for _ in ranks]
    roots = {}
    for block in blocks(package / "EB2"):
        data = block.read_bytes()
        box, n, _, offset = decode(data)
        owner = mapping[box]
        for member in requests(data, offset, n, owner, owners, incident, response):
            if member in roots:
                raise ValueError("Duplicate response member")
            roots[member] = owner
            if owner != owners[member]:
                residual[owners[member]][owner] += 3
    if roots.keys() != owners.keys():
        raise ValueError("Incomplete response coverage")
    columns = [defaultdict(Counter) for _ in ranks]
    for rank, needed in enumerate(response):
        for facet, mask in needed.items():
            peer = roots[facet]
            if peer != rank:
                columns[peer][rank][bin(mask).count("1")] += 1

    def counts(histogram, limit, fixed):
        rows = []
        for rank, peers in enumerate(histogram):
            hist = sum(peers.values(), Counter())
            row = dict(
                fanout=dict(sorted(hist.items())),
                fixed_scalars=sum(fixed[rank].values()),
            )
            for label, cap in (("old_bytes", None), ("new_bytes", limit)):
                packets = {}
                for peer in sorted(peers.keys() | fixed[rank].keys()):
                    # Residual gather and solution return have distinct sends.
                    width = sum(
                        (min(n, cap) if cap else n) * m for n, m in peers[peer].items()
                    )
                    sizes = [fixed[rank][peer], width]
                    packets[peer] = [8 * size for size in sizes if size]
                row[label] = sum(map(sum, packets.values()))
                row[label + "_by_peer"] = packets
            rows.append(row)
        return rows

    return dict(
        incident=counts(incident, 4, [Counter() for _ in ranks]),
        response=counts(columns, 3, residual),
    )


def check(plan, before, after):
    for stage, rows in plan.items():
        for label, trace in (("old_bytes", before), ("new_bytes", after)):
            expected = [row[label] for row in rows]
            measured = trace["wall"][stage]["bytes_per_step_by_rank"]
            if expected != measured:
                raise AssertionError((stage, label, expected, measured))
        if any(row["new_bytes"] > row["old_bytes"] for row in rows):
            raise AssertionError("Packet grew")
    for stage in ("even_aa", "guard", "sample"):
        if before["wall"][stage] != after["wall"][stage]:
            raise AssertionError(f"Unexpected traffic change for {stage}")


def check_peers(plan, folder, label, steps):
    """Verify both endpoints of each fixed-size exchange for the whole trace."""
    query = """
        SELECT tag, value, remoteRank, size
        FROM MPI_P2P_EVENTS JOIN StringIds ON textId=id
        WHERE tag IN (1002,1003) AND value IN ('MPI_Isend','MPI_Irecv')
        ORDER BY start
    """
    expected = defaultdict(list)
    actual = defaultdict(list)
    for tag, stage in [(1002, "incident"), (1003, "response")]:
        for rank, row in enumerate(plan[stage]):
            for peer, sizes in row[label + "_by_peer"].items():
                expected[rank, tag, "MPI_Isend", peer] = sizes * steps
                expected[peer, tag, "MPI_Irecv", rank] = sizes * steps
    for rank in range(len(plan["incident"])):
        path = (folder / f"wmp{rank}.sqlite").resolve().as_uri()
        with sqlite3.connect(path + "?mode=ro", uri=True) as db:
            for tag, op, peer, size in db.execute(query):
                actual[rank, tag, op, peer].append(size)
    for key in expected.keys() | actual.keys():
        if expected.get(key) != actual.get(key):
            raise AssertionError((folder, key, expected[key][:4], actual[key][:4]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--traces", nargs=2, type=Path, metavar=("OLD", "NEW"))
    parser.add_argument("--nsys", nargs=2, type=Path, metavar=("OLD_DIR", "NEW_DIR"))
    args = parser.parse_args()
    plan = audit(args.package, args.log.read_text())
    if args.traces:
        traces = [json.loads(path.read_text()) for path in args.traces]
        check(plan, *traces)
        if args.nsys:
            for folder, trace, label in zip(
                args.nsys, traces, ("old_bytes", "new_bytes")
            ):
                check_peers(plan, folder, label, trace["fine_steps"])
    elif args.nsys:
        parser.error("--nsys requires --traces")
    print(json.dumps(plan, indent=2))
