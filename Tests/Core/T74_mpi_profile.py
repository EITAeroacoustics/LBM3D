"""Check and summarize a 10+20 MPI profiling window without collecting any fields."""

import argparse
import json
import math
from pathlib import Path
import re
import statistics

ROUTES = ("route_even_", "route_odd_")
RETURNS = ("return_even_", "return_odd_")
WALL_FIELDS = ("calls", "send_bytes", "recv_bytes", "mpi_s")
ROUTE_FIELDS = (*WALL_FIELDS, "send_peers", "recv_peers", "max_bytes")
WALL_WIDTH = {"wall_velocity_": 24, "wall_pressure_": 8}


def wall_plans(log, rows, ranks):
    # Plans are printed once at setup, independently of the timed counters.
    plans = {}
    for name, line in re.findall(r"\b(WALL_RETURN|WALL_SAMPLING|PGE_PLAN) (.*)", log):
        if name in plans:
            raise ValueError("duplicate wall plan " + name)
        plans[name] = line
    remote = {}
    if plans:
        if not {"WALL_RETURN", "WALL_SAMPLING"} <= plans.keys():
            raise ValueError("incomplete wall plans")
        for name, prefix in (
            ("WALL_SAMPLING", "wall_velocity_"),
            ("PGE_PLAN", "wall_pressure_"),
        ):
            if name in plans:
                counts = re.findall(r"\bremote=(\d+)(?=\s|$)", plans[name])
                if len(counts) != 1 or (ranks == 1 and int(counts[0])):
                    raise ValueError("invalid wall remote count " + name)
                remote[prefix] = int(counts[0])
    # Old ordinary logs have neither plans nor extra columns. Mixed curved
    # routes cannot be reconstructed from their aggregate traffic.
    keys = {p + k for p in RETURNS for k in ROUTE_FIELDS}
    keys.update(p + k for p in WALL_WIDTH for k in WALL_FIELDS)
    if (plans or any(keys.intersection(r) for r in rows)) and not all(
        keys.issubset(r) for r in rows
    ):
        raise ValueError("partial wall counters")
    return remote


def check_wall_exchange(group, steps, remote):
    for prefix, width in WALL_WIDTH.items():
        calls = steps if prefix in remote else 0
        if any(row[prefix + "calls"] != calls for row in group):
            raise ValueError("invalid wall calls " + prefix)
        if not calls and any(row[prefix + "mpi_s"] for row in group):
            raise ValueError("unexpected wall timing " + prefix)
        for side in ("send_bytes", "recv_bytes"):
            sizes = [row[prefix + side] for row in group]
            if sum(sizes) != remote.get(prefix, 0) * width * steps or any(
                size % (width * steps) for size in sizes
            ):
                raise ValueError("inconsistent wall bytes " + prefix)


def check_route_phases(group, ranks, *, wall=False):
    phases = ROUTES + RETURNS if wall else ROUTES
    keys = {p + k for p in phases for k in ROUTE_FIELDS}
    for r in group:
        if not keys.issubset(r) or "route_calls" not in r:
            raise ValueError("partial AA route counters")
        # The physical odd table supplies arrivals every step. Only even
        # steps need another physical transfer before the AA write.
        half = r["steps"] // 2 if wall else r["route_calls"] / 2
        if sum(r[p + "calls"] for p in phases) != r["route_calls"]:
            raise ValueError("inconsistent AA route calls")
        for p in phases:
            calls = r[p + "calls"]
            if calls != (2 * half if wall and p == "route_odd_" else half):
                raise ValueError("invalid AA route calls")
            for side in ("send", "recv"):
                peers = r[p + side + "_peers"]
                size = r[p + side + "_bytes"]
                if (
                    peers >= ranks
                    or peers % 1
                    or bool(peers) != bool(size)
                    or (size and (not calls or size % (8 * calls)))
                    or size < 8 * calls * peers
                ):
                    raise ValueError("invalid AA route peer count")
            peak = r[p + "max_bytes"]
            size = r[p + "send_bytes"]
            # Each parity reuses a fixed plan. Its largest message is
            # sent once per call, and bounds every other peer's message.
            if (
                bool(peak) != bool(size)
                or peak % 8
                or (peak + 8 * max(0, r[p + "send_peers"] - 1)) * calls > size
                or peak * calls * r[p + "send_peers"] < size
            ):
                raise ValueError("invalid AA route maximum")
        if max(r[p + "send_peers"] for p in phases) != r["route_send_peers"]:
            raise ValueError("invalid AA route fan-out")
        if wall and sum(r[p + "mpi_s"] for p in phases) > r["route_mpi_s"]:
            raise ValueError("AA route timing exceeds MPI time")
        for k in ("send_bytes", "recv_bytes"):
            if sum(r[p + k] for p in phases) != r["route_" + k]:
                raise ValueError("inconsistent AA route bytes")
    for p in phases:
        for k in ("bytes", "peers"):
            if sum(r[p + "send_" + k] - r[p + "recv_" + k] for r in group):
                raise ValueError("unbalanced AA route " + k)


def check_window(log, rows, ranks, levels):
    # Every level repeats the same rank-local window. Different ranks need
    # not have identical wall times.
    if any(
        row["window_s"] != rows[0, rank]["window_s"] for (_, rank), row in rows.items()
    ):
        raise ValueError("inconsistent per-rank timing window across levels")

    # Standalone profile fragments have no application header or timing line.
    headers = re.findall(r"\bLBM_RUN(?:_REFINED)? (.*)", log)
    if headers:
        if len(headers) != 1:
            raise ValueError("multiple run headers")
        fields = dict(
            re.findall(r"\b(ranks|levels|level_cells|cells)=(\S+)", headers[0])
        )
        if (
            int(fields.get("ranks", 0)) != ranks
            or int(fields.get("levels", 1)) != levels
        ):
            raise ValueError("profile ranks or levels disagree with run header")
        if levels == 1:
            shape = fields.get("cells", "").split(",")
            if len(shape) != 3:
                raise ValueError("missing grid dimensions")
            expected = [math.prod(map(int, shape))]
        else:
            expected = [int(n) for n in fields.get("level_cells", "").split(",") if n]
        counts = [
            sum(rows[level, r]["cells"] for r in range(ranks))
            for level in range(levels)
        ]
        if counts != expected:
            raise ValueError("profile cells disagree with cells or level_cells")

    timings = re.findall(r"\bLBM_(?:REFINED|SINGLE_LEVEL)_TIMING (.*)", log)
    if timings:
        elapsed = re.findall(r"\bsteps=20 elapsed_max_s=(\S+)", timings[0])
        peak = max(rows[0, rank]["window_s"] for rank in range(ranks))
        if (
            len(timings) != 1
            or len(elapsed) != 1
            or not math.isclose(peak, float(elapsed[0]), rel_tol=1e-8)
        ):
            raise ValueError("profile window disagrees with elapsed_max_s")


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
        if len(row) != len(fields):
            raise ValueError("duplicate profile counter")
        key = (row["level"], row["rank"])
        if key in rows or not all(math.isfinite(v) and v >= 0 for v in row.values()):
            raise ValueError(f"invalid or duplicate profile row {key}")
        rows[key] = row
    if set(rows) != {(level, rank) for level in range(levels) for rank in range(ranks)}:
        raise ValueError(
            "profile must contain every requested level and rank exactly once"
        )
    check_window(log, rows, ranks, levels)
    remote = wall_plans(log, rows.values(), ranks)
    result = []
    for level in range(levels):
        group = [rows[level, rank] for rank in range(ranks)]
        steps = 20 * 2**level
        # Each parent refreshes its forward Halo after restriction on
        # alternate steps. Empty owners participate in the same schedule.
        halo_calls = steps if level == levels - 1 else steps + steps // 2
        wall = remote if level == levels - 1 else {}
        if remote and any(row.get("corrected_odd_splits") != 0 for row in group):
            raise ValueError("curved wall cannot use a corrected odd split")
        if "wall_velocity_calls" in group[0]:
            check_wall_exchange(group, steps, wall)
            if not wall and any(
                r[p + k] for r in group for p in RETURNS for k in ROUTE_FIELDS
            ):
                raise ValueError("unexpected wall return counters")
        # Phase maxima can belong to different ranks. Form each rank's
        # exposed MPI time before reducing.
        for row in group:
            if not {"ibm_wait_s", "sample_mpi_s", "route_mpi_s"} <= row.keys():
                raise ValueError("partial IBM MPI timing")
            total = row["sample_mpi_s"] + row["route_mpi_s"]
            total += sum(row[p + "mpi_s"] for p in wall)
            if row["ibm_wait_s"] > total:
                raise ValueError("IBM wait exceeds MPI time")
            row["ibm_mpi_s"] = total
            row["ibm_post_s"] = total - row["ibm_wait_s"]
        for row in group:
            if (
                row["steps"] != steps
                or row["reverse_calls"] != steps // 2
                or row["halo_calls"] != halo_calls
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
        extended = {
            "sample_calls",
            "route_calls",
            "sample_send_peers",
            "route_send_peers",
            "odd_link_bytes",
            "odd_link_updates",
            "odd_save_ms",
            "odd_restore_ms",
            "odd_restore_wait_s",
        }
        if not all(extended.issubset(row) for row in group):
            raise ValueError("partial communication counters")
        calls = {(row["sample_calls"], row["route_calls"]) for row in group}
        expected = (steps, 5 * steps // 2 if wall else steps)
        if level != levels - 1 or (not wall and calls == {(0, 0)}):
            expected = (0, 0)
        if calls != {expected}:
            raise ValueError("inconsistent IBM collective calls")
        for row in group:
            for kind in ("sample", "route"):
                peers = row[kind + "_send_peers"]
                if (
                    peers >= ranks
                    or bool(peers) != bool(row[kind + "_send_bytes"])
                    or (peers and not row[kind + "_calls"])
                ):
                    raise ValueError("invalid IBM peer count")
            if bool(row["odd_link_bytes"]) != bool(row["odd_link_updates"]) or (
                row["odd_link_updates"]
                and (level == levels - 1 or row["odd_link_updates"] % (steps // 2))
            ):
                raise ValueError("invalid odd boundary link counts")
        check_route_phases(group, ranks, wall=bool(wall))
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


def check_ibm_odd(levels, mode):
    """Check a fixed EB2 window, including ranks without local targets."""
    if any(
        row["corrected_odd_splits"] for level in levels[:-1] for row in level["rows"]
    ):
        raise ValueError("corrected split outside finest level")
    active = False
    for row in levels[-1]["rows"]:
        wall = bool(row.get("wall_velocity_calls"))
        if wall and mode == "split":
            raise ValueError("curved wall cannot use a corrected odd split")
        remote = row["send_messages"] or row["recv_messages"]
        split = mode == "split" and remote
        expected = row["steps"] // 2 if split else 0
        if row["corrected_odd_splits"] != expected:
            raise ValueError(
                f"unexpected corrected odd split count on rank {row['rank']}"
            )
        if (
            row["sample_calls"] != row["steps"]
            or row["route_calls"] != (5 * row["steps"] // 2 if wall else row["steps"])
            or min(row["corrected_even_s"], row["corrected_odd_s"]) <= 0
            or (not remote and row["odd_producer_cells"] != 0)
            or row["odd_producer_cells"] + row["odd_interior_cells"] != row["cells"]
        ):
            raise ValueError("incomplete corrected AA window or cell partition")
        for parity in ("even", "odd"):
            boxes = row[parity + "_target_boxes"]
            slots = row[parity + "_target_slots"]
            if boxes > row["boxes"] or boxes > slots or bool(boxes) != bool(slots):
                raise ValueError("unexpected IBM target coverage")
        if split and row["odd_interior_cells"] and row["odd_producer_cells"]:
            if min(row["remote_collision_ms"], row["interior_stream_ms"]) <= 0:
                raise ValueError("missing collision stream timings")
            active = True
    if mode == "split" and not active:
        raise ValueError("no rank exercised both collision phases")


def node_placement(records, ranks, minimum_nodes):
    """Group by MPI hostname, even when global rank numbers are interleaved."""
    hosts = {}
    seen = set()
    for rank, host, gpu in records:
        rank = int(rank)
        if rank in seen or not 0 <= rank < ranks:
            raise ValueError("invalid or duplicate rank placement")
        devices = hosts.setdefault(host, {})
        if not gpu or gpu == "unset" or "," in gpu or gpu in devices:
            raise ValueError(f"expected one distinct visible GPU per rank on {host}")
        devices[gpu] = rank
        seen.add(rank)
    if len(seen) != ranks:
        raise ValueError("need one explicit visible GPU per profiled rank")
    if minimum_nodes < 1 or len(hosts) < minimum_nodes:
        raise ValueError(
            f"expected at least {minimum_nodes} nodes, observed {len(hosts)}"
        )
    return hosts


def profile_nodes(log, ranks, minimum_nodes):
    matches = re.findall(
        r"LBM_PROFILE_DEVICE rank=(\d+) device_id=0 visible_devices=([^,\s]+) "
        r"hardware=([^|\s]+)\|",
        log,
    )
    return node_placement(
        ((r, host, gpu) for r, gpu, host in matches), ranks, minimum_nodes
    )


def staging_by_device(log: str, ranks: int) -> dict:
    """Join single-node, single-level Halo timings to the actual visible GPU."""
    rows = summarize(log, ranks, 1)[0]["rows"]
    nodes = profile_nodes(log, ranks, 1)
    if len(nodes) != 1:
        raise ValueError("GPU permutation comparison requires one host")
    host, devices_on_host = next(iter(nodes.items()))
    placement = {rank: (gpu, host) for gpu, rank in devices_on_host.items()}

    devices = {}
    owners = set()
    all_ids = []
    for match in re.finditer(
        r"CASE_MAPPING rank=(\d+) boxes=(\d+) cells=(\d+) box_ids=([\d,]*)(?=\s|$)",
        log,
    ):
        rank, boxes, cells, ids = match.groups()
        rank = int(rank)
        if rank not in placement or rank in owners:
            raise ValueError("invalid or duplicate mapping rank")
        gpu, host = placement[rank]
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
    parser.add_argument(
        "--min-nodes",
        type=int,
        help="require reported rank/GPU placement and group by MPI host",
    )
    parser.add_argument(
        "--ibm-odd",
        choices=("split", "batched"),
        help="check fixed EB2 odd collision plan and executed path on each rank",
    )
    args = parser.parse_args()
    if args.ibm_odd and args.compare_placement:
        parser.error("--ibm-odd requires a single IBM log")
    if args.compare_placement:
        if args.min_nodes is not None:
            parser.error("--compare-placement cannot be combined with --min-nodes")
        if args.levels != 1:
            parser.error("--compare-placement requires a single level")
        result = compare_staging(
            args.log.read_text(), args.compare_placement.read_text(), args.ranks
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    log = args.log.read_text()
    levels = summarize(log, args.ranks, args.levels)
    if args.ibm_odd:
        check_ibm_odd(levels, args.ibm_odd)
    if args.min_nodes is not None:
        hosts = profile_nodes(log, args.ranks, args.min_nodes)
        for level in levels:
            level["nodes"] = {}
            for host, devices in hosts.items():
                rows = [level["rows"][rank] for rank in devices.values()]
                level["nodes"][host] = {
                    "gpu_to_rank": devices,
                    "cell_updates": sum(row["cells"] * row["steps"] for row in rows),
                    "boxes": sum(row["boxes"] for row in rows),
                    "max_level_s": max(row["level_s"] for row in rows),
                }
    print(json.dumps(levels, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
