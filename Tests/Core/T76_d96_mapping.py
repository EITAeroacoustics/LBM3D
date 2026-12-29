"""Profile actual rank work with T74 and time independent D96 windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from T74_mpi_profile import summarize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from mpi_log import check_mpi_exit  # noqa: E402
from rank_gpu import checked_affinity, launch_prefix  # noqa: E402

sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from generate_d96_box_wake import REGIONS, d96_package_layout  # noqa: E402
from sphere_layout_reference import volume  # noqa: E402
from sphere_test_common import DONE  # noqa: E402
from compare_field_summary import sha256  # noqa: E402


def calibrate(levels, work):
    # Equivalent collision cells per operation. These empirical proxies include
    # launch and synchronization overheads and are specific to this fixture.
    def metric(level, key):
        return levels[level]["metrics"][key]["mean"]

    def collision(level):
        return (
            sum(
                metric(level, k)
                for k in ("batched_ms", "interior_stream_ms", "remote_collision_ms")
            )
            * 1.0e-3
            / metric(level, "steps")
        )

    unit = statistics.median(collision(i) / metric(i, "cells") for i in (1, 2, 3))
    if unit <= 0:
        raise ValueError("Missing device collision timings")
    sponge = max(0.0, collision(0) / unit - metric(0, "cells")) / metric(
        0, "sponge_patch_cells"
    )
    interface_time = 0.0
    face_updates = 0
    for parent, regions in enumerate(REGIONS):
        surface = 0
        for j, region in enumerate(regions):
            x, y, z = (region[d + 3] - region[d] for d in range(3))
            surface += 2 * (x * y + x * z + y * z)
            if j:
                surface -= 2 * y * z
        # Coarse exterior and fine interior faces, with two child updates.
        face_updates += surface * (2**parent / 2) ** 2 * 9 * metric(parent, "steps")
        interface_time += sum(
            metric(parent, k) for k in ("half_s", "full_s", "restrict_s", "snapshot_s")
        ) * len(levels[parent]["rows"])
    interface = interface_time / face_updates / unit
    # EbWork counts source cells and arrivals. GPU counters count directional
    # records and routed messages, so use the same units as GridMappingPlan here.
    per_rank = metric(4, "steps") / len(levels[4]["rows"])
    sources = sum(row[1] for row in work) * per_rank
    arrivals = sum(row[2] for row in work) * per_rank
    source = (metric(4, "gather_s") + metric(4, "reflect_s")) / sources / unit
    target = (metric(4, "route_s") + metric(4, "writer_s")) / arrivals / unit
    weights = [interface, sponge, source, target]
    if not all(math.isfinite(x) and x >= 0 for x in weights):
        raise ValueError(weights)
    return weights


def check_route_cut(package, text, levels, *, profile_only=False):
    """Reconcile preprocessed AA edges against the measured FP64 sends."""
    if profile_only:
        with (package / "Manifest").open() as manifest:
            header = manifest.readline().split()
        if header[:1] == ["LBM3D_CASE_V25"] and "eb2=0" in header:
            if any(
                row[kind + "_" + side + "_bytes"]
                for level in levels
                for row in level["rows"]
                for kind in ("route", "sample")
                for side in ("send", "recv")
            ):
                raise ValueError("Unexpected IBM traffic in non-EB package")
            return
    path = package / "EbRoutes"
    level = levels[-1]["level"]
    owners = {}
    for rank, ids in re.findall(
        rf"CASE_MAPPING level={level} rank=(\d+) boxes=\d+ cells=\d+ box_ids=([0-9,]+)",
        text,
    ):
        for box in map(int, ids.split(",")):
            if box in owners:
                raise ValueError(f"Duplicate owner for box {box}")
            owners[box] = int(rank)
    counts = [0, 0]
    with path.open() as edges:
        if not next(edges).startswith("AA1 "):
            raise ValueError(path)
        for line in edges:
            if line.startswith("end "):
                break
            a, b, even, odd = map(int, line.split())
            if owners[a] != owners[b]:
                counts[0] += even
                counts[1] += odd
        else:
            raise ValueError(path)
    route_slots = counts
    rows = levels[-1]["rows"]
    steps = rows[0]["steps"]
    if steps % 2 or any(row["steps"] != steps for row in rows):
        raise ValueError("Expected complete AA pairs on every rank")
    for phase, slots in zip(("even", "odd"), counts):
        measured = sum(row[f"route_{phase}_send_bytes"] for row in rows)
        expected = slots * 8 * (steps // 2)
        if measured != expected:
            raise ValueError(f"{phase} AA sends {measured} expected {expected}")

    path = package / "EbSamples"
    counts = [0, 0]
    with path.open() as groups:
        if not next(groups).startswith("AA1 "):
            raise ValueError(path)
        for line in groups:
            if line.startswith("end "):
                break
            even, odd, *ids = map(int, line.split())
            peers = len({owners[i] for i in ids}) - 1
            counts[0] += even * peers
            counts[1] += odd * peers
        else:
            raise ValueError(path)
    even_bytes = sum(row["sample_even_send_bytes"] for row in rows)
    odd_bytes = sum(row["sample_send_bytes"] for row in rows) - even_bytes
    for phase, measured, slots in zip(("even", "odd"), (even_bytes, odd_bytes), counts):
        expected = slots * 8 * (steps // 2)
        if measured != expected:
            raise ValueError(f"{phase} samples {measured} expected {expected}")
    # These edges come from the static package, independent of timing and
    # MPI instrumentation. Report one even/odd pair, not an entire run.
    return {
        "route_slots": route_slots,
        "sample_slots": counts,
        "remote_bytes_per_aa_pair": 8 * (sum(route_slots) + sum(counts)),
    }


def rank_totals(levels):
    """Count actual subcycled work and outgoing payload once per rank."""
    result = []
    for rank in range(len(levels[0]["rows"])):
        rows = [level["rows"][rank] for level in levels]
        if any(row["rank"] != rank for row in rows):
            raise ValueError("T74 rank order changed")
        result.append(
            {
                "rank": rank,
                "cell_updates": sum(row["cells"] * row["steps"] for row in rows),
                "sponge_updates": sum(
                    row["sponge_patch_cells"] * row["steps"] for row in rows
                ),
                **{
                    key: sum(row[key] for row in rows)
                    for key in (
                        "shell_updates",
                        "sources",
                        "routes",
                        "send_bytes",
                        "interface_send_bytes",
                        "parent_send_bytes",
                        "sample_send_bytes",
                        "route_send_bytes",
                        "wait_recv_s",
                        "wait_send_s",
                        "ibm_wait_s",
                        "parent_wait_s",
                        "interface_wait_s",
                    )
                },
                "peak_fab_bytes": max(row["peak_fab_bytes"] for row in rows),
                "peak_rss_kib": max(row["peak_rss_kib"] for row in rows),
                "device_used_end_bytes": max(
                    row["device_used_end_bytes"] for row in rows
                ),
            }
        )
    return result


def load_summary(rows):
    """Keep profile counters separate from independent slowest-rank timing."""
    if not rows:
        raise ValueError("A mapping needs rank counters")
    updates = [row["cell_updates"] for row in rows]
    if not sum(updates):
        raise ValueError("No cell updates")
    # Parent and fine interface traffic have disjoint counters. Count sends
    # once, excluding receives, rank-local copies and device staging.
    payload = [
        sum(
            row[key]
            for key in (
                "send_bytes",
                "interface_send_bytes",
                "parent_send_bytes",
                "sample_send_bytes",
                "route_send_bytes",
            )
        )
        for row in rows
    ]
    waiting = max(rows, key=lambda row: row["wait_recv_s"])
    return {
        "cell_updates_max_over_mean": max(updates) / statistics.mean(updates),
        "idle_ranks": [row["rank"] for row in rows if not row["cell_updates"]],
        "send_bytes_total": sum(payload),
        "halo_send_bytes": sum(row["send_bytes"] for row in rows),
        "refinement_send_bytes": sum(
            row["interface_send_bytes"] + row["parent_send_bytes"] for row in rows
        ),
        "ibm_send_bytes": sum(
            row["sample_send_bytes"] + row["route_send_bytes"] for row in rows
        ),
        "max_rank_send_bytes": max(payload),
        "send_bytes_max_over_mean": max(payload) / statistics.mean(payload)
        if any(payload)
        else None,
        "max_send_rank": payload.index(max(payload)) if any(payload) else None,
        "max_halo_recv_wait_s": waiting["wait_recv_s"],
        "max_halo_recv_wait_rank": waiting["rank"],
        "peak_rank_rss_kib": max(row["peak_rss_kib"] for row in rows),
        "peak_rank_fab_bytes": max(row["peak_fab_bytes"] for row in rows),
    }


def mapping_summary(rows, seconds):
    if not seconds or any(not math.isfinite(s) or s <= 0 for s in seconds):
        raise ValueError("A mapping needs positive step times")
    return {
        **load_summary(rows),
        "median_coarse_step_s": statistics.median(seconds),
        "coarse_step_range_s": [min(seconds), max(seconds)],
        "windows": len(seconds),
    }


def layout_digest(text, levels, ranks, *, boxes=None):
    """Retain one digest per mapping instead of all block lists across windows."""
    rows = re.findall(r"^CASE_MAPPING (?:level=(\d+) )?rank=(\d+) (.+)$", text, re.M)
    rows = sorted((int(level or 0), int(rank), data) for level, rank, data in rows)
    expected = [(level, rank) for level in range(levels) for rank in range(ranks)]
    if [(level, rank) for level, rank, _ in rows] != expected:
        raise ValueError("incomplete or duplicate level/rank mapping")
    if boxes is not None:
        owned = [set() for _ in boxes]
        for level, rank, data in rows:
            fields = dict(item.split("=", 1) for item in data.split())
            listed = fields["box_ids"]
            ids = list(map(int, listed.split(","))) if listed else []
            if len(ids) != int(fields["boxes"]):
                raise ValueError(f"wrong box count on level {level} rank {rank}")
            for i in ids:
                if i in owned[level] or not 0 <= i < len(boxes[level]):
                    raise ValueError(f"invalid ownership of level {level} box {i}")
                owned[level].add(i)
            if sum(volume(boxes[level][i]) for i in ids) != int(fields["cells"]):
                raise ValueError(f"wrong cell count on level {level} rank {rank}")
        if any(len(ids) != len(boxes[i]) for i, ids in enumerate(owned)):
            raise ValueError("incomplete D96 ownership")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def check_window(text, mode, levels, *, profile):
    check_mpi_exit(text)
    # Profiling adds instrumentation and must never supply a timing sample.
    if ("LBM_MPI_PROFILE " in text) != profile:
        raise ValueError("unexpected MPI profiling state")
    mappings = re.findall(r"^CASE PACKAGE (?:level(\d+)_)?mapping=(.*)$", text, re.M)
    expected = [(str(level) if level else "", mode) for level in range(levels)]
    if mappings != expected:
        raise ValueError(f"expected {mode} on all {levels} levels, got {mappings}")

    records = re.findall(
        r"^(?:LBM_TIMING_START |LBM_(?:REFINED|SINGLE_LEVEL)_TIMING |"
        r"CASE PACKAGE completed ).*$|^AMReX \([^)]+\) finalized$",
        text,
        re.M,
    )
    if (
        len(records) != 4
        or records[0] != "LBM_TIMING_START step=10"
        or not re.match(r"CASE PACKAGE completed step=30(?:\s|$)", records[2])
        or not records[3].startswith("AMReX ")
    ):
        raise ValueError("expected one 10+20 window ending at step 30")
    kind = "REFINED" if levels > 1 else "SINGLE_LEVEL"
    timing = re.fullmatch(
        rf"LBM_{kind}_TIMING steps=20 elapsed_max_s=(\S+) sec_per_step=(\S+)",
        records[1],
    )
    if not timing:
        raise ValueError(f"expected 20 measured {kind} steps")
    elapsed, seconds = map(float, timing.groups())
    if not (
        math.isfinite(elapsed)
        and seconds > 0
        and math.isclose(elapsed, 20 * seconds, rel_tol=1e-8)
    ):
        raise ValueError("inconsistent elapsed and per-step timings")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--default-mapping-only",
        action="store_true",
        help="Use solver defaults, without selecting a mapping or calibrating weights",
    )
    parser.add_argument(
        "--profile-only",
        type=int,
        metavar="LEVELS",
        help="Profile a supplied layout with unit weights, without D96 calibration or timing verdict",
    )
    parser.add_argument(
        "--bind-local-core",
        action="store_true",
        help="Bind each rank to a GPU-local CPU core",
    )
    parser.add_argument("--nu", type=float, default=0.0048)
    args = parser.parse_args()
    if args.profile_only is not None and not 1 <= args.profile_only <= 31:
        parser.error("Expected 1 to 31 levels")
    if (
        not math.isfinite(args.nu)
        or args.nu <= 0
        or (not args.profile_only and args.nu != 0.0048)
    ):
        parser.error("Use positive nu in --profile-only mode. D96 uses 0.0048.")
    solver = args.solver.resolve(strict=True)
    package = args.package.resolve(strict=True)
    boxes = None
    if args.profile_only is None:
        try:
            boxes = d96_package_layout(package)
        except (ValueError, OSError) as error:
            parser.error(f"Expected the T76 D96 box-wake package: {error}")
    args.output.mkdir()
    report = {
        "binary": sha256(solver),
        "header": sha256(package / "Header"),
        "profile_only": bool(args.profile_only),
        "default_mapping_only": args.default_mapping_only,
        "nu": args.nu,
        "manifest": sha256(package / "Manifest"),
        "profiles": {},
        "bind_local_core": args.bind_local_core,
        "static_cut": {},
        "rank_totals": {},
        "seconds": {},
        "summary": {},
    }
    layouts = report["layout_sha256"] = {}
    modes = ["automatic", "weighted_sfc", "weighted_knapsack", "locality_sfc"]
    if args.default_mapping_only:
        modes = ["weighted_sfc"]
        report["weights"] = [1.0] * 4

    def launch(name, mode, profile):
        path = args.output / f"{name}.log"
        prefix, env = launch_prefix(os.environ, 4, gpu=True, unbound=True)
        if args.bind_local_core:
            prefix.append("--bind-local-core")
        cmd = [
            *prefix,
            str(solver),
            f"package.path={package}",
            "package.mapping_detail=1",
            f"physics.nu={args.nu}",
            "amrex.the_arena_init_size=0",
            "max_step=30",
            "lbm3d.progress_interval=30",
            "lbm3d.timing=1",
            "ibm.load_interval=0",
            f"lbm3d.mpi_profile={int(profile)}",
        ]
        if not args.default_mapping_only:
            cmd.append(f"lbm3d.mapping={mode}")
            if mode != modes[0]:
                weights = " ".join(map(str, report["weights"]))
                cmd.append(f"lbm3d.mapping_weights={weights}")
        with path.open("x") as log:
            subprocess.run(
                cmd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1200,
            )
        text = path.read_text()
        level_count = args.profile_only or 5
        try:
            seconds = check_window(text, mode, level_count, profile=profile)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        # Only compare timing against the profiled static decomposition.
        if args.bind_local_core:
            binding = checked_affinity(text, 4)
            if report.setdefault("affinity", binding) != binding:
                raise ValueError(f"{path}: changed CPU/GPU binding")
        if boxes is not None:
            (done,) = DONE.findall(text)
            if float(done[1]) != 60 or done[2:] != ("480", "30,60,120,240,480"):
                raise ValueError(f"{path}: incorrect D96 clock or subcycles")
        layout = layout_digest(text, level_count, 4, boxes=boxes)
        if layouts.setdefault(mode, layout) != layout:
            raise ValueError(f"{path}: incomplete or changed rank ownership")
        if profile:
            levels = summarize(text, 4, level_count)
            report["static_cut"][mode] = check_route_cut(
                package, text, levels, profile_only=bool(args.profile_only)
            )
            if args.profile_only:
                report["weights"] = [1.0] * 4
            elif not args.default_mapping_only and mode == modes[0]:
                work = [
                    tuple(map(int, line.split()))
                    for line in (package / "EbWork").read_text().splitlines()
                ]
                report["weights"] = calibrate(levels, work)
            report["rank_totals"][mode] = rank_totals(levels)
            report["summary"][mode] = load_summary(report["rank_totals"][mode])
            report["profiles"][mode] = [
                {
                    "level": v["level"],
                    "empty": v["ranks_without_boxes"],
                    "metrics": {
                        k: v["metrics"][k]
                        for k in (
                            "cells",
                            "sources",
                            "corrected_even_s",
                            "corrected_odd_s",
                            "corrected_odd_splits",
                            "odd_producer_cells",
                            "odd_interior_cells",
                            "even_target_slots",
                            "odd_target_slots",
                            "even_target_boxes",
                            "odd_target_boxes",
                            "sponge_patch_cells",
                            "send_bytes",
                            "interface_send_bytes",
                            "parent_send_bytes",
                            "shell_updates",
                            "sample_send_bytes",
                            "sample_even_send_bytes",
                            "odd_link_updates",
                            "odd_link_bytes",
                            "odd_save_ms",
                            "odd_restore_ms",
                            "odd_restore_wait_s",
                            "sample_calls",
                            "sample_send_peers",
                            "route_calls",
                            "route_send_peers",
                            "snapshot_s",
                            "restrict_s",
                            "route_send_bytes",
                            "wait_recv_s",
                            "peak_rss_kib",
                            "peak_fab_bytes",
                            "level_s",
                        )
                    },
                }
                for v in levels
            ]
        else:
            report["seconds"].setdefault(mode, []).append(seconds)
            report["summary"][mode] = mapping_summary(
                report["rank_totals"][mode], report["seconds"][mode]
            )
        print(name, report["weights"], report["seconds"], flush=True)
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")

    for mode in modes:
        launch("profile-" + mode, mode, True)
    if args.profile_only:
        return
    for repeat in range(3):
        for mode in modes[repeat:] + modes[:repeat]:
            launch(f"{mode}-{repeat}", mode, False)


if __name__ == "__main__":
    main()
