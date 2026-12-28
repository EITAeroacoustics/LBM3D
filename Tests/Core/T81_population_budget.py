"""Check the per-rank AA storage limit against independently sized packages."""

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import blocks  # noqa: E402
from rank_gpu import launch_prefix  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


# T81 uses FP32 population storage, including the Halo and interface messages.
POPULATION_BYTES = 4


def check_staging(payloads, halos, ranks, levels):
    # The plan reports compact/generic counts for rank 0. In a two-rank
    # run its only peer has the same paired D3Q19 traffic.
    assert len(halos) == levels, halos
    halo_peak = 0
    for plan in halos:
        sent = int(plan["rank0_send_values"].split("/")[0])
        received = int(plan["rank0_recv_values"].split("/")[0])
        assert sent == received and sent >= 0, plan
        halo_peak = max(halo_peak, sent * POPULATION_BYTES)
    if ranks == 1:
        assert halo_peak == 0, halos

    for row in payloads:
        device = int(row["halo_device_bytes"])
        pinned = int(row["halo_pinned_bytes"])
        # FixedHierarchyDriver lends L0 storage to all finer levels and
        # interfaces. Only the owner reports the shared allocations.
        assert int(row["interface_device_buffer_bytes"]) == 0, row
        assert int(row["interface_pinned_buffer_bytes"]) == 0, row
        if ranks == 1 or int(row["level"]) > 0:
            assert device == pinned == 0, row
            continue

        assert device % POPULATION_BYTES == pinned % POPULATION_BYTES == 0, row
        # Device storage covers the larger direction. The remainder of
        # the pinned total is the smaller direction, also used by Halo.
        smaller = pinned - device
        assert 0 <= smaller <= device, row
        if levels == 1:
            assert smaller == device, row
        if ranks == 2 or int(row["rank"]) == 0:
            assert smaller >= halo_peak, (row, halo_peak)
            if levels == 1:
                assert device == halo_peak, (row, halo_peak)


def check_resource_windows(records, ranks, restart_step=None):
    start_phase = "initialize" if restart_step is None else "restore"
    devices = set()
    for rank in range(ranks):
        rows = [row for row in records if int(row["rank"]) == rank]
        phases = {row["phase"] for row in rows}
        assert {start_phase, "run", "finalize_outputs"} <= phases, rows
        uuid = rows[0]["gpu_uuid"]
        assert len(uuid) == 32 and int(uuid, 16) > 0, uuid
        devices.add(uuid)
        window = "init"
        peaks = {}
        for row in rows:
            assert row["gpu_uuid"] == uuid and row["window"] == window, row
            assert int(row["peak_rss_kib"]) > 0, row
            assert 0 <= int(row["device_used_bytes"]) <= int(row["device_total_bytes"])
            keys = ["device_used_bytes"]
            for pool in ("arena", "pinned"):
                live, reserved = pool + "_live_bytes", pool + "_reserved_bytes"
                if live in row or reserved in row:
                    assert 0 <= int(row[live]) <= int(row[reserved]), row
                    keys.extend((live, reserved))
            for key in keys:
                peaks[key] = max(peaks.get(key, 0), int(row[key]))
                assert int(row["sampled_peak_" + key]) == peaks[key], row
            if row["phase"] == start_phase:
                assert int(row["step"]) == (restart_step or 0), row
                window = "run"
                peaks.clear()
    # launch_prefix assigns a distinct GPU per local rank.
    assert len(devices) == ranks, devices


def fluid_plan_bytes(package, levels):
    # Independently count the V25 cells. Each job stores xyz, local FAB and
    # the missing volume, even when that weight is zero.
    cells = [0] * levels
    for level in range(levels):
        records = blocks(package / f"Level{level}/Surfels")
        assert records, level
        for block in records:
            with block.open() as stream:
                kind, _, count, reserved = stream.readline().split()
                assert kind == "LBM3D_EB2_FLUID_V25" and reserved == "0"
                for _ in range(int(count)):
                    assert len(stream.readline().split()) == 7
                cells[level] += int(count)
    assert cells == [0, 0, 0, 1184], cells
    return sum(cells) * struct.calcsize("@4id")


def check_accounting(
    log, ranks, levels, executing, sponge=False, fluid_bytes=0, *, restart_step=None
):
    def records(marker):
        return [
            dict(item.split("=", 1) for item in line.split()[1:])
            for line in log.splitlines()
            if line.startswith(marker + " ")
        ]

    layouts = records("LBM_LAYOUT")
    payloads = [row for row in records("LBM_STORAGE") if "rank" in row]
    loads = records("LBM_LOAD")
    assert len(loads) == 1 and len(layouts) == levels * ranks, log
    updates = [0] * ranks
    peak = [0] * ranks
    planned = {}
    for row in sorted(layouts, key=lambda item: int(item["level"])):
        rank, level = int(row["rank"]), int(row["level"])
        assert 0 <= rank < ranks and 0 <= level < levels, row
        assert (rank, level) not in planned, row
        updates[rank] += int(row["valid_cells"]) * 2**level
        assert int(row["cumulative_cell_updates"]) == updates[rank], row
        cumulative = int(row["cumulative_aa_bytes"])
        planned[rank, level] = cumulative - peak[rank]
        if not int(row["valid_cells"]):
            assert planned[rank, level] == 0, row
        peak[rank] = cumulative
    for key, values in (("cell_updates", updates), ("aa", peak)):
        ratio = float(loads[0][key + "_max_over_mean"])
        assert abs(ratio - max(values) * ranks / sum(values)) < 1e-6, log
    assert int(loads[0]["idle_ranks"]) == updates.count(0), log
    assert len(payloads) == (levels * ranks if executing else 0), log
    totals = records("LBM_PAYLOAD")
    assert len(totals) == (2 * ranks if executing else 0), totals
    combined = records("COMBINED_CAPACITY")
    phases = ["layout"] + (["prebind", "initialize", "run"] if executing else [])
    assert [row["phase"] for row in combined] == phases, combined
    plans = records("LBM_PHASE_CAPACITY")
    assert len(plans) == (3 * ranks if executing else 0), plans
    for summary in combined[1:]:
        rows = [r for r in plans if r["phase"] == summary["phase"]]
        rows.sort(key=lambda r: int(r["rank"]))
        assert [int(r["rank"]) for r in rows] == list(range(ranks)), rows
        for name in ("host", "pinned_subset", "device"):
            key = name + "_bytes"
            values = [
                int(r["solver_" + key]) + int(r["sampling_plan_" + key]) for r in rows
            ]
            assert int(summary[key]) == max(values), (summary, rows)
            owner = "pinned" if name == "pinned_subset" else name
            assert int(summary[owner + "_rank"]) == values.index(max(values))
            assert int(summary["job_" + key]) == sum(values)
    for row in combined:
        size = int(row["device_bytes"])
        assert size >= max(peak) and int(row["job_device_bytes"]) >= size, row
        if row["phase"] in ("initialize", "run"):
            for payload in totals:
                if payload["phase"] == row["phase"]:
                    assert size >= int(payload["device_bytes"]), (row, payload)
                    assert int(row["pinned_subset_bytes"]) >= int(
                        payload["pinned_bytes"]
                    )
    if not executing:
        return combined[0]
    assert any(int(row["ibm_device_bytes"]) for row in totals) == sponge, totals
    for phase in ("initialize", "run"):
        rows = [row for row in totals if row["phase"] == phase]
        assert sum(int(row["fluid_plan_device_bytes"]) for row in rows) == fluid_bytes
        reserved = {
            r["rank"]: int(r["solver_device_bytes"])
            for r in plans
            if r["phase"] == phase
        }
        for row in rows:
            assert reserved[row["rank"]] >= int(row["device_bytes"]), row
            assert 0 <= int(row["fluid_plan_device_bytes"]) <= int(row["ibm_device_bytes"])
    check_resource_windows(records("LBM_RESOURCE"), ranks, restart_step)
    check_staging(payloads, records("LBM_HALO_EXCHANGE"), ranks, levels)
    for rank in range(ranks):
        rows = [row for row in payloads if int(row["rank"]) == rank]
        assert sorted(int(row["level"]) for row in rows) == list(range(levels)), log
        for row in rows:
            assert int(row["aa_bytes"]) == planned[rank, int(row["level"])], row
        assert sum(int(row["aa_bytes"]) for row in rows) == peak[rank], rows
        snapshots = [r for r in totals if int(r["rank"]) == rank]
        assert [r["phase"] for r in snapshots] == ["initialize", "run"], snapshots
        device_keys = (
            "aa_bytes",
            "halo_device_bytes",
            "sponge_bytes",
            "interface_field_bytes",
            "interface_device_buffer_bytes",
            "interface_plan_bytes",
            "odd_link_bytes",
        )
        device = sum(int(row[key]) for row in rows for key in device_keys)
        pinned = sum(
            int(row["halo_pinned_bytes"]) + int(row["interface_pinned_buffer_bytes"])
            for row in rows
        )
        for row in snapshots:
            assert int(row["device_bytes"]) == (
                device
                + int(row["level_plan_device_bytes"])
                + int(row["ibm_device_bytes"])
            ), row
            assert int(row["pinned_bytes"]) == pinned + int(row["ibm_pinned_bytes"]), (
                row
            )
            if not sponge:
                assert int(row["ibm_host_bytes"]) == int(row["ibm_pinned_bytes"]) == 0
        for row in rows:
            if int(row["level"]) == levels - 1:
                assert (
                    int(row["interface_field_bytes"]) == int(row["odd_link_bytes"]) == 0
                )
            if int(row["level"]) > 0:
                assert int(row["sponge_bytes"]) == 0
    assert any(int(row["interface_field_bytes"]) for row in payloads) == (levels > 1)
    assert any(int(row["sponge_bytes"]) for row in payloads) == sponge
    assert any(int(row["odd_links"]) for row in payloads) == sponge
    return combined[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument(
        "--default-mapping-only",
        action="store_true",
        help="Keep all rank counts but omit explicit solver mapping overrides",
    )
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    writer = args.preprocess.resolve(strict=True)

    def run(folder, ranks, flag, reservation=None):
        prefix, env = launch_prefix(os.environ, ranks, gpu=True, unbound=True)
        env.pop("AMREX_DEFAULT_INIT", None)
        env.pop("AMREX_THE_ARENA_INIT_SIZE", None)
        if reservation is not None:
            env["AMREX_THE_ARENA_INIT_SIZE"] = str(reservation)
        return subprocess.run(
            [*prefix, str(solver), flag, "budget.inputs"],
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )

    def check_reservation(folder, ranks, levels):
        # Use the same small two-rank case so only the initial reservation
        # differs. The AA budget continues to cover the populations alone.
        reserve = 128 * 2**20
        for flag in ("--check-config", "--config"):
            result = run(folder, ranks, flag, reserve)
            log = result.stdout
            assert result.returncode == 0, log
            initial = 0 if flag == "--check-config" else reserve
            assert f"# gpu_arena initial_bytes={initial}" in log.splitlines(), log
            if flag == "--config":
                assert "CASE PACKAGE completed step=1 " in log, log
                check_accounting(log, ranks, levels, True)
        print("PASS on-demand arena and explicit reservation", flush=True)

    def check(folder, ranks, mode, expected, rejected_level, macro_bytes):
        # Both grids have equal-size blocks, evenly divisible by ranks.
        limit = (expected + 2**20 - 1) // 2**20
        mapping = "" if args.default_mapping_only else f"run.mapping = {mode}\n"
        for allowed in (False, True):
            budget = limit if allowed else limit - 1
            (folder / "budget.inputs").write_text(
                "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
                f"run.max_steps = 1\n{mapping}"
                f"run.population_budget_mib = {budget}\nlog.resource_usage = 1\n"
            )
            for flag in ("--check-config", "--config"):
                result = run(folder, ranks, flag)
                log = result.stdout
                if allowed:
                    assert "# gpu_arena initial_bytes=0" in log.splitlines(), log
                    check_accounting(log, ranks, rejected_level + 1, flag == "--config")
                    assert f"initial_macro_host_bytes={macro_bytes} " in log, log
                    for rank in range(ranks):
                        assert (
                            f"LBM_LAYOUT level={rejected_level} rank={rank} " in log
                        ), log
                        for stage in ("initialize", "run", "finalize_outputs"):
                            line = f"LBM_RESOURCE phase={stage} rank={rank} "
                            assert (line in log) == (flag == "--config"), log
                    marker = (
                        "CONFIG_OK solve"
                        if flag == "--check-config"
                        else "CASE PACKAGE completed step=1 "
                    )
                    if (
                        result.returncode
                        or marker not in log
                        or f"max_population_bytes={expected} budget_bytes={budget * 2**20}"
                        not in log
                    ):
                        raise AssertionError(log)
                elif (
                    result.returncode == 0
                    or "AA population budget exceeded on rank" not in log
                    or f"through level {rejected_level} " not in log
                    or "CASE PACKAGE completed" in log
                ):
                    raise AssertionError(log)
        label = "default" if args.default_mapping_only else mode
        print(folder.name, ranks, label, expected, "bytes passed", flush=True)

    def preprocess(folder):
        subprocess.run(
            [str(writer), "--config", "preprocess.inputs"],
            cwd=folder,
            check=True,
            timeout=120,
        )

    def check_exact_limit(folder):
        # A single 62³ box has exactly one MiB per FP32 direction with ghosts.
        # Write the odd checkpoint on two ranks (one idle), then read it on one.
        folder.mkdir()
        source = ROOT / "Examples/UniformFlow/preprocess.inputs"
        (folder / "preprocess.inputs").write_text(
            source.read_text()
            .replace("128 64 64", "62 62 62")
            .replace("grid.max_block_size_cells = 32", "grid.max_block_size_cells = 64")
            .replace("grid.blocking_factors = 8 8 8", "grid.blocking_factors = 2 2 2")
        )
        preprocess(folder)
        aa = 19 * 2**20
        for ranks, budget, step in ((2, 18, 1), (2, 19, 1), (1, 19, 2)):
            restoring = step == 2
            state = (
                "restart.path = state_1" if restoring else "checkpoint.prefix = state"
            )
            (folder / "budget.inputs").write_text(
                "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
                f"run.max_steps = {step}\n{state}\nlog.resource_usage = 1\n"
                f"run.population_budget_mib = {budget}\n"
            )
            for flag in ("--check-config", "--config"):
                result = run(folder, ranks, flag)
                log = result.stdout
                if budget == 18:
                    assert result.returncode != 0, log
                    assert "AA population budget exceeded on rank" in log, log
                    assert "LBM_RUN " not in log, log
                    assert not (folder / "state_1").exists(), log
                    continue
                assert result.returncode == 0 and " blocks=1 " in log, log
                executing = flag == "--config"
                marker = (
                    f"CASE PACKAGE completed step={step} "
                    if executing
                    else "CONFIG_OK solve"
                )
                assert marker in log and f" idle_ranks={ranks - 1} " in log, log
                if restoring:
                    assert " restart_step=1 " in log, log
                layout = check_accounting(
                    log, ranks, 1, executing, restart_step=1 if restoring else None
                )
                # Only a fresh start holds the four FP64 macros on host and
                # a single FAB on device. Checkpoint I/O has its own workspace.
                macro = 0 if restoring else 62**3 * struct.calcsize("4d")
                assert f"initial_macro_host_bytes={macro} " in log, log
                assert f"max_population_bytes={aa} budget_bytes={aa}" in log, log
                for prefix in ("", "job_"):
                    assert int(layout[prefix + "host_bytes"]) == macro, layout
                    assert int(layout[prefix + "device_bytes"]) == aa + macro, layout
        print("PASS exact 19 MiB AA budget, idle rank and 2->1 restore", flush=True)

    def check_sponge_layout(folder):
        # Allocating L0 sponge FABs before assigning finer levels can alter
        # AMReX's memory-based rank ordering. Compare the two entry points
        # without prescribing any particular rank or box ordering.
        path = folder / "preprocess.inputs"
        path.write_text(
            "".join(
                line
                for line in path.read_text().splitlines(keepends=True)
                if not line.startswith("sponge.") or line.startswith("sponge.x_min.")
            )
        )
        preprocess(folder)
        (folder / "budget.inputs").write_text(
            "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
            "run.max_steps = 1\nlog.resource_usage = 1\n"
        )
        ranks = 2
        levels = 4
        fluid = fluid_plan_bytes(folder / "package", levels)
        for flag in ("--check-config", "--config"):
            result = run(folder, ranks, flag)
            log = result.stdout
            assert result.returncode == 0, log
            layouts = sorted(
                line for line in log.splitlines() if line.startswith("LBM_LAYOUT ")
            )
            storage = [
                line for line in log.splitlines() if line.startswith("# storage ")
            ]
            check_accounting(log, ranks, levels, flag == "--config", sponge=True, fluid_bytes=fluid)
            assert len(layouts) == levels * ranks and len(storage) == 1, log
            if flag == "--check-config":
                assert "CONFIG_OK solve" in log and "LBM_RUN_REFINED" not in log, log
                planned = (layouts, storage)
            else:
                assert "sponge_mode=precomputed" in log, log
                assert "CASE PACKAGE completed step=1 " in log, log
                assert planned == (layouts, storage), (planned, layouts, storage)
        print("PASS asymmetric L0 sponge and four-level preflight layout", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        check_exact_limit(Path(tmp) / "exact")
        # UniformFlow uses 16 blocks of 32³. Both RefinedTGV levels use 8
        # blocks of 16³. Count the separate ghost layer of every FAB.
        for name, width, levels, layouts in (
            ("UniformFlow", 32, 1, ((2, "automatic"),)),
            ("RefinedTGV", 16, 2, ((1, "weighted_sfc"), (2, "weighted_knapsack"))),
        ):
            folder = Path(tmp) / name
            shutil.copytree(ROOT / "Examples" / name, folder)
            preprocess(folder)
            for ranks, mode in layouts:
                expected = (16 // ranks) * (width + 2) ** 3 * 19 * POPULATION_BYTES
                macro_bytes = (16 // levels // ranks) * width**3 * 4 * 8
                check(folder, ranks, mode, expected, levels - 1, macro_bytes)
                if name == "UniformFlow":
                    check_reservation(folder, ranks, levels)

        sphere = Path(tmp) / "RefinedSphere3D"
        shutil.copytree(ROOT / "Examples/RefinedSphere3D", sphere)
        check_sponge_layout(sphere)


if __name__ == "__main__":
    main()
