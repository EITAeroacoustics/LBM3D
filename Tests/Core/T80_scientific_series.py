"""Run the T67 sphere through synchronized scientific frames and an AA restart."""

import argparse
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

from T78_xdmf import GPU, fields, run_fields, snapshot

sys.path.insert(0, str(GPU.parent))
from rank_gpu import selected_devices  # noqa: E402


def check_output_capacity(log, ranks):
    rows = [
        dict(pair.split("=", 1) for pair in line.split()[1:])
        for line in log.splitlines()
        if line.startswith("LBM_OUTPUT_CAPACITY ")
    ]
    assert len(rows) == 4 * ranks, rows
    for rank in range(ranks):
        local = [row for row in rows if int(row["rank"]) == rank]
        assert [r["phase"] for r in local] == ["frame", "checkpoint", "run", "released"]
        frame, saved, run, released = local
        for row in local:
            assert int(row["host_bytes"]) >= int(row["pinned_subset_bytes"])
            for group in ("grid", "surface"):
                for key in ("host_bytes", "pinned_subset_bytes", "device_bytes"):
                    assert row[group + "_" + key] == frame[group + "_" + key]
        assert int(frame["archive_host_bytes"]) == 0
        assert int(released["archive_host_bytes"]) == 0
        assert saved["archive_host_bytes"] == run["archive_host_bytes"]
        assert int(run["host_bytes"]) - int(released["host_bytes"]) == int(
            run["archive_host_bytes"]
        )
    if "LBM_CHECKPOINT_DRIVER requested=inherit driver=ifab" in log:
        # A synchronous native checkpoint releases each batch before returning.
        assert all(int(r["archive_host_bytes"]) == 0 for r in rows)
        transfers = [
            dict(pair.split("=", 1) for pair in line.split()[1:])
            for line in log.splitlines()
            if line.startswith("LBM_NATIVE_AA phase=write ")
        ]
        assert {int(r["rank"]) for r in transfers} == set(range(ranks))
        assert all(int(r["batches"]) > 0 for r in transfers)
        assert 0 < max(int(r["peak_payload_bytes"]) for r in transfers) <= 32 << 20
    else:
        assert any(int(r["archive_host_bytes"]) > 0 for r in rows)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use at most two allocated GPUs"
    )
    parser.add_argument(
        "--with-t78", type=Path, help="Generate T78 volume cases in a new directory"
    )
    args = parser.parse_args()
    devices = selected_devices(os.environ, 2 if args.two_gpu else 4, "0,1,2,3")
    root = args.output.resolve()
    root.mkdir(parents=True)

    if args.with_t78:
        args.with_t78.mkdir(parents=True)

    def run(name, ranks, last, interval, extra="", outputs=fields(), reject=False):
        directory = root / name
        inputs = outputs + extra + f"series.interval_steps = {interval}\n"
        run_fields(args, directory, ranks, last, inputs, devices=devices, reject=reject)
        if reject:
            return
        first = 3 if "restart.path" in extra else 0
        expected = sorted(
            {
                first,
                last,
                *range((first // interval + 1) * interval, last + 1, interval),
            }
        )
        assert len(list(directory.glob("*.h5"))) == 4
        for field in ("center_y", "center_z", "surface", "volume"):
            grids = ET.parse(directory / f"{field}.xdmf").findall("Domain/Grid/Grid")
            assert [float(g.find("Time").attrib["Value"]) for g in grids] == expected
        if name == "r2":
            check_output_capacity((directory / "config.log").read_text(), ranks)
        print("PASS", name, flush=True)

    run(
        "r2",
        2,
        5,
        2,
        "checkpoint.prefix = state\ncheckpoint.interval = 3\nlog.resource_usage = 1\n",
    )
    run(
        "restart",
        1 if args.two_gpu else 4,
        5,
        2,
        f"restart.path = {root / 'r2/state_3'}\n",
    )
    run("r1", 1, 5, 1)
    if args.two_gpu:
        run("r2_even", 2, 4, 2)
    else:
        run("r4", 4, 4, 2)
    run("zero", 1, 0, 2)
    for step in range(6):
        path = root / f"snapshot{step}"
        snapshot(args, path, 1, step, devices=devices)
        if args.with_t78 and step < 3:
            # Share only this run's finished snapshots. Keep both readers independent.
            shutil.copytree(path, args.with_t78 / f"s{step}-r1")
            for ranks in (2,) if args.two_gpu else (2, 4):
                target = args.with_t78 / f"s{step}-r{ranks}"
                snapshot(args, target, ranks, step, devices=devices)
        print("PASS", path.name, flush=True)
    run("invalid", 1, 1, 0, reject=True)
    run("missing", 1, 1, 2, outputs="", reject=True)


if __name__ == "__main__":
    main()
