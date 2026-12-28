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


def compare_planes(directory):
    """Match T67 native polygons to volume slabs without loading a 3-D field."""
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    import numpy as np
    from check_grid_formats import attr, open_archive, vector

    def frames(file):
        layout = attr(file, "layout_version")
        assert layout in (4, 5)
        return (
            [file]
            if layout == 4
            else sorted(file.values(), key=lambda f: attr(f, "coarse_step"))
        )

    for axis, stem in ((1, "center_y"), (2, "center_z")):
        with (
            open_archive(directory / "volume.h5") as volume,
            open_archive(directory / (stem + ".h5")) as plane,
        ):
            fields, slices = frames(volume), frames(plane)
            grid, mesh = fields[0], slices[0]
            points = mesh["points"][:]
            normal = points[0, axis]
            assert (points[:, axis] == normal).all()
            # Split coarse edges have extra vertices. The lower corner still
            # identifies the original cell, including along the fine normal.
            topology = mesh["connectivity"][:].ravel()
            lower = []
            cursor = 0
            while cursor < len(topology):
                kind, n = topology[cursor : cursor + 2]
                assert kind == 3 and 4 <= n <= 8
                ids = topology[cursor + 2 : cursor + 2 + n]
                assert len(ids) == n and ids.min() >= 0 and ids.max() < len(points)
                lower.append(points[ids].min(axis=0))
                cursor += n + 2
            lower = np.asarray(lower)
            level = mesh["refinement_level"][:]
            assert len(level) == len(lower)
            matched = np.zeros(len(level), bool)
            plan = []
            for name, region in grid.items():
                spacing = vector(region, "spacing")
                xyz = np.floor((lower - vector(region, "origin")) / spacing).astype(int)
                size = region["rho"].shape[::-1]
                at = xyz[0, axis]
                if not 0 <= at < size[axis]:
                    continue
                slab = [slice(None)] * 3
                slab[2 - axis] = at
                slab = tuple(slab)
                rows = np.flatnonzero(
                    (level == attr(region, "level"))
                    & ((xyz >= 0) & (xyz < size)).all(axis=1)
                )
                local = xyz[rows]
                assert not matched[rows].any() and len(np.unique(local, axis=0)) == len(
                    rows
                )
                matched[rows] = True
                index = tuple(np.delete(local, axis, axis=1).T[::-1])
                valid = region["cell_kind"][slab] >= 2
                assert valid.sum() == len(rows) and valid[index].all()
                plan.append((name, slab, index, rows))
            assert matched.all(), stem
            assert len(fields) == len(slices)
            for field, cut in zip(fields, slices):
                for key in ("time", "coarse_step"):
                    np.testing.assert_array_equal(field.attrs[key], cut.attrs[key])
                names = ["rho", "velocity"]
                if field is grid:
                    names.extend(
                        (
                            "cell_kind",
                            "fluid_fraction",
                            "fluid_valid",
                            "cell_width",
                            "refinement_level",
                        )
                    )
                for key in names:
                    data = cut[key][:]
                    assert len(data) == len(level)
                    for name, slab, index, rows in plan:
                        expected = field[name][key][slab][index]
                        actual = data[rows]
                        where = (directory, stem, field.name, name, key)
                        assert (
                            actual.dtype == expected.dtype
                            and actual.shape == expected.shape
                        ), where
                        assert actual.tobytes() == expected.tobytes(), where
            print(
                f"PASS plane-volume {directory} {stem} cells={len(level)} frames={len(fields)}"
            )


def main():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solver", "package", "output"):
        parser.add_argument(name, type=Path, nargs="?")
    parser.add_argument(
        "--compare-planes",
        nargs="+",
        type=Path,
        help="Read existing T67 snapshot or series directories only",
    )
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use at most two allocated GPUs"
    )
    parser.add_argument(
        "--with-t78", type=Path, help="Generate T78 volume cases in a new directory"
    )
    args = parser.parse_args()
    if args.compare_planes:
        for directory in args.compare_planes:
            compare_planes(directory)
        return
    if not all((args.solver, args.package, args.output)):
        parser.error("solver, package and output are required for generation")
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
