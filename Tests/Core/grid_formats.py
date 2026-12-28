"""Exercise optional volume writers against XDMF on the T67 sphere package."""

import argparse
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from check_grid_formats import check
from T77_checkpoint_io import signature
from T78_xdmf import fields, run_fields
from T80_scientific_series import (
    check_output_capacity,
    compare_planes,
    selected_devices,
)


def compare_hdf(a, b):
    # Include root, groups, attributes and candidate-only entries.
    assert set(a.attrs) == set(b.attrs), a.name
    for key in a.attrs:
        x, y = a.attrs.get_id(key), b.attrs.get_id(key)
        where = (a.name, key)
        assert x.dtype == y.dtype and x.shape == y.shape, where
        left, right = np.asarray(a.attrs[key]), np.asarray(b.attrs[key])
        if x.dtype.hasobject:
            np.testing.assert_array_equal(left, right, err_msg=str(where))
        else:
            assert left.tobytes() == right.tobytes(), where
    if isinstance(a, h5py.Dataset):
        assert a.dtype == b.dtype and a.shape == b.shape, a.name
        assert a[...].tobytes() == b[...].tobytes(), a.name
        return
    assert set(a) == set(b), (a.name, set(a) ^ set(b))
    for key in a:
        left, right = a[key], b[key]
        assert type(left) is type(right), (a.name, key)
        compare_hdf(left, right)


def verify_side_outputs(reference, candidate):
    for stem in ("center_y", "center_z", "surface"):
        xml = stem + ".xdmf"
        expected = (reference / xml).read_bytes()
        assert (candidate / xml).read_bytes() == expected, xml
        # Identical relative references must resolve in each run separately.
        items = ET.fromstring(expected).findall(".//DataItem[@Format='HDF']")
        assert items, xml
        with (
            h5py.File(reference / (stem + ".h5")) as a,
            h5py.File(candidate / (stem + ".h5")) as b,
        ):
            compare_hdf(a, b)
            for item in items:
                file, key = item.text.strip().rsplit(":", 1)
                assert file == stem + ".h5" and key.startswith("/"), item.text
                shape = tuple(map(int, item.attrib["Dimensions"].split()))
                for archive in (a, b):
                    data = archive[key]
                    assert isinstance(data, h5py.Dataset) and data.shape == shape, key
                    assert data.dtype.itemsize == int(item.attrib["Precision"]), key
                    assert (
                        data.dtype.kind
                        == {"UInt": "u", "Int": "i", "Float": "f"}[
                            item.attrib["NumberType"]
                        ]
                    ), key

    def loads(folder):
        return [
            s
            for s in (folder / "config.log").read_text().splitlines()
            if s.startswith(("LBM_IBM_LOAD ", "LBM_IBM_BODY_LOAD "))
        ]

    expected = loads(reference)
    assert expected and expected == loads(candidate)


def verify_capacity(directory, fmt, ranks, frames):
    pattern = r" rank=(\d+) staging_bytes=(\d+) max_staging_bytes=(\d+)"
    preflight = (directory / "check-config.log").read_text()
    log = (directory / "config.log").read_text()
    planned = re.findall("LBM_VOLUME_CAPACITY" + pattern, preflight)
    budget = re.findall("LBM_VOLUME_CAPACITY" + pattern, log)
    used = re.findall("LBM_" + fmt.upper() + pattern, log)
    assert len(budget) == ranks and {int(r) for r, _, _ in budget} == set(
        range(ranks)
    ), budget
    assert all(int(amount) <= int(limit) for _, amount, limit in budget)
    assert sorted(planned) == sorted(budget), (planned, budget)
    assert sorted(used) == sorted(budget * frames), (budget, used)
    if directory.name == "start":
        check_output_capacity(log, ranks)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solver", "reader", "package", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--cgns",
        action="store_true",
        help="Both binaries were built with LBM_ENABLE_CGNS",
    )
    parser.add_argument("--two-gpu", action="store_true")
    args = parser.parse_args()
    devices = selected_devices(os.environ, 2 if args.two_gpu else 4, "0,1,2,3")
    root = args.output.resolve()
    root.mkdir(parents=True)
    formats = {"plotfile": "plt"}
    if args.cgns:
        formats["cgns"] = "cgns"
    restart_ranks = 1 if args.two_gpu else 4
    identity = None
    for fmt in ("xdmf", *formats):
        for segment, ranks in (("start", 2), ("resume", restart_ranks)):
            directory = root / fmt / segment
            options = (
                fields()
                + "loads.interval_steps = 1\nlog.resource_usage = 1\nseries.interval_steps = 2\n"
            )
            if fmt != "xdmf":
                options += f"volume.format = {fmt}\n"
            start = segment == "start"
            if start:
                options += "checkpoint.prefix = state\ncheckpoint.interval = 3\n"
            else:
                options += f"restart.path = {root / fmt / 'start/state_3'}\n"
            run_fields(args, directory, ranks, 5, options, devices=devices)
            if fmt == "xdmf":
                compare_planes(directory)
                continue
            ref = root / "xdmf" / segment
            assert not any(directory.glob("volume.h5*"))
            assert not any(directory.glob("volume.xdmf*"))
            ids = check(
                args.reader.resolve(),
                ref / "volume.h5",
                directory / ("volume." + formats[fmt]),
                ranks,
                {0, 1, 2, 3},
            )
            assert identity is None or identity == ids
            identity = ids
            verify_side_outputs(ref, directory)
            verify_capacity(directory, fmt, ranks, 4 if start else 3)
            if start:
                for state in ("state_3", "state_5"):
                    assert signature(ref / state) == signature(directory / state)
            print("PASS", fmt, segment, ranks, flush=True)
    invalid = {
        "unknown": ("volume.output = volume\nvolume.format = unknown", "volume.format"),
        "missing": ("volume.format = plotfile", "volume.output"),
        "zero-staging": (
            "volume.output = volume\nvolume.format = plotfile\nvolume.max_staging_mib = 0",
            "expected an integer >= 1",
        ),
        "xdmf-limit": (
            "volume.output = volume\nvolume.max_staging_mib = 1",
            "volume.max_staging_mib",
        ),
    }
    if not args.cgns:
        invalid["unbuilt"] = (
            "volume.output = volume\nvolume.format = cgns",
            "LBM_ENABLE_CGNS",
        )
    for fmt in formats:
        invalid[fmt] = (
            "volume.output = volume\nvolume.format = "
            + fmt
            + "\nvolume.max_staging_mib = 1",
            "staging budget exceeded",
        )
    for name, (text, message) in invalid.items():
        directory = root / "reject" / name
        run_fields(args, directory, 2, 1, text + "\n", devices=devices, reject=True)
        assert message in (directory / "check-config.log").read_text(), directory
        print("PASS rejected", name, flush=True)


if __name__ == "__main__":
    main()
