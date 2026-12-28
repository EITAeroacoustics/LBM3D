"""Inject a Step_2 collision into a two-rank T67 volume series."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import os
from pathlib import Path
import subprocess

from T78_xdmf import run_fields
from T80_scientific_series import selected_devices


def check_collision(args, directory, fmt, suffix, devices, *, extra_shard=False):
    root = directory / f"volume.{suffix}"
    conflict = root / "Step_2"
    marker = conflict / ("rank_2.cgns" if extra_shard else "sentinel")
    payload = b"existing output must survive\n"
    options = (
        f"volume.output = volume\nvolume.format = {fmt}\nseries.interval_steps = 1\n"
    )
    # run_fields checks configuration first and bounds each mpirun by 180 s.
    # Step_1 only appears after Step_0 is registered. A late injector must
    # fail mkdir or the exact diagnostic check, never count as a rejection.
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(run_fields, args, directory, 2, 2, options, devices=devices)
        watch = conflict if extra_shard else root / "Step_1"
        while not watch.is_dir():
            if job.done():
                job.result()
                raise AssertionError(f"Missed injection window in {directory}")
            wait([job], timeout=0.005)
        if not extra_shard:
            conflict.mkdir()
        with marker.open("xb") as stream:
            stream.write(payload)
        before = conflict.stat(), marker.stat()
        try:
            job.result()
        except subprocess.CalledProcessError as error:
            assert error.returncode != 0
            assert error.cmd[-2:] == ["--config", "run.inputs"]
        else:
            raise AssertionError(f"Unexpected publication success in {directory}")

    log = (directory / "config.log").read_text(errors="replace")
    reason = (
        "Unexpected CGNS frame contents"
        if extra_shard
        else "Cannot reserve volume frame"
    )
    assert f"{reason} volume.{suffix}/Step_2" in log, directory
    assert not os.path.lexists(root / "Complete")
    assert set(root.glob("Step_*")) == {root / "Step_0", root / "Step_1", conflict}
    if not extra_shard:
        assert list(conflict.iterdir()) == [marker]
    assert marker.read_bytes() == payload
    for path, previous in zip((conflict, marker), before):
        assert os.path.samestat(path.lstat(), previous), path
    header, first, second = (root / "Complete.tmp").read_text().splitlines()
    assert header == f"EXAFLOW_VOLUME_2 {fmt}"
    for step, row in enumerate((first, second)):
        number, _, levels, ranks = row.split()
        assert int(number) == step and int(levels) > 1 and int(ranks) == 2
        frame = root / f"Step_{step}"
        files = (
            [frame / "Header"] if fmt == "plotfile" else list(frame.glob("rank_*.cgns"))
        )
        assert files and all(p.is_file() and p.stat().st_size for p in files)
    print("PASS", fmt, reason, "without publishing Complete", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solver", "package", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cgns", action="store_true", help="Also test the CGNS build")
    args = parser.parse_args()
    devices = selected_devices(os.environ, 2, "0,1")
    root = args.output.resolve()
    root.mkdir(parents=True)
    check_collision(args, root / "plotfile", "plotfile", "plt", devices)
    if args.cgns:
        check_collision(args, root / "cgns", "cgns", "cgns", devices)
        check_collision(args, root / "extra", "cgns", "cgns", devices, extra_shard=True)


if __name__ == "__main__":
    main()
