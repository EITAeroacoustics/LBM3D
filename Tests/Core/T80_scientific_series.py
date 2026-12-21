"""Run the T67 sphere through synchronized scientific frames and an HDF5 restart."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

GPU = Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(GPU.parent))
from rank_gpu import selected_devices  # noqa: E402

FIELDS = """plane.output = center_y
plane.axis = y
plane.position = 16
plane2.output = center_z
plane2.axis = z
plane2.position = 16
surface.output = surface
volume.output = volume
"""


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
    args = parser.parse_args()
    devices = selected_devices(os.environ, 2 if args.two_gpu else 4, "0,1,2,3")
    root = args.output.resolve()
    root.mkdir(parents=True)

    def run(name, ranks, last, interval=None, extra="", fields=FIELDS, reject=False):
        directory = root / name
        directory.mkdir()
        inputs = (
            f"package.directory = {args.package.resolve()}\nfluid.kinematic_viscosity = 0.02\nrun.max_steps = {last}\n"
            + fields
            + extra
        )
        if interval is not None:
            inputs += f"series.interval_steps = {interval}\n"
        (directory / "run.inputs").write_text(inputs)
        for option in ("--check-config", "--config"):
            command = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                sys.executable,
                str(GPU),
                str(args.solver.resolve()),
                option,
                "run.inputs",
            ]
            with (directory / f"{option[2:]}.log").open("w") as log:
                completed = subprocess.run(
                    command,
                    cwd=directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, LBM_GPU_MAP=",".join(devices[:ranks])),
                    timeout=180,
                )
            if option == "--check-config":
                assert not list(directory.glob("*.h5")) and not list(
                    directory.glob("*.xdmf*")
                )
                if reject:
                    assert completed.returncode != 0
                    return
            completed.check_returncode()
        assert not list(directory.glob("*.tmp"))
        if interval is not None:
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
                grids = ET.parse(directory / f"{field}.xdmf").findall(
                    "Domain/Grid/Grid"
                )
                assert [
                    float(g.find("Time").attrib["Value"]) for g in grids
                ] == expected
        print("PASS", name, flush=True)

    run(
        "r2",
        2,
        5,
        2,
        "checkpoint.prefix = state\ncheckpoint.interval = 3\n",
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
        run(f"snapshot{step}", 1, step)
    run("invalid", 1, 1, 0, reject=True)
    run("missing", 1, 1, 2, fields="", reject=True)


if __name__ == "__main__":
    main()
