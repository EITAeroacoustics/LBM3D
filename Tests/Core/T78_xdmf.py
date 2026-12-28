"""Generate paired end states for read_xdmf_paraview.py on a refined sphere."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys

GPU = Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D/rank_gpu.py"


def fields(center=16, volume=True):
    return f"""plane.output = center_y
plane.axis = y
plane.position = {center}
plane2.output = center_z
plane2.axis = z
plane2.position = {center}
surface.output = surface
""" + ("volume.output = volume\n" if volume else "")


def run_fields(
    args, directory, ranks, step, outputs, *, nu=0.02, devices=None, reject=False
):
    directory.mkdir(parents=True)
    (directory / "run.inputs").write_text(
        f"package.directory = {args.package.resolve()}\n"
        f"fluid.kinematic_viscosity = {nu}\nrun.max_steps = {step}\n" + outputs
    )
    launch = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        str(ranks),
        sys.executable,
        str(GPU),
        str(args.solver.resolve()),
    ]
    # Series runs select the allocated devices and retain per-stage logs.
    options = {"timeout": 240}
    if devices is not None:
        env = dict(os.environ, LBM_GPU_MAP=",".join(devices[:ranks]))
        options = dict(timeout=180, env=env, stderr=subprocess.STDOUT)
    for option in ("--check-config", "--config"):
        log = directory / f"{option[2:]}.log"
        with log.open("w") if devices is not None else nullcontext() as stream:
            result = subprocess.run(
                [*launch, option, "run.inputs"],
                cwd=directory,
                stdout=stream,
                **options,
            )
        if option == "--check-config":
            assert not any(directory.glob("*.h5"))
            assert not any(directory.glob("*.xdmf*"))
            assert not any(directory.glob("*.plt"))
            assert not any(directory.glob("*.cgns"))
            if reject:
                assert result.returncode != 0
                return
        result.check_returncode()
    assert not any(directory.glob("*.tmp"))


def snapshot(
    args, directory, ranks, step, *, nu=0.02, center=16, volume=True, devices=None
):
    outputs = fields(center, volume)
    run_fields(args, directory, ranks, step, outputs, nu=nu, devices=devices)
    assert len(list(directory.glob("*.h5"))) == 3 + int(volume)
    assert len(list(directory.glob("*.xdmf"))) == 3 + int(volume)


def main():
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nu", type=float, default=0.02)
    parser.add_argument("--center", type=float, default=16)
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--volume", action="store_true")
    args = parser.parse_args()
    for step in args.steps:
        for ranks in args.ranks:
            snapshot(
                args,
                args.output / f"s{step}-r{ranks}",
                ranks,
                step,
                nu=args.nu,
                center=args.center,
                volume=args.volume,
            )


if __name__ == "__main__":
    main()
