"""Generate paired end states for read_xdmf_paraview.py on a refined sphere."""

import argparse
from pathlib import Path
import subprocess
import sys

GPU = Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D/rank_gpu.py"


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
            directory = args.output / f"s{step}-r{ranks}"
            directory.mkdir(parents=True)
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
            config = directory / "run.inputs"
            config.write_text(f"""package.directory = {args.package.resolve()}
fluid.kinematic_viscosity = {args.nu}
run.max_steps = {step}
plane.output = center_y
plane.axis = y
plane.position = {args.center}
plane2.output = center_z
plane2.axis = z
plane2.position = {args.center}
surface.output = surface
""")

            if args.volume:
                with config.open("a") as out:
                    out.write("volume.output = volume\n")

            def execute(*options):
                subprocess.run(
                    [*launch, *options], cwd=directory, check=True, timeout=240
                )

            execute("--check-config", config.name)
            assert not list(directory.glob("*.h5")) and not list(
                directory.glob("*.xdmf")
            )
            execute("--config", config.name)
            assert (
                len(list(directory.glob("*.h5")))
                == len(list(directory.glob("*.xdmf")))
                == 3 + int(args.volume)
            )


if __name__ == "__main__":
    main()
