"""Exercise A5 public model keys and reject unsupported combinations before stepping."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

EXAMPLES = Path(__file__).resolve().parents[2] / "Examples"
TARGETS = ("models", "invalid", "eb", "sponge")
MODEL = "turbulence.model = smagorinsky\n"
LES = MODEL + "turbulence.cs = 0.1\n"


def invoke(binary, work, *arguments, error=None):
    process = subprocess.run(
        [binary, *arguments],
        cwd=work,
        env=dict(os.environ, AMREX_THE_ARENA_INIT_SIZE="0", OMP_NUM_THREADS="2"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    if error is None:
        if process.returncode:
            raise RuntimeError(process.stdout)
    elif process.returncode == 0 or error not in process.stdout:
        raise RuntimeError(f"expected rejection mentioning {error}\n{process.stdout}")
    return process.stdout


def run(preprocess, solver, root, only=None):
    targets = set(only or TARGETS)
    for case in ("TGV3D", "RefinedSphere3D"):
        if case == "TGV3D" and not (targets - {"sponge"}):
            continue
        if case == "RefinedSphere3D" and "sponge" not in targets:
            continue
        work = root / case
        work.mkdir()
        example = EXAMPLES / case
        if case == "RefinedSphere3D":
            shutil.copy(example / "body.stl", work)
        invoke(preprocess, work, "--config", example / "preprocess.inputs")
        base = (example / "run.inputs").read_text() + "\n"
        inputs = work / "model.inputs"
        if case == "RefinedSphere3D":
            inputs.write_text(base + LES)
            for option in ("--check-config", "--config"):
                invoke(solver, work, option, inputs, error="Type II sponge")
            continue
        if "eb" in targets:
            reason = "requires a refined fixed STL package"
            inputs.write_text(base + LES + "wall.model = eb_spalding\n")
            for option in ("--check-config", "--config"):
                invoke(solver, work, option, inputs, error=reason)
            invoke(
                solver,
                work,
                "package.path=package",
                "physics.nu=0.02",
                "max_step=1",
                "turbulence.model=smagorinsky",
                "turbulence.cs=0.1",
                "wall.model=eb_spalding",
                error=reason,
            )
        if "models" in targets:
            for suffix in (
                "",
                "turbulence.model = laminar\nwall.model = resolved\n",
                MODEL + "turbulence.cs = 0\n",
                LES,
            ):
                inputs.write_text(base + suffix)
                for option in ("--check-config", "--config"):
                    text = invoke(solver, work, option, inputs)
                    if ("TURBULENCE model=smagorinsky" in text) != (MODEL in suffix):
                        raise RuntimeError(text)
        if "invalid" in targets:
            for suffix, key in (
                ("turbulence.model = vles", "turbulence.model"),
                ("wall.model = spalding", "wall.model"),
                ("turbulence.cs = 0", "turbulence.cs"),
                (MODEL, "turbulence.cs"),
                (MODEL + "turbulence.cs = -0.1", "turbulence.cs"),
                (MODEL + "turbulence.cs = nan", "turbulence.cs"),
                (MODEL + "turbulence.cs = 1e300", "turbulence.cs"),
            ):
                inputs.write_text(base + suffix + "\n")
                invoke(solver, work, "--check-config", inputs, error=key)
    if only:
        print("A5 selected model input checks passed", sorted(targets))
    else:
        print("A5 model input checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--only", action="append", choices=TARGETS)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args.preprocess.resolve(), args.solver.resolve(), Path(tmp), args.only)
