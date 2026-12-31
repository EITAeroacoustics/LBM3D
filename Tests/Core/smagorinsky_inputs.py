"""Exercise A5 public model keys and reject unsupported combinations before stepping."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

EXAMPLES = Path(__file__).resolve().parents[2] / "Examples"
sys.path.insert(0, str(EXAMPLES.parent / "Benchmarks/TGV3D"))
from rank_gpu import selected_devices  # noqa: E402

TARGETS = ("models", "invalid", "eb", "sponge")
MODEL = "turbulence.model = smagorinsky\n"
LES = MODEL + "turbulence.cs = 0.1\n"


def invoke(binary, work, *arguments, error=None, device=None):
    env = dict(os.environ, AMREX_THE_ARENA_INIT_SIZE="0", OMP_NUM_THREADS="2")
    if device is not None:
        env.update(CUDA_VISIBLE_DEVICES=device, LBM_GPU_MAP=device)
    process = subprocess.run(
        [binary, *arguments],
        cwd=work,
        env=env,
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


def configurations(case, targets):
    if case == "RefinedSphere3D":
        for model in (
            MODEL + "turbulence.cs = 0\n",
            LES,
            LES + "wall.model = eb_wmles\nwall.law = pge\n",
        ):
            yield model, None, ("--check-config", "--config")
        yield (
            LES + "wall.model = spalding\n",
            "sponge-free level",
            ("--check-config", "--config"),
        )
        return
    if "eb" in targets:
        reason = "excluded from the LES baseline"
        yield LES + "wall.model = eb_spalding\n", reason, ("--check-config", "--config")
        yield None, reason, ()
    if "models" in targets:
        for suffix in (
            "",
            "turbulence.model = laminar\nwall.model = resolved\n",
            MODEL + "turbulence.cs = 0\n",
            LES,
        ):
            yield suffix, None, ("--check-config", "--config")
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
            yield suffix + "\n", key, ("--check-config",)


def run(preprocess, solver, root, only=None, gpus=1):
    devices = selected_devices(os.environ, gpus) if gpus > 1 else [None]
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
        jobs = list(enumerate(configurations(case, targets)))

        def worker(index):
            device = devices[index]
            for number, (suffix, reason, options) in jobs[index :: len(devices)]:
                folder = work / str(number)
                folder.mkdir()
                (folder / "package").symlink_to(work / "package")
                if suffix is None:
                    invoke(
                        solver,
                        folder,
                        "package.path=package",
                        "physics.nu=0.02",
                        "max_step=1",
                        "turbulence.model=smagorinsky",
                        "turbulence.cs=0.1",
                        "wall.model=eb_spalding",
                        error=reason,
                        device=device,
                    )
                    continue
                inputs = folder / "model.inputs"
                inputs.write_text(base + suffix)
                for option in options:
                    text = invoke(
                        solver, folder, option, inputs, error=reason, device=device
                    )
                    if not reason and ("TURBULENCE model=smagorinsky" in text) != (
                        MODEL in suffix
                    ):
                        raise RuntimeError(text)

                    if not reason and case == "RefinedSphere3D":
                        if ("type_ii_tau=positive_molecular_v1" in text) != (
                            LES in suffix
                        ):
                            raise RuntimeError(text)

        count = min(len(devices), len(jobs))
        if count == 1:
            worker(0)
        else:
            with ThreadPoolExecutor(max_workers=count) as pool:
                list(pool.map(worker, range(count)))
    if only:
        print("A5 selected model input checks passed", sorted(targets))
    else:
        print("A5 model input checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--only", action="append", choices=TARGETS)
    parser.add_argument("--gpus", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(
            args.preprocess.resolve(),
            args.solver.resolve(),
            Path(tmp),
            args.only,
            args.gpus,
        )
