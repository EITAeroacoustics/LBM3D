"""Validate production EB2 model input and exact MPIO restart after remapping."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from wall_guard_package import ROOT, run

sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import archives  # noqa: E402
from sphere_test_common import RANK_WRAPPER  # noqa: E402


def check(work, cpu, gpu):
    example = ROOT / "Examples/NonconvexSTL"
    for name in ("body.stl", "layout.txt"):
        shutil.copy(example / name, work)
    prep = (example / "preprocess.inputs").read_text()
    for sampling in (False, True):
        text = prep.replace("= package", "= sampled" if sampling else "= ordinary")
        if sampling:
            text += "\nsurface.eb_wall_guard = 1\nsurface.eb_wall_sampling = 1\n"
        (work / "pre.inputs").write_text(text)
        run(work, cpu, 2, "lbm3d_preprocess", "--config", "pre.inputs")

    base = """package.directory = sampled
fluid.kinematic_viscosity = 0.02
run.max_steps = 4
turbulence.model = smagorinsky
turbulence.cs = 0.16
wall.model = eb_spalding
"""

    def invoke(ranks, config, *, validate=False, reject=""):
        (work / "solve.inputs").write_text(config)
        result = subprocess.run(
            [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                sys.executable,
                str(RANK_WRAPPER),
                str(gpu / "lbm3d"),
                "--check-config" if validate else "--config",
                "solve.inputs",
            ],
            cwd=work,
            env=dict(os.environ, LBM_GPU_MAP="0,1,2,3"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        if bool(result.returncode) != bool(reject) or reject not in result.stdout:
            raise RuntimeError(f"Expected {reject!r}\n{result.stdout}")

    invoke(1, base, validate=True)
    for config, reason in (
        (base.replace("sampled", "ordinary"), "surface.eb_wall_sampling"),
        (base + "wall.sample_layer = 1\n", "wall.sample_layer"),
        (base.replace("0.16", "0"), "positive turbulence.cs"),
    ):
        invoke(1, config, validate=True, reject=reason)

    def records(name):
        folder = work / f"{name}_4"
        return {b.relative_to(folder): b.read_bytes() for b in archives(folder)}

    output = "checkpoint.hdf5_driver = mpio\ncheckpoint.prefix = "
    invoke(
        1,
        base
        + "loads.interval_steps = 1\ncheckpoint.interval = 1\n"
        + output
        + "direct\n",
    )
    restart = "restart.path = direct_1\n"
    invoke(4, base + restart + output + "resume\n")
    resolved = base.replace("eb_spalding", "resolved")
    invoke(
        1,
        resolved + restart,
        validate=True,
        reject="Incompatible or incomplete checkpoint",
    )
    invoke(1, resolved + output + "baseline\n")
    direct = records("direct")
    if len(direct) != 32 or direct != records("resume"):
        raise AssertionError("AA restart mismatch across four levels")
    baseline = records("baseline")
    if baseline.keys() != direct.keys() or baseline == direct:
        raise AssertionError("Missing EB2 wall feedback")
    print("EB2 input, model separation and 32-block 1-to-4 rank restart passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="eb-restart-") as tmp:
        check(Path(tmp), args.cpu.resolve(), args.gpu.resolve())
