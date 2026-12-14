"""Exercise wall impulses, distributed samples, both AA parities and restarts."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import archives  # noqa: E402

EXAMPLE = ROOT / "Examples/ChannelWMLES"
WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"


def digest(folder):
    hashes = [
        hashlib.sha256(record.read_bytes()).digest() for record in archives(folder)
    ]
    assert hashes
    return hashlib.sha256(b"".join(hashes)).hexdigest()


def check(work, preprocess, solver, channel):
    def run(n, binary, *args, reject=""):
        command = ["mpirun", "--bind-to", "none", "-np", str(n)]
        if binary != preprocess:
            command += [sys.executable, str(WRAPPER)]
        result = subprocess.run(
            [*command, binary, *args],
            cwd=work,
            env=dict(os.environ, LBM_GPU_MAP="0,1,2,3", OMP_NUM_THREADS="2"),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        if bool(result.returncode) != bool(reject) or reject not in result.stdout:
            raise RuntimeError(f"{args} expected {reject!r}\n{result.stdout}")
        return result.stdout

    for layer in (1, 2, 3, 4):
        for ranks in (1, 2, 4):
            output = run(
                ranks,
                channel,
                "channel.contract=1",
                "channel.half=4",
                f"channel.layer={layer}",
                "channel.steps=12",
                "amrex.the_arena_init_size=0",
            )
            print(
                ranks,
                next(
                    line
                    for line in output.splitlines()
                    if line.startswith("CHANNEL_OK")
                ),
                flush=True,
            )
    prep = (
        (EXAMPLE / "preprocess.inputs")
        .read_text()
        .replace("192 64 96", "48 16 24")
        .replace("cells = 64", "cells = 16 2 8")
        .replace("8 8 8", "8 2 8")
        .replace("0.07 0 0", "-0.03 0 0.012")
    )
    (work / "prep").write_text(prep)
    run(2, preprocess, "--config", "prep")
    base = (
        (EXAMPLE / "run.inputs")
        .read_text()
        .replace("run.max_steps = 100", "run.max_steps = 4")
        .replace("sample_layer = 5", "sample_layer = 3")
    )
    for change, reason in [
        (("layer = 3", "layer = 9"), "wall.sample_layer"),
        (("layer = 3", "layer = 0"), "wall.sample_layer"),
        (("cs = 0.10", "cs = 0"), "positive turbulence.cs"),
        (("spalding", "resolved"), "wall.sample_layer"),
    ]:
        (work / "invalid").write_text(base.replace(*change))
        run(1, solver, "--check-config", "invalid", reject=reason)

    def solve(ranks, prefix, extra="", settings=base, reject=""):
        (work / "run").write_text(
            settings
            + f"\ncheckpoint.prefix = {prefix}\ncheckpoint.interval = 1\ncheckpoint.hdf5_driver = mpio\n"
            + extra
        )
        run(ranks, solver, "--config", "run", reject=reject)

    for ranks in (1, 2, 4):
        solve(ranks, f"run{ranks}")
    for step in (1, 2, 3, 4):
        fields = {digest(work / f"run{n}_{step}") for n in (1, 2, 4)}
        assert len(fields) == 1, (step, fields)
        print("AA", step, fields.pop(), flush=True)
    for step in (1, 2):
        solve(4, f"resume{step}", f"restart.path = run2_{step}\n")
        assert digest(work / f"resume{step}_4") == digest(work / "run1_4")
    solve(
        1,
        "other",
        "restart.path = run2_1\n",
        base.replace("layer = 3", "layer = 2"),
        "Incompatible or incomplete checkpoint",
    )
    print("Channel WMLES contracts passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "solver", "channel"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        check(
            Path(temporary),
            args.preprocess.resolve(),
            args.solver.resolve(),
            args.channel.resolve(),
        )
