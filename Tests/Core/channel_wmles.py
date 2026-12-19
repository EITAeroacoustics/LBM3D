"""Exercise wall impulses, distributed samples, both AA parities and restarts."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
sys.path.insert(0, str(ROOT / "Benchmarks/ChannelWMLES"))
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402
from block_archive import checked_records  # noqa: E402
from statistics_window import check_impulses  # noqa: E402

EXAMPLE = ROOT / "Examples/ChannelWMLES"
TARGETS = ("impulse", "budget", "input", "aa", "restart")


def digest(folder):
    result = hashlib.sha256()
    count = 0
    for count, (_, data) in enumerate(checked_records(folder), 1):
        result.update(hashlib.sha256(data).digest())
    if not count:
        raise AssertionError(f"No AA records in {folder}")
    return result.hexdigest()


def check(work, preprocess, solver, channel, only=None):
    targets = set(only or TARGETS)
    if "restart" in targets:
        targets.add("aa")

    def run(n, binary, *args, reject=""):
        command, env = launch_prefix(
            os.environ, n, gpu=binary != preprocess, unbound=True
        )
        result = subprocess.run(
            [*command, binary, *args],
            cwd=work,
            env=dict(
                env,
                OMP_NUM_THREADS="2",
                AMREX_THE_ARENA_INIT_SIZE="0",
            ),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        if bool(result.returncode) != bool(reject) or reject not in result.stdout:
            raise RuntimeError(f"{args} expected {reject!r}\n{result.stdout}")
        return result.stdout

    if "impulse" in targets:
        for ranks in (1, 2, 4):
            output = run(
                ranks,
                channel,
                "channel.contract=1",
                "channel.half=4",
                "channel.layer=1 2 3 4",
                "channel.steps=12",
                "amrex.the_arena_init_size=0",
            )
            rows = re.findall(
                r"^CHANNEL_OK layer=(\d+) contract=1 .*", output, re.MULTILINE
            )
            if rows != ["1", "2", "3", "4"]:
                raise AssertionError(f"Missing or repeated channel layers: {output}")
            for line in output.splitlines():
                if line.startswith("CHANNEL_OK"):
                    print(ranks, line, flush=True)
    if "budget" in targets:
        # One short audit with the two sampling planes in different y boxes.
        # The small four-rank case also exercises empty surface owners.
        reference = None
        for half, ranks in ((36, 1), (36, 4), (8, 4)):
            output = run(
                ranks,
                channel,
                f"channel.half={half}",
                "channel.layer=5",
                "channel.steps=100",
                "channel.interval=1",
                "channel.integrate_stress=1",
                "channel.box_mode=1",
                "channel.asymmetric=1",
                "amrex.the_arena_init_size=0",
            )
            path = work / "budget.log"
            path.write_text(output)
            result = check_impulses(path)
            if (result["half"], result["layer"], result["integral"]["steps"]) != (
                half,
                5,
                100,
            ):
                raise AssertionError("Unexpected channel grid, sample or duration")
            values = result["integral"]["stress"] + result["integral"]["stress_z"]
            if ranks == 1:
                reference = values
            elif (
                half == 36
                and max(abs(a - b) for a, b in zip(reference, values)) > 1.0e-13
            ):
                raise AssertionError("Integrated wall requests changed with partition")
            print(
                f"Channel budget H={half} ranks={ranks} worst={result['worst']:.6g}",
                flush=True,
            )
    if not targets.intersection(("input", "aa")):
        return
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
    if "input" in targets:
        for change, reason in [
            (("layer = 3", "layer = 9"), "wall.sample_layer"),
            (("layer = 3", "layer = 0"), "wall.sample_layer"),
            (("cs = 0.10", "cs = 0"), "positive turbulence.cs"),
            (("spalding", "resolved"), "wall.sample_layer"),
        ]:
            (work / "invalid").write_text(base.replace(*change))
            run(1, solver, "--check-config", "invalid", reject=reason)
    if "aa" not in targets:
        return

    def solve(ranks, prefix, extra="", settings=base, reject=""):
        (work / "run").write_text(
            settings
            + f"\ncheckpoint.prefix = {prefix}\ncheckpoint.hdf5_driver = subfiling\n"
            + extra
        )
        run(ranks, solver, "--config", "run", reject=reject)

    # Keep only the odd/even restart inputs after comparing each AA record.
    reference = {}
    for ranks in (1, 2, 4):
        solve(ranks, f"run{ranks}", "checkpoint.interval = 1\n")
        for step in (1, 2, 3, 4):
            folder = work / f"run{ranks}_{step}"
            field = digest(folder)
            if field != reference.setdefault(step, field):
                raise AssertionError((step, ranks, field, reference[step]))
            if not ("restart" in targets and ranks == 2 and step in (1, 2)):
                shutil.rmtree(folder)
    for step, field in reference.items():
        print("AA", step, field, flush=True)
    if "restart" not in targets:
        return
    for step in (1, 2):
        # The uninterrupted trajectory already exercised periodic publication.
        # For each restart we compare only the final AA state.
        solve(4, f"resume{step}", f"restart.path = run2_{step}\n")
        if digest(work / f"resume{step}_4") != reference[4]:
            raise AssertionError(f"AA restart mismatch from step {step}")
    solve(
        1,
        "other",
        "restart.path = run2_1\n",
        base.replace("layer = 3", "layer = 2"),
        "Incompatible or incomplete checkpoint",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "solver", "channel"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--only",
        action="append",
        choices=TARGETS,
        help="repeatable, restart includes aa",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        check(
            Path(temporary),
            args.preprocess.resolve(),
            args.solver.resolve(),
            args.channel.resolve(),
            args.only,
        )
    if args.only:
        print("Channel WMLES selected targets passed", sorted(set(args.only)))
    else:
        print("Channel WMLES contracts passed")
