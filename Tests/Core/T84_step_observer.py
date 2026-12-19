"""Compare the installed read-only observer with production point probes."""

import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RANK_WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from rank_gpu import selected_devices  # noqa: E402

TGV = """case.type = tgv
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = 16 16 16
grid.cell_counts = 16 16 16
grid.max_block_size_cells = 8
grid.blocking_factors = 8 8 8
boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = periodic
boundary.z_max.type = periodic
initial.velocity_amplitude = 0.02
"""
PATCH = """refinement.mode = regions
refinement.center.level = 1
refinement.center.lower_corner = 4 4 4
refinement.center.upper_corner = 12 12 12
"""
BASE = """package.directory = package
fluid.kinematic_viscosity = 0.06
turbulence.model = laminar
wall.model = resolved
run.max_steps = {stop}
"""
PROBES = """probe.groups = point
probe.point.points_file = point.csv
probe.point.fields = velocity_x velocity_y velocity_z
probe.point.interval_steps = 1
probe.point.output_file = """
SAVE = """checkpoint.prefix = state
checkpoint.interval = {checkpoint}
checkpoint.hdf5_driver = subfiling
"""
SAMPLE = re.compile(
    r"OBSERVER_VELOCITY step=(\d+) level=(\d+) level_step=(\d+) ux=(\S+) uy=(\S+) uz=(\S+)"
)


def observations(log, level, *, stop, start=0, checkpoints=()):
    events = [line for line in log.splitlines() if line.startswith("OBSERVER_")]
    values = []
    for step in range(start, stop + 1):
        match = SAMPLE.fullmatch(events.pop(0))
        assert match and tuple(map(int, match.groups()[:3])) == (
            step,
            level,
            step << level,
        ), log
        velocity = tuple(map(float, match.groups()[3:]))
        assert all(map(math.isfinite, velocity)), velocity
        values.append(velocity)
        if step in checkpoints:
            assert events.pop(0) == f"OBSERVER_CHECKPOINT step={step}", log
    assert events == [f"OBSERVER_FINISH step={stop}"], events
    return values


def check(args, work, level, cell):
    sizes = (1, 2) if args.two_gpu else (1, 2, 4)
    reader = 1 if args.two_gpu else 4
    devices = ",".join(selected_devices(os.environ, max(sizes), "0,1,2,3"))
    env = dict(os.environ, OMP_NUM_THREADS="1", LBM_GPU_MAP=devices)
    env.pop("DISPLAY", None)

    def launch(label, binary, inputs, ranks=1, *, preflight=False, reject=None):
        (work / "case.inputs").write_text(inputs)
        before = set(work.iterdir())
        cmd = [binary, "--check-config" if preflight else "--config", "case.inputs"]
        if binary != args.preprocess:
            cmd = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                sys.executable,
                RANK_WRAPPER,
                *cmd,
            ]
        result = subprocess.run(
            cmd,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        log = result.stdout
        (args.output / f"L{level}-{label}.log").write_text(log)
        if reject:
            assert result.returncode and "test.observer_cell" in log, log
            assert reject in log, log
            assert "CONFIG_OK" not in log
        else:
            assert result.returncode == 0, log
            if preflight:
                assert "CONFIG_OK solve" in log, log
        if preflight and not reject:
            assert before == set(work.iterdir()), label
        if preflight or reject:
            assert "OBSERVER_" not in log, log
        return log

    launch("package", args.preprocess, TGV + (PATCH if level else ""))
    xyz = [(index + 0.5) / (1 << level) for index in cell]
    (work / "point.csv").write_text("x,y,z\n" + ",".join(map(str, xyz)) + "\n")
    option = f"test.observer_cell = {level} " + " ".join(map(str, cell)) + "\n"
    checkpoint = 3 if args.quick else 5
    stop = 2 * checkpoint
    base = BASE.format(stop=stop)
    paired = (
        base + option + SAVE.format(checkpoint=checkpoint) + PROBES + "paired.csv\n"
    )
    launch("preflight", args.verification, paired, preflight=True)
    if level:
        # Inside the fine-level domain but outside every valid fine box.
        invalid = base + "test.observer_cell = 1 0 0 0\n"
        reason = "outside the requested level"
        launch("bad-cell", args.verification, invalid, preflight=True, reject=reason)
        launch("reject-cell", args.verification, invalid, reject=reason)
    else:
        launch(
            "guard",
            args.production,
            base + option,
            preflight=True,
            reject="unknown or inactive key",
        )
        disabled = launch("disabled", args.verification, base)
        assert "OBSERVER_" not in disabled

    launch("reference", args.production, base + PROBES + "reference.csv\n")
    reference = work / "reference.csv"
    rows = list(csv.DictReader(reference.read_text().splitlines()))
    assert len(rows) == stop
    expected = []
    for step, row in enumerate(rows, 1):
        assert tuple(int(row[k]) for k in ("coarse_step", "level", "level_step")) == (
            step,
            level,
            step << level,
        )
        assert tuple(int(row[k]) for k in "ijk") == cell
        expected.append(tuple(float(row[k]) for k in ("ux", "uy", "uz")))
    assert expected[0] != expected[-1]

    # Series start after step 1. Check the initial sample against the TGV seed.
    x, y, z = (v * math.tau / 16 for v in xyz)
    initial = (
        0.02 * math.sin(x) * math.cos(y) * math.cos(z),
        -0.02 * math.cos(x) * math.sin(y) * math.cos(z),
        0.0,
    )
    zero = BASE.format(stop=0)
    zero_log = launch("zero", args.verification, zero + option)
    for ranks in sizes:
        inputs = paired if ranks == 2 else base + option
        log = launch(f"r{ranks}", args.verification, inputs, ranks)
        values = observations(
            log, level, stop=stop, checkpoints=(checkpoint, stop) if ranks == 2 else ()
        )
        if ranks == 1:
            assert math.dist(initial, values[0]) < 1e-8
            assert observations(zero_log, level, stop=0) == values[:1]
            expected.insert(0, values[0])
        assert values == expected, (level, ranks, values, expected)

    assert (work / "paired.csv").read_bytes() == reference.read_bytes()
    for step in (checkpoint, stop):
        assert (work / f"state_{step}/Complete").is_file()
        assert (work / f"state_{step}/ProbeSegments").is_file()
    restart = base + option + f"restart.path = state_{checkpoint}\n"
    log = launch("restart", args.verification, restart, reader)
    assert (
        observations(log, level, stop=stop, start=checkpoint) == expected[checkpoint:]
    )
    print(
        f"T84 PASS level={level} steps=0..{stop} ranks={sizes} restart=2->{reader}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if not __debug__:
        parser.error("T84 requires enabled Python assertions")
    for name in ("preprocess", "production", "verification", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--quick", action="store_true", help="Restart at 3 and stop at 6"
    )
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use 2->1 restart instead of 2->4"
    )
    args = parser.parse_args()
    args.preprocess = args.preprocess.resolve(strict=True)
    args.production = args.production.resolve(strict=True)
    args.verification = args.verification.resolve(strict=True)
    args.output.mkdir(parents=True)
    for level, cell in enumerate(((12, 10, 13), (20, 18, 21))):
        with tempfile.TemporaryDirectory() as folder:
            check(args, Path(folder), level, cell)


if __name__ == "__main__":
    main()
