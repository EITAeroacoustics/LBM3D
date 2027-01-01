"""Check V25 wall laws and odd/even checkpoint handover on one CPU rank and two GPUs."""

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from Benchmarks.CurvedWMLES import production_check as wall  # noqa: E402
from Benchmarks.TGV3D.rank_gpu import selected_devices  # noqa: E402
from Postprocess.FWH import replay  # noqa: E402
from Tests.FWH.check_p3 import run  # noqa: E402
from Tools.verification.exaflow_verify import check_snapshot, sha256  # noqa: E402

# The short template's original viscosity leaves PGE below its activation range.
INPUTS = """package.directory = ../input/package
fluid.kinematic_viscosity = 0.000012
run.max_steps = {end}
turbulence.model = smagorinsky
turbulence.cs = 0.1
wall.model = eb_wmles
wall.law = {law}
log.wall_interval_steps = 1
wall.output = wall
loads.interval_steps = 1
checkpoint.prefix = state
checkpoint.interval = {interval}
log.metrics_interval_steps = 1
surface_sampling.output = fwh
surface_sampling.interval_steps = 1
surface_sampling.wall.type = solid
probe.groups = positions
probe.positions.points_file = points.csv
probe.positions.output_file = probes.csv
probe.positions.fields = density velocity_x velocity_y velocity_z
probe.positions.interval_steps = 1
probe.positions.interpolation = cell
"""


@dataclass
class Result:
    folder: Path
    loads: dict
    probes: list
    frames: list
    walls: dict
    peak: float


def history(folder, start, checkpoints):
    """Recompute each P4 checkpoint seal including the actual segment boundaries."""
    archive = folder / "fwh.h5"
    with replay.open_archive(archive) as file:
        signature = replay.unsigned(file["Metadata"], "sampling_signature")
        geometry = replay.unsigned(file["Surfaces/wall/Geometry"], "checksum")
    checksum = replay.digest(struct.pack("<Q", geometry), 0)
    segments = 0
    frames = list(replay.read_frames(folder / "fwh.xdmf"))
    assert [f.step for f in frames] == list(range(1, checkpoints[-1] + 1))
    surface = frames[0].surfaces["wall"]
    assert surface["attributes"]["body_id"] == "fixed_body"
    assert len(surface["geometry"]["surfel_id"]) == 10544
    for f in frames:
        assert f.time == f.step and f.segment_start == (f.row in (0, start))
        assert f.integrity == replay.ORDERED_PROFILE and set(f.fields) == {"wall"}
        assert set(f.fields["wall"]) == set(replay.DYNAMIC)
        if f.segment_start:
            checksum ^= replay.digest(f"segment {segments} {f.row}".encode())
            segments += 1
        checksum ^= f.field_digest
        if f.step in checkpoints and f.step > start:
            checkpoint = folder / f"state_{f.step}"
            extension = (checkpoint / "Header").read_text().splitlines()[-1]
            assert shlex.split(extension) == [
                "FWH_BOX",
                "1",
                str(signature),
                str(f.step),
                str(segments),
                str(checksum),
                str(archive),
            ], checkpoint
    return frames


def probes(folder, steps, checkpoints):
    path = folder / "probes.csv"
    lines = path.read_bytes().splitlines(keepends=True)
    rows = list(csv.DictReader(line.decode() for line in lines))
    assert len(rows) == 4 * len(steps)
    for i, step in enumerate(steps, 1):
        if step not in checkpoints:
            continue
        size = sum(map(len, lines[: 1 + 4 * i]))
        header, record = (
            (folder / f"state_{step}/ProbeSegments").read_text().splitlines()
        )
        assert header.startswith("LBM3D_PROBES_V2 ")
        assert shlex.split(record) == [
            "positions",
            "1",
            str(step),
            str(size),
            str(path),
        ]
    for i, row in enumerate(rows):
        step, level = steps[i // 4], i % 4
        assert int(row["coarse_step"]) == float(row["time"]) == step
        assert int(row["level"]) == int(row["point"]) == level
        assert int(row["level_step"]) == step << level
        assert all(np.isfinite(float(row[k])) for k in ("rho", "ux", "uy", "uz"))
    return rows


def compare_aa(binary, reference, current, step, package_header):
    def snapshot(path):
        extension = (path / "Header").read_text().splitlines()[-1]
        sums, meta = check_snapshot(
            path, step, package_header + "\n" + extension + "\n"
        )
        # The archive path, segmentation and segment seal can differ after restart.
        return sums, (meta[:-1], shlex.split(extension)[:4])

    a, b = reference / f"state_{step}", current / f"state_{step}"
    left, meta = snapshot(a)
    right, actual = snapshot(b)
    assert meta == actual, b
    with (current / "aa.log").open("a") as out:
        for level, (x, y) in enumerate(zip(left, right, strict=True)):
            field = f"AA_{level}/State.h5"
            print(a, b, field, file=out, flush=True)
            result = subprocess.run(
                [binary, a / field, b / field, x, y],
                text=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60,
            )
            out.write(result.stdout)
            result.check_returncode()
            assert "AA identical boxes=" in result.stdout, (b, field)


def solve(args, law, backend, start=0):
    gpu = backend == "cuda"
    ranks = 2 if gpu else 1
    name = f"{law}-{backend}"
    folder = args.output / (f"{name}-from-{start}" if start else name)
    folder.mkdir()
    (folder / "points.csv").write_text("x,y,z\n6,16,16\n10,16,16\n13,16,16\n17,16,16\n")
    end = args.checkpoints[-1]
    inputs = INPUTS.format(law=law, end=end, interval=args.checkpoints[0])
    if start:
        source = "cpu" if gpu else "cuda"
        inputs += f"restart.path = ../{law}-{source}/state_{start}\n"
    log = run(args.cuda if gpu else args.cpu, folder, inputs, ranks, gpu=gpu)
    (folder / "run.log").write_text(log)
    wall.check_mpi_exit(log)
    markers = [s for s in log.splitlines() if s.startswith("# solver_backend=")]
    assert markers == [f"# solver_backend={backend}"], folder
    assert f" law={law}(input)" in log
    assert ("Initializing CUDA..." in log) == gpu
    assert f"MPI initialized with {ranks} MPI processes" in log
    assert f"# completed step={end} time={end} stop=max_steps" in log
    assert f"FWH_WINDOW new_frames={end - start} prefix_frames={start} " in log
    if start:
        assert f"FWH_RESTORE frames={start} " in log
    steps = range(start + 1, end + 1)
    checks = wall.records(log, "INCIDENT_CHECK")
    assert [int(c["steps"]) for c in checks] == [8 * (s - start) for s in steps]
    assert all(0 <= float(c[k]) < 1e-11 for c in checks for k in ("mass", "momentum"))
    samples = wall.records(log, "EB_WALL_SAMPLE")
    assert [int(s["step"]) for s in samples] == list(steps)
    assert all(0 <= float(s["max_traction_error"]) < 1e-11 for s in samples)
    assert all(0 <= float(s["max_root"]) < 1e-10 for s in samples)
    if law == "pge":
        (plan,) = wall.records(log, "PGE_PLAN")
        assert (int(plan["remote"]) > 0) == gpu
        assert 0 <= float(plan["stencil_error"]) < 1e-11
        assert all(0 < float(s["adverse_fraction"]) <= 1 for s in samples)
    loads = wall.loads(log)
    assert list(loads) == list(steps)
    peak = wall.checked_peak(log, steps)
    walls = wall.frames(folder, steps, law == "pge", dt=1, sites=656)
    return Result(
        folder,
        loads,
        probes(folder, steps, args.checkpoints),
        history(folder, start, args.checkpoints),
        walls,
        peak,
    )


def compare(args, reference, current, header):
    folder = current.folder
    error = max(
        float(np.max(abs(reference.loads[s] - x))) for s, x in current.loads.items()
    )
    assert error < 1e-10, (folder, error)
    assert current.probes == reference.probes[-len(current.probes) :], folder
    wall_error = wall.compare(reference.walls, current.walls)
    for a, b in zip(reference.frames, current.frames, strict=True):
        assert a.metadata == b.metadata and a.field_digest == b.field_digest
        if a.row == 0:
            x, y = (f.surfaces["wall"]["geometry"] for f in (a, b))
            assert x.keys() == y.keys()
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])
        for k in replay.DYNAMIC:
            assert a.fields["wall"][k].tobytes() == b.fields["wall"][k].tobytes()
    for step in args.checkpoints:
        if step not in current.loads:
            continue
        compare_aa(args.compare_state, reference.folder, folder, step, header)
    return dict(
        reference=reference.folder.name,
        steps=list(current.loads),
        peak_ma=current.peak,
        load_delta=error,
        wall_delta=wall_error,
        history=[f.field_digest for f in current.frames],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--continuous",
        dest="checkpoints",
        action="store_const",
        const=(31, 62, 64),
        default=(1, 2, 3),
        help="check a 64-step continuous window separately from the restart matrix",
    )
    for name in ("cpu", "cuda", "preprocess", "compare-state"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    selected_devices(os.environ, 2)
    binaries = ("cpu", "cuda", "preprocess", "compare_state")
    for name in (*binaries, "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True)
    fixture = args.output / "input"
    shutil.copytree(ROOT / "Examples/RefinedSphere3D", fixture)
    log = run(
        args.preprocess, fixture, (fixture / "preprocess.inputs").read_text(), gpu=False
    )
    (fixture / "run.log").write_text(log)
    wall.check_mpi_exit(log)
    header = (fixture / "package/Header").read_text()
    results = {}
    for law in ("pge", "spalding"):
        base = {b: solve(args, law, b) for b in ("cpu", "cuda")}
        results[law] = compare(args, base["cpu"], base["cuda"], header)
        for s in (1, 2):
            if s not in args.checkpoints:
                continue
            for b in base:
                resumed = solve(args, law, b, s)
                results[resumed.folder.name] = compare(args, base[b], resumed, header)
    report = {
        "checks": results,
        "checkpoints": args.checkpoints,
        "sha256": {k: sha256(getattr(args, k)) for k in binaries},
    }
    (args.output / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("PASS V25 curved-wall backend parity", args.output)


if __name__ == "__main__":
    main()
