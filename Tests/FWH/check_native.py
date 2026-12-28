"""Compare the optional AMReX executable against the standalone FW-H CLI."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import check_dual
import check_p6
from check_p6_shared import fixture
from Postprocess.FWH import acoustic, job, native

ROOT = Path(__file__).resolve().parents[2]


def run(cfg, output, executable=None, *, fail=False):
    cmd = [sys.executable, "-B", "-m", "Postprocess.FWH.acoustic"]
    if executable and not fail and cfg.parent.name == "permeable":
        # Exercise the installed launcher with its real AMReX default.
        from Tools.fwh_install import fingerprint, launcher

        prefix = cfg.parent / "native prefix"
        (prefix / "bin").mkdir(parents=True)
        (prefix / "lib").symlink_to(ROOT, target_is_directory=True)
        entry = prefix / "bin/fwh"
        entry.write_text(
            launcher("acoustic", (str(executable), fingerprint(executable)))
        )
        entry.chmod(0o755)
        cmd = [entry]
    elif executable:
        cmd.extend(["--amrex", executable])
    else:
        cmd.append("--numpy")
    result = subprocess.run(
        [*cmd, cfg, output], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    report = output.with_suffix(".csv.json")
    if fail:
        assert result.returncode > 0, result
        assert not output.exists() and not report.exists()
        return
    assert result.returncode == 0, (cmd, result.stdout, result.stderr)
    record = json.loads(report.read_text())
    assert record["status"] == "complete" and record["field_payload_checked"]
    if executable:
        native = record["amrex"]
        assert native["backend"] in ("cpu", "cuda")
        program = Path(native["executable"])
        assert program.is_absolute() and program.samefile(executable)
        assert record["memory_terms"]["native_arrays"] > 0
    else:
        assert not record.get("amrex")
    with output.open(newline="") as source:
        return record, list(csv.DictReader(source))


def compare(cfg, executable, *, joint=False):
    ref, rows = run(cfg, cfg.parent / "reference.csv")
    candidate, actual = run(cfg, cfg.parent / "native.csv", executable)
    for key in ("windows", "observer_windows", "frequency_grid"):
        assert ref[key] == candidate[key], key
    assert candidate["performance"]["joint"] == joint
    if joint:
        assert candidate["memory_terms"]["native_arrays"] == 112 * sum(
            candidate["surface_panels"].values()
        )
    assert (
        candidate["performance"]["decoded_frames"] == ref["metadata"]["committed_count"]
    )
    assert rows and len(rows) == len(actual)
    groups = defaultdict(list)
    for a, b in zip(rows, actual, strict=True):
        for key in ("estimate", "id", "domain", "time_or_frequency"):
            assert a[key] == b[key], (key, a, b)
        groups[a["estimate"], a["id"], a["domain"]].append(
            [complex(float(row["real"]), float(row["imag"])) for row in (a, b)]
        )
    domains = ("time",) if joint else ("time", "frequency")
    assert set(groups) == {
        (label, observer, domain)
        for label in ref["estimates"]
        for observer in ref["observers"]
        for domain in domains
    }
    worst = 0.0
    for key, samples in groups.items():
        source, computed = np.asarray(samples).T
        peak = np.max(np.abs(source))
        error = np.max(np.abs(computed - source))
        assert 0 < peak < np.inf and error <= 1e-12 * peak, (key, peak, error)
        worst = max(worst, error / peak)
    print("PASS", cfg.parent.name, candidate["amrex"]["backend"], len(rows), worst)


def check_capacity(cfg, executable):
    # Each 54-panel wall fits independently, but this group needs 216 slots.
    # Reject the native plan before creating output, not the NumPy path.
    target = cfg.parent / "oversize.csv"
    with patch.object(native, "KERNEL_LIMIT", 215):
        job.plan(cfg, acoustic.InputPair(), 2 << 30)
        with np.testing.assert_raises_regex(
            ValueError, "native fixed.*panels=108, observers=2, end=63"
        ):
            acoustic.publish(cfg, target, limit=2 << 30, amrex=executable)
    assert not target.exists() and not job.report_path(target).exists()

    bound = (2**31 - 1) // 64
    assert native.fixed_bytes(bound, 64, bound) == (72 * 64 + 8 * 64 + 64) * bound
    with np.testing.assert_raises_regex(ValueError, "native fixed.*panels=33554432"):
        native.fixed_bytes(bound + 1, 64, 1)
    with np.testing.assert_raises_regex(ValueError, "native fixed.*end=33554432"):
        native.fixed_bytes(1, 64, bound + 1)
    assert native.rotor_bytes(2**31 - 1) == 112 * (2**31 - 1)
    with np.testing.assert_raises_regex(ValueError, "native rotor"):
        native.rotor_bytes(2**31)

    # Independent buffer counts for P=2, O=2, E=7. Only send headers. A
    # mismatched reservation must fail before the first payload read.
    fixed = struct.pack("=c3q6d", b"F", 2, 2, 7, 1, 0, 0, 0, 0, 1)
    rotor = struct.pack("=cq4d", b"R", 2, 0, 0, 0, 1)
    for request, actual, plan in (
        (fixed, "288,112,128", "288,112,127"),
        (rotor, "160,64", "160,63"),
    ):
        result = subprocess.run(
            [executable, "amrex.the_arena_init_size=0", "amrex.verbose=0"],
            env=dict(os.environ, EXAFLOW_FWH_WINDOW_V2=f"window={plan}"),
            input=request,
            capture_output=True,
            timeout=60,
        )
        error = f"native window requires window={actual}, planned window={plan}"
        assert result.returncode and error.encode() in result.stderr, result
        assert len(result.stdout.split()) in (2, 5), result.stdout
    # Reject a mismatched layout even with the same total byte count.
    with np.testing.assert_raises_regex(ValueError, "native window requires"):
        native.Worker(executable, {}, (159, 65)).rotor(None, None, None, [1, 2], None, 1)
    print("PASS native fixed and rotor window sizes before payload")


def check_resident_windows(cfg, base, executable):
    # Each window fits. The alias shares its window even with workers=1.
    cfg.write_text(
        base
        + "estimate.a.surfaces = wall0\nestimate.b.surfaces = wall1\n"
        + "estimate.alias.surfaces = wall0\n"
    )
    size = native.fixed_bytes(54, 2, 63)
    devices = {}
    arrays = native.fixed_buffers(54, 2, 63)
    assert arrays == (7776, 1008, 3456)
    hello = f"FWH2 cuda 0 {2 * size} 1\n".encode()
    for _ in range(2):
        native.reserve_window(hello, {}, devices, arrays)
    native.reserve_window(hello, {"CUDA_VISIBLE_DEVICES": "1"}, devices, arrays)
    native.reserve_window(f"FWH2 cuda 1 {size} 1\n".encode(), {}, devices, arrays)
    assert native.reserve_window(b"FWH2 cpu\n", {}, devices, arrays) == "cpu"
    assert native.reserve_window(b"FWH2 managed\n", {}, devices, arrays) == "cuda"
    for old in (
        b"FWH1 cpu\n",
        b"FWH1 cuda\n",
        b"FWH1 cuda 0 100 1\n",
        b"FWH2 cuda 0 100\n",
    ):
        with np.testing.assert_raises_regex(ValueError, "FWH2 required"):
            native.reserve_window(old, {}, devices, arrays)
    assert sorted(devices.values()) == [size, size, 2 * size]
    # A worker with 256-byte alignment reserves 31, 4 and 14 blocks.
    aligned = (31 + 4 + 14) * 256
    devices = {}
    reply = f"FWH2 cuda 0 {2 * aligned} 256\n".encode()
    for _ in range(2):
        native.reserve_window(reply, {}, devices, arrays)
    assert list(devices.values()) == [2 * aligned]
    with np.testing.assert_raises_regex(ValueError, "alignment"):
        native.reserve_window(b"FWH2 cuda 0 100000 0\n", {}, {}, arrays)

    # A tiny worker can exercise the real pipe and child cleanup before
    # any payload is sent, without reserving any GPU or large array.
    launch = subprocess.Popen

    def worker(cmd, **options):
        assert cmd[0] == str(executable.resolve())
        assert options["env"]["EXAFLOW_FWH_WINDOW_V2"] == "window=7776,1008,3456"
        script = (
            f"import sys\nprint('FWH2 cuda 0 {total - 1}{suffix}', flush=True)\n"
            "sys.stdin.buffer.read(1)"
        )
        child = launch([sys.executable, "-B", "-c", script], **options)
        processes.append(child)
        return child

    target = cfg.parent / "shared.csv"
    pair = acoustic.InputPair()
    with patch.object(subprocess, "Popen", side_effect=AssertionError):
        planned = job.plan(cfg, pair, 2 << 30, amrex=executable)
        acoustic.check_config(planned, pair)
    assert pair.record["memory_terms"]["native_arrays"] == 2 * size
    assert pair.record["memory_terms"]["native_runtime"] == 2 * 641 * 2**20
    for total, suffix in ((2 * size, " 1"), (2 * aligned, " 256")):
        processes = []
        with (
            patch.object(
                native,
                "subprocess",
                SimpleNamespace(Popen=worker, PIPE=subprocess.PIPE),
            ),
            np.testing.assert_raises_regex(MemoryError, f"device 0 require {total}"),
        ):
            acoustic.publish(cfg, target, limit=2 << 30, amrex=executable)
        assert len(processes) == 2 and all(p.returncode is not None for p in processes)
        assert not target.exists() and not job.report_path(target).exists()
        assert not list(cfg.parent.glob(".fwh-*"))
    print("PASS native resident window capacity and cleanup")


def check(root, executable):
    box = root / "permeable"
    box.mkdir()
    velocity = 0.2 * check_p6.C
    check_p6.make(box, 6, 32, np.array([velocity, 0, 0]))
    (box / "mic.csv").write_text("id,x,y,z\ndown,5,0,0\nup,-5,0,0\nside,0,5,0\n")
    cfg = box / "job.inputs"
    cfg.write_text(
        "input.file = fwh.xdmf\nobserver.file = mic.csv\nestimate.surfaces = box\n"
        f"reference.velocity = {velocity} 0 0\ntime.order = 4\nfrequency.bins = 4 8\n"
    )
    compare(cfg, executable)
    run(cfg, box / "failed.csv", "/bin/false", fail=True)

    walls = root / "solid"
    walls.mkdir()
    cfg, base, _ = fixture(walls)
    (walls / "mic.csv").write_text("id,x,y,z\nA,6,1,0\nB,-5,2,1\n")
    check_resident_windows(cfg, base, executable)
    cfg.write_text(base + "estimate.walls.surfaces = wall0 wall1\ntime.order = 2\n")
    check_capacity(cfg, executable)
    compare(cfg, executable)

    rotor = root / "rotating"
    rotor.mkdir()
    check_dual.make(rotor, 6, 64)
    (rotor / "mic.csv").write_text("id,x,y,z\nA,6,3,1\nB,-4,2,-1\n")
    cfg = rotor / "job.inputs"
    cfg.write_text(
        "input.file = fwh.xdmf\nobserver.file = mic.csv\n"
        "estimate.surfaces = fore aft\nestimate.pair.surfaces = fore aft\n"
        "reference.velocity = 0.01 0.02 0\ntime.order = 4\n"
    )
    compare(cfg, executable, joint=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    if not args.executable.is_absolute():
        parser.error("provide an absolute path to the AMReX executable")
    with TemporaryDirectory() as tmp:
        check(Path(tmp), args.executable)
