"""Compare the optional AMReX executable against the standalone FW-H CLI."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import check_dual
import check_p6
from check_p6_shared import fixture

ROOT = Path(__file__).resolve().parents[2]


def run(cfg, output, executable=None, *, fail=False):
    cmd = [sys.executable, "-B", "-m", "Postprocess.FWH.acoustic"]
    if executable:
        cmd.extend(["--amrex", executable])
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
    cfg.write_text(base + "estimate.walls.surfaces = wall0 wall1\ntime.order = 2\n")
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
