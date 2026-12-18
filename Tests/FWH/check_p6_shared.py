"""Independent windows, shared replay and 1/2/4 CPU worker diagnostics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np

from check_p6 import box, write_h5, xdmf
from Postprocess.FWH import acoustic


def fixture(path, n=3, count=64, *, mixed=False):
    groups = {}
    fields = {}
    for k in range(4):
        name = f"wall{k}"
        mesh, points = box(n)
        mesh.update(
            body="" if mixed and k == 0 else name,
            vertices=(np.array(mesh["vertices"]) * (1 + 0.25 * k)).tolist(),
        )
        groups[name] = mesh
        fields[name] = points[:, 0] * 1e-6
    frames = []
    for i in range(count):
        values = {}
        for name, p in fields.items():
            q = p * np.cos(i * 2 * np.pi * 4 / count)
            values[name] = np.column_stack((1 + 3 * q, np.zeros((len(q), 3)), q))
        frames.append(dict(step=i + 1, time=0.25 * (i + 1), fields=values))
    with h5py.File(path / "fwh.h5", "w") as file:
        write_h5(file, dict(frames=frames, regions=dict(fixed={}), surfaces=groups))
        file["Metadata"].attrs.update(start_step=1, end_step=count, interval_steps=1)
        xdmf(file).write(path / "fwh.xdmf")
    (path / "mic.csv").write_text("id,x,y,z\nA,6,0,0\nB,0,6,0\n")
    base = f"reference.velocity = 0 0 0\ninput.file = {path}/fwh.xdmf\nobserver.file = {path}/mic.csv\nfrequency.bins = 4 8\n"
    cfg = path / "job"
    requests = [f"estimate.{name}.surfaces = {name}\n" for name in groups]
    cfg.write_text(base + "".join(requests))
    return cfg, base, requests


def compare(path):
    cfg, base, requests = fixture(path)
    expected = []
    for req in requests:
        single = path / "single"
        single.write_text(base + req)
        expected.append(list(acoustic.solve(single))[0])
    assert len(set(len(row[2][0]) for row in expected)) > 1
    cfg.write_text(
        cfg.read_text() + requests[0].replace("estimate.wall0", "estimate.repeat")
    )
    original = acoustic.read_frames
    counts = []

    def tracked(*args, **kwargs):
        counts.append(0)
        for frame in original(*args, **kwargs):
            counts[-1] += 1
            yield frame

    with patch.object(acoustic, "read_frames", tracked):
        result = list(acoustic.solve(cfg))
    assert counts == [64] and len(result) == 5
    for got, ref in zip(result, expected + [expected[0]]):
        assert got[1] == ref[1]
        for a, b in zip(got[2], ref[2], strict=True):
            np.testing.assert_array_equal(a, b)
    assert result[-1][0] == "repeat"
    files = []
    for workers in (1, 2, 4):
        out = path / f"out{workers}.csv"
        acoustic.publish(cfg, out, workers=workers)
        data = json.loads(Path(str(out) + ".json").read_text())
        perf = data["performance"]
        assert perf["workers"] == workers and perf["decoded_frames"] == 64
        files.append(out.read_bytes())
    assert files[0] == files[1] == files[2]
    print("PASS one scan, duplicate labels, distinct windows, exact worker output")


def mixed_estimates(path):
    cfg, base, requests = fixture(path, n=1, count=32, mixed=True)
    pair = acoustic.InputPair()
    acoustic.job.plan(cfg, pair, 1 << 30)
    assert pair.record["surface_types"]["wall0"] == "permeable"
    cfg.write_text(base + "estimate.surfaces = wall0 wall1 wall2 wall3\n")
    short = acoustic.InputPair()
    acoustic.job.plan(cfg, short, 1 << 30)
    assert list(short.record["estimates"].items()) == list(
        pair.record["estimates"].items()
    )
    cfg.write_text(base + "estimate.bad.surfaces = wall0 wall1\n")
    with patch.object(acoustic, "read_frames", side_effect=AssertionError):
        try:
            acoustic.job.plan(cfg, acoustic.InputPair(), 1 << 30)
        except ValueError as exc:
            assert "one envelope" in str(exc) and "estimate.bad" in str(exc)
        else:
            raise AssertionError("mixed group accepted")
    print("PASS separate envelope and walls accepted, mixed group rejected at estimate")


def measure(cfg, workers, baseline):
    out = cfg.parent / "bench.csv"
    scans = []
    original = acoustic.read_frames

    def tracked(*a, **kw):
        scans.append(0)
        for row in original(*a, **kw):
            scans[-1] += 1
            yield row

    acoustic.read_frames = tracked
    start = perf_counter()
    if baseline:
        acoustic.publish(cfg, out)
    else:
        acoustic.publish(cfg, out, workers=workers)
    wall = perf_counter() - start
    peak = next(
        int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    assert scans == [128] * (4 if baseline else 1), scans
    record = json.loads(Path(str(out) + ".json").read_text())
    print(
        json.dumps(
            dict(
                workers=workers,
                baseline=baseline,
                elapsed=wall,
                scans=scans,
                rss_kib=peak,
                sha=hashlib.sha256(out.read_bytes()).hexdigest(),
                csv_bytes=out.stat().st_size,
                perf=record.get("performance"),
            )
        )
    )


def benchmark(path, baseline):
    cfg, _, _ = fixture(path, 6, 128)
    legacy = path / "baseline.inputs"
    if baseline:
        # Pre-I0 baseline assumes the same still medium by default.
        legacy.write_text(cfg.read_text().replace("reference.velocity = 0 0 0\n", ""))
    print(json.dumps({k: (path / k).stat().st_size for k in ("fwh.h5", "fwh.xdmf")}))
    runs = []
    for repeat in range(2):
        for workers in ([0] if baseline else []) + (
            [1, 2, 4] if not repeat else [4, 2, 1]
        ):
            cmd = [
                sys.executable,
                "-B",
                "-c",
                """from pathlib import Path
from Postprocess.FWH import acoustic
from check_p6_shared import measure
measure(Path(%r),%d,%r)"""
                % (str(cfg if workers else legacy), workers or 1, workers == 0),
            ]
            env = dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONPATH=str(Path(__file__).parent.resolve())
                + os.pathsep
                + os.environ.get("PYTHONPATH", ""),
            )
            raw = subprocess.check_output(
                cmd,
                text=True,
                cwd=baseline if not workers else Path(__file__).resolve().parents[2],
                env=env,
                timeout=90,
            )
            row = json.loads(raw)
            print(raw.strip(), flush=True)
            runs.append(row)
            for suffix in ("", ".json"):
                (path / ("bench.csv" + suffix)).unlink()
    assert len({r["sha"] for r in runs}) == 1
    assert all(r["perf"]["decoded_frames"] == 128 for r in runs if not r["baseline"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--baseline", type=Path)
    args = ap.parse_args()
    with TemporaryDirectory() as folder:
        if args.benchmark:
            benchmark(Path(folder), args.baseline)
        else:
            compare(Path(folder))
            mixed_estimates(Path(folder))
