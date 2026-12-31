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
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

from check_p6 import box, write_h5, xdmf
from Postprocess.FWH import acoustic, replay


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


def check_row_blocks():
    # One full verification batch and a short tail. Include signed zero.
    data = np.arange(65539 * 5, dtype="<f8").reshape(-1, 5)
    data[-1, 2] = -0.0
    key = "/Surfaces/wall/Fields/00000000"
    reference = replay.rows(key, data)
    columns = [data[:, 0].copy(), data[:, 1:4].copy(), data[:, 4].copy()]
    assert replay.rows(key, *columns) == reference
    columns[-1][-1] += 1
    assert replay.rows(key, *columns) != reference


def check_geometry_search():
    # Disjoint shells straddle a gap inside the common bounding box.
    # Their 4704 triangles also exercise the final partial batch.
    mesh, _ = box(14)
    points = np.array(mesh["vertices"])
    faces = np.array([e["vertices"] for e in mesh["elements"]])
    quads = np.concatenate((faces, faces + len(points)))
    g = dict(
        coordinates=np.concatenate((points - [3, 0, 0], points + [3, 0, 0])),
        connectivity=np.column_stack((np.tile([3, 4], (len(quads), 1)), quads)),
    )
    wall = dict(attributes=dict(region_id="r", surface_type="solid"), geometry=g)
    first = SimpleNamespace(
        metadata={"sound_speed": 1.0},
        motions={"r": {"motion_type": "fixed"}},
        surfaces={"a": wall, "b": wall},
        time=0.0,
    )
    obs = dict(gap=np.zeros(3), edge=np.array([5, 2, 0]), vertex=np.array([5, 2, 2]))
    record = {"observers": {key: {} for key in obs}}
    acoustic.observer_distances(first, ["b", "a"], obs, record)
    for key, distance in zip(obs, [2, np.sqrt(2), np.sqrt(3)], strict=True):
        result = record["observers"][key]
        assert result["nearest_surface"] == "b"
        np.testing.assert_allclose(result["first_frame_distance"], distance, rtol=1e-14)
    obs["gap2"] = np.array([1, 0, 0])
    checked = set()
    with patch.object(acoustic, "fan_indices", wraps=acoustic.fan_indices) as fans:
        for group in (["a"], ["a", "b"]):
            acoustic.check_geometry(
                first, group, obs, np.zeros(3), np.array([]), checked=checked
            )
        assert fans.call_count == 2
    for x in ([3, 0, 0], [2, 0, 0], [2, 1, 1]):
        with np.testing.assert_raises(ValueError):
            acoustic.outside(np.array(x), g)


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
    # A complete set of fixed walls still needs independent reception windows.
    cfg.write_text(
        cfg.read_text() + "estimate.all.surfaces = wall0 wall1 wall2 wall3\n"
    )
    pair = acoustic.InputPair()
    options = acoustic.job.plan(cfg, pair, 1 << 30, workers=4)
    assert not pair.record["window_groups"]
    acoustic.check_config(options, pair)
    groups = pair.record["window_groups"]
    assert not pair.record["joint_window"] and len(set(groups.values())) == 5
    assert groups["wall0"] == groups["repeat"]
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


def measure(cfg, workers):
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
    acoustic.publish(cfg, out, workers=workers)
    wall = perf_counter() - start
    peak = next(
        int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    assert scans == [128], scans
    record = json.loads(Path(str(out) + ".json").read_text())
    print(
        json.dumps(
            dict(
                workers=workers,
                elapsed=wall,
                scans=scans,
                rss_kib=peak,
                sha=hashlib.sha256(out.read_bytes()).hexdigest(),
                csv_bytes=out.stat().st_size,
                perf=record.get("performance"),
            )
        )
    )


def benchmark(path):
    cfg, _, _ = fixture(path, 6, 128)
    print(json.dumps({k: (path / k).stat().st_size for k in ("fwh.h5", "fwh.xdmf")}))
    runs = []
    for repeat in range(2):
        for workers in (
            [1, 2, 4] if not repeat else [4, 2, 1]
        ):
            cmd = [
                sys.executable,
                "-B",
                "-c",
                """from pathlib import Path
from Postprocess.FWH import acoustic
from check_p6_shared import measure
measure(Path(%r),%d)"""
                % (str(cfg), workers),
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
                cwd=Path(__file__).resolve().parents[2],
                env=env,
                timeout=90,
            )
            row = json.loads(raw)
            print(raw.strip(), flush=True)
            runs.append(row)
            for suffix in ("", ".json"):
                (path / ("bench.csv" + suffix)).unlink()
    assert len({r["sha"] for r in runs}) == 1
    assert all(r["perf"]["decoded_frames"] == 128 for r in runs)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    with TemporaryDirectory() as folder:
        if args.benchmark:
            benchmark(Path(folder))
        else:
            check_row_blocks()
            check_geometry_search()
            compare(Path(folder))
            mixed_estimates(Path(folder))
