"""Check mature W2.2 states and replay four steps in isolated directories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def verify_state(data, folder, state, h):
    if h == 35:
        entries = data / "paired_20261217/extension.sha256"
        hashes = dict(line.split()[::-1] for line in entries.read_text().splitlines())
        for name in ("Header", "Complete", "AA_0/State.h5"):
            path = state / name
            assert file_hash(path) == hashes[str(path.relative_to(folder))]
    else:
        original = json.loads((data / "long_20261217/h170_state.json").read_text())
        hsh = sha256()
        header = (state / "Header").read_text().splitlines()
        assert (state / "Complete").is_file()
        assert header[0] == "LBM3D_RESTART_HDF5_2 2040000 1 mpio"
        assert header[1] == original["identity"]
        with h5py.File(state / "AA_0/State.h5") as af:
            aa = af["AA"]
            assert aa.nbytes == original["bytes"] and aa.dtype == np.dtype("<f4")
            total = 0
            for i, row in enumerate(af["Index"][:].reshape(-1, 6), 1):
                order, _, pos, length, *_ = map(int, row)
                assert order == i and pos % 4 == length % 76 == 0 and length > 0
                payload = aa[pos // 4 : (pos + length) // 4]
                assert payload.nbytes == length
                total += length
                hsh.update(payload.tobytes())
            assert total == aa.nbytes and hsh.hexdigest() == original["sha256"]


def check(args):
    data = args.release / "source/Benchmarks/ChannelWMLES"
    sys.path.insert(0, str(data))
    from channel_production import reduce_planes, sampled_state, fields, Reference
    from channel_high_re_repeat import DNS
    from channel_face_budget import faces

    api = runpy.run_path(str(args.release / "runtime/check.py"))
    reference = args.original or args.release / "runtime/bin/exaflow"
    if args.original:
        assert (
            file_hash(reference)
            == (data / "long_20261217/frozen.sha256").read_text().split()[0]
        )
    for group, h, start in (
        ("h48", 48, 2040000),
        ("long", 35, 2450000),
        ("reverse", 35, 2450000),
    ):
        root = args.history if h == 48 else args.history / group
        state = root / (f"h48_{start}" if h == 48 else f"state_{start}")
        verify_state(data, args.history, state, h)
        archive = data / (
            "long_20261217/h170.npz" if h == 48 else f"paired_20261217/{group}/t280.npz"
        )
        with np.load(archive) as raw:
            terminal = raw["planes"][-1]
        cfg = (
            args.solver.parents[1] / f"share/exaflow/ChannelWMLES/W22/h{h}-run.inputs"
        ).read_text()
        stop = start + 4
        cfg = cfg.replace("run.max_steps = 4", f"run.max_steps = {stop}")
        cfg += f"restart.path = {state}\nlog.metrics_interval_steps = 1\ncheckpoint.prefix = after\ncheckpoint.hdf5_driver = mpio\n"
        ref = Reference() if h == 48 else DNS
        results = []
        observations = []
        # Repeat the H48 candidate to quantify run-to-run FP64 reduction noise.
        binaries = [reference, args.solver]
        if h == 48:
            binaries.append(args.solver)
        for binary in binaries:
            with TemporaryDirectory() as tmp:
                work = Path(tmp)
                (work / "channel").symlink_to((root / "channel").resolve(strict=True))
                log = api["run"](work, binary, cfg)
                path = work / "run.log"
                path.write_text(log)
                metrics = [
                    fields(s) for s in log.splitlines() if s.startswith("LBM_METRICS ")
                ]
                assert [int(row["step"]) for row in metrics][-4:] == list(
                    range(start + 1, stop + 1)
                )
                ma = max(sampled_state(row, h, domain=ref.domain)[0] for row in metrics)
                layer, means, walls, q = reduce_planes(
                    [path], start, stop, 1, 4, reference=ref
                )
                assert layer == (7 if h == 48 else 4)
                np.testing.assert_allclose(q[0], terminal, rtol=0, atol=1e-12)
                balance = max(
                    faces(b - a, wall, 1)[1] / 2
                    for a, b, wall in zip(q[:-1], q[1:], walls, strict=True)
                )
                tags = (
                    "PLANAR_PROFILE ",
                    "PLANAR_WALL_TARGET ",
                    "PLANAR_WALL_ACTUAL ",
                    "PLANAR_WALL_UNITS ",
                )
                rows = [s for s in log.splitlines() if s.startswith(tags)]
                assert [sum(s.startswith(tag) for s in rows) for tag in tags] == [
                    5 * 2 * h,
                    4,
                    4,
                    4,
                ]
                observations.append(
                    {
                        tag: [fields(line) for line in rows if line.startswith(tag)]
                        for tag in tags
                    }
                )
                results.append(
                    dict(
                        AA=api["digest"](work / f"after_{stop}"),
                        rows=len(rows),
                        max_ma=ma,
                        max_balance=balance,
                        endpoint=float(np.max(np.abs(q[0] - terminal))),
                    )
                )
        for key in ("AA", "rows", "max_ma"):
            assert all(item[key] == results[0][key] for item in results), results
        summary = results[1].copy()
        for i in range(1, len(observations)):
            errors = {}
            for tag in tags:
                peak = 0.0
                for left, right in zip(
                    observations[i - 1][tag], observations[i][tag], strict=True
                ):
                    assert left.keys() == right.keys()
                    for key in left:
                        a, b = float(left[key]), float(right[key])
                        assert np.isfinite(a) and np.isfinite(b)
                        if tag == "PLANAR_PROFILE ":
                            # Plane sums use unordered FP64 GPU atomic additions.
                            assert abs(a - b) <= 1e-12, (group, key, a, b)
                        else:
                            assert left[key] == right[key], (group, key, a, b)
                        peak = max(peak, abs(a - b))
                errors[tag.strip()] = peak
            summary["repeat" if i > 1 else "reference"] = errors
        print(group, json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "history", "solver"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--original", type=Path, help="Optional original signed C executable"
    )
    if not __debug__:
        parser.error("enable assertions")
    check(parser.parse_args())
