"""Compare GPU intermediate and spin factors after remapping an EB2 archive."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import tempfile

from wall_guard_package import ROOT, run


def serve(folder, rank, fixture):
    # Test-only FIFOs, scoped to a private temporary directory.
    import numpy as np

    with (folder / f"request.{rank}").open("rb") as source:
        n, m, count = struct.unpack("=QQQ", source.read(24))
        facets = list(struct.iter_unpack("=3i", source.read(count * 12)))
        columns = list(struct.iter_unpack("=4i", source.read(n * 16)))
        cells = list(struct.iter_unpack("=3i", source.read(m * 12)))
    with (folder / f"reference.{rank}").open("wb") as out:

        def send(values):
            out.write(np.asarray(values, dtype="=f8").tobytes())

        send(fixture["post"])
        send([fixture["rhs"][cell] for cell in facets])
        send([fixture["changes"][key[:3], key[3]] for key in columns])
        for name in ("volumes", "base", "expected"):
            send([fixture[name][cell] for cell in cells])


def compare(cpu, gpu, shape, folder, sampling=False, uniform=False):
    case = ROOT / "Examples" / shape
    for file in ("body.stl", "layout.txt"):
        (folder / file).write_bytes((case / file).read_bytes())
    (folder / "pre.inputs").write_text(
        (case / "preprocess.inputs").read_text()
        + f"\nsurface.eb_wall_guard = 1\nsurface.eb_wall_sampling={int(sampling)}\n"
    )
    run(folder, cpu, 2, "lbm3d_preprocess", "--config", "pre.inputs")
    binary = gpu / "lbm3d_wall_return_guard_contract"
    answer = {
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "runs": {},
    }
    previous = None
    fixture = {}
    digest = None
    if uniform:
        from wall_response_audit import audit

        answer["reference"] = audit(folder / "package", fixture)
        for rank in range(4):
            for name in ("request", "reference"):
                os.mkfifo(folder / f"{name}.{rank}", 0o600)
    for count, devices in ((1, "0"), (2, "0,2"), (4, "0,1,2,3")):
        workers = []
        if uniform:
            for rank in range(count):
                worker = threading.Thread(
                    target=serve, args=(folder, rank, fixture), daemon=True
                )
                worker.start()
                workers.append(worker)
        proc = subprocess.run(
            [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(count),
                "python3",
                str(ROOT / "Benchmarks" / "TGV3D" / "rank_gpu.py"),
                str(binary),
                "package.path=package",
                "amrex.the_arena_init_size=0",
                *(["test.wall_uniform=1"] if uniform else []),
            ],
            cwd=folder,
            env=dict(os.environ, LBM_GPU_MAP=devices),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout[-1600:] + proc.stderr[-1200:])
        if uniform:
            for worker in workers:
                worker.join(timeout=3)
                if worker.is_alive():
                    raise RuntimeError("No reply from GPU test hook")
            ((direction_error, peak_bytes, all_bytes, remote, op_us),) = re.findall(
                r"wall_operator error=([\d.eE+-]+) max_bytes=(\d+) total_bytes=(\d+) remote=(\d+) us=([\d.eE+-]+)",
                proc.stdout,
            )
            if (int(remote) > 0) != (count > 1):
                raise AssertionError((count, remote))
            answer.setdefault("operator", {})[count] = dict(
                direction_error=float(direction_error),
                max_bytes=int(peak_bytes),
                total_bytes=int(all_bytes),
                remote_scalars=int(remote),
                us=float(op_us),
            )
            ((error, minimum, checksum),) = re.findall(
                r"wall_uniform error=([\d.eE+-]+) min=([\d.eE+-]+) digest=(\d+)",
                proc.stdout,
            )
            if digest is not None and checksum != digest:
                raise AssertionError("corrected masses changed across ranks")
            digest = checksum
            answer.setdefault("uniform", {})[count] = dict(
                max_error=float(error), minimum=float(minimum), digest=digest
            )
        rows = [
            dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
            for line in proc.stdout.splitlines()
            if line.startswith("return_guard ")
        ]
        if (
            [r["trial"] for r in rows] != [0, 1, 2, 0]
            or any((row["corrected"] != 0) != sampling for row in rows)
            or rows[0] != rows[-1]
            or (previous is not None and previous != rows)
        ):
            raise AssertionError((previous, rows))
        previous = rows
        ((peak, total),) = re.findall(
            r"guard_memory max_bytes=(\d+) total_bytes=(\d+)", proc.stdout
        )
        (us,) = re.findall(r"guard_timing steps=50 us=([\d.eE+-]+)", proc.stdout)
        if not (0 < int(peak) <= int(total) and float(us) > 0):
            raise AssertionError(proc.stdout)
        answer["runs"][count] = dict(
            max_bytes=int(peak), total_bytes=int(total), us=float(us), devices=devices
        )
    answer["checks"] = previous
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--wall-sampling", action="store_true")
    parser.add_argument("--uniform-response", action="store_true")
    args = parser.parse_args()
    result = {}
    for geometry in ("NonconvexSTL", "FixedSTL"):
        with tempfile.TemporaryDirectory(prefix="guard-gpu-") as temp:
            result[geometry] = compare(
                args.cpu.resolve(),
                args.gpu.resolve(),
                geometry,
                Path(temp),
                args.wall_sampling or args.uniform_response,
                args.uniform_response,
            )
    print(json.dumps(result, indent=2))
