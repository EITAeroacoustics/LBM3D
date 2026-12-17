"""Small controlled partition and MPIO sweep. No extra field output."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np

from check_rebind import check, group, invoke, prepare_case


def run(work, solver, weighted, batch, volume):
    config = """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 48
fwh.output_directory = result
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
    if weighted:
        config += "run.mapping = weighted_knapsack\n"
    (work / "case").write_text(
        config
        + group(
            "g",
            "shell extra tiny",
            2,
            start_step=0,
            batch_frames=batch,
            frames_per_file=volume,
        )
    )
    start = perf_counter()
    log = invoke(work, 2, solver, "--config", "case")
    elapsed = perf_counter() - start

    def rows(key):
        return [
            dict(kv.split("=", 1) for kv in line.split()[1:])
            for line in log.splitlines()
            if line.startswith(key + " ")
        ]

    (plan,) = rows("FWH_PLAN")
    (times,) = rows("FWH_TIME")
    parts = rows("FWH_PART")
    check(sum(int(part["frames"]) for part in parts) == 25, parts)
    path = work / "result/g"
    order = []
    with h5py.File(path / "geometry.h5") as f:
        for name in ("shell", "extra", "tiny"):
            face = f["surfaces/" + name]
            order.extend(
                int(face.attrs["first_surfel"]) + np.argsort(face["surfel_id"][:])
            )
    digest = hashlib.sha256()
    for file in sorted(path.glob("samples_*.h5")):
        with h5py.File(file) as f:
            digest.update(f["samples"][:][:, order, :].tobytes())
    result = dict(
        wall_s=elapsed,
        plan=plan,
        times=times,
        parts=len(parts),
        batches=sum(int(x["batches"]) for x in parts),
        modes=sorted(set(x["fields_modes"] for x in parts)),
        causes=sorted(set(x["fields_cause"] for x in parts)),
        digest=digest.hexdigest(),
    )
    for metric in (
        "max_write_s",
        "max_store_s",
        "max_seal_s",
        "max_copy_s",
        "max_prepare_s",
        "max_select_digest_s",
    ):
        result[metric] = sum(float(x[metric]) for x in parts)
    shutil.rmtree(work / "result")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    exe = args.runtime.resolve() / "bin"
    cases = [(True, 2, 3), (True, 2, 64), (True, 8, 64), (False, 8, 64)]
    data = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare_case(folder, exe / "lbm3d_preprocess")
        for repeat in range(3):
            for case in cases[repeat:] + cases[:repeat]:
                record = run(folder, exe / "lbm3d", *case)
                data.setdefault("_".join(map(str, case)), []).append(record)
                print(
                    case,
                    record["plan"]["max_rows"],
                    record["max_store_s"],
                    record["max_seal_s"],
                    flush=True,
                )
    check(
        len({row["digest"] for runs in data.values() for row in runs}) == 1,
        "sample mismatch",
    )
    args.output.write_text(json.dumps(data, indent=2) + "\n")
