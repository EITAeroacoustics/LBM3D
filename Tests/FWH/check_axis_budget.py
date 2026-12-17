"""Small sealed cube with streamed time axes and no GPU dependency."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_restart import Series
from check_v1 import attributes
from read_fwh import anchor, fingerprint, mix, rows_digest


def archive(work, count, materialize):
    folder = work / "data/g"
    folder.mkdir(parents=True, exist_ok=True)
    common = dict(
        layout_version=2,
        run_id="test",
        geometry_id="cube",
        layout_id="rows",
        level=0,
        components="rho ux uy uz",
    )
    path = folder / "geometry.h5"
    with h5py.File(path, "w") as f:
        attributes(
            f,
            **common,
            format="LBM3D_FWH_GEOMETRY",
            units="dimensionless",
            frame="inertial",
            association="surfel_centroid",
            group_name="g",
            dt0=1.0,
            level_dt=1.0,
            start_step=0,
            interval_steps=1,
            end_step=count - 1,
            reference_density=1.0,
            reference_velocity=[0.0, 0.0, 0.0],
            sound_speed=3**-0.5,
            surface_names="cube",
            surfel_count=6,
            source="lbm3d",
            integrity_version=1,
        )
        face = f.create_group("surfaces/cube")
        lo = np.zeros(3)
        hi = np.ones(3)
        attributes(
            face,
            type="box",
            cut_scale="cell",
            first_surfel=0,
            surfel_count=6,
            cut_level=0,
            requested_lower=lo,
            actual_lower=lo,
            shift_lower=lo,
            requested_upper=hi,
            actual_upper=hi,
            shift_upper=lo,
        )
        xyz = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            dtype="<f8",
        )
        links = np.array(
            [
                [0, 4, 7, 3],
                [1, 2, 6, 5],
                [0, 1, 5, 4],
                [3, 7, 6, 2],
                [0, 3, 2, 1],
                [4, 5, 6, 7],
            ],
            dtype="<i8",
        )
        face["vertices"] = xyz
        face["vertex_id"] = np.arange(8, dtype="<i8")
        face["surfel_id"] = np.arange(6, dtype="<i8")
        face["offsets"] = 4 * np.arange(7, dtype="<i8")
        face["connectivity"] = links.ravel()
        face["patch_id"] = np.arange(6, dtype="u1")
        face["area"] = np.ones(6)
        face["cell"] = np.zeros((6, 3), dtype="<i8")
        face["level"] = np.zeros(6, dtype="<i4")
        face["centroid"] = xyz[links].mean(axis=1)
    steps = np.arange(count, dtype="<i8")
    times = steps.astype("<f8")
    axis = int(
        np.bitwise_xor.reduce(
            mix(mix(mix(steps.view("<u8")) ^ steps.view("<u8")) ^ times.view("<u8"))
        )
    )
    checksum = 0
    sample = folder / "samples_000000.h5"
    with h5py.File(sample, "w") as f:
        f["level_step"] = steps
        f["time"] = times
        data = f.create_dataset(
            "samples",
            (count, 6, 4),
            chunks=(1, 6, 4),
            maxshape=(None, 6, 4),
            dtype="<f8",
        )
        # Long structural cases allocate no sample chunks. Only the fully
        # materialized case is used for verification and integration.
        if materialize:
            values = np.zeros(data.shape)
            values[:, :, 0] = 1 + np.sin(times[:, None] * 0.01) * 0.001
            data[:] = values
            for i, row in enumerate(values):
                checksum ^= rows_digest(i, 0, row)
        words = f"{axis:016x}{checksum:016x}"
        seal = f"{fingerprint(words.encode(), mix(mix(anchor(path)) ^ count)):016x}"
        attributes(
            f,
            **common,
            format="LBM3D_FWH_SAMPLES",
            part_index=0,
            frame_count=count,
            integrity=words,
            prefix_seal=seal,
        )
    (folder.parent / "Complete").write_text(f"""format = LBM3D_FWH_COMPLETE_V3
run_id = test
group_names = g
stop_coarse_step = {count - 1}
g.geometry_id = cube
g.layout_id = rows
g.level = 0
g.part_count = 1
g.frame_count = {count}
g.first_step = 0
g.last_step = {count - 1}
g.seal = {seal}
""")
    return sample


def exercise(work, post):
    csv = work / "obs.csv"
    config = work / "post"

    def launch(mode, ranks, reason="", budget=2):
        config.write_text(f"""post.module = eitfwh
input.directory = data
observer.file = obs.csv
input.batch_frames = 32
resources.max_memory_mib_per_rank = {budget}
eitfwh.bins = 0
output.file = out.h5
""")
        result = subprocess.run(
            ["mpirun", "--bind-to", "none", "-np", str(ranks), post, mode, "post"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        log = result.stdout
        assert bool(result.returncode) == bool(reason) and reason in log, log[-1800:]
        assert not (work / "out.h5.partial").exists()
        if reason or mode != "--config":
            assert not (work / "out.h5").exists()
        return log

    for text in (
        "x" * (2**21 + 1),
        "id,x,y,z\n" + "".join(f"m{i},3,4,5\n" for i in range(12000)),
    ):
        csv.write_text(text)
        for mode in ("--check-config", "--config", "--verify"):
            launch(mode, 2, "CSV estimate_bytes=")
    # Same valid long CSV fits with a larger limit. Rank 1 has no axis row.
    archive(work, 1, True)
    log = launch("--verify", 2, budget=4)
    assert "observers=12000 " in log and "axis_bytes=16 " in log, log
    csv.write_text("id,x,y,z\nmic,3,4,5\n")
    for count in (65536, 150000):
        archive(work, count, False)
        log = launch("--check-config", 1)
        assert "axis_bytes=65536 " in log, log
        print(count, next(line for line in log.splitlines() if "EITFWH_MEMORY" in line))
    # Rank zero has one extra frame in the second collective round.
    sample = archive(work, 8193, True)
    Series(work / "data", "g").verify()
    results = []
    for ranks in (1, 2):
        for mode in ("--check-config", "--verify", "--config"):
            log = launch(mode, ranks)
            assert "axis_bytes=65536 " in log, log
        with h5py.File(work / "out.h5") as f:
            results.append(f["cube/0/p_total_real"][:])
        (work / "out.h5").unlink()
    np.testing.assert_allclose(*results, rtol=1e-11, atol=1e-14)
    with h5py.File(sample, "r+") as f:
        f["time"][4096] += 1
    launch("--verify", 2, "frame=4096")
    print("PASS CSV guards, sealed axes, short tail and corruption")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--post", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        exercise(Path(folder), args.post.resolve())
