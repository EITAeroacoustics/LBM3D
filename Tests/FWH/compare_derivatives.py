"""Compare receiver amplitudes at several strides of one F6 monopole record."""

from observer_csv import write_observers
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import check


def decimate(source, root, stride):
    # Test-only, one synthetic volume per stride. Preserve the absolute
    # solver steps and sample values, without evolving a different flow.
    directory = root / "wave"
    directory.mkdir(parents=True)
    shutil.copyfile(source / "wave/geometry.h5", directory / "geometry.h5")
    with h5py.File(directory / "geometry.h5", "r+") as file:
        check(
            file.attrs["interval_steps"] == 1 and file.attrs["start_step"] == 0,
            "expected F6 clock",
        )
        file.attrs.modify("interval_steps", stride)
    volumes = sorted((source / "wave").glob("samples_*.h5"))
    count = 0
    with h5py.File(directory / "samples_000000.h5", "x") as output:
        for path in volumes:
            with h5py.File(path) as volume:
                if not count:
                    for key in volume.attrs:
                        output.attrs.create(
                            key, volume.attrs[key], dtype=volume.attrs.get_id(key).dtype
                        )
                    ds = volume["samples"]
                    target = output.create_dataset(
                        "samples",
                        shape=(0, *ds.shape[1:]),
                        maxshape=ds.maxshape,
                        chunks=ds.chunks,
                        dtype=ds.dtype,
                    )
                select = volume["level_step"][:] % stride == 0
                rows = int(select.sum())
                target.resize(count + rows, axis=0)
                target[count : count + rows] = volume["samples"][:][select]
                count += rows
        output.attrs.modify("frame_count", count)
        steps = np.arange(count, dtype=np.int64) * stride
        output["level_step"] = steps
        output["time"] = steps.astype(float)
    fields = dict(
        line.split(" = ", 1) for line in (source / "Complete").read_text().splitlines()
    )
    check(
        fields["wave.frame_count"] == "160" and fields["stop_coarse_step"] == "159",
        "expected F6 series",
    )
    fields.update(
        {
            "wave.frame_count": count,
            "wave.part_count": 1,
            "wave.last_step": int(steps[-1]),
        }
    )
    (root / "Complete").write_text(
        "".join(f"{key} = {value}\n" for key, value in fields.items())
    )


def compare(program, source):
    results = []
    for stride in (1, 2, 3, 4):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            decimate(source, root / "fixture", stride)
            write_observers(root, "64 16 16 16 80 16")
            for scheme in ("central2", "central4"):
                text = f"""post.module = eitfwh
input.directory = fixture
input.group = wave
observer.file = observers.csv
eitfwh.derivative = {scheme}
output.file = {scheme}.h5
"""
                (root / "post.inputs").write_text(text)
                subprocess.run(
                    ["mpirun", "-np", "1", program, "--config", "post.inputs"],
                    cwd=root,
                    timeout=60,
                    check=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                )
            with (
                h5py.File(root / "central2.h5") as second,
                h5py.File(root / "central4.h5") as fourth,
            ):
                for face in fourth:
                    for observer in fourth[face]:
                        key = f"{face}/{observer}"
                        group = fourth[key]
                        times = group["time"][:]
                        check(
                            np.allclose(
                                second[key]["time"][1:-1], times, rtol=0, atol=1.0e-12
                            ),
                            "common window",
                        )
                        radius = np.linalg.norm(group.attrs["position"] - 16.0)
                        phase = 2 * np.pi / 16 * (radius - times / np.sqrt(3))
                        row = dict(
                            interval=stride,
                            points_per_cycle=16 * np.sqrt(3) / stride,
                            signal=key,
                            common_frames=len(times),
                        )
                        for method, pressure in [
                            ("central2", second[key]["p_total"][1:-1]),
                            ("central4", group["p_total"][:]),
                        ]:
                            scaled = pressure * radius / 1.0e-5
                            cosine, sine = np.linalg.lstsq(
                                np.column_stack((np.cos(phase), np.sin(phase))),
                                scaled,
                                rcond=None,
                            )[0]
                            row[method] = dict(
                                gain=np.hypot(cosine, sine),
                                phase_deg=np.degrees(np.arctan2(-sine, cosine)),
                                rms=np.sqrt(np.mean((scaled - np.cos(phase)) ** 2)),
                            )
                        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("post", "source", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    results = compare(args.post.resolve(), args.source)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
