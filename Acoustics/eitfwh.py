"""EITFWH static-surface 3D time-domain bridge for LBM3D HDF5 V1."""

import argparse
import ctypes
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

if not (Path(__file__).parent / "read_fwh.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools"))
from read_fwh import Series, require


def kernel(path):
    integrate = ctypes.CDLL(str(path.resolve())).Integrate
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    integrate.argtypes = [ctypes.c_size_t] * 4 + [ctypes.c_double] * 3 + [array] * 6
    integrate.restype = ctypes.c_int
    return integrate


def geometry(face):
    offsets = face["offsets"][:]
    centers = face["centroid"][:]
    points = face["vertices"][:][face["connectivity"][:]]
    points -= np.repeat(centers, np.diff(offsets), axis=0)
    following = np.roll(points, -1, axis=0)
    following[offsets[1:] - 1] = points[offsets[:-1]]
    vector = np.add.reduceat(np.cross(points, following), offsets[:-1], axis=0)
    length = np.linalg.norm(vector, axis=1)
    require((length > 0).all(), "degenerate polygon")
    return np.column_stack((centers, vector / length[:, None], face["area"][:]))


def integrate_surface(args, series, name, integrate, output):
    with h5py.File(series.path / "geometry.h5") as file:
        mesh = geometry(file["surfaces"][name])
        sound = float(file.attrs["sound_speed"])
    count = series.total
    dt = series.interval * series.dt
    first_time = series.sequence * series.dt
    observers = np.asarray(args.observer, dtype=np.float64)
    limits = np.empty((len(observers), 2))
    starts = []
    empty = np.empty(0)

    def run(index, offset, samples, result):
        error = integrate(
            len(mesh),
            len(samples),
            offset,
            count,
            dt,
            sound,
            series.density,
            series.velocity,
            observers[index],
            mesh,
            samples,
            limits[index],
            result,
        )
        require(
            error == 0,
            f"{name} observer {index}: invalid Mach, distance, delay or allocation ({error})",
        )

    for i in range(len(observers)):
        run(i, 0, empty, empty)
        low, high = limits[i]
        start = 2 + int(np.ceil((high - low) / dt))
        require(
            start < count - 2,
            f"{name} observer {i}: need {start + 3} frames, got {count}",
        )
        starts.append(start)
        print(
            f"{name} observer {i}: {count - start - 2} valid frames [{first_time + low + start * dt:.10g}, {first_time + low + (count - 3) * dt:.10g}]"
        )
    if output is None:
        return
    # Each new source frame contributes exactly once. Keep the last four
    # samples across H5 parts, batch boundaries and authorized restarts.
    pressure = np.zeros((len(observers), count, 2))
    batch = np.empty((min(count, args.batch + 4), len(mesh), 4))
    used = offset = 0
    for index, (step, time, values) in enumerate(series.frames(name)):
        require(
            step == series.sequence + index * series.interval
            and time == step * series.dt,
            "clock mismatch",
        )
        batch[used] = values
        used += 1
        if used == len(batch) or index + 1 == count:
            for i in range(len(observers)):
                run(i, offset, batch[:used], pressure[i])
            offset += used - 4
            batch[:4] = batch[used - 4 : used].copy()
            used = 4
    require(
        offset + 4 == count and np.isfinite(pressure).all(),
        "incomplete or nonfinite signal",
    )
    surface = output.create_group(name)
    surface.attrs["panels"] = len(mesh)
    for i, start in enumerate(starts):
        # Each receiver has its own earliest arrival, hence its own time axis.
        receiver = surface.create_group(str(i))
        receiver.attrs["position"] = observers[i]
        receiver.attrs["delay_range"] = limits[i]
        receiver.attrs["first_valid_index"] = start
        receiver["time"] = first_time + limits[i, 0] + np.arange(start, count - 2) * dt
        receiver["p_thickness"] = pressure[i, start:-2, 0]
        receiver["p_loading"] = pressure[i, start:-2, 1]
        receiver["p_total"] = pressure[i, start:-2].sum(axis=1)
        require(np.isfinite(receiver["p_total"][:]).all(), "pressure overflow")


def solve(args):
    series = Series(args.directory, args.group)
    names = args.surfaces or list(series.spans)
    require(
        len(set(names)) == len(names) and set(names) <= set(series.spans),
        "invalid surface selection",
    )
    require(
        args.batch > 0 and np.isfinite(args.observer).all(),
        "invalid batch or observers",
    )
    require(
        np.all(series.velocity[1:] == 0) and series.velocity[0] >= 0,
        "only zero or positive x freestream supported",
    )
    integrate = kernel(args.library)
    if args.check:
        for name in names:
            integrate_surface(args, series, name, integrate, None)
        return
    target = args.output
    require(not target.exists(), "output exists")
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "result.h5"
        with h5py.File(path, "x") as file:
            file.attrs.update(
                format="EITFWH_TIME_PROTOTYPE",
                units="dimensionless",
                group=args.group,
                method="Farassat1A",
                derivative="central4",
                density=series.density,
                velocity=series.velocity,
                dt=series.dt * series.interval,
                source_frames=series.total,
                first_step=series.sequence,
                geometry_id=series.token["geometry_id"],
                source_runs=" ".join(s.run for s in series.segments),
            )
            with h5py.File(series.path / "geometry.h5") as source:
                file.attrs["sound_speed"] = source.attrs["sound_speed"]
            for name in names:
                integrate_surface(args, series, name, integrate, file)
            file.attrs["complete"] = 1
        os.link(path, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--surfaces", nargs="+")
    parser.add_argument(
        "--observer", action="append", nargs=3, type=float, required=True
    )
    parser.add_argument(
        "--library", type=Path, default=Path(__file__).with_name("libeitfwh.so")
    )
    parser.add_argument("--batch", type=int, default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", action="store_true")
    try:
        solve(parser.parse_args())
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        parser.exit(1, f"eitfwh: {exc}\n")
