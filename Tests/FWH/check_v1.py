"""Generate and check a small, solver-independent FW-H V1 analytic fixture."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from read_demo import read_demo


def surface(xmax, reordered):
    lo = (128, 96, 96)
    hi = (xmax * 4, 112, 112)
    rows = []
    for axis, side in product(range(3), (0, 1)):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for a, b in product(range(lo[u], hi[u]), range(lo[v], hi[v])):
            c = list(lo)
            c[u], c[v] = a, b
            c[axis] = hi[axis] if side else lo[axis]
            points = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                corner = c[:]
                corner[u] += du
                corner[v] += dv
                points.append(tuple(corner))
            if not side:
                points.reverse()
            inner = c[:]
            inner[axis] -= side
            owner = (inner[0] - 128) // 8
            rows.append((owner, len(rows), 2 * axis + side, inner, points))
    vertices = sorted(set(p for row in rows for p in row[-1]))
    vid = {p: i for i, p in enumerate(vertices)}
    rows.sort(key=lambda row: (-row[0] if reordered else row[0], row[1]))
    xyz = np.array(vertices, dtype="<f8") / 4
    conn = np.array([[vid[p] for p in row[-1]] for row in rows], dtype="<i8")
    pos = xyz[conn]
    center = pos.mean(axis=1)
    patches = np.array([r[2] for r in rows], dtype="u1")
    fields = dict(
        vertices=xyz,
        vertex_id=np.arange(len(xyz), dtype="<i8"),
        offsets=np.arange(len(rows) + 1, dtype="<i8") * 4,
        connectivity=conn.reshape(-1),
        surfel_id=np.array([r[1] for r in rows], dtype="<i8"),
        patch_id=patches,
        level=np.full(len(rows), 2, dtype="<i4"),
        cell=np.array([r[3] for r in rows], dtype="<i8"),
        centroid=center,
        area=np.full(len(rows), 1 / 16, dtype="<f8"),
    )
    return fields


def attributes(group, **values):
    for key, value in values.items():
        if isinstance(value, str):
            group.attrs[key] = np.bytes_(value)
        elif isinstance(value, int):
            group.attrs.create(key, value, dtype="<i8")
        else:
            group.attrs.create(key, value, dtype="<f8")


def create_segment(root, restart, empty=False):
    number = 3 if empty else (2 if restart else 1)
    folder = root / f"sound-{number:02d}" / "wake"
    folder.mkdir(parents=True)
    run_id = f"demo{number:02d}"
    layout = f"rows{number:02d}"
    common = dict(
        layout_version=1,
        run_id=run_id,
        geometry_id="boxes01",
        layout_id=layout,
        level=2,
        components="rho ux uy uz",
    )
    centers = []
    with h5py.File(folder / "geometry.h5", "x") as geo:
        attributes(
            geo,
            **common,
            format="LBM3D_FWH_GEOMETRY",
            units="dimensionless",
            frame="inertial",
            association="surfel_centroid",
            group_name="wake",
            dt0=1.0,
            level_dt=0.25,
            start_step=102,
            interval_steps=1,
            end_step=107,
            reference_density=1.0,
            reference_velocity=[0.02, 0.0, 0.0],
            sound_speed=3**-0.5,
            surface_names="near far",
            surfel_count=3584,
            source="analytic_fixture",
        )
        if restart:
            attributes(
                geo,
                parent_run_id="demo01",
                parent_geometry_id="boxes01",
                parent_layout_id="rows01",
                parent_directory="../sound-01",
                parent_part_count=1,
                parent_frame_count=3,
                parent_last_step=104,
                restart_coarse_step=26,
                sequence_first_step=102,
            )
        first = 0
        for name, xmax in (("near", 36), ("far", 38)):
            group = geo.create_group("surfaces/" + name)
            fields = surface(xmax, restart)
            lower = np.array([32.0, 24.0, 24.0])
            upper = np.array([xmax, 28.0, 28.0])
            requested = np.array([32.05, 24.0, 24.0])
            count = len(fields["area"])
            attributes(
                group,
                type="box",
                cut_scale="cell",
                first_surfel=first,
                surfel_count=count,
                requested_lower=requested,
                actual_lower=lower,
                shift_lower=lower - requested,
                requested_upper=upper,
                actual_upper=upper,
                shift_upper=np.zeros(3),
            )
            for key, data in fields.items():
                group.create_dataset(key, data=data)
            centers.append(fields["centroid"])
            first += count
    x, y, z = np.concatenate(centers).T
    starts = [] if empty else ([105] if restart else [102, 105])
    for index, start in enumerate(starts):
        steps = np.arange(start, start + 3, dtype="<i8")
        with h5py.File(folder / f"samples_{index:06d}.h5", "x") as part:
            attributes(
                part,
                **common,
                format="LBM3D_FWH_SAMPLES",
                part_index=index,
                frame_count=3,
            )
            part.create_dataset("level_step", data=steps)
            part.create_dataset("time", data=steps * 0.25)
            values = part.create_dataset(
                "samples",
                (3, 3584, 4),
                dtype="<f8",
                chunks=(1, 3584, 4),
                maxshape=(None, 3584, 4),
            )
            for i, step in enumerate(steps):
                values[i, :, 0] = 1 + (step + x + 2 * y + 3 * z) * 2**-20
                values[i, :, 1] = 0.02 + x * 2**-16
                values[i, :, 2] = (y - 32) * 2**-16
                values[i, :, 3] = (z - 32) * 2**-16
    marker = dict(
        format="LBM3D_FWH_COMPLETE_V1",
        run_id=run_id,
        group_names="wake",
        stop_coarse_step=25 if empty else 27,
    )
    info = dict(
        geometry_id="boxes01",
        layout_id=layout,
        level=2,
        part_count=len(starts),
        frame_count=len(starts) * 3,
        first_step=starts[0] if starts else -1,
        last_step=107 if starts else -1,
    )
    marker.update({"wake." + key: value for key, value in info.items()})
    (folder.parent / "Complete").write_text(
        "".join(f"{k} = {v}\n" for k, v in marker.items()), encoding="utf-8"
    )
    read_demo(folder.parent)


def check_damage(root):
    # Corrupt only a newly generated temporary copy.
    from contextlib import redirect_stdout
    from io import StringIO
    from shutil import copytree

    with TemporaryDirectory() as temp:
        folder = Path(temp) / "sound-01"
        copytree(root / "sound-01", folder)
        file = folder / "wake" / "samples_000001.h5"
        for key, value in (
            ("level", 1),
            ("layout_id", b"bad"),
            ("frame_count", 2),
            ("layout_version", 2),
            ("time", 0.0),
            ("level_step", 104),
            ("samples", 0.0),
            ("missing", None),
        ):
            if key == "missing":
                file.unlink()
            else:
                with h5py.File(file, "r+") as part:
                    if key in part.attrs:
                        previous = part.attrs[key]
                        part.attrs.modify(key, value)
                    else:
                        previous = part[key][0]
                        part[key][0] = value
            try:
                with redirect_stdout(StringIO()):
                    read_demo(folder)
            except (ValueError, FileNotFoundError):
                pass
            else:
                raise AssertionError(f"accepted damaged {key}")
            if key != "missing":
                with h5py.File(file, "r+") as part:
                    if key in part.attrs:
                        part.attrs.modify(key, previous)
                    else:
                        part[key][0] = previous
    print("PASS  8 damaged fixtures rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New directory for the two example segments"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        root = args.output or Path(temp) / "example"
        root.mkdir()
        create_segment(root, False)
        create_segment(root, True)
        create_segment(root, False, empty=True)
        check_damage(root)


if __name__ == "__main__":
    main()
