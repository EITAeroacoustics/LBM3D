"""F2 production preflight, parallel publication, remapped readback and preview."""

import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import BASE, check, matrix, surface

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from sphere_test_common import write_sphere_stl  # noqa: E402


def validate(package, reference=None):
    check((package / "Complete").read_text().strip() == "LBM3D_CASE_V21", package)
    header = (package / "Header").read_text().splitlines()
    check(header[0] == "LBM3D_CASE_V21", header[0])
    geometry = package / "Fwh/Geometry.h5"
    check(geometry.with_suffix(".xdmf").is_file(), geometry)
    digest = {}
    with h5py.File(geometry) as f:
        names = f.attrs["surface_names"].decode().split()
        check(
            f.attrs["format"] == b"LBM3D_FWH_PACKAGE"
            and f.attrs["layout_version"] == 3
            and f.attrs["units"] == b"dimensionless",
            geometry,
        )
        check(
            names == sorted(f["surfaces"])
            and header[1] == f"Fwh/Geometry.h5 3 dimensionless {len(names)}",
            names,
        )
        first = 0
        for i, name in enumerate(names):
            group = f["surfaces"][name]
            attrs = group.attrs
            count = attrs["surfel_count"]
            check(
                header[2 + i]
                == f"{name} {attrs['level']} {count} {attrs['surface_id'].decode()}",
                name,
            )
            check(attrs["first_surfel"] == first, name)
            first += count
            for field in (
                "block_id",
                "vertex_id",
                "offsets",
                "connectivity",
                "surfel_id",
                "cell",
                "block_vertex_offsets",
                "block_surfel_offsets",
            ):
                check(group[field].dtype.str == "<i8", field)
            for field in ("vertices", "centroid", "area", "preview/normal"):
                check(group[field].dtype.str == "<f8", field)
            check(
                group["level"].dtype.str == "<i4"
                and group["patch_id"].dtype.str == "|u1",
                name,
            )
            blocks = group["block_id"][:]
            check(np.all(np.diff(blocks) > 0), name)
            offsets = group["offsets"][:]
            conn = group["connectivity"][:]
            ids = group["surfel_id"][:]
            vid = group["vertex_id"][:]
            check(
                len(np.unique(ids)) == count and len(np.unique(vid)) == len(vid), name
            )
            check(
                offsets[0] == 0
                and offsets[-1] == len(conn)
                and np.all(np.diff(offsets) >= 3),
                name,
            )
            check(conn.min() >= 0 and conn.max() < len(vid), name)
            check(
                np.all(
                    (group["level"][:] >= attrs["level"])
                    & (group["level"][:] <= attrs["cut_level"])
                ),
                name,
            )
            # Recover each vertex's owner from its lowest incident stable face ID.
            face_blocks = np.repeat(blocks, np.diff(group["block_surfel_offsets"][:]))
            vertex_blocks = np.repeat(blocks, np.diff(group["block_vertex_offsets"][:]))
            lowest = np.full(len(vid), np.iinfo(np.int64).max)
            np.minimum.at(lowest, conn, np.repeat(ids, np.diff(offsets)))
            order = np.argsort(ids)
            owners = order[np.searchsorted(ids[order], lowest)]
            check(
                np.array_equal(ids[owners], lowest)
                and np.array_equal(face_blocks[owners], vertex_blocks),
                name,
            )
            for keys, rows in ((ids, face_blocks), (vid, vertex_blocks)):
                check(np.all((np.diff(rows) > 0) | (np.diff(keys) > 0)), name)
            xyz = group["vertices"][:]
            following = np.roll(conn, -1)
            following[offsets[1:] - 1] = conn[offsets[:-1]]
            edges = conn * len(vid) + following
            check(
                np.array_equal(np.sort(edges), np.sort(following * len(vid) + conn))
                and len(np.unique(edges)) == len(edges),
                name,
            )
            origins = np.repeat(group["centroid"][:], np.diff(offsets), axis=0)
            vectors = (
                np.add.reduceat(
                    np.cross(xyz[conn] - origins, xyz[following] - origins),
                    offsets[:-1],
                    axis=0,
                )
                / 2
            )
            check(
                np.allclose(
                    vectors,
                    group["area"][:][:, None] * group["preview/normal"][:],
                    rtol=1e-10,
                    atol=2e-13,
                ),
                name,
            )
        check(first == f.attrs["surfel_count"], first)
        if reference is not None:
            import hashlib

            def capture(key, item):
                if isinstance(item, h5py.Dataset):
                    digest[key] = hashlib.sha256(item[:].tobytes()).digest()

            f.visititems(capture)
            if reference:
                check(digest == reference, "partition-dependent dataset")
    return digest


def fixed(directory):
    write_sphere_stl(directory / "body.stl", (8.1, 8.2, 7.95), 3.17, 4)
    with (directory / "layout.txt").open("w") as layout:
        print("LBM3D_REFINEMENT_LAYOUT_V1\n2 9\n0 0 0 0 16 16 16", file=layout)
        for corner in product((4, 16), repeat=3):
            print(1, *corner, *(x + 12 for x in corner), file=layout)
    return (
        (ROOT / "Examples/FixedSTL/preprocess.inputs")
        .read_text()
        .replace("32 32 32", "16 16 16")
        .replace("8 8 8", "2 2 2")
        .replace("subdivisions = 4", "subdivisions = 2")
    )


def exercise(options, folder):
    def invoke(ranks, target, *args, reason=None):
        result = subprocess.run(
            [options.mpiexec, "-n", str(ranks), str(options.build / target), *args],
            cwd=folder,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        check(
            (
                result.returncode == 0
                if reason is None
                else result.returncode != 0 and reason in result.stdout
            ),
            result.stdout[-2500:],
        )
        return result.stdout

    def run(text, tag, ranks=2, write=False, reason=None):
        package = folder / tag
        (folder / "case.inputs").write_text(
            "\n".join(
                "package.directory = " + tag
                if line.startswith("package.directory")
                else line
                for line in text.splitlines()
            )
            + "\n"
        )
        before = set(folder.iterdir())
        out = invoke(
            ranks,
            "lbm3d_preprocess",
            "--config" if write else "--check-config",
            "case.inputs",
            reason=reason,
        )
        if not write and not reason:
            check("CONFIG_OK" in out and set(folder.iterdir()) == before, tag)
        check((package / "Complete").exists() == (write and reason is None), tag)
        if not write:
            check(not package.exists(), tag)
        return out

    def read(tag, ranks):
        out = invoke(ranks, "lbm3d_fwh_package_contract", tag)
        check("FWH_READ_OK" in out, out)
        print(
            tag,
            ranks,
            "read ranks",
            out.split("FWH_READ_OK ")[1].splitlines()[0],
            flush=True,
        )

    def preview(tag):
        if options.pvpython:
            subprocess.run(
                [
                    options.pvpython,
                    str(Path(__file__).with_name("check_preview.py").resolve()),
                    str(folder / tag / "Fwh/Geometry.xdmf"),
                ],
                cwd=folder,
                check=True,
                timeout=120,
            )

    base = BASE + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    run(base, "ordinary", write=True)
    check(
        (folder / "ordinary/Complete").read_text().strip() == "LBM3D_CASE_V4"
        and not (folder / "ordinary/Fwh").exists(),
        "ordinary package",
    )
    reference = {}
    for writers, readers in [(1, 4), (2, 1), (4, 2)]:
        tag = f"matrix{writers}"
        run(base + matrix(), tag, writers, True)
        read(tag, readers)
        reference = validate(folder / tag, reference)
    preview("matrix4")
    with h5py.File(folder / "matrix1/Fwh/Geometry.h5", "r+") as geometry:
        geometry["surfaces/box/centroid"][0, 0] += 0.01
    invoke(2, "lbm3d_fwh_package_contract", "matrix1", reason="surface identity")
    header = folder / "matrix2/Header"
    header.write_text(header.read_text().replace("Geometry.h5 3", "Geometry.h5 2"))
    invoke(
        1,
        "lbm3d_fwh_package_contract",
        "matrix2",
        reason="Invalid FW-H package manifest",
    )
    refined = (ROOT / "Examples/FWH/preprocess.inputs").read_text()
    outer = surface("envelope", "box", lower_corner="8 4 4", upper_corner="72 56 56")
    middle = surface("mid", "box", lower_corner="20 12 12", upper_corner="52 44 44")
    out = run(refined + outer + middle, "levels", 4)
    for name, level in [("envelope", 0), ("mid", 1), ("near", 2), ("ball", 2)]:
        check(f"surface={name} level={level}" in out, out)
    run(refined + outer + middle, "levels", 4, True)
    read("levels", 2)
    validate(folder / "levels")
    preview("levels")
    run(refined.replace("32.05", "27"), "mixed")
    run(refined.replace("32.05", "28.0625"), "boundary")
    scaffold = refined.split("fwh.surface.")[0]
    curved = surface("curve", "sphere", center="31.1 26 26", radius=3.04)
    run(scaffold + curved, "curve")
    # Same closed implicit component in a tight nonaligned search region.
    # Its stencil can extend beyond that region.
    tight = surface(
        "tight",
        "implicit",
        expression="2.56-(x-35)^2-(y-26)^2-(z-26)^2",
        lower_corner="33.39 24.39 24.39",
        upper_corner="36.61 27.61 27.61",
    )
    run(scaffold + tight, "tight")
    other = surface(
        "split",
        "implicit",
        expression="max(2.56-(x-35)^2-(y-26)^2-(z-26)^2,16-(x-90.1)^2-(y-30.2)^2-(z-30.3)^2)",
    )
    run(scaffold + other, "split", reason="components=")
    run(scaffold + other, "incomplete", write=True, reason="components=")
    solid = fixed(folder)
    casing = surface("outer", "box", lower_corner="3 3 3", upper_corner="13 13 13")
    casing += surface("up", "box", lower_corner="3 7 7", upper_corner="4 9 9")
    casing += surface("wake", "box", lower_corner="12 7 7", upper_corner="13 9 9")
    casing += surface("ball", "sphere", center="8 8 8", radius=4.9)
    casing += surface(
        "tube", "cylinder", center="8 8 8", radius=4.9, length=10, axis="x"
    )
    casing += surface(
        "oval",
        "implicit",
        expression="24-(x-8)^2-(y-8)^2-(z-8)^2",
        cut_scale="half_cell",
    )
    run(solid + casing, "wall", 4)
    run(solid + casing, "wall", 4, True)
    read("wall", 1)
    validate(folder / "wall")
    preview("wall")
    for name, radius in [("intersect", 3), ("cut_support", 4.6)]:
        run(
            solid + surface(name, "sphere", center="8 8 8", radius=radius),
            name,
            reason="FWH_SOLID_OR_CUT",
        )
    sponge = (
        solid.replace("x_min.type = periodic", "x_min.type = velocity_inlet").replace(
            "x_max.type = periodic", "x_max.type = density_outlet"
        )
        + "boundary.reference_density = 1\nsponge.x_min.thickness_cells = 1\n"
    )
    run(
        sponge
        + surface("absorbing", "box", lower_corner="1 1 1", upper_corner="15 15 15"),
        "absorbing",
        reason="FWH_SUPPORT_SPONGE",
    )
    print("PASS F2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--pvpython")
    args = parser.parse_args()
    args.build = args.build.resolve(strict=True)
    with TemporaryDirectory(prefix="fwh_package_") as tmp:
        exercise(args, Path(tmp))
