"""Exercise production EB2 input, V25 publication and remapped CPU readback."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time

from make_l_shape_stl import triangles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from block_archive import blocks, checked_records, digest as archive_digest  # noqa: E402
from sphere_test_common import write_sphere_stl  # noqa: E402


def write_shape(path: Path, shape: str) -> None:
    if shape in ("u", "gap"):
        faces = triangles({(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (2, 1, 0)})
        xs = (6.02, 7.02, 7.04 if shape == "gap" else 8.04, 9.04)
    else:
        faces = triangles()
        xs = (6.11, 8.11, 10.11)
    base = 7.14 if shape == "split" else 7.04
    thickness = {"thin": 0.02, "split": 0.2}.get(shape, 2.0)

    def position(i: int, j: int, k: int) -> tuple[float, float, float]:
        if shape == "aligned":
            return 6 + 2 * i, 6 + 2 * j, 7 + 2 * k
        return xs[i], 6.13 + 2 * j, base + thickness * k

    with path.open("wb") as stream:
        stream.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            vertices = [value for point in face for value in position(*point)]
            stream.write(struct.pack("<12fH", 0, 0, 0, *vertices, 0))


def check_geometry(
    case: Path, shape: str, n: int, fields: dict[str, str]
) -> tuple[float, float, float]:
    # Integrate the solid complement of the recorded fluid. The reference
    # uses dimensions of the original solids, independent of the subgrid.
    if shape == "sphere":
        size = 3.17
        volume, area = 4 * math.pi * size**3 / 3, 4 * math.pi * size**2
        center = (8.1, 8.2, 7.95)
    elif shape == "u":
        # Lower bar (3.02 by 2) plus two arms (1 by 2), extruded by 2.
        volume, area = 20.08, 56.16
        center = (7.53, 6.13 + (6.04 + 4 * 3) / 10.04, 8.04)
    else:
        volume, area = 24.0, 56.0
        x, y, z = (6.0, 6.0, 7.0) if shape == "aligned" else (6.11, 6.13, 7.04)
        center = (x + 5 / 3, y + 5 / 3, z + 1)
    solid = []
    first = [[], [], []]
    for level, dx in enumerate((1.0, 0.5)):
        for path in blocks(case / f"Level{level}" / "Surfels"):
            with path.open() as stream:
                count = int(stream.readline().split()[2])
                for _ in range(count):
                    row = list(map(float, stream.readline().split()))
                    if (
                        len(row) != 7
                        or not all(map(math.isfinite, row))
                        or not 0 <= row[3] <= dx**3
                    ):
                        raise ValueError(f"Invalid fluid record in {path}")
                    solid.append(dx**3 - row[3])
                    for d in range(3):
                        midpoint = dx * (row[d] + 0.5)
                        if row[3] and abs(row[d + 4] - midpoint) > dx / 2 + 1e-12:
                            raise AssertionError("Fluid centroid outside its cell")
                        first[d].append(
                            dx**3 * (midpoint - center[d])
                            - row[3] * (row[d + 4] - center[d])
                        )
    measured = math.fsum(solid)
    if not math.isclose(measured, float(fields["volume"]), rel_tol=1e-9):
        raise AssertionError("V25 reader and integrated solid volume disagree")
    errors = (
        abs(measured / volume - 1),
        abs(float(fields["area"]) / area - 1),
        max(abs(math.fsum(x) / measured) for x in first),
    )
    # These are small-fixture regression bounds, not a CAD accuracy claim.
    # The sphere includes a fixed triangulation error at every resolution.
    if errors[0] > 0.01 or errors[1] > 0.04 or errors[2] > 0.1 * (0.5 / n):
        raise AssertionError((shape, n, errors))
    return errors


def exercise(root: Path, build: Path, launcher: str) -> None:
    write_sphere_stl(root / "sphere.stl", (8.1, 8.2, 7.95), 3.17, 4)
    for shape in ("corner", "aligned", "u", "gap", "thin", "split"):
        write_shape(root / f"{shape}.stl", shape)
    (root / "inputs").write_text("""geometry.prob_lo = 0 0 0
geometry.prob_hi = 16 16 16
geometry.is_periodic = 1 1 1
amr.n_cell = 16 16 16
amr.max_level = 0
amr.blocking_factor = 2
amr.max_grid_size = 16
refinement.n_levels = 2
refinement.layout_file = layout
case.kind = uniform
""")
    with (root / "layout").open("w") as layout:
        print("LBM3D_REFINEMENT_LAYOUT_V1\n2 9\n0 0 0 0 16 16 16", file=layout)
        for corner in product((4, 16), repeat=3):
            print(1, *corner, *(x + 12 for x in corner), file=layout)

    writer = "lbm3d_preprocess_contract"
    reader = "lbm3d_eb_package_contract"

    def run(
        ranks: int, name: str, *args: str, failure: str = "", cwd: Path = root
    ) -> str:
        result = subprocess.run(
            [
                launcher,
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                str(build / name),
                *args,
            ],
            cwd=cwd,
            env=dict(os.environ, OMP_NUM_THREADS="2"),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        if (
            bool(result.returncode) != bool(failure)
            or failure not in result.stdout
            or "exiting improperly" in result.stdout
            or (
                name == reader
                and not failure
                and result.stdout.splitlines().count("EB_TEST_MPI_FINALIZED") != 1
            )
        ):
            raise RuntimeError(
                f"launcher returncode={result.returncode} command={result.args}\n"
                f"{result.stdout}"
            )
        return result.stdout

    if sys.platform.startswith("linux"):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            output = run(3, "lbm3d_archive_contract", cwd=Path(tmp))
            if output.splitlines().count("ARCHIVE_CONTRACT_OK") != 1:
                raise RuntimeError(f"missing archive test completion\n{output}")
            for option, reason in [
                (
                    "--fail-marker",
                    "HDF5 attribute close failed for incomplete/Blocks.h5",
                ),
                (
                    "--fail-close",
                    "HDF5 dataset close failed for incomplete/Blocks.h5/Index",
                ),
            ]:
                directory = Path(tmp) / option[2:]
                directory.mkdir()
                run(3, "lbm3d_archive_contract", option, failure=reason, cwd=directory)
                if (directory / "incomplete/Identity").exists():
                    raise RuntimeError("Published an incomplete archive")
            print("ARCHIVE_CONTRACT_OK")

    def check_publication(case: Path) -> None:
        import h5py

        # The SDK callback owns its input. Supply a separate copy so that
        # faults never touch the published fixture that the writer reads.
        for fault, expected in (
            ("clean", ""),
            ("identity", "EB2/Identity"),
            ("marker", "SurfaceSupportV2/Blocks.h5"),
            ("route", "EbRoutes"),
            ("samples", "EbSamples"),
        ):
            transport = root / ("callback_" + fault)
            transport.mkdir()
            for name in ("EB2", "SurfaceSupportV2"):
                shutil.copytree(case / name, transport / name)
            for name in ("EbWork", "EbRoutes", "EbSamples"):
                shutil.copyfile(case / name, transport / name)
            if fault == "marker":
                with h5py.File(transport / expected, "r+") as f:
                    f.attrs.modify("exaflow_mpio", 1)
            elif expected:
                path = transport / expected
                before = path.read_text()
                after = before.replace("LBM3D_HDF5_2", "LBM3D_HDF5_1", 1)
                assert before != after
                path.write_text(after)
            run(
                1,
                reader,
                f"package.path={case}",
                f"test.transport={transport}",
                failure=expected,
            )
            out = transport.with_suffix(".out")
            if expected:
                for name in ("Manifest", "Complete", "Complete.tmp"):
                    assert not (out / name).exists(), (fault, name)
            else:
                run(2, reader, f"package.path={out}", "test.check_surface=1")
                assert (out / "Manifest").read_bytes() == (
                    case / "Manifest"
                ).read_bytes()
        print("SDK transport publication guards passed", flush=True)

    def check_corruption(case: Path) -> None:
        bad = blocks(case / "EB2")[1].file
        content = bad.read_bytes()
        bad.write_bytes(content[:-1])
        run(
            2,
            reader,
            f"package.path={case}",
            failure="Invalid or unavailable parallel HDF5",
        )
        bad.write_bytes(content)
        import h5py

        with h5py.File(bad, "r+") as archive:
            archive["Records"][-1] ^= 1
        run(
            2,
            reader,
            f"package.path={case}",
            failure="Invalid archive checksum",
        )
        bad.write_bytes(content)
        old = blocks(case / "Level1/Surfels")[0].file
        with h5py.File(old, "r+") as archive:
            archive["Records"][0] ^= 1
        run(2, reader, f"package.path={case}", failure="Invalid archive checksum")

    fingerprints = {}
    errors = {}
    for shape, n, write_ranks, read_ranks in [
        ("sphere", 2, 1, 4),
        ("sphere", 2, 2, 1),
        ("sphere", 2, 4, 2),
        ("sphere", 4, 2, 4),
        ("sphere", 8, 4, 2),
        ("corner", 4, 1, 2),
        ("corner", 4, 4, 1),
        ("corner", 8, 2, 4),
        ("u", 4, 3, 4),
        ("u", 8, 2, 4),
        ("aligned", 4, 2, 4),
        ("aligned", 8, 2, 4),
        ("open", 4, 2, 4),
    ]:
        case = root / f"{shape}_{n}_{write_ranks}"
        source = "corner" if shape == "open" else shape
        extra = (
            [
                "geometry.is_periodic=0 0 0",
                "case.boundary_x=inlet_outlet",
                "case.ux=0.03",
                "case.boundary_y=far_field",
                "case.boundary_z=symmetry",
                "sponge.x_max.thickness_cells=1",
            ]
            if shape == "open"
            else []
        )
        start = time.monotonic()
        run(
            write_ranks,
            writer,
            "inputs",
            f"surface.stl_file={source}.stl",
            f"package.path={case}",
            f"surface.eb_subdivisions={n}",
            *extra,
        )
        elapsed = time.monotonic() - start
        if (case / "Complete").read_text().strip() != "LBM3D_CASE_V25":
            raise AssertionError("Incorrect version")
        check_surface = shape == "sphere" and n == 2
        rows = run(
            read_ranks,
            reader,
            f"package.path={case}",
            f"test.check_surface={int(check_surface)}",
        )
        if check_surface and write_ranks == 1:
            check_publication(case)
        if check_surface:
            (surface,) = [
                line for line in rows.splitlines() if line.startswith("V25_SURFACE_OK ")
            ]
            print(f"surface {write_ranks}->{read_ranks} {surface}", flush=True)
        (row,) = [line for line in rows.splitlines() if line.startswith("V25 ")]
        fields = dict(item.split("=") for item in row.split()[1:])
        # Independent legacy AA identity, including the open case's sponge.
        # Do not derive the expected checksum from the new Manifest reader.
        names = ["EB2/Identity", "Level0/Surfels/Identity", "Level1/Surfels/Identity"]
        if shape == "open":
            names.append("SpongeStrength/Identity")
        static = 0
        for name in names:
            static ^= archive_digest(name.encode() + (case / name).read_bytes())
        if (
            int(fields["static"]) != static
            or int(fields["n"]) != n
            or int(fields["boundaries"]) < 1
            or (
                source == "sphere"
                and float(fields["max_repeat"]) > 64 * sys.float_info.epsilon
            )
            or (source in ("corner", "u") and float(fields["max_repeat"]) < 1.0e-5)
            or (
                source in ("corner", "aligned")
                and abs(float(fields["volume"]) - 24.0) > 0.1
            )
            or (
                source in ("corner", "aligned")
                and abs(float(fields["area"]) - 56.0) > 1.2
            )
        ):
            raise AssertionError(row)
        errors[source, n] = check_geometry(case, source, n, fields)
        print(
            f"geometry {source} n={n} volume_rel,area_rel,centroid_max={errors[source, n]}",
            flush=True,
        )
        digest = [
            (path, hashlib.sha256(data).digest())
            for path, data in checked_records(case)
        ]
        if fingerprints.setdefault((source, n), digest) != digest:
            raise AssertionError("Changed geometric records after repartitioning")
        print(f"{shape} {write_ranks}->{read_ranks} {elapsed:.3f}s {row}", flush=True)

        if shape == "open":
            check_corruption(case)
        # All later comparisons use only fingerprints and integrated errors.
        shutil.rmtree(case)

    for source in ("sphere", "corner", "aligned", "u"):
        coarse, fine = errors[source, 4], errors[source, 8]
        if fine[0] >= coarse[0] or fine[1] >= coarse[1]:
            raise AssertionError(
                f"{source}: volume or area did not converge: {coarse} -> {fine}"
            )

    # One finest box leaves three ranks without EB2 work.
    (root / "single").write_text(
        "LBM3D_REFINEMENT_LAYOUT_V1\n2 2\n0 0 0 0 16 16 16\n1 4 4 4 28 28 28\n"
    )
    run(
        4,
        writer,
        "inputs",
        "surface.stl_file=sphere.stl",
        "refinement.layout_file=single",
        "surface.eb_subdivisions=2",
        "package.path=single_case",
    )
    output = run(4, reader, "package.path=single_case")
    if (
        output.count("target_rows=0") != 3
        or "V25 n=2 sources=1711 boundaries=764" not in output
    ):
        raise AssertionError(output)
    print("V25 empty owners passed", flush=True)

    for key in ("surface.eb_wall_guard", "surface.eb_wall_sampling"):
        for value in (0, 1):
            run(
                1,
                writer,
                "inputs",
                "surface.stl_file=sphere.stl",
                "refinement.layout_file=single",
                f"{key}={value}",
                "package.path=unsupported",
                failure="obsolete option",
            )

    for shape, reason in [
        ("thin", "unresolved wall or gap"),
        ("gap", "unresolved fluid gap"),
        ("split", "disconnected fluid regions"),
    ]:
        run(
            2,
            writer,
            "inputs",
            f"surface.stl_file={shape}.stl",
            f"package.path={shape}",
            failure=reason,
        )
        if (root / shape / "Complete").exists():
            raise AssertionError("Unresolved geometry was published")
    # Collective output may use any rank as an aggregator.
    wrapper = root / "limited"
    wrapper.write_text("""#!/bin/bash
trap '' XFSZ
ulimit -f 512
exec "$@"
""")
    wrapper.chmod(0o700)
    run(
        2,
        str(wrapper),
        str(build / writer),
        "inputs",
        "surface.stl_file=sphere.stl",
        "surface.eb_subdivisions=2",
        "package.path=failed",
        failure="HDF5",
    )
    if any((root / "failed" / key).exists() for key in ("Complete", "Complete.tmp")):
        raise AssertionError("Failed archive was published")
    print("V25 rejection checks passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lbm3d_eb_package_") as path:
        exercise(Path(path), args.build.resolve(strict=True), args.mpirun)


if __name__ == "__main__":
    main()
