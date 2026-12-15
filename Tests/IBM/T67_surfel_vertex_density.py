"""Validate final Surfel vertex density and 1/2/4-rank VTK output."""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GPU_WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import blocks  # noqa: E402
from sphere_test_common import write_sphere_stl  # noqa: E402


def run(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    with log_path.open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )


def read_surface(path: Path, ranks: int) -> tuple[list[tuple[float, ...]], int]:
    header = ET.parse(path).getroot()
    assert header.attrib["type"] == "PPolyData"
    pieces = header.findall("./PPolyData/Piece")
    assert len(pieces) == ranks
    values = []
    polygons = 0
    edges = Counter()
    signed_volumes = []
    origin = None
    for piece in pieces:
        root = ET.parse(path.parent / piece.attrib["Source"]).getroot()
        poly = root.find("./PolyData/Piece")
        assert poly is not None
        points_array = poly.find("./Points/DataArray")
        rho_array = poly.find("./PointData/DataArray[@Name='rho']")
        connectivity_array = poly.find("./Polys/DataArray[@Name='connectivity']")
        offsets_array = poly.find("./Polys/DataArray[@Name='offsets']")
        assert points_array is not None and rho_array is not None
        assert connectivity_array is not None and offsets_array is not None
        coordinates = (
            [float(value) for value in points_array.text.split()]
            if points_array.text
            else []
        )
        densities = (
            [float(value) for value in rho_array.text.split()] if rho_array.text else []
        )
        offsets = (
            [int(value) for value in offsets_array.text.split()]
            if offsets_array.text
            else []
        )
        connectivity = (
            [int(value) for value in connectivity_array.text.split()]
            if connectivity_array.text
            else []
        )
        assert len(coordinates) == 3 * len(densities)
        assert len(densities) == int(poly.attrib["NumberOfPoints"])
        assert len(offsets) == int(poly.attrib["NumberOfPolys"])
        assert not offsets or offsets[-1] == len(densities)
        assert connectivity == list(range(len(densities)))
        assert all(end - start >= 3 for start, end in zip((0, *offsets[:-1]), offsets))
        assert all(math.isfinite(rho) and rho > 0.0 for rho in densities)
        values.extend(
            (
                coordinates[3 * index],
                coordinates[3 * index + 1],
                coordinates[3 * index + 2],
                rho,
            )
            for index, rho in enumerate(densities)
        )
        for start, end in zip((0, *offsets[:-1]), offsets):
            loop = [tuple(coordinates[3 * i : 3 * i + 3]) for i in range(start, end)]
            assert len(set(loop)) == len(loop)
            assert all(math.isfinite(x) for point in loop for x in point)
            edges.update(zip(loop, loop[1:] + loop[:1]))
            # A closed surface with every face reversed still pairs all edges.
            # Check winding independently of the EB2 normal in the package.
            if origin is None:
                origin = loop[0]
            vectors = [tuple(x - y for x, y in zip(point, origin)) for point in loop]
            a = vectors[0]
            for b, c in zip(vectors[1:], vectors[2:]):
                signed_volumes.append(
                    sum(
                        a[i]
                        * (
                            b[(i + 1) % 3] * c[(i + 2) % 3]
                            - b[(i + 2) % 3] * c[(i + 1) % 3]
                        )
                        for i in range(3)
                    )
                    / 6
                )
        polygons += len(offsets)
    assert edges and all(
        count == 1 and edges[b, a] == 1 for (a, b), count in edges.items()
    ), "EB2 mesh has a crack, duplicate edge or inconsistent winding"
    assert math.fsum(signed_volumes) > 0, "Surface normals point into the solid"
    shared_vertices = {}
    for x, y, z, rho in values:
        coordinate = (x, y, z)
        if coordinate in shared_vertices:
            assert shared_vertices[coordinate] == rho, (
                "Shared Surfel vertex has a density seam"
            )
        shared_vertices[coordinate] = rho
    assert len(shared_vertices) - len(edges) // 2 + polygons == 2
    return sorted(values), polygons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    layout = args.output / "layout.txt"
    coarse_boxes = "0 0 0 0 32 32 32\n1 16 16 16 48 48 48\n2 48 48 48 80 80 80\n"
    fine_boxes = "".join(
        f"3 {x} {y} {z} {x + 16} {y + 16} {z + 16}\n"
        for x, y, z in itertools.product((112, 128), repeat=3)
    )
    layout.write_text("LBM3D_REFINEMENT_LAYOUT_V1\n4 11\n" + coarse_boxes + fine_boxes)
    package = args.output / "package"
    inputs = args.output / "inputs"
    stl_file = args.output / "sphere.stl"
    write_sphere_stl(stl_file, (16.0, 16.0, 16.0), 0.75, 2)
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        "geometry.is_periodic = 0 0 0\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 2\n"
        "amr.max_grid_size = 16\n"
        "refinement.n_levels = 4\n"
        f"refinement.layout_file = {layout}\n"
        "case.kind = sphere_static\n"
        f"surface.stl_file = {stl_file}\n"
        "sphere.radius = 0.75\n"
        "sphere.subdivisions = 2\n"
        "sphere.center_x = 16\n"
        "sphere.center_y = 16\n"
        "sphere.center_z = 16\n"
        "sphere.ux = 0.02\n"
        "sphere.inlet_outlet = 1\n"
        "sphere.boundary_y = symmetry\nsphere.boundary_z = symmetry\n"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    run([str(preprocess), str(inputs)], args.output / "preprocess.log", env)
    facet_files = blocks(package / "Level3/SurfelFacets")
    assert len(facet_files) == 8, "Missing finest-level EB2 facets"
    facet_count = 0
    for path in facet_files:
        with path.open() as stream:
            version, box, count = stream.readline().split()
            assert version == "LBM3D_EB2_FACETS_V1" and path.name == f"Box_{box}"
            facet_count += int(count)
    for ranks in (2, 4):
        parallel_package = args.output / f"package_pre{ranks}"
        parallel_inputs = args.output / f"inputs_pre{ranks}"
        parallel_inputs.write_text(
            inputs.read_text().replace(
                f"package.path = {package}",
                f"package.path = {parallel_package}",
            )
        )
        run(
            ["mpirun", "-np", str(ranks), str(preprocess), str(parallel_inputs)],
            args.output / f"preprocess_rank{ranks}.log",
            env,
        )
        parallel_facets = blocks(parallel_package / "Level3/SurfelFacets")
        assert len(parallel_facets) == len(facet_files)
        for reference, other in zip(facet_files, parallel_facets):
            assert other.read_bytes() == reference.read_bytes(), (
                "Surfel polygon geometry changed with preprocess rank count"
            )
    for steps in (0, 2):
        reference = None
        for ranks in (1, 2, 4):
            run_dir = args.output / f"step{steps}_rank{ranks}"
            run_dir.mkdir()
            surface = run_dir / "surface.pvtp"
            env["LBM_GPU_MAP"] = ",".join(str(device) for device in range(ranks))
            command = [
                "mpirun",
                "-np",
                str(ranks),
                sys.executable,
                str(GPU_WRAPPER),
                str(solver),
                "physics.nu=0.02",
                f"max_step={steps}",
                f"package.path={package}",
                f"lbm3d.surfel_density_path={surface}",
                "amrex.the_arena_init_size=0",
            ]
            run(command, run_dir / "solver.log", env)
            values, polygons = read_surface(surface, ranks)
            assert polygons == facet_count > 0 and len(values) >= 3 * polygons
            if ranks == 4:
                populated_ranks = sum(
                    int(
                        ET.parse(run_dir / f"surface_rank{rank}.vtp")
                        .getroot()
                        .find("./PolyData/Piece")
                        .attrib["NumberOfPolys"]
                    )
                    > 0
                    for rank in range(ranks)
                )
                assert populated_ranks >= 2
            if steps == 0:
                # FP32 rest-deviation storage quantizes the uniform initial
                # populations before the FP64 vertex reconstruction.
                assert max(abs(row[3] - 1.0) for row in values) < 1e-8
            else:
                assert (
                    max(row[3] for row in values) - min(row[3] for row in values) > 1e-4
                )
            if reference is None:
                reference = values
            else:
                assert values == reference, f"Vertex density differs at {ranks} ranks"
        print(f"SURFEL_VERTEX_DENSITY_PASS steps={steps} ranks=1,2,4", flush=True)


if __name__ == "__main__":
    main()
