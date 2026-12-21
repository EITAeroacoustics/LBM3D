"""Validate final Surfel centroid density and 1/2/4-rank Parallel HDF5 output."""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GPU_WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
sys.path.insert(0, str(GPU_WRAPPER.parent))
from rank_gpu import selected_devices  # noqa: E402
from block_archive import checked_records, open_archive  # noqa: E402
from sphere_test_common import write_sphere_stl  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def run(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    with log_path.open("w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )


def read_surface(path: Path) -> tuple[list[tuple[tuple, float]], int]:
    assert ET.parse(path).find(".//Attribute[@Name='rho'][@Center='Cell']") is not None
    with open_archive(path.with_suffix(".h5")) as field:
        points = field["points"][:].tolist()
        densities = field["rho"][:].ravel().tolist()
        topology = field["connectivity"][:].ravel().tolist()
    polygons = len(densities)
    values = []
    edges = Counter()
    signed_volumes = []
    origin = None
    offset = 0
    for rho in densities:
        kind, count = topology[offset : offset + 2]
        assert kind == 3 and count >= 3 and math.isfinite(rho) and rho > 0
        indices = topology[offset + 2 : offset + 2 + count]
        assert len(indices) == count and min(indices) >= 0
        offset += 2 + count
        loop = [tuple(points[i]) for i in indices]
        values.append((tuple(sorted(loop)), rho))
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
    assert offset == len(topology)
    assert edges and all(
        count == 1 and edges[b, a] == 1 for (a, b), count in edges.items()
    ), "EB2 mesh has a crack, duplicate edge or inconsistent winding"
    assert math.fsum(signed_volumes) > 0, "Surface normals point into the solid"
    assert len(dict(values)) == polygons
    assert len({a for a, b in edges}) - len(edges) // 2 + polygons == 2
    return sorted(values), polygons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use at most two allocated GPUs"
    )
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    sizes = (1, 2) if args.two_gpu else (1, 2, 4)
    devices = selected_devices(os.environ, max(sizes), "0,1,2,3")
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

    def facets(root):
        return checked_records(root / "Level3/SurfelFacets")

    facet_count = 0
    for ranks in sizes[1:]:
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
        total = records = 0
        for original, other in zip(
            facets(package), facets(parallel_package), strict=True
        ):
            assert original == other, (
                "Surfel polygon geometry changed with preprocess rank count"
            )
            path, data = original
            version, box, count = data[: data.index(b"\n")].decode().split()
            assert version == "LBM3D_EB2_FACETS_V1" and path.name == f"Box_{box}"
            total += int(count)
            records += 1
        assert records == 8 and total > 0, "Missing finest-level EB2 facets"
        # Owners may change. Ordered facet rows, support offsets and FP64
        # weights must be identical by global box, including empty boxes.
        support = "SurfaceSupportV2"
        assert f"{support}/Identity " in (parallel_package / "Manifest").read_text()
        checked = 0
        for left, right in zip(
            checked_records(package / support),
            checked_records(parallel_package / support),
            strict=True,
        ):
            assert left == right, "Surface stencil changed with CPU partition"
            checked += 1
        assert checked == records
        facet_count = total
        shutil.rmtree(parallel_package)
    for steps in (0, 2):
        reference = None
        for ranks in sizes:
            run_dir = args.output / f"step{steps}_rank{ranks}"
            run_dir.mkdir()
            surface = run_dir / "surface.xdmf"
            env["LBM_GPU_MAP"] = ",".join(devices[:ranks])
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
                f"lbm3d.surfel_density_path={surface.with_suffix('')}",
                "amrex.the_arena_init_size=0",
            ]
            run(command, run_dir / "solver.log", env)
            values, polygons = read_surface(surface)
            assert polygons == facet_count > 0 and len(values) == polygons
            if steps == 0:
                # FP32 rest-deviation storage quantizes the uniform initial
                # populations before the FP64 centroid reconstruction.
                assert max(abs(row[1] - 1.0) for row in values) < 1e-8
            else:
                assert (
                    max(row[1] for row in values) - min(row[1] for row in values) > 1e-4
                )
            if reference is None:
                reference = values
            else:
                assert values == reference, f"Centroid density differs at {ranks} ranks"
        print(f"SURFEL_CENTROID_DENSITY_PASS steps={steps} ranks={sizes}", flush=True)


if __name__ == "__main__":
    main()
