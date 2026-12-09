"""Check sparse overlapping Type II sponge packages and AA rank invariance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "TGV3D"))
from T11_mpi_bitwise import run  # noqa: E402

BOX = re.compile(
    r"^\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)$",
    re.M,
)
CELLS = 32 * 16 * 16
ACTIVE_CELLS = 8 * 16 * 16 + 8 * 32 * 16 - 8 * 8 * 16


def box_bounds(path: Path) -> list[tuple[int, ...]]:
    text = path.read_text()
    lines = text.splitlines()
    if path.name == "Header" and lines[0] == "LBM3D_CASE_V17":
        count = int(lines[6].split()[1])
        text = "\n".join(lines[7 + count :])
    return [tuple(map(int, match)) for match in BOX.findall(text)]


def cell_storage(package: Path, storage: bytearray, cell: tuple[int, ...]) -> bytes:
    offset = 0
    for lx, ly, lz, hx, hy, hz in box_bounds(package / "Header"):
        nx, ny, nz = hx - lx + 1, hy - ly + 1, hz - lz + 1
        count = nx * ny * nz
        if lx <= cell[0] <= hx and ly <= cell[1] <= hy and lz <= cell[2] <= hz:
            local = cell[0] - lx + nx * ((cell[1] - ly) + ny * (cell[2] - lz))
            return b"".join(
                storage[
                    offset + 4 * (q * count + local) : offset
                    + 4 * (q * count + local + 1)
                ]
                for q in range(19)
            )
        offset += 19 * count * 4
    raise ValueError(f"Cell outside package: {cell}")


def write_inputs(
    path: Path, sparse: bool, all_faces: bool = False, periodic_x: bool = False
) -> None:
    regions = ""
    if sparse:
        if not periodic_x:
            regions += (
                "sponge.x_min.thickness_cells = 8\n"
                "sponge.x_min.maximum_strength = 0.15\n"
            )
        regions += "sponge.y_min.thickness_cells = 8\n"
    extra_faces = (
        "sponge.x_max.thickness_cells = 4\n"
        "sponge.y_max.thickness_cells = 4\n"
        "sponge.z_min.thickness_cells = 4\n"
        "sponge.z_max.thickness_cells = 4\n"
        if all_faces
        else ""
    )
    path.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 16 16\n"
        f"geometry.is_periodic = {1 if periodic_x else 0} 0 {0 if all_faces else 1}\n"
        "amr.n_cell = 32 16 16\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = uniform\n"
        "case.rho = 1.01\n"
        "case.ux = 0.02\n"
        "case.uy = 0\n"
        "case.uz = 0\n"
        "case.outlet_rho = 1\n"
        f"case.boundary_x = {'periodic' if periodic_x else 'inlet_outlet'}\n"
        "case.boundary_y = far_field\n"
        f"{'case.boundary_z = far_field' if all_faces else ''}\n"
        "case.sponge_width_cells = 0\n"
        f"{regions}{extra_faces}"
        "amrex.the_arena_init_size = 0\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "preprocess_sha256": hashlib.sha256(args.preprocess.read_bytes()).hexdigest(),
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "runs": [],
    }
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    packages = {}
    for sparse in (False, True):
        name = "sparse" if sparse else "plain"
        directory = args.run_root / name
        directory.mkdir()
        inputs = directory / "inputs"
        package = directory / "package"
        write_inputs(inputs, sparse)
        with (directory / "preprocess.log").open("w") as log:
            subprocess.run(
                [
                    "mpirun",
                    "-np",
                    "2",
                    str(args.preprocess),
                    str(inputs),
                    f"package.path={package}",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        expected_version = "LBM3D_CASE_V17" if sparse else "LBM3D_CASE_V9"
        if (package / "Complete").read_text().strip() != expected_version:
            raise ValueError(f"Wrong {name} package version")
        if sparse:
            header = (package / "Header").read_text().splitlines()
            if header[6].split() != ["0", "2"] or [
                float(line.split()[-1]) for line in header[7:9]
            ] != [0.15, 0.5]:
                raise ValueError("Sparse sponge face strengths or default changed")
            active = sum(
                (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1)
                for lx, ly, lz, hx, hy, hz in box_bounds(package / "SpongeStrength_H")
            )
            if active != ACTIVE_CELLS or active >= CELLS:
                raise ValueError(f"Sponge storage is not sparse: {active}")
            report["active_cells"] = active
        packages[name] = package

    invalid_package = args.run_root / "invalid_region_count"
    invalid_package.mkdir()
    (invalid_package / "Complete").write_text("LBM3D_CASE_V17\n")
    invalid_header = (packages["sparse"] / "Header").read_text().splitlines()
    invalid_header[6] = "0 7"
    (invalid_package / "Header").write_text("\n".join(invalid_header) + "\n")
    rejected = subprocess.run(
        [
            str(args.solver),
            "physics.nu=0.02",
            "max_step=0",
            f"package.path={invalid_package}",
            "amrex.the_arena_init_size=0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=environment,
    )
    if rejected.returncode == 0 or "one to six regions" not in (
        rejected.stdout + rejected.stderr
    ):
        raise ValueError("Invalid V17 sponge region count was not rejected early")
    report["invalid_region_count_rejected"] = True

    plain_result, plain_field = run(
        args.solver,
        args.run_root / "plain",
        1,
        1,
        None,
        packages["plain"],
        nu=0.02,
        expected_cells=CELLS,
    )
    report["runs"].append({"kind": "plain", **plain_result})
    sparse_step1 = None
    for steps in (0, 1, 2, 10):
        baseline = None
        for ranks in (1, 2, 4):
            result, captured = run(
                args.solver,
                args.run_root / "sparse",
                steps,
                ranks,
                baseline,
                packages["sparse"],
                nu=0.02,
                expected_cells=CELLS,
            )
            if ranks == 1:
                baseline = captured
                if steps == 1:
                    sparse_step1 = captured
                    if cell_storage(
                        packages["sparse"], captured, (6, 6, 6)
                    ) == cell_storage(packages["plain"], plain_field, (6, 6, 6)):
                        raise ValueError("Sponge had no effect in the overlap support")
                    if cell_storage(
                        packages["sparse"], captured, (20, 10, 6)
                    ) != cell_storage(packages["plain"], plain_field, (20, 10, 6)):
                        raise ValueError(
                            "Cell outside sponge changed on the first step"
                        )
            report["runs"].append({"kind": "sparse", **result})
            print(f"sparse sponge: {ranks} ranks, {steps} steps passed", flush=True)
    if sparse_step1 is None:
        raise ValueError("Missing one-step sparse field reference")
    for ranks in (1, 4):
        directory = args.run_root / f"sparse_preprocess_rank{ranks}"
        directory.mkdir()
        inputs = directory / "inputs"
        package = directory / "package"
        write_inputs(inputs, True)
        with (directory / "preprocess.log").open("w") as log:
            subprocess.run(
                [
                    "mpirun",
                    "-np",
                    str(ranks),
                    str(args.preprocess),
                    str(inputs),
                    f"package.path={package}",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V17":
            raise ValueError(f"{ranks}-rank preprocessing did not write V17")
        result, _ = run(
            args.solver,
            directory,
            1,
            1,
            sparse_step1,
            package,
            nu=0.02,
            expected_cells=CELLS,
        )
        report["runs"].append({"kind": f"preprocess_rank{ranks}", **result})
        print(f"sparse sponge: {ranks}-rank preprocessing passed", flush=True)
    all_faces = args.run_root / "six_faces"
    all_faces.mkdir()
    inputs = all_faces / "inputs"
    package = all_faces / "package"
    write_inputs(inputs, True, all_faces=True)
    with (all_faces / "preprocess.log").open("w") as log:
        subprocess.run(
            [
                "mpirun",
                "-np",
                "2",
                str(args.preprocess),
                str(inputs),
                f"package.path={package}",
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    header = (package / "Header").read_text().splitlines()
    active = sum(
        (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1)
        for lx, ly, lz, hx, hy, hz in box_bounds(package / "SpongeStrength_H")
    )
    if header[6].split() != ["0", "6"] or active != 7552:
        raise ValueError(f"Six-face sponge metadata or sparse volume changed: {active}")
    for steps in (0, 1, 2, 10):
        baseline = None
        for ranks in (1, 2, 4):
            result, captured = run(
                args.solver,
                all_faces,
                steps,
                ranks,
                baseline,
                package,
                nu=0.02,
                expected_cells=CELLS,
            )
            if ranks == 1:
                baseline = captured
            report["runs"].append({"kind": "six_faces", **result})
            print(f"six-face sponge: {ranks} ranks, {steps} steps passed", flush=True)
    report["six_face_active_cells"] = active
    periodic_root = args.run_root / "periodic_x_y_sponge"
    periodic_root.mkdir()
    periodic_packages = {}
    for sparse in (False, True):
        name = "sponge" if sparse else "plain"
        directory = periodic_root / name
        directory.mkdir()
        inputs = directory / "inputs"
        package = directory / "package"
        write_inputs(inputs, sparse, periodic_x=True)
        with (directory / "preprocess.log").open("w") as log:
            subprocess.run(
                [
                    "mpirun",
                    "-np",
                    "2",
                    str(args.preprocess),
                    str(inputs),
                    f"package.path={package}",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        version = "LBM3D_CASE_V17" if sparse else "LBM3D_CASE_V9"
        if (package / "Complete").read_text().strip() != version:
            raise ValueError(f"Periodic-x y-face package must use {version}")
        periodic_packages[name] = package
    active = sum(
        (hx - lx + 1) * (hy - ly + 1) * (hz - lz + 1)
        for lx, ly, lz, hx, hy, hz in box_bounds(
            periodic_packages["sponge"] / "SpongeStrength_H"
        )
    )
    if active != 8 * 32 * 16:
        raise ValueError(f"Periodic-x y-face sparse volume changed: {active}")
    _, plain_field = run(
        args.solver,
        periodic_root / "plain",
        1,
        1,
        None,
        periodic_packages["plain"],
        nu=0.02,
        expected_cells=CELLS,
    )
    for steps in (0, 1, 2):
        baseline = None
        for ranks in (1, 2, 4):
            result, captured = run(
                args.solver,
                periodic_root / "sponge",
                steps,
                ranks,
                baseline,
                periodic_packages["sponge"],
                nu=0.02,
                expected_cells=CELLS,
            )
            if ranks == 1:
                baseline = captured
                if steps == 1:
                    if cell_storage(
                        periodic_packages["sponge"], captured, (20, 1, 6)
                    ) == cell_storage(
                        periodic_packages["plain"], plain_field, (20, 1, 6)
                    ):
                        raise ValueError("Periodic-x y-face sponge had no effect")
                    if cell_storage(
                        periodic_packages["sponge"], captured, (20, 12, 6)
                    ) != cell_storage(
                        periodic_packages["plain"], plain_field, (20, 12, 6)
                    ):
                        raise ValueError("Cell outside the y-face sponge changed")
            report["runs"].append({"kind": "periodic_x_y_sponge", **result})
    report["periodic_x_y_active_cells"] = active
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
