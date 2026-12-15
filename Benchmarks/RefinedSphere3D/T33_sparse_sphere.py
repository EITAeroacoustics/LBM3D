"""Run the Re=250 sphere on the reviewed four-level sparse shell layout."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from sphere_test_common import (
    RANK_WRAPPER,
    binary_stl_solid_volume,
    eb_solid_volume,
    format_real,
    sha256_file,
    write_sphere_stl,
)
from effective_plane_vtk import convert_composite_plane


HERE = Path(__file__).resolve().parent
DEFAULT_LAYOUT = HERE / "sphere_shell_r5_8_layout.txt"
D48_BINARY_STL_SHA256 = (
    "7c5729ae6e1abae4b91c9a660be048bcaebd130f147c9e35e19420f77220e65e"
)
RUN = re.compile(
    r"^LBM_RUN_REFINED package=.+ version=(\S+) units=(\S+) "
    r"ranks=(\d+) levels=(\d+) level_cells=([\d,]+) ratio=2 nu=([^\n]+)$",
    re.M,
)
DONE = re.compile(
    r"^CASE PACKAGE completed step=(\d+) time=([^ ]+) "
    r"fine_step=(\d+) level_steps=([\d,]+)$",
    re.M,
)
FLUID_MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^\n]+)$",
    re.M,
)
V23_TRANSPORT_CONTRACT = re.compile(
    r"^V23_TRANSPORT_CONTRACT boxes=(\d+) sources=(\d+) targets=(\d+) "
    r"gradients=(\d+) hash=([0-9a-f]+)$",
    re.M,
)


def layout_counts(path: Path) -> list[int]:
    with path.open() as stream:
        if stream.readline().strip() != "LBM3D_REFINEMENT_LAYOUT_V1":
            raise ValueError("Unknown sparse refinement layout format")
        level_count, box_count = map(int, stream.readline().split())
        counts = [0] * level_count
        boxes = 0
        for line in stream:
            level, x0, y0, z0, x1, y1, z1 = map(int, line.split())
            if not 0 <= level < level_count or min(x1 - x0, y1 - y0, z1 - z0) <= 0:
                raise ValueError("Sparse refinement layout contains an invalid box")
            counts[level] += (x1 - x0) * (y1 - y0) * (z1 - z0)
            boxes += 1
    if level_count not in (4, 5, 6) or boxes != box_count:
        raise ValueError("Sparse sphere layout requires four to six complete levels")
    return counts


def input_text(
    package: Path,
    layout: Path,
    subdivisions: int,
    level_count: int = 4,
    stl_file: Path | None = None,
    x_sponge_cells: tuple[int, int] | None = None,
    side_far_field: bool = False,
) -> str:
    if stl_file is None:
        stl_file = package.parent / "sphere.stl"
        write_sphere_stl(stl_file, (96.0, 96.0, 96.0), 6.0, subdivisions)
    source = "\n".join(
        (
            "geometry.prob_lo = 0 0 0",
            "geometry.prob_hi = 384 192 192",
            "geometry.is_periodic = 0 0 0"
            if side_far_field
            else "geometry.is_periodic = 0 1 1",
            "amr.n_cell = 192 96 96",
            "amr.max_level = 0",
            "amr.blocking_factor = 2",
            "amr.max_grid_size = 32",
            f"refinement.n_levels = {level_count}",
            f"refinement.layout_file = {layout}",
            "case.kind = sphere_static",
            f"surface.stl_file = {stl_file}",
            "sphere.radius = 6",
            f"sphere.subdivisions = {subdivisions}",
            "sphere.center_x = 96",
            "sphere.center_y = 96",
            "sphere.center_z = 96",
            "sphere.ux = 0.1",
            "sphere.inlet_outlet = 1",
            "sphere.wake_perturbation_amplitude = 0.01",
            f"package.path = {package}",
            "amrex.the_arena_init_size = 0",
            "",
        )
    )
    if side_far_field:
        source += "sphere.boundary_y = far_field\nsphere.boundary_z = far_field\n"
    if x_sponge_cells is not None:
        if len(x_sponge_cells) != 2 or min(x_sponge_cells) < 0:
            raise ValueError("Expected nonnegative inlet and outlet sponge thicknesses")
        for face, width in zip(("x_min", "x_max"), x_sponge_cells):
            source += f"sponge.{face}.thickness_cells = {width}\n"
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout-file", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--package-contract", type=Path)
    parser.add_argument("--transport-package-contract", type=Path)
    parser.add_argument(
        "--x-sponge-cells",
        type=int,
        nargs=2,
        metavar=("INLET", "OUTLET"),
        help="Type II L0 widths for the two open x faces",
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--gpu-devices")
    parser.add_argument("--subdivisions", type=int, default=5)
    parser.add_argument("--stl-file", type=Path)
    parser.add_argument("--metrics-interval", type=int, default=10)
    parser.add_argument("--load-interval", type=int, default=2)
    parser.add_argument("--export-center-plane", action="store_true")
    parser.add_argument("--timeout", type=float, default=14400.0)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    if args.x_sponge_cells and min(args.x_sponge_cells) < 0:
        parser.error("Inlet and outlet sponge thicknesses must be nonnegative")
    if (
        args.steps < 1
        or args.ranks not in (1, 2, 4)
        or not 0 <= args.subdivisions <= 7
        or args.metrics_interval < 1
        or args.load_interval < 1
        or args.timeout <= 0
    ):
        parser.error("Invalid steps, ranks, subdivisions, interval or timeout")

    layout = args.layout_file.resolve(strict=True)
    expected_cells = layout_counts(layout)
    if len(expected_cells) != 4:
        parser.error("T33 creates only the reviewed four-level case; use T38 for L4")
    gpu_devices = args.gpu_devices or ",".join(map(str, range(args.ranks)))
    if len(gpu_devices.split(",")) != args.ranks:
        parser.error("--gpu-devices must list one device per rank")
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    stl_file = args.stl_file.resolve(strict=True) if args.stl_file else None
    package_contract = (
        args.package_contract.resolve(strict=True) if args.package_contract else None
    )
    transport_contract = (
        args.transport_package_contract.resolve(strict=True)
        if args.transport_package_contract
        else None
    )
    # Both optional checks run with 1, 2 and 4 ranks, independent of the solver.
    contract_devices = (
        gpu_devices.split(",") if args.gpu_devices else list(map(str, range(4)))
    )
    if (package_contract or transport_contract) and len(contract_devices) < 4:
        parser.error("Package contract checks need four GPU IDs in --gpu-devices")
    args.output.mkdir(parents=True, exist_ok=False)
    package = args.output / "package"
    input_path = args.output / "inputs"
    local_layout = args.output / "refinement_layout.txt"
    shutil.copyfile(layout, local_layout)
    input_path.write_text(
        input_text(
            package,
            local_layout,
            args.subdivisions,
            stl_file=stl_file,
            x_sponge_cells=tuple(args.x_sponge_cells) if args.x_sponge_cells else None,
        )
    )
    surface_path = stl_file or args.output / "sphere.stl"
    surface_sha256 = sha256_file(surface_path)
    if args.subdivisions == 5:
        if surface_sha256 != D48_BINARY_STL_SHA256:
            raise ValueError("D48 binary STL differs from the frozen mesh")
    reference_solid_volume = (
        binary_stl_solid_volume(surface_path) if args.subdivisions == 5 else None
    )
    package_version = "LBM3D_CASE_V23"

    env = os.environ.copy()
    env["LBM_GPU_MAP"] = gpu_devices
    preprocess_env = os.environ.copy()
    preprocess_env.pop("LBM_GPU_MAP", None)
    preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    nu = 0.1 * 12.0 / 250.0
    report: dict = {
        "status": "running",
        "purpose": "Sparse shell structural pilot, not Re=250 physical acceptance",
        "geometry": {
            "domain": [384, 192, 192],
            "base_cells": [192, 96, 96],
            "cell_widths": [2.0, 1.0, 0.5, 0.25],
            "sphere_radius": 6.0,
        },
        "layout_sha256": sha256_file(local_layout),
        "expected_level_cells": expected_cells,
        "ranks": args.ranks,
        "steps": args.steps,
        "subdivisions": args.subdivisions,
        "x_sponge_cells": args.x_sponge_cells or [0, 0],
        "preprocess_sha256": sha256_file(preprocess),
        "solver_sha256": sha256_file(solver),
    }
    report["stl_file_sha256"] = surface_sha256
    if package_contract is not None:
        report["package_contract_sha256"] = sha256_file(package_contract)
    if transport_contract is not None:
        report["transport_package_contract_sha256"] = sha256_file(transport_contract)
    if reference_solid_volume is not None:
        report["reference_solid_volume"] = reference_solid_volume
    result_path = args.output / "result.json"

    def save() -> None:
        result_path.write_text(json.dumps(report, indent=2) + "\n")

    def command(binary: Path, *options: str, gpu: bool) -> list[str]:
        arguments = [
            args.mpirun,
            "-np",
            str(args.ranks),
        ]
        if gpu:
            arguments.extend(("python3", str(RANK_WRAPPER)))
        arguments.extend((str(binary), str(input_path), *options))
        return arguments

    try:
        save()
        for phase, binary, options in (
            ("preprocess", preprocess, ()),
            (
                "solver",
                solver,
                (
                    f"physics.nu={format_real(nu)}",
                    f"max_step={args.steps}",
                    f"lbm3d.progress_interval={max(1, args.steps // 4)}",
                    f"lbm3d.metrics_interval={args.metrics_interval}",
                    f"ibm.load_interval={args.load_interval}",
                    "amrex.the_arena_init_size=0",
                    *(
                        (
                            f"lbm3d.sample_plane_path={args.output / 'center_y.vtk'}",
                            "lbm3d.sample_plane_axis=1",
                            "lbm3d.sample_plane_position=96",
                            f"lbm3d.sample_plane2_path={args.output / 'center_z.vtk'}",
                            "lbm3d.sample_plane2_axis=2",
                            "lbm3d.sample_plane2_position=96",
                        )
                        if args.export_center_plane
                        else ()
                    ),
                ),
            ),
        ):
            logfile = args.output / f"{phase}.log"
            phase_command = command(binary, *options, gpu=phase == "solver")
            start = time.perf_counter()
            with logfile.open("w") as output:
                completed = subprocess.run(
                    phase_command,
                    env=env if phase == "solver" else preprocess_env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                    check=False,
                )
            report[f"{phase}_seconds"] = time.perf_counter() - start
            report[f"{phase}_command"] = phase_command
            if completed.returncode:
                raise RuntimeError(f"{phase} failed; see {logfile}")
            if phase == "preprocess":
                if (package / "Complete").read_text().strip() != package_version:
                    raise ValueError("Preprocess completed the wrong case version")
                report["package_header_sha256"] = sha256_file(package / "Header")
                discrete_volume = eb_solid_volume(package, local_layout, 8.0)
                report["eb_solid_volume"] = discrete_volume
                if reference_solid_volume is not None:
                    report["eb_minus_stl_volume"] = (
                        discrete_volume - reference_solid_volume
                    )
                if package_contract:
                    volumes = []
                    level_records = []
                    for rank_count in (1, 2, 4):
                        contract_env = env.copy()
                        contract_env["LBM_GPU_MAP"] = ",".join(
                            contract_devices[:rank_count]
                        )
                        contract_log = (
                            args.output / f"package_contract_{rank_count}.log"
                        )
                        contract_command = [
                            args.mpirun,
                            "-np",
                            str(rank_count),
                            "python3",
                            str(RANK_WRAPPER),
                            str(package_contract),
                            str(input_path),
                        ]
                        with contract_log.open("w") as output:
                            completed = subprocess.run(
                                contract_command,
                                env=contract_env,
                                stdout=output,
                                stderr=subprocess.STDOUT,
                                timeout=args.timeout,
                                check=False,
                            )
                        text = contract_log.read_text(errors="replace")
                        match = re.search(
                            rf"REFINEMENT_PACKAGE_PASS ranks={rank_count} .*"
                            r"composite_solid_volume=([^\s]+)",
                            text,
                        )
                        if completed.returncode or match is None:
                            raise RuntimeError(
                                f"Sphere package contract failed with {rank_count} ranks"
                            )
                        volumes.append(float(match.group(1)))
                        rank_levels = []
                        for level in range(4):
                            macro_hash = re.search(
                                rf"\blevel{level}_macro_hash=([0-9a-f]+)\b", text
                            )
                            fluid_cells = re.search(
                                rf"\blevel{level}_fluid_cells=(\d+)\b", text
                            )
                            solid_volume = re.search(
                                rf"\blevel{level}_solid_volume=([^\s]+)", text
                            )
                            if any(
                                item is None
                                for item in (macro_hash, fluid_cells, solid_volume)
                            ):
                                raise ValueError(
                                    f"Rank {rank_count} omitted level {level} "
                                    "field or fluid-volume data"
                                )
                            rank_levels.append(
                                {
                                    "macro_hash": macro_hash.group(1),
                                    "fluid_cells": int(fluid_cells.group(1)),
                                    "solid_volume": float(solid_volume.group(1)),
                                }
                            )
                        level_records.append(rank_levels)
                    if not all(
                        math.isclose(volume, volumes[0], rel_tol=1.0e-12)
                        for volume in volumes
                    ):
                        raise ValueError("Sphere solid volume changes with MPI ranks")
                    for rank_levels in level_records[1:]:
                        for first, other in zip(level_records[0], rank_levels):
                            if (
                                first["macro_hash"] != other["macro_hash"]
                                or first["fluid_cells"] != other["fluid_cells"]
                                or not math.isclose(
                                    first["solid_volume"],
                                    other["solid_volume"],
                                    rel_tol=1.0e-12,
                                )
                            ):
                                raise ValueError(
                                    "Sphere macro field or effective fluid data "
                                    "changes with MPI ranks"
                                )
                    if not all(
                        math.isclose(
                            volume,
                            discrete_volume,
                            rel_tol=0.0,
                            abs_tol=1.0e-8,
                        )
                        for volume in volumes
                    ):
                        raise ValueError(
                            "Composite solid volume differs from V23 fluid records"
                        )
                    report["package_contract_solid_volumes"] = volumes
                    report["package_contract_levels"] = level_records[0]
                if transport_contract:
                    transport_records = []
                    for rank_count in (1, 2, 4):
                        contract_env = env.copy()
                        contract_env["LBM_GPU_MAP"] = ",".join(
                            contract_devices[:rank_count]
                        )
                        contract_log = (
                            args.output / f"transport_contract_{rank_count}.log"
                        )
                        contract_command = [
                            args.mpirun,
                            "-np",
                            str(rank_count),
                            "python3",
                            str(RANK_WRAPPER),
                            str(transport_contract),
                            str(input_path),
                        ]
                        with contract_log.open("w") as output:
                            completed = subprocess.run(
                                contract_command,
                                env=contract_env,
                                stdout=output,
                                stderr=subprocess.STDOUT,
                                timeout=args.timeout,
                                check=False,
                            )
                        match = V23_TRANSPORT_CONTRACT.search(
                            contract_log.read_text(errors="replace")
                        )
                        if completed.returncode or match is None:
                            raise RuntimeError(
                                f"V23 transport package contract failed with {rank_count} ranks"
                            )
                        record = {
                            "boxes": int(match.group(1)),
                            "sources": int(match.group(2)),
                            "targets": int(match.group(3)),
                            "gradients": int(match.group(4)),
                            "hash": match.group(5),
                        }
                        if any(
                            record[key] <= 0 for key in ("boxes", "sources", "targets")
                        ):
                            raise ValueError("V23 transport package is empty")
                        transport_records.append(record)
                    if any(
                        record != transport_records[0]
                        for record in transport_records[1:]
                    ):
                        raise ValueError("V23 transport package changes with MPI ranks")
                    report["transport_package_contract"] = transport_records[0]
                    report["transport_package_contract_ranks"] = [1, 2, 4]
                save()

        log = (args.output / "solver.log").read_text(errors="replace")
        run = RUN.search(log)
        done = DONE.search(log)
        fluid = list(FLUID_MASS.finditer(log))
        fluid = fluid[-1] if fluid else None
        if run is None or done is None or fluid is None:
            raise ValueError("Refined solver did not print complete state")
        actual_cells = [int(value) for value in run.group(5).split(",")]
        level_steps = [int(value) for value in done.group(4).split(",")]
        if (
            run.group(1) != package_version
            or run.group(2) != "dimensionless"
            or int(run.group(3)) != args.ranks
            or int(run.group(4)) != 4
            or actual_cells != expected_cells
            or int(done.group(1)) != args.steps
            or int(done.group(3)) != level_steps[-1]
            or level_steps != [args.steps * (1 << level) for level in range(4)]
            or int(fluid.group(1)) != args.steps
            or not math.isfinite(float(fluid.group(2)))
            or float(fluid.group(2)) <= 0.0
            or not math.isfinite(float(fluid.group(3)))
            or float(fluid.group(3)) <= 0.0
        ):
            raise ValueError("Sparse solver state differs from the requested case")
        report["level_cells"] = actual_cells
        report["level_steps"] = level_steps
        report["final_fluid_volume"] = float(fluid.group(2))
        report["final_fluid_mass"] = float(fluid.group(3))
        report["final_solid_volume"] = (
            math.prod(report["geometry"]["domain"]) - report["final_fluid_volume"]
        )
        if not math.isclose(
            report["final_solid_volume"],
            report["eb_solid_volume"],
            rel_tol=0.0,
            abs_tol=1.0e-6,
        ):
            raise ValueError("Final volume differs from V23 fluid records")
        report["solver_log_sha256"] = sha256_file(args.output / "solver.log")
        if args.export_center_plane:
            center = args.output / "center_y.vtk"
            actual = args.output / "center_y_actual_grid.vtk"
            report["center_plane"] = convert_composite_plane(center, actual)
            report["center_plane_sha256"] = sha256_file(actual)
            center_xy = args.output / "center_z.vtk"
            actual_xy = args.output / "center_z_actual_grid.vtk"
            report["center_xy_plane"] = convert_composite_plane(center_xy, actual_xy)
            report["center_xy_plane_sha256"] = sha256_file(actual_xy)
        report["status"] = "complete"
        save()
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
