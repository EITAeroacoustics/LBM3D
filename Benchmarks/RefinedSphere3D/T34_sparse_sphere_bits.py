"""Check supported sparse-sphere AA storage across 1, 2 and 4 MPI ranks."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import RANK_WRAPPER, run_stream, sha256_file  # noqa: E402
from sphere_test_common import (  # noqa: E402
    REFINED_CHECK as CHECK,
    REFINED_LOAD as LOAD,
    binary_stl_solid_volume,
    eb_sponge_faces,
    eb_solid_volume,
    parse_loads,
    same_loads,
)
from T33_sparse_sphere import (  # noqa: E402
    D48_BINARY_STL_SHA256,
    DEFAULT_LAYOUT,
    layout_counts,
)


STEPS = (0, 1, 2, 10)
RANKS = (1, 2, 4)
POPULATION_BYTES = 4
SMALL_SPHERE_BINARY_STL_SHA256 = (
    "1dfe9ba6c39b06d9943e5f82952c85231d8afd25e190e8c52fada59d5f7e152f"
)
FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=(\d+) cells=([\d,]+) bytes=(\d+)$", re.M
)
LEDGER = re.compile(
    r"^REFINED_SURFEL_LEDGER step=(\d+) mass_residual=([^ ]+) "
    r"momentum_residual=([^,]+),([^,]+),([^ ]+) fluid_mass=([^ ]+) "
    r"body_impulse=([^,]+),([^,]+),([^ ]+) "
    r"open_exchange=([^,]+),([^,]+),([^,]+),([^\n]+)$",
    re.M,
)


def surfel_exits(log: str, ranks: int, trace: dict | None = None) -> dict:
    """Rank-local teardown is independent of root's PASS and launcher status."""
    records = re.findall(
        r"^REFINED_SURFEL_EXIT rank=(\d+) pid=([1-9]\d*) teardown_us=(\d+)$", log, re.M
    )
    exits = {rank: {"pid": pid, "teardown_us": int(us)} for rank, pid, us in records}
    if (
        log.count("REFINED_SURFEL_EXIT") != ranks
        or set(exits) != {str(rank) for rank in range(ranks)}
        or "finwait timeout fired" in log
    ):
        raise ValueError("Incomplete rank teardown or PMIx timeout")
    if trace is not None and any(
        trace["ranks"].get(rank, {}).get("pid") != row["pid"]
        for rank, row in exits.items()
    ):
        raise ValueError("Rank teardown PID differs from PMPI trace")
    return exits


def input_path(text: str, name: str, inputs: Path) -> Path:
    values = re.findall(rf"^{re.escape(name)}\s*=\s*(\S+)\s*$", text, re.M)
    if len(values) != 1:
        raise ValueError(f"Expected one {name} entry in {inputs}")
    path = Path(values[0])
    if not path.is_absolute() and not path.exists():
        path = inputs.parent / path
    return path.resolve(strict=True)


D96_BOX_LAYOUT_SHA256 = (
    "aabd6360946860cf78a2d86d9e7c61602fdf332cd20313bfcf4da8abce3ec33b"
)


def reviewed_box_wake(text: str, boundaries: tuple, faces: dict, layout: Path) -> bool:
    return (
        boundaries == (2, 3, 4, 4, 4, 4)
        and input_values(text, "geometry.is_periodic", int) == (0, 0, 0)
        and all(
            input_values(text, f"sphere.boundary_{axis}", str) == ("far_field",)
            for axis in "yz"
        )
        and input_values(text, "refinement.n_levels", int) == (5,)
        and input_values(text, "sphere.ux", float) == (0.1,)
        and input_values(text, "sphere.wake_perturbation_amplitude", float) == (0.01,)
        and faces
        == {
            f"{axis}_{side}": {"thickness_cells": 12, "maximum_strength": 0.15}
            for axis in "xyz"
            for side in ("min", "max")
        }
        and sha256_file(layout)
        in (
            D96_BOX_LAYOUT_SHA256,
            "ffbe05305cfd55a9f49b314d728429135afc058f5207f8888241ed61401dfb98",
        )
    )


def reviewed_sphere_geometry(text: str) -> bool:
    return (
        input_values(text, "geometry.prob_lo", float) == (0.0, 0.0, 0.0)
        and input_values(text, "geometry.prob_hi", float) == (384.0, 192.0, 192.0)
        and (
            input_values(text, "geometry.is_periodic", int) == (0, 1, 1)
            or (
                input_values(text, "geometry.is_periodic", int) == (0, 0, 0)
                and (
                    all(
                        input_values(text, f"sphere.boundary_{axis}", str)
                        == ("far_field",)
                        for axis in "yz"
                    )
                    or all(
                        input_values(text, f"sphere.boundary_{axis}", str)
                        == ("symmetry",)
                        for axis in "yz"
                    )
                )
            )
        )
        and input_values(text, "amr.n_cell", int) == (192, 96, 96)
        and input_values(text, "sphere.radius", float) == (6.0,)
        and input_values(text, "sphere.center_x", float) == (96.0,)
        and input_values(text, "sphere.center_y", float) == (96.0,)
        and input_values(text, "sphere.center_z", float) == (96.0,)
        and input_values(text, "sphere.subdivisions", int) == (5,)
        and input_values(text, "sphere.inlet_outlet", int) == (1,)
    )


def reviewed_small_sphere_geometry(
    text: str, sparse_sponge: bool = False, mixed: bool = False
) -> bool:
    widths = (2, 2) if mixed else (4, 0) if sparse_sponge else (0, 0)
    return (
        input_values(text, "geometry.prob_lo", float) == (0.0, 0.0, 0.0)
        and input_values(text, "geometry.prob_hi", float) == (32.0, 32.0, 32.0)
        and (
            input_values(text, "geometry.is_periodic", int) == (0, 1, 1)
            or (
                input_values(text, "geometry.is_periodic", int) == (0, 0, 0)
                and (
                    mixed
                    or all(
                        input_values(text, f"sphere.boundary_{axis}", str)
                        == ("far_field",)
                        for axis in "yz"
                    )
                    or all(
                        input_values(text, f"sphere.boundary_{axis}", str)
                        == ("symmetry",)
                        for axis in "yz"
                    )
                )
            )
        )
        and input_values(text, "amr.n_cell", int) == (32, 32, 32)
        and input_values(text, "sphere.radius", float) == (0.75,)
        and all(
            input_values(text, f"sphere.center_{axis}", float) == (16.0,)
            for axis in "xyz"
        )
        and input_values(text, "sphere.subdivisions", int) == (2,)
        and input_values(text, "sphere.ux", float) == (0.02,)
        and input_values(text, "sphere.inlet_outlet", int) == (1,)
        and input_sponge_thicknesses(text) == widths
        and input_values(text, "refinement.n_levels", int) == (4,)
        and input_values(text, "amr.max_grid_size", int) == (32,)
        and input_values(text, "amr.blocking_factor", int) == (2,)
    )


def input_values(text: str, name: str, cast: type) -> tuple:
    matches = re.findall(rf"^{re.escape(name)}\s*=\s*(.*?)\s*$", text, re.M)
    return (
        tuple(cast(value) for value in matches[0].split()) if len(matches) == 1 else ()
    )


def input_sponge_thicknesses(text: str) -> tuple[int, int]:
    inlet = input_values(text, "sponge.x_min.thickness_cells", int)
    outlet = input_values(text, "sponge.x_max.thickness_cells", int)
    return (inlet or (0,))[0], (outlet or (0,))[0]


def manifest_geometry(
    manifest_path: Path, text: str, inputs: Path, layout: Path
) -> tuple[float, float]:
    manifest = json.loads(manifest_path.read_text())
    prob_lo = input_values(text, "geometry.prob_lo", float)
    prob_hi = input_values(text, "geometry.prob_hi", float)
    base_cells = input_values(text, "amr.n_cell", int)
    center = tuple(
        input_values(text, f"sphere.center_{axis}", float)[0] for axis in "xyz"
    )
    diameter = 2.0 * input_values(text, "sphere.radius", float)[0]
    speed = input_values(text, "sphere.ux", float)[0]
    widths = tuple(
        (hi - lo) / count for lo, hi, count in zip(prob_lo, prob_hi, base_cells)
    )
    if (
        manifest["status"] != "prepared_not_run"
        or manifest["input_sha256"] != sha256_file(inputs)
        or manifest["layout_sha256"] != sha256_file(layout)
        or prob_lo != tuple(manifest["prob_lo"])
        or prob_hi != tuple(manifest["prob_hi"])
        or base_cells != tuple(manifest["base_cells"])
        or center != tuple(manifest["sphere_center"])
        or diameter != manifest["sphere_diameter"]
        or speed != manifest["speed"]
        or input_values(text, "sphere.subdivisions", int)
        != (manifest["sphere_subdivisions"],)
        or input_sponge_thicknesses(text)
        != (
            manifest.get("x_min_sponge_thickness_cells", 0),
            manifest.get("x_max_sponge_thickness_cells", 0),
        )
        or input_values(text, "geometry.is_periodic", int)
        != tuple(manifest["periodic"])
        or input_values(text, "sphere.inlet_outlet", int) != (1,)
        or input_values(text, "refinement.n_levels", int)
        != (manifest.get("level_count", 4),)
        or input_values(text, "amr.max_grid_size", int) != (32,)
        or input_values(text, "amr.blocking_factor", int) != (2,)
        or input_values(text, "sphere.wake_perturbation_amplitude", float)
        != (manifest["wake_perturbation_amplitude"],)
        or input_values(text, "case.kind", str) != ("sphere_static",)
        or diameter != 12.0
        or speed != 0.1
        or not all(math.isclose(width, manifest["coarse_width"]) for width in widths)
    ):
        raise ValueError("Case input or layout differs from the sphere manifest")
    domain_volume = math.prod(hi - lo for lo, hi in zip(prob_lo, prob_hi))
    reynolds = manifest["reynolds"]
    if not math.isfinite(reynolds) or reynolds <= 0.0:
        raise ValueError("Sphere manifest has invalid Reynolds number")
    viscosity = speed * diameter / reynolds
    runtime_viscosity = float(manifest["runtime_viscosity_required"])
    if domain_volume <= 0.0 or not math.isclose(
        viscosity,
        runtime_viscosity,
        rel_tol=1.0e-12,
    ):
        raise ValueError("Sphere manifest has invalid domain volume or viscosity")
    return domain_volume, runtime_viscosity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed-layout", type=Path)
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--small-sphere", action="store_true")
    parser.add_argument("--gpu-devices")
    parser.add_argument(
        "--two-gpu",
        action="store_true",
        help="Limited regression on 1 and 2 ranks only",
    )
    parser.add_argument("--no-loads", action="store_true")
    parser.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument(
        "--mpi-exit-trace",
        type=Path,
        metavar="LIB",
        help="Linux/Open MPI 4 diagnostic PMPI library (requires strace)",
    )
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--smagorinsky-cs", type=float)
    args = parser.parse_args()
    if args.smagorinsky_cs is not None and not (0 <= args.smagorinsky_cs < math.inf):
        parser.error("expected finite nonnegative --smagorinsky-cs")
    rank_counts = (1, 2) if args.two_gpu else RANKS
    count = max(rank_counts)
    if args.gpu_devices is None:
        sys.path.insert(0, str(HERE.parent / "TGV3D"))
        from rank_gpu import selected_devices

        devices = selected_devices(os.environ, count, "0,1,2,3")
    else:
        devices = [device.strip() for device in args.gpu_devices.split(",")]
    if (
        len(devices) != count
        or len(set(devices)) != count
        or not all(devices)
        or not 0 < args.timeout < math.inf
    ):
        parser.error(f"Specify {count} distinct GPU IDs and a positive timeout")
    if tuple(args.steps) != tuple(sorted(set(args.steps))):
        parser.error("--steps must be strictly increasing without duplicates")
    if args.small_sphere and args.case_manifest is not None:
        parser.error("--small-sphere cannot be combined with --case-manifest")

    contract = args.contract.resolve(strict=True)
    if args.mpi_exit_trace:
        sys.path.insert(0, str(HERE.parents[1] / "Tests/Core"))
        from trace_mpi_exit import inspect_exit, trace_command

        trace_library = args.mpi_exit_trace.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    input_text = inputs.read_text()
    package = input_path(input_text, "package.path", inputs)
    layout = input_path(
        input_text,
        "refinement.layout_output"
        if "refinement.layout_output" in input_text
        else "refinement.layout_file",
        inputs,
    )
    version = (package / "Complete").read_text().strip()
    header_lines = (package / "Header").read_text().splitlines()
    sponge_faces = eb_sponge_faces(header_lines, input_text)
    sparse_sponge = bool(sponge_faces)
    boundary_codes = tuple(int(value) for value in header_lines[2].split())
    mixed = boundary_codes == (2, 3, 5, 5, 4, 4)
    if mixed and args.small_sphere:
        if (
            input_values(input_text, "sphere.boundary_y", str) != ("symmetry",)
            or input_values(input_text, "sphere.boundary_z", str) != ("far_field",)
            or sponge_faces
            != {
                f"{axis}_{side}": {"thickness_cells": 2, "maximum_strength": 0.15}
                for axis in "xyz"
                for side in ("min", "max")
            }
        ):
            raise ValueError(
                "Mixed small sphere requires y mirrors, z far fields and six two-cell sponges"
            )
    periodic_side_faces = boundary_codes[2:] == (0, 0, 0, 0)
    ledger_available = periodic_side_faces and not sparse_sponge
    case_manifest = (
        args.case_manifest.resolve(strict=True)
        if args.case_manifest is not None
        else None
    )
    reviewed_layout = (
        args.reviewed_layout.resolve(strict=True)
        if args.reviewed_layout is not None
        else layout
        if case_manifest is not None
        else DEFAULT_LAYOUT
    )
    if (
        (
            boundary_codes[2:] == (4, 4, 4, 4)
            and any(
                input_values(input_text, f"sphere.boundary_{axis}", str)
                != ("far_field",)
                for axis in "yz"
            )
        )
        or (
            boundary_codes[2:] == (5, 5, 5, 5)
            and any(
                input_values(input_text, f"sphere.boundary_{axis}", str)
                != ("symmetry",)
                for axis in "yz"
            )
        )
        or (
            sparse_sponge
            and args.small_sphere
            and not mixed
            and case_manifest is None
            and (
                input_values(input_text, "sponge.x_min.thickness_cells", int) != (4,)
                or input_values(input_text, "sponge.x_min.maximum_strength", float)
                != (0.15,)
                or input_values(input_text, "sponge.y_min.thickness_cells", int) != (4,)
                or input_values(input_text, "sponge.y_min.maximum_strength", float)
                != (0.20,)
            )
        )
        or (
            sparse_sponge
            and not args.small_sphere
            and case_manifest is None
            and (not periodic_side_faces or set(sponge_faces) - {"x_min", "x_max"})
            and not reviewed_box_wake(input_text, boundary_codes, sponge_faces, layout)
        )
        or header_lines[0] != version
        or sha256_file(layout) != sha256_file(reviewed_layout)
        or (
            case_manifest is None
            and not (
                reviewed_small_sphere_geometry(input_text, sparse_sponge, mixed)
                if args.small_sphere
                else reviewed_sphere_geometry(input_text)
            )
        )
    ):
        raise ValueError("T34 requires the reviewed sparse-sphere package")
    if args.small_sphere:
        domain_volume = 32.0**3
        viscosity = 0.1
    elif case_manifest is None:
        domain_volume = 384.0 * 192.0 * 192.0
        viscosity = 0.0048
    else:
        domain_volume, viscosity = manifest_geometry(
            case_manifest, input_text, inputs, layout
        )
    viscosity_option = (
        "0.1"
        if args.small_sphere
        else "0.0048"
        if case_manifest is None
        else f"{viscosity:.17g}"
    )
    level_cells = layout_counts(layout)
    level_count = len(level_cells)
    level_bytes = [cells * 19 * POPULATION_BYTES for cells in level_cells]
    field_bytes = sum(level_bytes)
    surface_file = input_path(input_text, "surface.stl_file", inputs)
    surface_sha256 = sha256_file(surface_file)
    if args.small_sphere and surface_sha256 != SMALL_SPHERE_BINARY_STL_SHA256:
        raise ValueError("T34 small-sphere binary STL differs from the frozen mesh")
    if case_manifest is None and not args.small_sphere:
        if surface_sha256 != D48_BINARY_STL_SHA256:
            raise ValueError("T34 D48 binary STL differs from the frozen mesh")
    base_cells = math.prod(input_values(input_text, "amr.n_cell", int))
    solid_volume = eb_solid_volume(package, layout, domain_volume / base_cells)
    reference_fluid_volume = domain_volume - solid_volume

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "smagorinsky_cs": args.smagorinsky_cs,
        "package_version": version,
        "package": str(package),
        "package_header_sha256": sha256_file(package / "Header"),
        "layout_sha256": sha256_file(layout),
        "reviewed_layout": str(reviewed_layout),
        "case_manifest": str(case_manifest) if case_manifest is not None else None,
        "small_sphere": args.small_sphere,
        "contract_sha256": sha256_file(contract),
        "input_sha256": sha256_file(inputs),
        "stl_file_sha256": surface_sha256,
        "gpu_devices": devices,
        "requested_ranks": rank_counts,
        "stl_solid_volume": binary_stl_solid_volume(surface_file),
        "reference_solid_volume": solid_volume,
        "reference_fluid_volume": reference_fluid_volume,
        "level_cells": level_cells,
        "field_bytes": field_bytes,
        "collect_loads": not args.no_loads,
        "x_boundary_ledger_available": ledger_available,
        "sponge_faces": sponge_faces,
        "requested_steps": args.steps,
        "runs": [],
    }
    result_path = args.output / "result.json"
    if args.mpi_exit_trace:
        report["trace_sha256"] = sha256_file(trace_library)

    def save() -> None:
        staged = result_path.with_suffix(".tmp")
        staged.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(result_path)

    try:
        save()
        zero_sha256 = None
        for steps in args.steps:
            reference = None
            for ranks in rank_counts:
                label = f"step{steps}-rank{ranks}"
                log_path = args.output / f"{label}.log"
                launcher = [
                    args.mpirun,
                    "-np",
                    str(ranks),
                    "python3",
                    str(RANK_WRAPPER),
                ]
                program = [
                    str(contract),
                    str(inputs),
                    f"physics.nu={viscosity_option}",
                    "amrex.the_arena_init_size=0",
                    f"test.steps={steps}",
                    f"test.collect_loads={int(not args.no_loads)}",
                ]
                if args.smagorinsky_cs is not None:
                    program.append(f"test.smagorinsky_cs={args.smagorinsky_cs}")
                command = launcher + program
                if args.mpi_exit_trace:
                    wait_path = args.output / f"{label}.wait.log"
                    command = trace_command(launcher, trace_library, program, wait_path)
                # A complete field and PASS marker can precede an MPI failure.
                # Keep that same attempt's evidence, even on a short read.
                observation = {
                    "steps": steps,
                    "ranks": ranks,
                    "log": str(log_path),
                    "command": command,
                    "cwd": str(Path.cwd()),
                    "gpu_map": ",".join(devices[:ranks]),
                    "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
                    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                    "expected_bytes": field_bytes,
                }
                report["active_run"] = observation
                save()
                try:
                    exit_code, log, _ = run_stream(
                        command,
                        observation["gpu_map"],
                        field_bytes,
                        log_path,
                        args.timeout,
                        "LBM_REFINEMENT_FIELD_FIFO",
                        observation=observation,
                        level_bytes=level_bytes,
                    )
                finally:
                    if log_path.is_file():
                        observation["log_sha256"] = sha256_file(log_path)
                    if args.mpi_exit_trace:
                        observation["exit_trace"] = inspect_exit(
                            log_path.read_text(errors="replace")
                            if log_path.is_file()
                            else "",
                            wait_path.read_text(errors="replace")
                            if wait_path.is_file()
                            else "",
                            observation.get("launcher_status"),
                            rank_count=ranks,
                            surfel=True,
                            require_pmix=True,
                        )
                if args.mpi_exit_trace and observation["exit_trace"]["issues"]:
                    raise RuntimeError(f"Incomplete MPI shutdown evidence: {log_path}")
                observation["rank_exits"] = surfel_exits(
                    log, ranks, observation.get("exit_trace")
                )
                marker = FIELD.search(log)
                check = CHECK.search(log)
                if (
                    exit_code != 0
                    or marker is None
                    or check is None
                    or log.splitlines().count("REFINED_SURFEL_PASS") != 1
                    or "exiting improperly" in log
                ):
                    raise RuntimeError(f"Sparse Surfel contract failed: {log_path}")
                actual_cells = [int(value) for value in marker.group(2).split(",")]
                level_steps = [int(value) for value in check.group(3).split(",")]
                time = float(check.group(4))
                coarse_dt = float(check.group(5))
                fluid_volume = float(check.group(6))
                fluid_mass = float(check.group(7))
                if (
                    int(marker.group(1)) != level_count
                    or actual_cells != level_cells
                    or int(marker.group(3)) != field_bytes
                    or int(check.group(1)) != ranks
                    or int(check.group(2)) != 1
                    or level_steps
                    != [steps * (1 << level) for level in range(level_count)]
                    or not math.isfinite(time)
                    or not math.isfinite(coarse_dt)
                    or coarse_dt <= 0.0
                    or abs(time - steps * coarse_dt) > 1.0e-12 * max(1.0, time)
                    or not math.isfinite(fluid_volume)
                    or abs(fluid_volume - reference_fluid_volume) > 1.0e-6
                    or not 0.0 < fluid_mass < 2.0 * fluid_volume
                ):
                    raise ValueError(f"Invalid sparse sphere state: {log_path}")
                if args.no_loads and LOAD.search(log):
                    raise ValueError(f"Disabled loads were printed: {log_path}")
                loads = [] if args.no_loads else parse_loads(log, LOAD, steps)
                ledger = []
                if ledger_available and not args.no_loads:
                    markers = list(LEDGER.finditer(log))
                    if [int(marker.group(1)) for marker in markers] != list(
                        range(1, steps + 1)
                    ):
                        raise ValueError(f"Incomplete momentum ledger: {log_path}")
                    for marker in markers:
                        mass = float(marker.group(6))
                        residual = [float(marker.group(index)) for index in range(2, 6)]
                        body_impulse = [
                            float(marker.group(index)) for index in range(7, 10)
                        ]
                        open_exchange = [
                            float(marker.group(index)) for index in range(10, 14)
                        ]
                        if (
                            not math.isfinite(mass)
                            or mass <= 0.0
                            or any(
                                not math.isfinite(value) or abs(value) > 1.0e-9 * mass
                                for value in residual
                            )
                            or any(
                                not math.isfinite(value)
                                for value in body_impulse + open_exchange
                            )
                        ):
                            raise ValueError(f"Momentum ledger failed: {log_path}")
                        ledger.append(
                            {
                                "step": int(marker.group(1)),
                                "residual": residual,
                                "body_impulse": body_impulse,
                                "open_exchange": open_exchange,
                            }
                        )
                elif LEDGER.search(log):
                    raise ValueError(f"Unexpected momentum ledger: {log_path}")
                field_sha256 = observation["field_sha256"]
                level_sha256 = observation["level_sha256"]
                if reference is None:
                    reference = (field_sha256, level_sha256, fluid_mass, loads)
                elif (
                    field_sha256 != reference[0]
                    or level_sha256 != reference[1]
                    or abs(fluid_mass - reference[2]) > 1.0e-10 * fluid_volume
                    or not same_loads(loads, reference[3])
                ):
                    raise ValueError(f"Rank-dependent sparse sphere state: {log_path}")
                if steps == 0 and ranks == 1:
                    zero_sha256 = field_sha256
                if (
                    steps == 1
                    and ranks == 1
                    and zero_sha256 is not None
                    and field_sha256 == zero_sha256
                ):
                    raise ValueError("AA storage did not advance after one coarse step")
                run_report = {
                    **report.pop("active_run"),
                    "level_steps": level_steps,
                    "fluid_volume": fluid_volume,
                    "fluid_mass": fluid_mass,
                    "last_load": loads[-1] if loads else None,
                }
                if ledger_available and not args.no_loads:
                    run_report["ledger"] = ledger
                report["runs"].append(run_report)
                save()
                print(f"{steps} coarse steps, {ranks} ranks passed", flush=True)
        report["status"] = "passed"
        save()
    except Exception as error:
        report["status"] = "failed"
        if "active_run" in report:
            report["failed_run"] = report.pop("active_run")
        report["error"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
