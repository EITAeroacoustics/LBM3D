"""Check V13-V16 sparse-sphere AA storage across 1, 2 and 4 MPI ranks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import RANK_WRAPPER, run_stream, sha256_file  # noqa: E402
from sphere_test_common import (  # noqa: E402
    REFINED_CHECK as CHECK,
    REFINED_LOAD as LOAD,
    parse_loads,
    same_loads,
)
from T33_sparse_sphere import DEFAULT_LAYOUT, REFERENCE_GEOMETRY, layout_counts  # noqa: E402
from T42_l5_surface_shell import sphere_solid_volume  # noqa: E402


STEPS = (0, 1, 2, 10)
RANKS = (1, 2, 4)
POPULATION_BYTES = 4
REFLECTED_VERSIONS = (
    "LBM3D_CASE_V13",
    "LBM3D_CASE_V14",
    "LBM3D_CASE_V15",
    "LBM3D_CASE_V16",
    "LBM3D_CASE_V17",
)
SMALL_SPHERE_FLUID_VOLUME = 32766.389395316633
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


def input_path(text: str, name: str, inputs: Path) -> Path:
    values = re.findall(rf"^{re.escape(name)}\s*=\s*(\S+)\s*$", text, re.M)
    if len(values) != 1:
        raise ValueError(f"Expected one {name} entry in {inputs}")
    path = Path(values[0])
    if not path.is_absolute() and not path.exists():
        path = inputs.parent / path
    return path.resolve(strict=True)


def reviewed_sphere_geometry(text: str) -> bool:
    return (
        input_values(text, "geometry.prob_lo", float) == (0.0, 0.0, 0.0)
        and input_values(text, "geometry.prob_hi", float) == (384.0, 192.0, 192.0)
        and (
            input_values(text, "geometry.is_periodic", int) == (0, 1, 1)
            or (
                input_values(text, "geometry.is_periodic", int) == (0, 0, 0)
                and input_values(text, "sphere.side_far_field", int) == (1,)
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


def reviewed_small_sphere_geometry(text: str, sparse_sponge: bool = False) -> bool:
    return (
        input_values(text, "geometry.prob_lo", float) == (0.0, 0.0, 0.0)
        and input_values(text, "geometry.prob_hi", float) == (32.0, 32.0, 32.0)
        and (
            input_values(text, "geometry.is_periodic", int) == (0, 1, 1)
            or (
                input_values(text, "geometry.is_periodic", int) == (0, 0, 0)
                and input_values(text, "sphere.side_far_field", int) == (1,)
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
        and input_sponge_widths(text) == ((0, 0) if sparse_sponge else (2, 2))
        and input_values(text, "refinement.n_levels", int) == (4,)
        and input_values(text, "amr.max_grid_size", int) == (32,)
        and input_values(text, "amr.blocking_factor", int) == (2,)
    )


def input_values(text: str, name: str, cast: type) -> tuple:
    matches = re.findall(rf"^{re.escape(name)}\s*=\s*(.*?)\s*$", text, re.M)
    return (
        tuple(cast(value) for value in matches[0].split()) if len(matches) == 1 else ()
    )


def input_sponge_widths(text: str) -> tuple[int, int]:
    shared = input_values(text, "sphere.sponge_width_cells", int)
    inlet = input_values(text, "sphere.inlet_sponge_width_cells", int)
    outlet = input_values(text, "sphere.outlet_sponge_width_cells", int)
    return (inlet or shared or (0,))[0], (outlet or shared or (0,))[0]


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
        or input_sponge_widths(text)
        != (
            manifest.get(
                "inlet_sponge_width_cells", manifest.get("sponge_width_cells")
            ),
            manifest.get(
                "outlet_sponge_width_cells", manifest.get("sponge_width_cells")
            ),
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
    parser.add_argument("--gpu-devices", default="0,1,2,3")
    parser.add_argument("--no-loads", action="store_true")
    parser.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--timeout", type=float, default=1200.0)
    args = parser.parse_args()
    devices = args.gpu_devices.split(",")
    if len(devices) != 4 or any(not device for device in devices) or args.timeout <= 0:
        parser.error("Specify four GPU IDs and a positive timeout")
    if tuple(args.steps) != tuple(sorted(set(args.steps))):
        parser.error("--steps must be strictly increasing without duplicates")
    if args.small_sphere and args.case_manifest is not None:
        parser.error("--small-sphere cannot be combined with --case-manifest")

    contract = args.contract.resolve(strict=True)
    inputs = args.inputs.resolve(strict=True)
    input_text = inputs.read_text()
    package = input_path(input_text, "package.path", inputs)
    layout = input_path(input_text, "refinement.layout_file", inputs)
    version = (package / "Complete").read_text().strip()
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
        version not in REFLECTED_VERSIONS
        or (
            version in ("LBM3D_CASE_V15", "LBM3D_CASE_V16", "LBM3D_CASE_V17")
            and input_values(input_text, "sphere.side_far_field", int) != (1,)
        )
        or (
            version == "LBM3D_CASE_V16"
            and (
                input_sponge_widths(input_text) != (0, 0)
                or input_values(input_text, "sponge.region_count", int) != (2,)
                or input_values(input_text, "sponge.maximum_combined_strength", float)
                != (0.25,)
                or input_values(input_text, "sponge.region0.lo", int) != (0, 0, 0)
                or input_values(input_text, "sponge.region0.hi", int) != (3, 31, 31)
                or input_values(input_text, "sponge.region0.normal_axis", int) != (0,)
                or input_values(input_text, "sponge.region0.upper_side", int) != (0,)
                or input_values(input_text, "sponge.region0.maximum_strength", float)
                != (0.15,)
                or input_values(input_text, "sponge.region1.lo", int) != (2, 0, 0)
                or input_values(input_text, "sponge.region1.hi", int) != (5, 31, 31)
                or input_values(input_text, "sponge.region1.normal_axis", int) != (0,)
                or input_values(input_text, "sponge.region1.upper_side", int) != (1,)
                or input_values(input_text, "sponge.region1.maximum_strength", float)
                != (0.20,)
            )
        )
        or (
            version == "LBM3D_CASE_V17"
            and (
                input_sponge_widths(input_text) != (0, 0)
                or input_values(input_text, "sponge.x_min.thickness_cells", int) != (4,)
                or input_values(input_text, "sponge.x_min.maximum_strength", float)
                != (0.15,)
                or input_values(input_text, "sponge.y_min.thickness_cells", int) != (4,)
                or input_values(input_text, "sponge.y_min.maximum_strength", float)
                != (0.20,)
            )
        )
        or (package / "Header").read_text().splitlines()[0] != version
        or sha256_file(layout) != sha256_file(reviewed_layout)
        or (
            case_manifest is None
            and not (
                reviewed_small_sphere_geometry(
                    input_text, version in ("LBM3D_CASE_V16", "LBM3D_CASE_V17")
                )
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
    subdivisions = input_values(input_text, "sphere.subdivisions", int)[0]
    if args.small_sphere:
        reference_fluid_volume = SMALL_SPHERE_FLUID_VOLUME
    elif case_manifest is not None:
        reference_fluid_volume = domain_volume - sphere_solid_volume(subdivisions)
    else:
        reference_fluid_volume = (
            domain_volume - json.loads(REFERENCE_GEOMETRY.read_text())["solid_volume"]
        )

    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "package_version": version,
        "package": str(package),
        "package_header_sha256": sha256_file(package / "Header"),
        "layout_sha256": sha256_file(layout),
        "reviewed_layout": str(reviewed_layout),
        "case_manifest": str(case_manifest) if case_manifest is not None else None,
        "small_sphere": args.small_sphere,
        "contract_sha256": sha256_file(contract),
        "input_sha256": sha256_file(inputs),
        "reference_solid_volume": domain_volume - reference_fluid_volume,
        "reference_fluid_volume": reference_fluid_volume,
        "level_cells": level_cells,
        "field_bytes": field_bytes,
        "collect_loads": not args.no_loads,
        "requested_steps": args.steps,
        "runs": [],
    }
    result_path = args.output / "result.json"

    def save() -> None:
        result_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        save()
        zero_sha256 = None
        for steps in args.steps:
            reference = None
            for ranks in RANKS:
                label = f"step{steps}-rank{ranks}"
                log_path = args.output / f"{label}.log"
                command = [
                    args.mpirun,
                    "-np",
                    str(ranks),
                    "python3",
                    str(RANK_WRAPPER),
                    str(contract),
                    str(inputs),
                    f"physics.nu={viscosity_option}",
                    "amrex.the_arena_init_size=0",
                    f"test.steps={steps}",
                    f"test.collect_loads={int(not args.no_loads)}",
                ]
                exit_code, log, field = run_stream(
                    command,
                    ",".join(devices[:ranks]),
                    field_bytes,
                    log_path,
                    args.timeout,
                    "LBM_REFINEMENT_FIELD_FIFO",
                )
                marker = FIELD.search(log)
                check = CHECK.search(log)
                if (
                    exit_code != 0
                    or marker is None
                    or check is None
                    or "REFINED_SURFEL_PASS" not in log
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
                if version in REFLECTED_VERSIONS and not args.no_loads:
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
                field_sha256 = hashlib.sha256(field).hexdigest()
                level_sha256 = []
                offset = 0
                for width in level_bytes:
                    level_sha256.append(
                        hashlib.sha256(
                            memoryview(field)[offset : offset + width]
                        ).hexdigest()
                    )
                    offset += width
                del field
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
                    "steps": steps,
                    "ranks": ranks,
                    "level_steps": level_steps,
                    "fluid_volume": fluid_volume,
                    "fluid_mass": fluid_mass,
                    "field_sha256": field_sha256,
                    "level_sha256": level_sha256,
                    "last_load": loads[-1] if loads else None,
                    "log": str(log_path),
                }
                if version in REFLECTED_VERSIONS and not args.no_loads:
                    run_report["ledger"] = ledger
                report["runs"].append(run_report)
                save()
                print(f"{steps} coarse steps, {ranks} ranks passed", flush=True)
        report["status"] = "passed"
        save()
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()
