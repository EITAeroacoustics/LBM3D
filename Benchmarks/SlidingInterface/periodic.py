"""Single-domain, triply periodic reference using the production input protocol."""

import csv
import math
from pathlib import Path

FIELDS = ("rho", "ux", "uy", "uz")
PROBE_HEADER = "coarse_step,time,point,x,y,z,level,level_step,i,j,k,rho,ux,uy,uz"


def _probe_indices(cells: int) -> tuple[int, int, int]:
    # The two corner probes exercise periodic links. The middle point is in the bulk.
    return 0, cells // 2, cells - 1


def _check_flow(velocity: tuple[float, float, float], steps: int) -> None:
    mach = math.sqrt(3) * math.hypot(*velocity)
    if type(steps) is not int or steps < 1 or len(velocity) != 3 or not mach < 0.3:
        raise ValueError("Expected steps >= 1 and three velocities with Ma < 0.3")


def write_inputs(
    directory: Path,
    cells: int,
    velocity: tuple[float, float, float],
    steps: int,
    viscosity: float,
) -> None:
    """Write a fresh uniform case, with no rotating region or immersed body."""
    _check_flow(velocity, steps)
    if (
        type(cells) is not int
        or cells < 4
        or not math.isfinite(viscosity)
        or viscosity <= 0
    ):
        raise ValueError("Expected cells >= 4 and positive finite viscosity")
    if any(directory.iterdir()):
        raise FileExistsError(f"Expected empty periodic case directory {directory}")

    factor = math.gcd(cells, 8)
    (directory / "preprocess.inputs").write_text(
        f"""case.type = uniform
package.directory = package
domain.lower_corner = 0 0 0
domain.upper_corner = {cells} {cells} {cells}
grid.cell_counts = {cells} {cells} {cells}
grid.max_block_size_cells = 32
grid.blocking_factors = {factor} {factor} {factor}
initial.density = 1.0
initial.velocity = {" ".join(format(value, ".17g") for value in velocity)}
boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = periodic
boundary.z_max.type = periodic
"""
    )
    (directory / "run.inputs").write_text(
        f"""package.directory = package
fluid.kinematic_viscosity = {viscosity:.17g}
turbulence.model = laminar
wall.model = resolved
run.max_steps = {steps}
log.metrics_interval_steps = {steps}
probe.groups = reference
probe.reference.points_file = points.csv
probe.reference.output_file = probes.csv
probe.reference.fields = density velocity_x velocity_y velocity_z
probe.reference.interval_steps = 1
"""
    )
    with (directory / "points.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "z"))
        for index in _probe_indices(cells):
            writer.writerow((index + 0.5,) * 3)


def _fields(line: str, prefix: str, required: str) -> dict[str, str]:
    fields = dict(token.split("=", 1) for token in line[len(prefix) :].split())
    missing = set(required.split()).difference(fields)
    if missing:
        raise ValueError(f"Missing {sorted(missing)} in solver record {line}")
    return fields


def _global_metrics(path: Path, steps: int) -> tuple[int, list[dict]]:
    """Read only actual scheduled reductions, which include steps 1 and N."""
    cells = 0
    records = []
    completions = []
    with path.open() as stream:
        for line in stream:
            if line.startswith("CASE PACKAGE completed "):
                end = _fields(line, "CASE PACKAGE completed ", "step time")
                completions.append((int(end["step"]), float(end["time"])))
                continue
            if line.startswith("LBM_RUN "):
                fields = _fields(
                    line, "LBM_RUN ", "cells boundary sponge_mode force dt"
                )
                shape = tuple(map(int, fields["cells"].split(",")))
                if (
                    cells
                    or shape != (shape[0],) * 3
                    or shape[0] < 4
                    or fields["boundary"] != "0,0,0,0,0,0"
                    or fields["sponge_mode"] != "none"
                    or tuple(map(float, fields["force"].split(","))) != (0, 0, 0)
                    or float(fields["dt"]) != 1.0
                ):
                    raise ValueError(f"Unexpected periodic case in {path}: {line}")
                cells = shape[0]
                continue
            if not line.startswith("LBM_METRICS "):
                continue
            fields = _fields(
                line,
                "LBM_METRICS ",
                "step time cells nonfinite mean_rho mean_kinetic min_rho min_f",
            )
            step = int(fields["step"])
            values = {
                key: float(fields[key])
                for key in ("mean_rho", "mean_kinetic", "min_rho", "min_f")
            }
            if (
                not cells
                or int(fields["cells"]) != cells**3
                or float(fields["time"]) != step
                or int(fields["nonfinite"]) != 0
                or not all(map(math.isfinite, values.values()))
                or min(values["mean_rho"], values["min_rho"], values["min_f"]) <= 0
                or values["mean_kinetic"] < 0
            ):
                raise ValueError(f"Invalid global reduction in {path}: {line}")
            records.append(
                {
                    "step": step,
                    **values,
                    "relative_mass_error": abs(values["mean_rho"] - 1.0),
                }
            )
    sampled_steps = [row["step"] for row in records]
    if completions != [(steps, steps)] or sampled_steps != sorted({1, steps}):
        raise ValueError(f"Missing, duplicate or incomplete solver records in {path}")
    return cells, records


def read_metrics(
    directory: Path, velocity: tuple[float, float, float], steps: int
) -> dict:
    """Keep pointwise errors distinct from the solver's global reductions."""
    _check_flow(velocity, steps)
    cells, records = _global_metrics(directory / "solver.log", steps)
    indices = _probe_indices(cells)
    expected = (1.0, *velocity)
    errors = dict.fromkeys(FIELDS, 0.0)
    if (directory / "probes.csv.partial").exists():
        raise ValueError(f"Unfinished periodic probes in {directory}")
    path = directory / "probes.csv"
    # A truncated final number may still parse as a valid float.
    with path.open("rb") as raw:
        raw.seek(max(0, path.stat().st_size - 1))
        if raw.read(1) != b"\n":
            raise ValueError(f"Truncated probes in {directory}")
    with path.open(newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != PROBE_HEADER.split(","):
            raise ValueError(f"Unexpected probe header in {directory}")
        for step in range(1, steps + 1):
            for point, index in enumerate(indices):
                row = next(rows, [])
                # Exact positions and times are representable in lattice units.
                if (
                    len(row) != 15
                    or tuple(map(int, row[6:11])) != (0, step, index, index, index)
                    or tuple(map(float, row[:3])) != (step, step, point)
                    or tuple(map(float, row[3:6])) != (index + 0.5,) * 3
                ):
                    raise ValueError(f"Missing or misplaced probe {point}, step {step}")
                values = tuple(map(float, row[11:]))
                if not all(map(math.isfinite, values)) or values[0] <= 0:
                    raise ValueError(f"Invalid state at probe {point}, step {step}")
                for field, value, target in zip(FIELDS, values, expected):
                    errors[field] = max(errors[field], abs(value - target))
        if next(rows, None) is not None:
            raise ValueError(f"Unexpected extra probe rows in {directory}")
    return {
        "cells_per_axis": cells,
        "probe_rows": len(indices) * steps,
        "probe_max_abs_error": errors,
        "global_reductions": records,
    }
