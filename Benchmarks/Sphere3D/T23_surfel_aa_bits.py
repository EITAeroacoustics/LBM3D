"""Compare moving-sphere AA storage bytes across one, two and four GPUs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from T21_surfel_transport import CX, CY, CZ, OPPOSITE, load_transport
from T22_surfel_step import WEIGHTS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "TGV3D"))
from T11_mpi_bitwise import run  # noqa: E402


MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^ ]+)$", re.M
)
LOAD = re.compile(r"^LBM_IBM_LOAD step=(\d+) force=([^ ]+) torque=([^ ]+)$", re.M)
BOX = re.compile(
    r"^\(\((\d+),(\d+),(\d+)\) \((\d+),(\d+),(\d+)\) \(0,0,0\)\)$",
    re.M,
)


def check_one_step(package: Path, storage: bytearray) -> float:
    boxes = [
        tuple(int(value) for value in match)
        for match in BOX.findall((package / "Header").read_text())
    ]
    if len(boxes) != 27:
        raise ValueError("Expected 27 grid boxes in moving-sphere package")
    stored: dict[tuple[int, int, int, int], float] = {}
    offset = 0
    for lo_x, lo_y, lo_z, hi_x, hi_y, hi_z in boxes:
        nx = hi_x - lo_x + 1
        ny = hi_y - lo_y + 1
        nz = hi_z - lo_z + 1
        count = nx * ny * nz
        for q in range(19):
            values = struct.unpack_from(f"<{count}f", storage, offset)
            offset += 4 * count
            for local, value in enumerate(values):
                i = lo_x + local % nx
                j = lo_y + (local // nx) % ny
                k = lo_z + local // (nx * ny)
                stored[(i, j, k, q)] = value
    if offset != len(storage):
        raise ValueError("Moving-sphere storage does not match the case grid")

    fluid_volume, directions, _ = load_transport(package)
    swept: defaultdict[tuple[tuple[int, int, int], int], float] = defaultdict(float)
    for incoming, supports in directions:
        for source, volume in supports:
            swept[(source, incoming)] += volume

    def physical(cell: tuple[int, int, int], q: int) -> float:
        source = tuple(
            (cell[axis] - velocity) % 24
            for axis, velocity in enumerate((CX[q], CY[q], CZ[q]))
        )
        return stored[(*source, OPPOSITE[q])] + WEIGHTS[q] / 36.0

    post_collision = [physical((0, 0, 0), q) for q in range(19)]
    max_error = 0.0
    for i in range(24):
        for j in range(24):
            for k in range(24):
                target = (i, j, k)
                target_volume = fluid_volume.get(target, 1.0)
                if target_volume == 0.0:
                    continue
                for q in range(19):
                    source = tuple(
                        (target[axis] - velocity) % 24
                        for axis, velocity in enumerate((CX[q], CY[q], CZ[q]))
                    )
                    direct = fluid_volume.get(source, 1.0) - swept[(source, q)]
                    reflected = swept[(target, OPPOSITE[q])]
                    expected = (
                        direct * post_collision[q]
                        + reflected * post_collision[OPPOSITE[q]]
                    ) / target_volume
                    max_error = max(max_error, abs(physical(target, q) - expected))
    if max_error > 1.0e-8:
        raise ValueError(f"Surfel one-step transport mismatch: {max_error}")
    return max_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    package = args.run_root / "package"
    inputs = args.run_root / "inputs"
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 24 24 24\n"
        "geometry.is_periodic = 1 1 1\n"
        "amr.n_cell = 24 24 24\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = sphere_static\n"
        "sphere.radius = 5\n"
        "sphere.subdivisions = 1\n"
        "sphere.ux = 0.02\n"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("LBM_GPU_MAP", None)
    with (args.run_root / "preprocess.log").open("w") as log:
        subprocess.run(
            [str(args.preprocess.resolve(strict=True)), str(inputs)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    report = {
        "status": "running",
        "preprocess_sha256": hashlib.sha256(args.preprocess.read_bytes()).hexdigest(),
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "runs": [],
    }
    initial_mass = None
    for steps in (0, 1, 2, 10):
        baseline = None
        reference_loads = None
        for ranks in (1, 2, 4):
            result, captured = run(
                args.solver.resolve(strict=True),
                args.run_root,
                steps,
                ranks,
                baseline,
                package,
                nu=0.1,
                cells_per_axis=24,
                extra_options=("ibm.load_interval=1",),
            )
            match = MASS.search(Path(result["log"]).read_text())
            if match is None or int(match.group(1)) != steps:
                raise ValueError(f"Missing Surfel fluid mass: {result['log']}")
            volume = float(match.group(2))
            mass = float(match.group(3))
            if not 0.0 < mass < 2.0 * volume:
                raise ValueError(f"Invalid Surfel fluid mass: {result['log']}")
            if initial_mass is None:
                initial_mass = mass
            if abs(mass - initial_mass) / initial_mass > 1.0e-8:
                raise ValueError(f"Surfel fluid mass drift: {result['log']}")
            result["fluid_volume"] = volume
            result["fluid_mass"] = mass
            if steps > 0:
                matches = LOAD.findall(Path(result["log"]).read_text())
                if len(matches) != steps or int(matches[-1][0]) != steps:
                    raise ValueError(f"Missing Surfel loads: {result['log']}")
                forces = tuple(float(value) for value in matches[-1][1].split(","))
                torques = tuple(float(value) for value in matches[-1][2].split(","))
                if len(forces) != 3 or len(torques) != 3:
                    raise ValueError(f"Invalid Surfel loads: {result['log']}")
                result["body_force"] = forces
                result["body_torque"] = torques
                transverse_load = max(abs(value) for value in (*forces[1:], *torques))
                if forces[0] <= 0 or transverse_load > 1.0e-10:
                    raise ValueError(f"Invalid symmetric-sphere loads: {result['log']}")
                if reference_loads is None:
                    reference_loads = (*forces, *torques)
                elif (
                    max(
                        abs(value - reference)
                        for value, reference in zip(
                            (*forces, *torques), reference_loads
                        )
                    )
                    > 1.0e-10
                ):
                    raise ValueError(
                        f"Surfel loads changed across ranks: {result['log']}"
                    )
            report["runs"].append(result)
            if ranks == 1:
                baseline = captured
                if steps == 1:
                    report["one_step_max_error"] = check_one_step(package, captured)
            print(f"{ranks} ranks, {steps} steps: passed", flush=True)
    if report["runs"][0]["sha256"] == report["runs"][3]["sha256"]:
        raise ValueError("Moving-sphere first step did not change AA storage")
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
