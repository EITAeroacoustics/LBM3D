"""Compare moving-sphere AA storage bytes across one, two and four GPUs."""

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


MASS = re.compile(
    r"^LBM_IBM_MASS step=(\d+) fluid_volume=([^ ]+) fluid_mass=([^ ]+)$", re.M
)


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
    env["CUDA_VISIBLE_DEVICES"] = "0"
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
            report["runs"].append(result)
            if ranks == 1:
                baseline = captured
            print(f"{ranks} ranks, {steps} steps: passed", flush=True)
    if report["runs"][0]["sha256"] == report["runs"][3]["sha256"]:
        raise ValueError("Moving-sphere first step did not change AA storage")
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
