"""Check a V17 refined sphere with periodic x and a y-face sponge."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import RANK_WRAPPER, run_stream  # noqa: E402
from T33_sparse_sphere import layout_counts  # noqa: E402

LAYOUT = HERE / "side_far_field_small_layout.txt"
STEPS = (0, 1, 2)
RANKS = (1, 2, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("contract", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    layout = args.output / "layout.txt"
    shutil.copyfile(LAYOUT, layout)
    package = args.output / "package"
    inputs = args.output / "inputs"
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 32 32 32\n"
        "geometry.is_periodic = 1 0 0\n"
        "amr.n_cell = 32 32 32\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 2\n"
        "amr.max_grid_size = 32\n"
        "refinement.n_levels = 4\n"
        f"refinement.layout_file = {layout}\n"
        "case.kind = sphere_static\n"
        "sphere.radius = 0.75\n"
        "sphere.subdivisions = 2\n"
        "sphere.center_x = 16\n"
        "sphere.center_y = 16\n"
        "sphere.center_z = 16\n"
        "sphere.ux = 0.02\n"
        "sphere.inlet_outlet = 0\n"
        "sphere.side_far_field = 1\n"
        "sphere.sponge_width_cells = 0\n"
        "sponge.y_min.thickness_cells = 4\n"
        "sponge.y_min.maximum_strength = 0.20\n"
        "package.reflected_transport = 1\n"
        f"package.path = {package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    with (args.output / "preprocess.log").open("w") as log:
        subprocess.run(
            ["mpirun", "-np", "2", str(args.preprocess), str(inputs)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            check=True,
        )
    if (package / "Complete").read_text().strip() != "LBM3D_CASE_V17":
        raise ValueError("Periodic-x side-sponge sphere needs a V17 package")
    header = (package / "Header").read_text().splitlines()
    if (
        header[2].split() != ["0", "0", "4", "4", "4", "4"]
        or header[6].split() != ["1", "1"]
        or header[7].split()[:5] != ["((0,0,0)", "(31,3,31)", "(0,0,0))", "1", "0"]
        or float(header[7].split()[-1]) != 0.2
    ):
        raise ValueError("Periodic-x side-sponge boundary or region changed")
    expected_bytes = sum(layout_counts(layout)) * 19 * 4
    report = {
        "status": "running",
        "package_version": "LBM3D_CASE_V17",
        "preprocess_sha256": hashlib.sha256(args.preprocess.read_bytes()).hexdigest(),
        "contract_sha256": hashlib.sha256(args.contract.read_bytes()).hexdigest(),
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "field_bytes": expected_bytes,
        "runs": [],
    }
    os.environ["OMP_NUM_THREADS"] = "1"
    for steps in STEPS:
        reference = None
        for ranks in RANKS:
            log_path = args.output / f"rank{ranks}_step{steps}.log"
            command = [
                "mpirun",
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                str(args.contract),
                str(inputs),
                "physics.nu=0.1",
                f"test.steps={steps}",
                "test.collect_loads=0",
                "amrex.the_arena_init_size=0",
            ]
            exit_code, log, field = run_stream(
                command,
                ",".join(str(device) for device in range(ranks)),
                expected_bytes,
                log_path,
                1200.0,
                "LBM_REFINEMENT_FIELD_FIFO",
            )
            if (
                exit_code
                or "REFINED_SURFEL_PASS" not in log
                or not re.search(
                    rf"^HIERARCHY_FIELD_BITS levels=4 .* bytes={expected_bytes}$",
                    log,
                    re.M,
                )
            ):
                raise RuntimeError(f"Refined side-sponge run failed: {log_path}")
            if reference is None:
                reference = field
            elif field != reference:
                raise ValueError(f"Rank-dependent AA field: {log_path}")
            report["runs"].append(
                {
                    "steps": steps,
                    "ranks": ranks,
                    "field_sha256": hashlib.sha256(field).hexdigest(),
                }
            )
    production_log = args.output / "production_2rank.log"
    production_env = environment.copy()
    production_env["LBM_GPU_MAP"] = "0,2"
    with production_log.open("w") as log:
        subprocess.run(
            [
                "mpirun",
                "-np",
                "2",
                "python3",
                str(RANK_WRAPPER),
                str(args.solver),
                str(inputs),
                "physics.nu=0.1",
                "max_step=2",
                "amrex.the_arena_init_size=0",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=production_env,
            check=True,
        )
    if "CASE PACKAGE completed step=2 " not in production_log.read_text():
        raise ValueError("Production solver did not finish the refined case")
    report["production_2rank_step2"] = "passed"
    report["status"] = "passed"
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
