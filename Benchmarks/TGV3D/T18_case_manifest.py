"""Check that case package Header and Complete reject extra records."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def run(
    program: Path, arguments: list[str], environment: dict[str, str], log: Path
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(program), *arguments],
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log.write_text(result.stdout)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    package = output / "case"
    inputs = output / "inputs"
    inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 8 8 8\n"
        "geometry.is_periodic = 1 1 1\n"
        "amr.n_cell = 8 8 8\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = uniform\n"
        "amrex.the_arena_init_size = 0\n"
    )
    preprocess_env = os.environ.copy()
    preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    preprocess_env["OMP_NUM_THREADS"] = "1"
    result = run(
        preprocess,
        [str(inputs), f"package.path={package}"],
        preprocess_env,
        output / "preprocess.log",
    )
    if result.returncode:
        raise RuntimeError("Uniform case preprocessing failed")

    solver_env = os.environ.copy()
    solver_env["CUDA_VISIBLE_DEVICES"] = "0"
    solver_env["OMP_NUM_THREADS"] = "1"
    solver_args = [
        f"package.path={package}",
        "physics.nu=0.06",
        "max_step=0",
        "amrex.the_arena_init_size=0",
    ]
    result = run(solver, solver_args, solver_env, output / "valid.log")
    if result.returncode:
        raise RuntimeError("Valid case package was rejected")
    print("valid=accepted")

    for name in ("Header", "Complete"):
        path = package / name
        original = path.read_bytes()
        path.write_bytes(original + b"EXTRA\n")
        try:
            result = run(
                solver,
                solver_args,
                solver_env,
                output / f"{name.lower()}_extra.log",
            )
            expected = f"Case package {name} has extra records"
            if result.returncode == 0 or expected not in result.stdout:
                raise RuntimeError(f"Extra {name} record was not rejected")
            print(f"{name}=extra_rejected")
        finally:
            path.write_bytes(original)


if __name__ == "__main__":
    main()
