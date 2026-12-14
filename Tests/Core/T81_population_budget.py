"""Check the per-rank AA storage limit against independently sized packages."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    writer = args.preprocess.resolve(strict=True)
    wrapper = ROOT / "Benchmarks/TGV3D/rank_gpu.py"

    def check(folder, ranks, mode, expected, rejected_level):
        # Both grids have equal-size blocks, evenly divisible by ranks.
        limit = (expected + 2**20 - 1) // 2**20
        for allowed in (False, True):
            budget = limit if allowed else limit - 1
            (folder / "budget.inputs").write_text(
                "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
                f"run.max_steps = 1\nrun.mapping = {mode}\n"
                f"run.population_budget_mib = {budget}\n"
            )
            for flag in ("--check-config", "--config"):
                result = subprocess.run(
                    [
                        "mpirun",
                        "--bind-to",
                        "none",
                        "-np",
                        str(ranks),
                        "python3",
                        str(wrapper),
                        str(solver),
                        flag,
                        "budget.inputs",
                    ],
                    cwd=folder,
                    env=dict(os.environ, LBM_GPU_MAP="0,1,2,3"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=120,
                )
                log = result.stdout
                if allowed:
                    marker = (
                        "CONFIG_OK solve"
                        if flag == "--check-config"
                        else "CASE PACKAGE completed step=1 "
                    )
                    if (
                        result.returncode
                        or marker not in log
                        or f"max_population_bytes={expected} budget_bytes={budget * 2**20}"
                        not in log
                    ):
                        raise AssertionError(log)
                elif (
                    result.returncode == 0
                    or "AA population budget exceeded on rank" not in log
                    or f"through level {rejected_level} " not in log
                    or "CASE PACKAGE completed" in log
                ):
                    raise AssertionError(log)
        print(folder.name, ranks, mode, expected, "bytes passed", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        # UniformFlow uses 16 blocks of 32³. Both RefinedTGV levels use 8
        # blocks of 16³. Count the separate ghost layer of every FAB.
        for name, ranks, mode, width, levels in (
            ("UniformFlow", 2, "automatic", 32, 1),
            ("RefinedTGV", 1, "weighted_sfc", 16, 2),
            ("RefinedTGV", 2, "weighted_knapsack", 16, 2),
        ):
            folder = Path(tmp) / f"{name}-{ranks}"
            shutil.copytree(ROOT / "Examples" / name, folder)
            path = folder / "preprocess.inputs"
            path.write_text(path.read_text().replace("package-v1", "package"))
            subprocess.run(
                [str(writer), "--config", path.name],
                cwd=folder,
                check=True,
                timeout=120,
            )
            expected = (16 // ranks) * (width + 2) ** 3 * 19 * 4
            check(folder, ranks, mode, expected, levels - 1)


if __name__ == "__main__":
    main()
