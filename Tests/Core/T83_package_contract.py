"""Check V21/V22 package integrity, reachable end times and oblique inlet data."""

import argparse
import csv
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
    writer = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    wrapper = ROOT / "Benchmarks/TGV3D/rank_gpu.py"

    with tempfile.TemporaryDirectory(prefix="lbm3d-v21-") as folder:
        work = Path(folder)

        def launch(binary, text, ranks=1, check=False, error=None):
            (work / "case.inputs").write_text(text)
            command = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
            if binary == solver:
                command.extend(["python3", str(wrapper)])
            result = subprocess.run(
                [
                    *command,
                    str(binary),
                    "--check-config" if check else "--config",
                    "case.inputs",
                ],
                cwd=work,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, LBM_GPU_MAP="0,1,2,3", OMP_NUM_THREADS="1"),
                timeout=120,
            )
            if error:
                assert result.returncode and error in result.stdout, result.stdout
            else:
                assert result.returncode == 0, result.stdout
            return result.stdout

        base = "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
        flow = (ROOT / "Examples/UniformFlow/preprocess.inputs").read_text()
        launch(writer, flow.replace("package-v1", "package"))
        launch(
            writer,
            flow.replace("package-v1", "other").replace(
                "initial.velocity = 0.02", "initial.velocity = 0.04"
            ),
        )
        zero = base + "run.max_steps = 0\n"
        launch(solver, zero)
        package = work / "package"
        assert (package / "Manifest").read_text().startswith("LBM3D_CASE_V21 ")
        (package / "InitialMacros").rename(work / "original")
        (work / "other/InitialMacros").rename(package / "InitialMacros")
        for check in (True, False):
            launch(solver, zero, ranks=2, check=check, error="Manifest")
        (package / "InitialMacros").rename(work / "other/InitialMacros")
        (work / "original").rename(package / "InitialMacros")
        (package / "Manifest").unlink()
        launch(solver, zero, check=True, error="Manifest")
        package.rename(work / "single")
        print("Missing Manifest and mixed initial archives rejected", flush=True)

        sphere = ROOT / "Examples/RefinedSphere3D"
        shutil.copyfile(sphere / "body.stl", work / "body.stl")
        pre = (
            (sphere / "preprocess.inputs")
            .read_text()
            .replace("initial.velocity = 0.02 0 0", "initial.velocity = 0 0 0")
        )
        for velocity, error in [
            ("-0.02 0 0", "inward"),
            ("0.02 0 0.3", "|velocity|"),
            ("0.02 0.005 0", "mirror sponge"),
        ]:
            launch(
                writer,
                pre + f"\nboundary.x_min.velocity = {velocity}\n",
                check=True,
                error=error,
            )
        pre += "\nboundary.x_min.velocity = 0.02 0 -0.005\n"
        launch(writer, pre, ranks=2)
        manifest = (package / "Manifest").read_text()
        for expected in (
            "LBM3D_CASE_V22",
            "EbWork ",
            "coarse_fine=chen2006_v1",
            "InitialMacros_3/Identity",
            "SpongeStrength/Identity",
            "EB2/Identity",
            "Level3/Surfels/Identity",
        ):
            assert expected in manifest, manifest
        work_file = package / "EbWork"
        original = work_file.read_text()
        records = original.splitlines()
        first = records[0].split()
        first[-1] = str(int(first[-1]) + 1)
        records[0] = " ".join(first)
        weighted = zero + "run.mapping = weighted_sfc\n"
        work_file.write_text("\n".join(records) + "\n")
        for check in (True, False):
            launch(solver, weighted, ranks=2, check=check, error="Manifest")
        work_file.unlink()
        launch(solver, zero, ranks=2, check=True, error="EbWork")
        work_file.write_text(original)
        old = manifest.replace("LBM3D_CASE_V22", "LBM3D_CASE_V21")
        (package / "Manifest").write_text(
            "".join(
                line for line in old.splitlines(True) if not line.startswith("EbWork ")
            )
        )
        launch(solver, zero, check=True, error="V22")
        (package / "Manifest").write_text(manifest)
        launch(solver, weighted, ranks=4, check=True)
        print("EB work table and manifest migration passed", flush=True)
        for key in ("max_steps", "stop_simulation_time"):
            launch(solver, base + f"run.{key} = 268435455\n", check=True)
            launch(
                solver, base + f"run.{key} = 268435456\n", check=True, error="overflow"
            )
        launch(
            solver,
            base + "run.stop_simulation_time = 268435456\nrun.max_steps = 1\n",
            check=True,
        )
        print("Four-level clock limits and combined stop passed", flush=True)

        (work / "points.csv").write_text(
            "x,y,z\n0.5,16.5,16.5\n0.5,18.5,18.5\n0.5,15.5,18.5\n0.5,18.5,16.5\n"
        )
        probe = """run.stop_simulation_time = 1.5
probe.groups = inlet
probe.inlet.points_file = points.csv
probe.inlet.fields = velocity_x velocity_y velocity_z
probe.inlet.interval_steps = 1
"""
        baseline = None
        for ranks in (1, 2, 4):
            path = work / f"inlet{ranks}.csv"
            log = launch(
                solver,
                base + probe + f"probe.inlet.output_file = {path.name}\n",
                ranks=ranks,
            )
            assert "step=2 time=2 stop=simulation_time" in log, log
            rows = list(csv.DictReader(path.read_text().splitlines()))
            # Interior, block edge and block corner must agree on both AA parities.
            samples = [row for row in rows if int(row["coarse_step"]) > 0]
            assert [
                (int(row["coarse_step"]), int(row["point"])) for row in samples
            ] == [(step, point) for step in (1, 2) for point in range(4)], rows
            for row in samples:
                for component, expected in zip(
                    ("ux", "uy", "uz"), (0.02, 0, -0.005), strict=True
                ):
                    assert abs(float(row[component]) - expected) < 1e-6, row
            if baseline is None:
                baseline = rows
            assert rows == baseline, rows
        print(
            "Four-level oblique inlet from rest passed odd/even probes on 1/2/4 ranks"
        )


if __name__ == "__main__":
    main()
