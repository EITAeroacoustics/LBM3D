"""Exercise the installed user configuration interface with MPI and CUDA."""

import argparse
import csv
import errno
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--template", type=Path, default=ROOT / "Examples/UniformFlow")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    wrapper = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
    with tempfile.TemporaryDirectory(prefix="lbm3d-input-") as directory:
        work = Path(directory) / "case"
        shutil.copytree(args.template, work)
        env = dict(os.environ, OMP_NUM_THREADS="1", LBM_GPU_MAP="0,1,2,3")
        env.pop("DISPLAY", None)

        def launch(binary, path, ranks=1, check=True, error=None):
            command = ["mpirun", "-np", str(ranks)]
            if binary == solver:
                command.extend(["python3", str(wrapper)])
            command.extend(
                [str(binary), "--check-config" if check else "--config", path]
            )
            result = subprocess.run(
                command,
                cwd=work,
                env=env,
                timeout=90,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if error:
                assert result.returncode and error in result.stdout, result.stdout
            else:
                assert result.returncode == 0, result.stdout
                if check:
                    assert "CONFIG_OK" in result.stdout
            return result.stdout

        pre = (work / "preprocess.inputs").read_text()
        run = (work / "run.inputs").read_text()
        bad = work / "invalid.inputs"
        bad.write_bytes(pre.encode() + b"\x00case.type = invalid\n")
        launch(preprocess, bad.name, 2, error="unexpected NUL byte")
        for source, old, new, expected in [
            (pre, "0.02 0 0", "0.24 0.20 0", "|velocity|"),
            (pre, "boundary.y = periodic", "boundary.y = no_slip_wall", "with x inlet"),
            (pre, "128 64 64", "128 64 63", "equal cell spacing"),
            (pre, "boundary.reference_density = 1.0", "", "missing required key"),
            (run, "kinematic_viscosity", "kinematic_viscocity", "did you mean"),
            (run, "0.06", "nan", "finite number"),
            (
                run,
                "max_steps = 100",
                "wall_time_limit_seconds = 0",
                "set run.max_steps",
            ),
            (run, "velocity_y", "velocity_x", "unique fields"),
            (run, "centerline.csv", "points.csv", "new probe output"),
            (run, "centerline.csv", "package-v1/Header", "new probe output"),
            (
                run,
                "run.max_steps = 100",
                "run.max_steps = 1\nrun.max_steps = 2",
                "duplicate key",
            ),
            (
                run,
                "run.max_steps = 100",
                "run.max_steps = 1\ncase.type = uniform",
                "unknown or inactive",
            ),
        ]:
            assert old in source
            bad.write_text(source.replace(old, new, 1))
            launch(preprocess if source == pre else solver, bad.name, 2, error=expected)

        for extent, sides, message in [
            ("2 64 64", "periodic", "at least 3 cells"),
            ("128 1 64", "far_field", "at least 2 cells"),
        ]:
            thin = pre.replace("128 64 64", extent).replace("8 8 8", "1 1 1")
            bad.write_text(
                thin.replace("boundary.y = periodic", f"boundary.y = {sides}")
            )
            launch(preprocess, bad.name, error=message)
        defaults = "\n".join(
            line
            for line in pre.splitlines()
            if not line.startswith(
                ("grid.max_block_size_cells", "grid.blocking_factors")
            )
        )
        (work / "defaults.inputs").write_text(defaults)
        report = launch(preprocess, "defaults.inputs", 2)
        assert "# default\ngrid.max_block_size_cells = 32" in report
        assert "# default\ngrid.blocking_factors = 8 8 8" in report
        launch(preprocess, "preprocess.inputs", 2)
        assert not (work / "package-v1").exists()
        launch(preprocess, "preprocess.inputs", 2, check=False)
        package = work / "package-v1"
        assert (package / "Complete").is_file()
        assert (package / "Header").read_text().startswith("LBM3D_CASE_V7")
        launch(preprocess, "preprocess.inputs", error="must be a new directory")
        launch(solver, "run.inputs", 2)
        assert not (work / "centerline.csv").exists()
        assert not list(work.glob("lbm3d-solve-*.inputs"))
        (work / "outside.csv").write_text("x,y,z\n128,0,0\n")
        bad.write_text(run.replace("points.csv", "outside.csv"))
        launch(solver, bad.name, 2, error="outside the physical domain at line 2")
        for alias in ("centerline.csv", "centerline.csv.partial"):
            bad.write_text(
                run.replace(
                    "probe.groups = centerline", "probe.groups = centerline second"
                )
                + "probe.second.points_file = points.csv\n"
                + f"probe.second.output_file = {work / alias}\n"
                + "probe.second.fields = density\nprobe.second.interval_steps = 10\n"
            )
            launch(solver, bad.name, 2, error="Diagnostic outputs overlap")
        baseline = None
        for ranks in (1, 2, 4):
            output = work / f"centerline-{ranks}.csv"
            (work / "test.inputs").write_text(
                run.replace("centerline.csv", output.name).replace(
                    "max_steps = 100", "max_steps = 105"
                )
            )
            report = launch(solver, "test.inputs", ranks, check=False)
            assert "completed step=105" in report and "stop=max_steps" in report
            if baseline is None:
                baseline = output.read_bytes()
            assert baseline == output.read_bytes()
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            assert [int(row["coarse_step"]) for row in rows] == [
                step for step in range(10, 101, 10) for _ in range(3)
            ]
            for row in rows:
                for field, target in zip(("rho", "ux", "uy", "uz"), (1, 0.02, 0, 0)):
                    assert abs(float(row[field]) - target) < 1e-6, row
        launch(solver, "test.inputs", error="new probe output")
        assert output.read_bytes() == baseline
        minimal = "package.directory = package-v1\nfluid.kinematic_viscosity = 0.03\n"
        (work / "minimal.inputs").write_text(
            minimal + "run.stop_simulation_time = 1.5\n"
        )
        result = launch(solver, "minimal.inputs", check=False)
        assert (
            "stop=simulation_time" in result
            and "log.progress_interval_steps = 100" in result
        )
        records = list(work.glob("lbm3d-solve-*.inputs"))
        assert len(records) == 4
        assert all("# completed step=" in path.read_text() for path in records)
        # Block the point reader after preflight, then create a competing file.
        # This exercises both atomic operations without relying on step timings.
        fifo = work / "delayed.csv"
        os.mkfifo(fifo)
        for conflict, message in [
            ("temporary.csv.partial", "Cannot reserve new probe output"),
            ("late.csv", "Cannot publish probe series output"),
        ]:
            contested = work / conflict
            target = conflict.removesuffix(".partial")
            bad.write_text(
                run.replace("points.csv", fifo.name).replace("centerline.csv", target)
            )
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(launch, solver, bad.name, 2, False, message)
                deadline = time.monotonic() + 60
                while True:
                    try:
                        writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                        break
                    except OSError as error:
                        if error.errno != errno.ENXIO or time.monotonic() > deadline:
                            raise
                        if pending.done():
                            pending.result()
                            raise AssertionError(
                                "solver exited before reading probe points"
                            )
                        time.sleep(0.05)
                with os.fdopen(writer, "w") as stream:
                    contested.write_text("reserved\n")
                    stream.write("x,y,z\n1,1,1\n")
                pending.result()
            assert contested.read_text() == "reserved\n"
        assert not (work / "temporary.csv").exists()
        assert (work / "late.csv.partial").read_text().startswith("coarse_step,")
        assert (
            len(
                [
                    p
                    for p in work.glob("lbm3d-solve-*.inputs")
                    if "# completed" not in p.read_text()
                ]
            )
            == 2
        )
        control = work / "resume.inputs"
        for option, message in [
            (
                "checkpoint.prefix = denied\ncheckpoint.format = mpi_io",
                "unknown or inactive",
            ),
            (
                "checkpoint.prefix = denied\ncheckpoint.format = hdf5",
                "unknown or inactive",
            ),
            ("checkpoint.hdf5_driver = mpio", "set checkpoint.prefix"),
            (
                "checkpoint.prefix = denied\ncheckpoint.hdf5_driver = other",
                "select auto, mpio or subfiling",
            ),
            ("checkpoint.interval = 1", "requires a prefix"),
            ("run.mapping = invalid", "Invalid lbm3d.mapping"),
            ("run.mapping_weights = 1 1 1 1", "requires a weighted mapping"),
        ]:
            control.write_text(minimal + "run.max_steps = 2\n" + option + "\n")
            launch(solver, control.name, error=message)
        control.write_text(
            minimal + "run.max_steps = 1\ncheckpoint.prefix = state\n"
            "checkpoint.interval = 1\ncheckpoint.hdf5_driver = auto\n"
        )
        launch(solver, control.name, 2)
        assert not (work / "state_1").exists()
        launch(solver, control.name, 2, check=False)
        assert (work / "state_1/Complete").exists()
        assert (work / "state_1/AA_0/State.h5").is_file()
        control.write_text(
            minimal + "run.max_steps = 3\nrestart.path = state_1\n"
            "run.mapping = weighted_sfc\nrun.mapping_weights = 1 1 1 1\n"
        )
        launch(solver, control.name)
        resumed = launch(solver, control.name, check=False)
        assert "LBM_RESTART path=state_1 step=1" in resumed
        assert "completed step=3" in resumed
        side = pre.replace("velocity_inlet_density_outlet", "periodic").replace(
            "boundary.y = periodic", "boundary.y = far_field"
        )
        (work / "side.inputs").write_text(side.replace("package-v1", "side-package"))
        result = launch(preprocess, "side.inputs", check=False)
        assert "periodic = 1 0 1" in result
        assert (work / "side-package/Header").read_text().startswith("LBM3D_CASE_V9")
    print("USER_CONFIG_PASS")


if __name__ == "__main__":
    main()
