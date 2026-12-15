"""Exercise the installed user configuration interface with MPI and CUDA."""

import argparse
import csv
import errno
import os
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    "input",
    "boundary",
    "control",
    "probes",
    "probe-fault",
    "fields",
    "restart",
    "continuation",
    "walls",
)


def check_uniform(work, launch, preprocess, solver, selected):
    """Run a union of checks in one disposable directory with one shared package."""
    pre = (work / "preprocess.inputs").read_text()
    run = (work / "run.inputs").read_text()
    bad = work / "invalid.inputs"
    minimal = "package.directory = package-v1\nfluid.kinematic_viscosity = 0.03\n"
    control = work / "resume.inputs"

    def invalid_options(binary, source, cases):
        for old, new, expected in cases:
            assert old in source
            bad.write_text(source.replace(old, new, 1))
            launch(binary, bad.name, 2, error=expected)

    if "input" in selected:
        bad.write_bytes(pre.encode() + b"\x00case.type = invalid\n")
        launch(preprocess, bad.name, 2, error="unexpected NUL byte")
        bad.write_text(pre + "\nrefinement.n_levels = 1")
        for check in (True, False):
            launch(
                preprocess, bad.name, 2, check=check, error="remove refinement.n_levels"
            )
        assert not (work / "package-v1").exists()
        invalid_options(
            preprocess,
            pre,
            [
                ("128 64 64", "128 64 63", "equal cell spacing"),
            ],
        )
        invalid_options(
            solver,
            run,
            [
                ("kinematic_viscosity", "kinematic_viscocity", "did you mean"),
                ("0.06", "nan", "finite number"),
                (
                    "run.max_steps = 100",
                    "run.max_steps = 1\nrun.max_steps = 2",
                    "duplicate key",
                ),
                (
                    "run.max_steps = 100",
                    "run.max_steps = 1\ncase.type = uniform",
                    "unknown or inactive",
                ),
            ],
        )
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

    if "boundary" in selected:
        y_pair = "boundary.y_min.type = periodic\nboundary.y_max.type = periodic"
        shared = pre.replace("boundary.x_min.velocity = 0.02 0 0\n\n", "").replace(
            "boundary.x_max.density = 1.0", "boundary.reference_density = 1.0"
        )
        x_pair = (
            "boundary.x_min.type = velocity_inlet\nboundary.x_max.type = density_outlet"
        )
        z_pair = "boundary.z_min.type = periodic\nboundary.z_max.type = periodic"
        assert all(pair in shared for pair in (x_pair, y_pair, z_pair))
        axes = (
            shared.replace(x_pair, "boundary.x = velocity_inlet_density_outlet")
            .replace(y_pair, "boundary.y = periodic")
            .replace(z_pair, "boundary.z = periodic")
        )
        bad.write_text(shared)
        shared_summary = launch(preprocess, bad.name, 2)
        side = shared.replace(
            x_pair, "boundary.x_min.type = periodic\nboundary.x_max.type = periodic"
        ).replace(y_pair, y_pair.replace("periodic", "far_field"))
        for text, expected in [
            (pre + "\nforce.density_x = 0.00001", "open boundaries require zero force"),
            (side + "\nforce.density_x = -0.001", "open boundaries require zero force"),
            (axes, "axis boundary removed"),
            (shared + "\nforce.density_x = 0.01", "open boundaries require zero force"),
            (
                shared.replace("y_max.type = periodic", "y_max.type = symmetry"),
                "unsupported boundary pair",
            ),
            (shared.replace("0.02 0 0", "0.24 0.20 0"), "|velocity|"),
            (
                shared.replace(y_pair, y_pair.replace("periodic", "no_slip_wall")),
                "with x inlet",
            ),
            (
                shared.replace("velocity_inlet", "far_field"),
                "unsupported boundary pair",
            ),
            (pre + "\nboundary.y = periodic", "axis boundary removed"),
            (pre + "\nboundary.reference_density = 1", "unknown or inactive"),
            (
                shared.replace("boundary.reference_density = 1.0", ""),
                "missing required key",
            ),
        ]:
            bad.write_text(text)
            for check in (True, False):
                launch(preprocess, bad.name, 2, check=check, error=expected)
            assert not (work / "package-v1").exists()
        bad.write_text(pre + "\nforce.density_x = 0")
        launch(preprocess, bad.name)
        invalid_options(
            preprocess,
            pre,
            [
                (
                    "x_min.velocity = 0.02 0 0",
                    "x_min.velocity = 0.24 0.20 0",
                    "|velocity|",
                ),
                (
                    "boundary.y_min.type = periodic",
                    "boundary.y_min.type = slip_wall",
                    "both faces must be periodic",
                ),
                (
                    "boundary.y_min.type = periodic",
                    "boundary.y_min.type = periodic\nboundary.y_min.density = 1",
                    "unknown or inactive",
                ),
                ("boundary.z_max.type = periodic", "", "missing required key"),
                ("density_outlet", "invalid", "unknown boundary type"),
                ("x_max.density = 1.0", "x_max.density = -1", "positive"),
                (
                    "boundary.y_min.type = periodic\nboundary.y_max.type = periodic",
                    "boundary.y_min.type = velocity_inlet\nboundary.y_min.velocity = 0 0.01 0\nboundary.y_max.type = density_outlet\nboundary.y_max.density = 1",
                    "one axis",
                ),
                ("boundary.x_max.density = 1.0", "", "missing required key"),
            ],
        )
        for extent, sides, message in [
            ("2 64 64", "periodic", "at least 3 cells"),
            ("128 1 64", "far_field", "at least 2 cells"),
        ]:
            thin = pre.replace("128 64 64", extent).replace("8 8 8", "1 1 1")
            bad.write_text(thin.replace(y_pair, y_pair.replace("periodic", sides)))
            launch(preprocess, bad.name, error=message)

    if "control" in selected:
        invalid_options(
            solver,
            run,
            [
                (
                    "max_steps = 100",
                    "wall_time_limit_seconds = 0",
                    "set run.max_steps",
                ),
            ],
        )

    if "probes" in selected:
        invalid_options(
            solver,
            run,
            [
                ("velocity_y", "velocity_x", "unique fields"),
                ("centerline.csv", "points.csv", "new probe output"),
                ("centerline.csv", "package-v1/Header", "new probe output"),
            ],
        )

    # Run preflight once before publishing a package shared across targets.
    if selected & {"input", "boundary"}:
        face_summary = launch(preprocess, "preprocess.inputs", 2)
        assert not (work / "package-v1").exists()
    if "boundary" in selected:
        for result in (shared_summary, face_summary):
            assert (
                "# effective boundaries x_min=velocity_inlet x_max=density_outlet "
                "y_min=periodic y_max=periodic z_min=periodic z_max=periodic"
            ) in result
        (work / "shared.inputs").write_text(
            shared.replace("package-v1", "shared-package")
        )
        launch(preprocess, "shared.inputs", 2, check=False)
        assert (work / "shared-package/Header").read_text().startswith("LBM3D_CASE_V23")
        shutil.rmtree(work / "shared-package")

    launch(preprocess, "preprocess.inputs", 2, check=False)
    package = work / "package-v1"
    assert (package / "Complete").is_file()
    assert (package / "Header").read_text().startswith("LBM3D_CASE_V23")
    if "input" in selected:
        launch(preprocess, "preprocess.inputs", error="must be a new directory")
    if selected & {"input", "probes"}:
        launch(solver, "run.inputs", 2)
        assert not list(work.glob("centerline.csv*"))
        assert not list(work.glob("exaflow-solve-*.inputs"))
    if "probes" in selected:
        (work / "outside.csv").write_text("x,y,z\n128,0,0\n")
        bad.write_text(run.replace("points.csv", "outside.csv"))
        launch(solver, bad.name, 2, error="outside the physical domain at line 2")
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

    if "control" in selected:
        (work / "minimal.inputs").write_text(
            minimal + "run.stop_simulation_time = 1.5\n"
        )
        result = launch(solver, "minimal.inputs", check=False)
        assert (
            "stop=simulation_time" in result
            and "log.progress_interval_steps = 100" in result
        )
    if selected & {"probes", "control"}:
        records = list(work.glob("exaflow-solve-*.inputs"))
        expected_runs = (3 if "probes" in selected else 0) + (
            1 if "control" in selected else 0
        )
        assert len(records) == expected_runs
        assert all("# completed step=" in path.read_text() for path in records)

    if "probes" in selected:
        # An invalid run may log its settings but must never claim a probe file.
        def reject_probe(text, reason, detail, ranks=1):
            bad.write_text(text)
            for check in (True, False):
                report = launch(solver, bad.name, ranks, check=check, error=reason)
                assert "CONFIG_OK" not in report and detail in report, report
                assert not (work / "centerline.csv").exists()

        reject_probe(
            run + "\nprobe.unlisted.output_file = ignored.csv\n",
            "unknown or inactive",
            "probe.unlisted.output_file",
        )
        assert not list(work.glob("ignored.csv*"))
        # Lexical normalization would hide the absent directory from preflight.
        reject_probe(
            run.replace("centerline.csv", "missing/../out.csv"),
            "new probe output",
            "out.csv",
        )
        assert not (work / "missing").exists()
        assert not list(work.glob("out.csv*"))
        directory = work / "alias"
        directory.symlink_to(".", target_is_directory=True)
        partial = work / "centerline.csv.partial"
        for alias in (work / "centerline.csv", directory / partial.name):
            reject_probe(
                run.replace(
                    "probe.groups = centerline", "probe.groups = centerline second"
                )
                + "\nprobe.second.points_file = points.csv\n"
                + f"probe.second.output_file = {alias}\n"
                + "probe.second.fields = density\nprobe.second.interval_steps = 10\n",
                "Diagnostic outputs overlap",
                alias.name,
                ranks=2,
            )
            assert not partial.exists()
        directory.unlink()
        partial.write_bytes(b"unfinished output\n")
        reject_probe(run, "new probe output", partial.name)
        assert partial.read_bytes() == b"unfinished output\n"
        partial.unlink()

    if selected & {"probe-fault", "fields"}:
        # Block the point reader after preflight, then create a competing file.
        # This exercises both atomic operations without relying on step timings.
        fifo = work / "delayed.csv"
        os.mkfifo(fifo)

        def conflict_after_preflight(inputs, conflict, message):
            contested = work / conflict
            original = b"reserved\x00by another job\r\n"
            bad.write_text(inputs.replace("points.csv", fifo.name))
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
                    with contested.open("xb") as other:
                        other.write(original)
                    stream.write("x,y,z\n1,1,1\n")
                pending.result()
            assert contested.read_bytes() == original, conflict

    if "probe-fault" in selected:
        before = set(work.glob("exaflow-solve-*.inputs"))
        for conflict, message in [
            ("temporary.csv.partial", "Cannot reserve new probe output"),
            ("late.csv", "Cannot publish probe series output"),
        ]:
            target = conflict.removesuffix(".partial")
            conflict_after_preflight(
                run.replace("centerline.csv", target), conflict, message
            )
        assert not (work / "temporary.csv").exists()
        assert (work / "late.csv.partial").read_text().startswith("coarse_step,")
        failed = set(work.glob("exaflow-solve-*.inputs")) - before
        assert len(failed) == 2
        assert all("# completed" not in path.read_text() for path in failed)

    if "fields" in selected:
        # Each failed solve can leave a probe partial, so give it a unique name.
        for conflict, message in [
            ("pending-plane.csv.partial", "Cannot reserve sample plane output"),
            ("late-plane.csv", "Cannot publish sample plane output"),
            ("pending-plane.xdmf.tmp", "Cannot open XDMF staging file"),
            ("late-plane.xdmf", "Cannot publish XDMF output"),
        ]:
            target = conflict.removesuffix(".partial").removesuffix(".tmp")
            inputs = run.replace("centerline.csv", f"probe-{target}.csv").replace(
                "run.max_steps = 100", "run.max_steps = 1"
            )
            inputs += f"\nplane.output_file = {target}\nplane.axis = y\nplane.cell_index = 0\n"
            conflict_after_preflight(inputs, conflict, f"{message}: {conflict}")
            if target != conflict:
                assert not (work / target).exists(), target

        # A failed publication retains a complete y=0 slice for diagnosis.
        with (work / "late-plane.csv.partial").open(newline="") as stream:
            rows = csv.reader(stream)
            assert next(rows) == ["i", "j", "k", "rho", "ux", "uy", "uz"]
            for k in range(64):
                for i in range(128):
                    row = next(rows)
                    assert len(row) == 7 and row[:3] == [str(i), "0", str(k)], row
            assert next(rows, None) is None
        xml = ET.parse(work / "late-plane.xdmf.tmp")
        topology = xml.find("./Domain/Grid/Topology")
        assert topology is not None and topology.get("NumberOfElements") == str(
            128 * 64
        )
        for field in ("rho", "velocity"):
            item = xml.find(f"./Domain/Grid/Attribute[@Name='{field}']/DataItem")
            assert item is not None and item.text == f"late-plane.h5:/{field}"
        assert (work / "late-plane.h5").stat().st_size > 0

    def invalid_settings(cases):
        for option, message in cases:
            control.write_text(minimal + "run.max_steps = 2\n" + option + "\n")
            launch(solver, control.name, error=message)

    if "control" in selected:
        invalid_settings(
            [
                ("run.mapping = invalid", "Invalid lbm3d.mapping"),
                ("run.mapping_weights = 1 1 1 1", "requires a weighted mapping"),
            ]
        )
        control.write_text(
            minimal + "run.max_steps = 1\nrun.mapping = weighted_knapsack\n"
            "run.mapping_weights = 1 2 -1 4\n"
        )
        for check in (True, False):
            launch(
                solver,
                control.name,
                2,
                check=check,
                error="four finite nonnegative costs",
            )

    if "restart" in selected:
        invalid_settings(
            [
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
            ]
        )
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
        # L0 dt = 1. Check only scheduled names after the restart step.
        for stop, occupied in [
            ("run.max_steps = 5", 2),
            ("run.max_steps = 5", 5),
            ("run.stop_simulation_time = 2.25", 3),
            ("run.max_steps = 5\nrun.stop_simulation_time = 1.0", 1),
            ("run.max_steps = 0", 0),
            ("restart.path = state_1\nrun.max_steps = 4", 2),
        ]:
            path = work / f"busy_{occupied}"
            path.mkdir()
            control.write_text(
                minimal + stop + "\ncheckpoint.prefix = busy\ncheckpoint.interval = 2\n"
            )
            for check in (True, False):
                launch(
                    solver,
                    control.name,
                    2,
                    check=check,
                    error=f"protected): {path.name}",
                )
            path.rmdir()
        assert not list(work.glob("busy_*"))
        # The restored checkpoint already exists. Do not check it as a new output.
        control.write_text(
            minimal + "restart.path = state_1\nrun.max_steps = 2\n"
            "checkpoint.prefix = state\ncheckpoint.interval = 1\n"
        )
        launch(solver, control.name, 2)
        launch(solver, control.name, 2, check=False)
        assert (work / "state_2/Complete").is_file()
        # A later interval beyond the time cap must not block this run.
        control.write_text(
            minimal + "run.max_steps = 4\nrun.stop_simulation_time = 0.5\n"
            "checkpoint.prefix = later\ncheckpoint.interval = 2\n"
        )
        (work / "later_2").mkdir()
        launch(solver, control.name, 2)

    if selected & {"restart", "continuation"}:
        # Exercise the installed continuation with a different MPI partition.
        control.write_text(run + "\ncheckpoint.prefix = state\n")
        launch(solver, control.name, 2, check=False)
        launch(solver, "restart.inputs")
        result = launch(solver, "restart.inputs", check=False)
        assert "completed step=150" in result
        assert (work / "continuation_150/Complete").is_file()
        with (work / "centerline-resumed.csv").open() as stream:
            steps = [int(row["coarse_step"]) for row in csv.DictReader(stream)]
        assert steps == [step for step in range(110, 151, 10) for _ in range(3)]

    if "boundary" in selected:
        (work / "side.inputs").write_text(side.replace("package-v1", "side-package"))
        result = launch(preprocess, "side.inputs", check=False)
        assert "periodic = 1 0 1" in result
        assert (work / "side-package/Header").read_text().startswith("LBM3D_CASE_V23")
        shutil.rmtree(work / "side-package")

        independent = (
            pre[: pre.index("boundary.x_min.type")]
            + """boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = far_field
boundary.y_min.density = 1.01
boundary.y_min.velocity = 0.01 0 0
boundary.y_max.type = slip_wall
boundary.z_min.type = periodic
boundary.z_max.type = periodic
"""
        )
        (work / "faces.inputs").write_text(
            independent.replace("package-v1", "face-package")
        )
        launch(preprocess, "faces.inputs", check=False)
        header = (work / "face-package/Header").read_text().splitlines()
        assert header[0] == "LBM3D_CASE_V23"
        assert header[2].split() == list("004600")
        assert list(map(float, header[7].split())) == [1.01, 0.01, 0, 0]
        bad.write_text(
            minimal.replace("package-v1", "face-package") + "run.max_steps = 0\n"
        )
        summary = launch(solver, bad.name)
        assert "boundary.y_max slip_wall" in summary
        # Matching legacy tags must not activate an old reader.
        for filename in ("Complete", "Header"):
            path = work / "face-package" / filename
            path.write_text(
                path.read_text().replace("LBM3D_CASE_V23", "LBM3D_CASE_V19")
            )
        launch(solver, bad.name, error="Complete requires LBM3D_CASE_V23")
        (work / "face-package/Complete").write_text("LBM3D_CASE_V23\n")
        launch(solver, bad.name, error="differs from Complete")
        for line, invalid, expected in [
            (2, "0 1 4 6 0 0", "unsupported boundary face pairing"),
            (7, "-1 0 0 0", "rho>0"),
        ]:
            damaged = header.copy()
            damaged[line] = invalid
            (work / "face-package/Header").write_text("\n".join(damaged) + "\n")
            launch(solver, bad.name, error=expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--template", type=Path, default=ROOT / "Examples/UniformFlow")
    parser.add_argument(
        "--only",
        choices=TARGETS,
        action="append",
        help=(
            "Run one target. Repeat to share a package between targets. "
            "The restart target includes continuation. Omit for full coverage."
        ),
    )
    args = parser.parse_args()
    selected = set(args.only or TARGETS)
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    wrapper = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
    with tempfile.TemporaryDirectory(prefix="lbm3d-input-") as directory:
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

        if selected - {"walls"}:
            work = Path(directory) / "case"
            shutil.copytree(args.template, work)
            check_uniform(work, launch, preprocess, solver, selected)
        if "walls" in selected:
            # Run the second shipped template in an independent working directory.
            work = Path(directory) / "walls"
            shutil.copytree(args.template.parent / "WallComparison", work)
            launch(preprocess, "preprocess.inputs", 2)
            launch(preprocess, "preprocess.inputs", 2, check=False)
            launch(solver, "run.inputs")
            launch(solver, "run.inputs", 4, check=False)
            with (work / "slip.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 20
            for lower, upper in zip(rows[::2], rows[1::2]):
                assert lower["point"] == "0" and upper["point"] == "1"
                assert 0 < float(lower["ux"]) < 0.019
                assert abs(float(upper["ux"]) - 0.02) < 1.0e-6
                assert max(abs(float(row["uz"])) for row in (lower, upper)) < 1.0e-6
            assert abs(float(rows[-2]["ux"]) - 0.00530) < 1.0e-5
    if args.only:
        print("USER_CONFIG_SELECTED_PASS targets=" + ",".join(sorted(selected)))
    else:
        print("USER_CONFIG_PASS")


if __name__ == "__main__":
    main()
