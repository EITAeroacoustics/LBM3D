"""Check V25 package integrity, reachable end times and oblique inlet data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")

TARGETS = ("single", "manifest", "control", "input", "inlet")


def check_oversized_metadata(work, launch, writer, solver):
    # Never pass a multi-GiB input to an older solver. A separate opt-in
    # keeps all ordinary T83 targets usable for baseline comparisons.
    message = "Archive metadata exceeds AMReX broadcast limit: "
    with (
        solver.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as binary,
    ):
        if binary.find(message.encode()) < 0:
            raise RuntimeError("Refusing oversized inputs without the solver guard")

    flow = (ROOT / "Examples/UniformFlow/preprocess.inputs").read_text()
    launch(writer, flow)
    for restart in (False, True):
        for name in ("Complete", "Header"):
            # A fresh directory per case, never a hard link or a copied archive.
            directory = Path(tempfile.mkdtemp(dir=work))
            if name == "Header":
                marker = "LBM3D_RESTART_HDF5_3 0" if restart else "LBM3D_CASE_V25"
                with (directory / "Complete").open("x") as stream:
                    stream.write(marker + "\n")
            path = directory / name
            with path.open("xb") as stream:
                stream.truncate(2**31 - 2)  # One byte past the accepted payload.
            assert path.stat().st_blocks < 2048, "Sparse fixture required"
            package = "package" if restart else directory.name
            text = (
                f"package.directory = {package}\n"
                "fluid.kinematic_viscosity = 0.02\nrun.max_steps = 0\n"
            )
            if restart:
                text += f"restart.path = {directory.name}\n"
            log = launch(solver, text, ranks=2, check=True, error=message)
            assert f"{directory.name}/{name}" in log, log
            print("PASS oversized", "restart" if restart else "case", name)


def check_targets(work, launch, writer, solver, selected, *, default_only=False):
    base = "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
    zero = base + "run.max_steps = 0\n"
    package = work / "package"
    version = "LBM3D_CASE_V25"
    manifest_file = package / "Manifest"

    def reject_fifo(path):
        # With no writer, opening this path would strand the other rank.
        saved = path.rename(work / "saved-metadata")
        try:
            os.mkfifo(path)
            error = (
                "Missing or inconsistent Manifest"
                if path == manifest_file
                else str(path.relative_to(work))
            )
            launch(solver, zero, ranks=2, check=True, error=error)
        finally:
            saved.replace(path)

    if "single" in selected:
        flow = (ROOT / "Examples/UniformFlow/preprocess.inputs").read_text()
        launch(writer, flow)
        launch(
            writer,
            flow.replace(
                "package.directory = package", "package.directory = other"
            ).replace("initial.velocity = 0.02", "initial.velocity = 0.04"),
        )
        launch(solver, zero)
        marker = package / "Complete"
        header = package / "Header"
        original_header = header.read_text()
        original_manifest = manifest_file.read_text()
        assert marker.read_text() == version + "\n"
        reject_fifo(manifest_file)
        reject_fifo(package / "InitialMacros/Identity")
        assert original_header.splitlines()[0] == version
        assert original_manifest.startswith(
            version + " levels=1 eb2=0 sponge=0 storage=mpio\n"
        )
        manifest_file.write_text(original_manifest.replace(" storage=mpio", ""))
        launch(solver, zero, ranks=2, check=True, error="Manifest")
        manifest_file.write_text(original_manifest)
        # Even matching old markers must fail before interpreting the layout.
        for old_version in (4, 7, 9, 10, 17, 19, 20, 21, 22, 23, 24):
            tag = f"LBM3D_CASE_V{old_version}"
            marker.write_text(tag + "\n")
            header.write_text(original_header.replace(version, tag))
            launch(solver, zero, check=True, error="Complete requires " + version)
        launch(solver, zero, error="Complete requires " + version)
        marker.write_text(version + "\n")
        launch(solver, zero, error="differs from Complete")
        for flags in ("0 0 1", "1 1 0", "2 0 0"):
            damaged = original_header.splitlines()
            damaged[4] = flags
            header.write_text("\n".join(damaged) + "\n")
            launch(solver, zero, check=True, error="Invalid V25 Header flags")
        header.write_text(original_header)
        manifest_file.write_text(original_manifest.replace(version, "LBM3D_CASE_V21"))
        for check in (True, False):
            launch(solver, zero, check=check, error="Manifest")
        manifest_file.write_text(original_manifest)
        archive = package / "InitialMacros/Blocks.h5"
        saved = archive.rename(work / "saved.h5")
        archive.touch()
        launch(solver, zero, ranks=2, check=True, error="empty file")
        saved.replace(archive)
        print("Old packages, invalid flags and empty archive rejected", flush=True)
        (package / "InitialMacros").rename(work / "original")
        (work / "other/InitialMacros").rename(package / "InitialMacros")
        for check in (True, False):
            launch(solver, zero, ranks=2, check=check, error="Manifest")
        (package / "InitialMacros").rename(work / "other/InitialMacros")
        (work / "original").rename(package / "InitialMacros")
        manifest_file.unlink()
        launch(solver, zero, check=True, error="Manifest")
        print("Missing Manifest and mixed initial archives rejected", flush=True)
        if selected == {"single"}:
            return
        # Release both disposable single-level archives before writing the EB2 case.
        shutil.rmtree(package)
        shutil.rmtree(work / "other")

    sphere = ROOT / "Examples/RefinedSphere3D"
    shutil.copyfile(sphere / "body.stl", work / "body.stl")
    pre = (
        (sphere / "preprocess.inputs")
        .read_text()
        .replace("initial.velocity = 0.02 0 0", "initial.velocity = 0 0 0")
    )
    if "input" in selected:
        cases = []
        for velocity, error in [
            ("-0.02 0 0", "inward"),
            ("0.02 0 0.3", "|velocity|"),
            ("0.02 0.005 0", "mirror sponge"),
        ]:
            text = pre.replace(".velocity = 0.02 0 0", f".velocity = {velocity}")
            cases.append((text, error))
        for key, value, error in [
            ("z_min.velocity", "0.01 0 0", "same velocity"),
            ("z_max.density", "1.01", "same density"),
        ]:
            old = "0.02 0 0" if key.endswith("velocity") else "1"
            text = pre.replace(f"boundary.{key} = {old}", f"boundary.{key} = {value}")
            cases.append((text, error))
        text = pre.replace("boundary.x_max.density", "boundary.reference_density")
        cases.append((text, "missing required key"))
        for text, error in cases:
            assert text != pre, f"Input fixture unchanged for {error}"

        # Only independent CPU rejections overlap. Each process must fail on its own.
        with ThreadPoolExecutor(max_workers=2) as pool:
            checks = [
                pool.submit(launch, writer, text, check=True, error=error)
                for text, error in cases
            ]
            for future in checks:
                future.result()
        print("Invalid oblique inlet configurations rejected", flush=True)

    # The negative input checks above never need a package or a solver run.
    if selected & {"manifest", "control", "inlet"}:
        pre = pre.replace(".velocity = 0.02 0 0", ".velocity = 0.02 0 -0.005")
        launch(writer, pre, ranks=2)
    if "manifest" in selected:
        manifest = manifest_file.read_text()
        for expected in (
            version,
            "EbWork ",
            "EbRoutes ",
            "EbSamples ",
            "SurfaceSupportV2/Identity ",
            "coarse_fine=chen2006_v1",
            "InitialMacros_3/Identity",
            "SpongeStrength/Identity",
            "EB2/Identity",
            "Level3/Surfels/Identity",
        ):
            assert expected in manifest, manifest
        support = package / "SurfaceSupportV2"
        legacy = support.rename(package / "SurfaceSupport")
        launch(solver, zero, check=True, error="Missing or inconsistent Manifest")
        legacy.rename(support)
        reject_fifo(package / "EbWork")
        locality = zero if default_only else zero + "run.mapping = locality_sfc\n"
        for name in ("EbRoutes", "EbSamples"):
            table = package / name
            # Keep the original table on disk even if a rejection check fails.
            size = table.stat().st_size
            try:
                with table.open("ab") as stream:
                    stream.write(b"extra")
                launch(solver, locality, ranks=2, check=True, error=name)
            finally:
                os.truncate(table, size)
            saved = table.rename(work / name)
            try:
                launch(solver, locality, ranks=2, check=True, error=name)
            finally:
                saved.rename(table)
            if name == "EbRoutes":
                launch(solver, locality, ranks=2, check=True)
        work_file = package / "EbWork"
        original = work_file.read_text()
        records = original.splitlines()
        first = records[0].split()
        first[-1] = str(int(first[-1]) + 1)
        records[0] = " ".join(first)
        weighted = zero if default_only else zero + "run.mapping = weighted_sfc\n"
        work_file.write_text("\n".join(records) + "\n")
        for check in (True, False):
            launch(solver, weighted, ranks=2, check=check, error="Manifest")
        work_file.unlink()
        launch(solver, zero, ranks=2, check=True, error="EbWork")
        work_file.write_text(original)
        for tag in ("LBM3D_CASE_V21", "LBM3D_CASE_V22", "LBM3D_CASE_V23", "LBM3D_CASE_V24"):
            manifest_file.write_text(manifest.replace(version, tag))
            launch(solver, zero, check=True, error="V25 required")
        manifest_file.write_text(manifest)
        launch(solver, weighted, ranks=4, check=True)
        print("EB work table and manifest migration passed", flush=True)
    if "control" in selected:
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

    if "inlet" in selected:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--default-mapping-only", action="store_true")
    parser.add_argument(
        "--oversized-metadata",
        action="store_true",
        help="Only test guarded sparse case and restart metadata on two ranks.",
    )
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument(
        "--only",
        choices=TARGETS,
        action="append",
        help=(
            "Run one target. Repeat to share a refined fixture between targets. "
            "Omit to run all checks."
        ),
    )
    args = parser.parse_args()
    if args.oversized_metadata and args.only:
        parser.error("--oversized-metadata cannot be combined with --only")
    writer = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")

    with tempfile.TemporaryDirectory(prefix="lbm3d-v25-") as folder:
        work = Path(folder)

        def launch(binary, text, ranks=1, check=False, error=None):
            cwd = work
            if binary == writer and check and error:
                cwd = Path(tempfile.mkdtemp(dir=work))
                (cwd / "body.stl").symlink_to(work / "body.stl")
            (cwd / "case.inputs").write_text(text)
            command, run_env = launch_prefix(
                env, ranks, gpu=binary == solver, unbound=True
            )
            result = subprocess.run(
                [
                    *command,
                    str(binary),
                    "--check-config" if check else "--config",
                    "case.inputs",
                ],
                cwd=cwd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=run_env,
                timeout=120,
            )
            if error:
                assert result.returncode and error in result.stdout, result.stdout
            else:
                assert result.returncode == 0, result.stdout
            return result.stdout

        if args.oversized_metadata:
            check_oversized_metadata(work, launch, writer, solver)
            return
        selected = set(args.only or TARGETS)
        check_targets(
            work,
            launch,
            writer,
            solver,
            selected,
            default_only=args.default_mapping_only,
        )
        if args.only:
            print("T83_SELECTED_PASS targets=" + ",".join(sorted(selected)))


if __name__ == "__main__":
    main()
