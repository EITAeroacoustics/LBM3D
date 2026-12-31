"""Check installed production templates against their native AMReX inputs."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from T77_checkpoint_io import signature

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402

sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import open_archive, checked_records  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def check_channel_inputs(folder):
    for source, chain in (
        ("h35.inputs", "Re5200"),
        ("reverse.inputs", "Re5200/reverse"),
    ):
        original = folder / "W22" / source
        installed = folder / chain / "pre.inputs"
        assert original.stat().st_size and digest(original) == digest(installed), (
            installed
        )


def dataset_digest(values):
    """Read complete rows in the same logical C order as the full dataset."""
    result = hashlib.sha256()
    rows = len(values)
    if rows:
        batch = max(1, (1 << 20) // max(1, values.nbytes // rows))
        for first in range(0, rows, batch):
            result.update(values[first : first + batch])
    return result.hexdigest()


def check(
    work, writer, solver, name, native, kind, pre_file="preprocess.inputs", *, reference, cpu=False
):
    reference_writer, reference_solver = reference
    env = dict(os.environ, OMP_NUM_THREADS="2")
    env.pop("DISPLAY", None)
    if cpu:
        env.pop("LBM_GPU_MAP", None)
        env["CUDA_VISIBLE_DEVICES"] = ""

    def launch(binary, ranks, *options, error=None):
        cmd, child = launch_prefix(
            env, ranks, gpu=not cpu and binary in (solver, reference_solver), unbound=True
        )
        result = subprocess.run(
            [*cmd, str(binary), *options],
            cwd=work,
            env=child,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        if error:
            if not result.returncode or error not in result.stdout:
                raise AssertionError((error, result.stdout))
        elif result.returncode or (
            "--check-config" in options and "CONFIG_OK" not in result.stdout
        ):
            raise AssertionError(result.stdout)
        return result.stdout

    def preflight(binary, path):
        before = set(work.iterdir())
        launch(binary, 2, "--check-config", path)
        assert before == set(work.iterdir())

    pre = (work / pre_file).read_text()
    run = (work / "run.inputs").read_text()
    if native is None:
        if pre_file == "external.inputs":
            # With periodic x, the first lateral far field supplies the EB2
            # reference state, independently of the initial velocity.
            side = (
                pre[: pre.index("boundary.x_min.type")]
                + "boundary.x_min.type = periodic\nboundary.x_max.type = periodic\n"
                + pre[pre.index("boundary.y_min.type") :]
            ).replace("initial.velocity = 0.02 0 0", "initial.velocity = 0 0 0")
            fixture = work / "lateral.inputs"
            fixture.write_text(side)
            preflight(writer, fixture.name)
            fixture.write_text(side.replace("y_max.density = 1", "y_max.density = 1.1"))
            launch(writer, 2, "--check-config", fixture.name, error="same density")
        preflight(writer, pre_file)
        launch(writer, 2, "--config", pre_file)
        preflight(solver, "run.inputs")
        log = launch(solver, 2, "--config", "run.inputs")
        if name == "ChannelWMLES":
            assert "completed step=100" in log and "SPALDING" in log
        else:
            assert "completed step=2" in log and "LBM_IBM_LOAD " in log
            assert all(
                (work / f"{stem}.{ext}").is_file()
                for stem in ("center", "surface")
                for ext in ("h5", "xdmf")
            )
        print(name, pre_file, "installed run passed", flush=True)
        return
    y_pair = "boundary.y_min.type = periodic\nboundary.y_max.type = periodic"
    duct = kind == "square_duct"
    bad = work / "bad.inputs"
    refined = "refinement.mode" in pre
    if refined:
        bad.write_text(
            pre.replace(y_pair, y_pair.replace("periodic", "no_slip_wall")).replace(
                "boundary.z_max.type = far_field", "boundary.z_max.type = periodic"
            )
        )
        message = {
            "sphere_static": "unsupported boundary pair",
            "uniform": "STL requires",
            "tgv": "nested refinement",
        }[kind]
        launch(writer, 2, "--check-config", bad.name, error=message)
        bad.write_text(pre + "\nrefinement.level1.unused = 1\n")
        launch(writer, 2, "--check-config", bad.name, error="unknown or inactive")
    else:
        for text, message in [
            (
                pre.replace(y_pair, y_pair.replace("periodic", "symmetry")),
                "requires periodic",
            ),
            (pre + "\ninitial.density = 1\n", "unknown or inactive"),
            (
                pre.replace("0.00006", "-1") if duct else pre.replace("0.02", "nan"),
                "positive" if duct else "finite number",
            ),
        ]:
            bad.write_text(text)
            launch(writer, 2, "--check-config", bad.name, error=message)
    if kind == "sphere_static":
        for text, message in [
            (pre + "\nboundary.y = symmetry\n", "axis boundary removed"),
            (pre.replace("boundary.y_max.type = symmetry", ""), "missing required key"),
            (pre.replace("velocity_inlet", "density_outlet"), "unsupported boundary"),
            (pre.replace("far_field", "periodic"), "open or mirror"),
            (pre.replace("0.02 0 0", "0.02 0.01 0"), "zero normal"),
            (
                pre.replace("slip_wall", "no_slip_wall").replace(
                    "symmetry", "no_slip_wall"
                ),
                "with x inlet/outlet",
            ),
        ]:
            bad.write_text(text)
            launch(writer, 2, "--check-config", bad.name, error=message)
    if name == "FixedSTL":
        # Both fixtures preserve the level bounds. Only the interior changes.
        layout = (work / "layout.txt").read_text()
        first = "1 16 16 16 32 32 32"
        assert layout.count(first) == 1
        bad.write_text(pre.replace("layout.txt", "invalid-layout.txt"))
        for contents, reason in [
            (
                layout.replace(first, "1 16 16 16 31 32 32"),
                "align with complete parent cells",
            ),
            (
                layout.replace("4 32\n", "4 31\n", 1).replace(first + "\n", ""),
                "two valid parent cells",
            ),
        ]:
            (work / "invalid-layout.txt").write_text(contents)
            launch(writer, 2, "--check-config", bad.name, error=reason)
            assert not (work / "package").exists()
    preflight(writer, "preprocess.inputs")
    launch(writer, 2, "--config", "preprocess.inputs")
    launch(
        reference_writer, 2, str(native), f"case.kind={kind}", "package.path=reference"
    )
    package = work / "package"
    reference = work / "reference"
    for folder in (package, reference):
        assert (folder / "Complete").exists()

    def contents(folder):
        # Compare logical datasets and hash the remaining files verbatim.
        result = {}
        files = {p for p in folder.rglob("*") if p.is_file()}
        for path in sorted(p for p in files if p.suffix == ".h5"):
            with open_archive(path) as archive:
                files.remove(path)
                result[path.relative_to(folder)] = {
                    k: dataset_digest(v) for k, v in archive.items()
                }
        for path in files:
            result[path.relative_to(folder)] = digest(path)
        return result

    if kind == "sphere_static":
        assert (package / "Header").read_text().splitlines()[2].split() == [
            "2",
            "3",
            "5",
            "5",
            "4",
            "4",
        ]
    actual, expected = contents(package), contents(reference)
    assert actual == expected, [
        k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
    ]
    if refined:
        # The native reference bypasses the user configuration's on-demand arena.
        launch(
            reference_solver,
            1,
            "package.path=reference",
            "amrex.the_arena_init_size=0",
            "physics.nu=0.02",
            "max_step=2",
            "checkpoint.prefix=gold",
            "checkpoint.hdf5_driver=auto",
        )
        baseline = signature(work / "gold_2")
        shutil.rmtree(work / "gold_2")
        for ranks in (1, 2, 4):
            config = work / "compare.inputs"
            config.write_text(
                re.sub(
                    r"(?m)^((?:plane2?|surface|volume)\.output = \S+)$",
                    rf"\g<1>-{ranks}",
                    run,
                )
                + f"\ncheckpoint.prefix = state{ranks}\ncheckpoint.hdf5_driver = auto\n"
            )
            log = launch(solver, ranks, "--config", config.name)
            assert signature(work / f"state{ranks}_2") == baseline
            assert "completed step=2" in log
            if kind != "tgv":
                assert "LBM_IBM_LOAD " in log
            shutil.rmtree(work / f"state{ranks}_2")
            print(name, ranks, baseline, "exact", flush=True)
        return
    preflight(solver, "run.inputs")
    if duct:
        for old, new, message in [
            ("plane.axis = y", "plane.axis = q", "expected x, y or z"),
            ("cell_index = 0", "cell_index = 8", "outside the domain"),
            ("sample_plane", "package/file", "new plane output"),
            ("sample_plane", "sample_plane.csv", "expected an output prefix"),
        ]:
            bad.write_text(run.replace(old, new))
            launch(solver, 1, "--check-config", bad.name, error=message)

    def state(prefix, step):
        folder = work / f"{prefix}_{step}"
        assert (folder / "Complete").exists()
        result = [
            hashlib.sha256(record).hexdigest()
            for _, record in checked_records(folder / "AA_0")
        ]
        assert result
        shutil.rmtree(folder)
        return result

    step = 400 if duct else 11
    extra = ["lbm3d.sample_plane_path=expected"] if duct else ["checkpoint.interval=10"]
    launch(
        reference_solver,
        1,
        str(native),
        "package.path=reference",
        "checkpoint.prefix=gold",
        "checkpoint.hdf5_driver=auto",
        *extra,
    )
    steps = [step] if duct else [10, 11]
    expected = {i: state("gold", i) for i in steps}
    for ranks in (1, 2, 4):
        config = work / "compare.inputs"
        output = f"plane-{ranks}.xdmf"
        config.write_text(
            run.replace("sample_plane", Path(output).stem)
            + "\ncheckpoint.prefix = actual\ncheckpoint.hdf5_driver = auto\n"
            + ("" if duct else "checkpoint.interval = 10\n")
        )
        log = launch(solver, ranks, "--config", config.name)
        assert f"completed step={step}" in log
        for i in steps:
            assert state("actual", i) == expected[i], (name, ranks, i)
        if duct:
            import numpy as np

            def read_plane(output):
                assert (work / output).is_file()
                with open_archive((work / output).with_suffix(".h5")) as archive:
                    faces = archive["connectivity"][:].reshape((-1, 6))
                    assert len(faces) == 1024 and (faces[:, 1] == 4).all()
                    centers = archive["points"][:][faces[:, 2:]].mean(axis=1)
                    return np.column_stack(
                        (centers * 2 - 0.5, archive["rho"][:], archive["velocity"][:])
                    )

            expected_plane = read_plane("expected.xdmf")
            actual_plane = read_plane(output)

            def ordered(data):
                return data[np.lexsort(data[:, :3].T)]

            np.testing.assert_array_equal(
                ordered(expected_plane), ordered(actual_plane)
            )
            if ranks == 1:
                launch(
                    solver,
                    ranks,
                    "--check-config",
                    config.name,
                    error="new plane output",
                )
        print(name, ranks, steps, "exact", flush=True)


def refined_reference(name):
    sphere = name == "RefinedSphere3D"
    factor = 2 if sphere else 8
    periodic = "0 0 0" if sphere else "1 1 1"
    grid = f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = 32 32 32
geometry.is_periodic = {periodic}
amr.max_level = 0
amr.n_cell = 32 32 32
amr.max_grid_size = 16
amr.blocking_factor_x = {factor}
amr.blocking_factor_y = {factor}
amr.blocking_factor_z = {factor}
"""
    if name == "RefinedTGV":
        return (
            "tgv",
            grid
            + """tgv.U0 = 0.02
refinement.n_levels = 2
refinement.level1.parent_boxes = 8 8 8 23 23 23
""",
        )
    grid += """surface.stl_file = body.stl
surface.eb_subdivisions = 4
refinement.n_levels = 4
"""
    if not sphere:
        return "uniform", grid + "case.ux = 0.02\nrefinement.layout_file = layout.txt\n"
    return (
        "sphere_static",
        grid
        + """sphere.ux = 0.02
sphere.inlet_outlet = 1
sphere.boundary_y = symmetry
sphere.boundary_z = far_field
sphere.outlet_density = 1
sphere.radius = 0.75
sphere.center_x = 16
sphere.center_y = 16
sphere.center_z = 16
sphere.wake_perturbation_amplitude = 0.001
refinement.mode = regions
refinement.level1.parent_boxes = 8 8 8 23 23 23
refinement.level2.parent_boxes = 24 24 24 39 39 39 40 28 28 43 35 35
refinement.level3.parent_boxes = 56 56 56 71 71 71
"""
        + "".join(
            f"sponge.{axis}_{side}.thickness_cells = 2\n"
            for axis in "xyz"
            for side in ("min", "max")
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("templates", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        nargs=2,
        required=True,
        metavar=("WRITER", "SOLVER"),
        help="Build-tree AMReX contract runners",
    )
    parser.add_argument("--cpu", action="store_true", help="use CPU solver and reference")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--refined-only",
        action="store_true",
        help="Run the four two-step hierarchy cases only",
    )
    scope.add_argument(
        "--only",
        action="append",
        choices=(
            "FixedSTL",
            "ChannelWMLES",
            "NonconvexSTL",
            "RefinedTGV",
            "RefinedSphere3D",
            "TGV3D",
            "SquareDuct",
        ),
        help="Check only these installed templates, including their negative cases",
    )
    args = parser.parse_args()
    reference = tuple(path.resolve(strict=True) for path in args.reference)
    templates = args.templates.resolve()
    if args.only:
        print("Selected installed templates", *sorted(set(args.only)), flush=True)
    for page in templates.rglob("*.md"):
        for link in re.findall(r"\]\(([^)#]+)", page.read_text()):
            if "://" not in link:
                target = (page.parent / link).resolve()
                assert templates in target.parents and target.exists(), (page, link)
    for name, pre_file in [
        ("FixedSTL", "external.inputs"),
        ("ChannelWMLES", "preprocess.inputs"),
    ]:
        if (args.refined_only and name == "ChannelWMLES") or (
            args.only and name not in args.only
        ):
            continue
        if name == "ChannelWMLES":
            check_channel_inputs(templates / name)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / name
            shutil.copytree(templates / name, work)
            check(
                work,
                args.writer.resolve(),
                args.solver.resolve(),
                name,
                None,
                None,
                pre_file,
                reference=reference,
                cpu=args.cpu,
            )
    for name in ("FixedSTL", "NonconvexSTL", "RefinedTGV", "RefinedSphere3D"):
        if args.only and name not in args.only:
            continue
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / name
            shutil.copytree(args.templates / name, work)
            kind, text = refined_reference(name)
            native = work / "native.inputs"
            native.write_text(text)
            check(
                work,
                args.writer.resolve(),
                args.solver.resolve(),
                name,
                native,
                kind,
                reference=reference,
                cpu=args.cpu,
            )
    if args.refined_only:
        return
    for name, kind, file in [
        ("TGV3D", "tgv", "inputs_smoke_64"),
        ("SquareDuct", "square_duct", "inputs_duct_32"),
    ]:
        if args.only and name not in args.only:
            continue
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / name
            shutil.copytree(args.templates / name, work)
            check(
                work,
                args.writer.resolve(),
                args.solver.resolve(),
                name,
                ROOT / "Benchmarks" / name / file,
                kind,
                reference=reference,
                cpu=args.cpu,
            )


if __name__ == "__main__":
    main()
