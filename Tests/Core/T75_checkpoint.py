"""Cross-rank exact AA restart and native plane regression on the production programs."""

from __future__ import annotations

import argparse
from contextlib import closing
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import open_archive, archives, checked_records, digest  # noqa: E402
from sphere_test_common import IBM_LOAD, parse_vector, write_sphere_stl  # noqa: E402

sys.path.insert(0, str(ROOT / "Benchmarks/TGV3D"))
from rank_gpu import launch_prefix  # noqa: E402
from T58_fluid_routing import write_inputs, write_layout  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled Python assertions")


def check_plane(native, volume):
    """Intersect the independent block output with the requested z=16 section."""
    import numpy as np

    actual = {}
    with open_archive(native) as field:
        points = field["points"][:]
        topology = field["connectivity"][:].ravel()
        offset = 0
        rows = np.column_stack(
            [
                field[name][:]
                for name in ("cell_width", "refinement_level", "rho", "velocity")
            ]
        )
        for row in rows:
            kind, count = topology[offset : offset + 2]
            assert kind == 3 and count >= 4
            corners = points[topology[offset + 2 : offset + 2 + count]]
            offset += count + 2
            key = tuple(corners.min(axis=0)[:2])
            assert key not in actual and np.isfinite(row).all()
            actual[key] = tuple(row)
        assert offset == topology.size
    expected = {}
    with open_archive(volume) as blocks:
        for grid in blocks.values():
            h = float(grid.attrs["spacing_0"])
            origin = [float(grid.attrs[f"origin_{d}"]) for d in range(3)]
            k = math.floor((16 - origin[2]) / h)
            if not 0 <= k < grid["rho"].shape[0]:
                continue
            rho = grid["rho"][k]
            velocity = grid["velocity"][k]
            for j, i in np.argwhere(grid["fluid_valid"][k]):
                key = (origin[0] + i * h, origin[1] + j * h)
                assert key not in expected
                expected[key] = (
                    h,
                    int(grid.attrs["level"]),
                    rho[j, i],
                    *velocity[j, i],
                )
    assert actual and actual == expected, "Section differs from active volume cells"


def make_hdf5_v1(source, target):
    """Recreate the single-level external Index layout independently."""

    import h5py

    lines = (source / "Header").read_bytes().splitlines(keepends=True)
    assert lines[0] == b"LBM3D_RESTART_HDF5_2 1 1 mpio storage=1\n"
    header = b"LBM3D_RESTART_HDF5_1 1 1\n" + b"".join(lines[2:])
    level = target / "AA_0"
    level.mkdir(parents=True)
    with (
        open_archive(source / "AA_0/State.h5") as src,
        h5py.File(level / "State.h5", "w") as dst,
    ):
        src.copy("AA", dst)
        index = src["Index"][:].tobytes()
    (level / "Index").write_bytes(index)
    (target / "Header").write_bytes(header)
    checksum = digest(header, digest(b"AA_0/Index" + index))
    (target / "Complete").write_text(f"LBM3D_RESTART_HDF5_1 {checksum}\n")


def compare_checkpoints(left: Path, right: Path):
    """Keep a single pair of checked AA blocks instead of two complete states."""
    with closing(checked_records(left)) as a, closing(checked_records(right)) as b:
        count = 0
        for name, data in a:
            if next(b, None) != (name, data):
                raise AssertionError(f"AA storage mismatch {left} {right} at {name}")
            count += 1
        if not count or next(b, None) is not None:
            raise AssertionError(f"AA block count mismatch {left} {right}")


def loads(log):
    result = {}
    for line in log.splitlines():
        if not line.startswith("LBM_IBM_LOAD "):
            continue
        match = IBM_LOAD.fullmatch(line)
        if not match or int(match[1]) in result:
            raise ValueError(f"Invalid or duplicate IBM load: {line}")
        result[int(match[1])] = parse_vector(match[2]) + parse_vector(match[3])
    return result


def selected_sections(only, core_only, subfiling, mpio_only=False):
    sections = set(only or ("restart", "integrity"))
    if not only and not core_only:
        sections.add("model")
    if subfiling:
        sections.add("subfiling")
    if mpio_only:
        sections.add("mpio-only")
    if {"subfiling", "mpio-only"} <= sections:
        raise ValueError("Subfiling and MPIO-only tests require different builds")
    if core_only and "model" in sections:
        raise ValueError("--section model is incompatible with --core-only")
    return sections


def check(
    root,
    writer,
    solver,
    refined,
    subfiling,
    core_only=False,
    two_gpu=False,
    sections=None,
):
    selected = sections or selected_sections(None, core_only, subfiling)
    reader = 1 if two_gpu else 4
    env = dict(os.environ, OMP_NUM_THREADS="2")
    if "CUDA_VISIBLE_DEVICES" not in env:
        env.setdefault("LBM_GPU_MAP", ",".join(map(str, range(max(2, reader)))))

    def run(n, *args, cpu=False, reject=""):
        command, child = launch_prefix(env, n, gpu=not cpu, unbound=True)
        command.append(str(writer if cpu else solver))
        if cpu:
            child["CUDA_VISIBLE_DEVICES"] = ""
        result = subprocess.run(
            [*command, *args],
            cwd=root,
            env=child,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
        if bool(result.returncode) != bool(reject) or reject not in result.stdout:
            raise RuntimeError(f"{command} {args}\n{result.stdout}")
        return result.stdout

    if refined:
        write_layout(root / "layout")
        # Place one child two parent cells from the outlet. Its restriction
        # updates an extrapolation donor after the boundary was computed.
        layout = root / "layout"
        layout.write_text(
            layout.read_text()
            .replace("4 32\n0", "4 33\n0", 1)
            .replace("\n2 48 48 48", "\n1 48 16 16 60 32 32\n2 48 48 48", 1)
        )
        write_sphere_stl(root / "wall.stl", (16, 16, 16), 0.75, 2)
        write_inputs(
            root / "inputs",
            root / "layout",
            root / "package",
            root / "wall.stl",
            radius=3,
            blocking_factor=2,
        )
        with (root / "inputs").open("a") as stream:
            stream.write("\nsphere.wake_perturbation_amplitude=0.01\n")
    else:
        (root / "inputs").write_text(
            (ROOT / "Tests/Core/inputs_contract_16").read_text()
            + "\ncase.kind=tgv\ntgv.U0=0.02\namr.max_grid_size=8\npackage.path=package\n"
        )
    run(2, "inputs", cpu=True)
    base = ["package.path=package", "physics.nu=0.02", "amrex.the_arena_init_size=0"]
    if core_only:
        base += ["turbulence.model=laminar", "wall.model=resolved"]
    if refined:
        base += ["ibm.load_interval=2"]

    def solve(n, prefix, end, *extra, reject="", driver=None):
        options = [f"checkpoint.hdf5_driver={driver}"] if driver else []
        return run(
            n,
            *base,
            f"max_step={end}",
            f"checkpoint.prefix={prefix}",
            *options,
            *extra,
            reject=reject,
        )

    def compare(left, right):
        compare_checkpoints(root / left, root / right)

    if "model" in selected:
        # The model suite also verifies model identity across an odd-step restart.
        les = ("turbulence.model=smagorinsky", "turbulence.cs=0.1")
        solve(2, "les", 3, *les, "checkpoint.interval=1")
        solve(reader, "les_resume", 3, *les, "restart.path=les_1")
        compare("les_3", "les_resume_3")
        for changed in ((), (les[0], "turbulence.cs=0.12")):
            solve(
                1,
                "invalid_model",
                3,
                *changed,
                "restart.path=les_1",
                reject="Incompatible or incomplete checkpoint",
            )
        print(
            f"refined={refined} Smagorinsky restart exact, model mismatch rejected",
            flush=True,
        )

    if "mpio-only" in selected:
        log = solve(
            2, "unavailable", 1, driver="subfiling", reject="unavailable Subfiling"
        )
        assert "LBM_CHECKPOINT path=" not in log
        assert not list(root.glob("unavailable_*")), "Rejected request produced output"
        print(
            f"refined={refined} MPIO-only rejected explicit Subfiling without output, "
            "cross-driver recovery requires a Subfiling build",
            flush=True,
        )
    if selected <= {"model", "mpio-only"}:
        return

    extra = []
    if refined and "restart" in selected:
        extra = [
            "lbm3d.sample_plane_path=actual",
            "lbm3d.sample_plane_position=16",
            "lbm3d.sample_plane_axis=2",
            "lbm3d.volume_path=volume",
        ]

    base_log = solve(2, "base", 4, "checkpoint.interval=1", *extra)
    assert "LBM_HDF5 write driver=mpio " in base_log
    assert "LBM_CHECKPOINT_DRIVER requested=inherit driver=mpio" in base_log
    reference = loads(base_log)
    if not refined and "restart" in selected:
        # The next due write consumes slot one. Run completion drains slot two.
        spaced = solve(
            2, "spaced", 4, "checkpoint.interval=2", "lbm3d.metrics_interval=3"
        )
        assert re.findall(r"^LBM_METRICS step=(\d+) ", spaced, re.M) == ["1", "3", "4"]
        for step in (2, 4):
            compare(f"base_{step}", f"spaced_{step}")
        assert not (root / "spaced_3").exists()

        # Without diagnostics, only the absolute checkpoint schedule wakes
        # the callback after restart. The final step is off cadence.
        resumed = solve(
            2,
            "periodic",
            4,
            "restart.path=base_1",
            "checkpoint.interval=3",
            "lbm3d.metrics_interval=0",
        )
        assert not re.search(r"^LBM_METRICS ", resumed, re.M)
        assert not (root / "periodic_2").exists()
        for step in (3, 4):
            compare(f"base_{step}", f"periodic_{step}")

        # The first wall poll after restart is due before the next metric.
        wall = solve(
            2,
            "wall",
            4,
            "restart.path=base_1",
            "lbm3d.metrics_interval=3",
            "lbm3d.wall_time_limit_s=1.e-9",
        )
        assert re.search(
            r"^LBM wall time limit reached after \S+ s at step 2$", wall, re.M
        )
        assert re.findall(r"^LBM_METRICS step=(\d+) ", wall, re.M) == ["2"]
        compare("base_2", "wall_2")
    assert (root / "base_1/AA_0/State.h5").exists()
    assert not (root / "base_1/AA_0/Index").exists()
    assert not list((root / "base_1").rglob("*.subfile_*"))
    first_line = (root / "base_1/Header").read_text().splitlines()[0]
    assert first_line.startswith("LBM3D_RESTART_HDF5_2 ")
    assert first_line.endswith(" mpio storage=1")

    def preflight(path, reject="", *, read="mpio", write="mpio", options=""):
        (root / "restore.inputs").write_text(
            "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
            f"restart.path = {path}\nrun.max_steps = 4\ncheckpoint.prefix = not_written\n"
            + options
        )
        log = run(2, "--check-config", "restore.inputs", reject=reject)
        assert ("CONFIG_OK solve" in log) == (not reject), log
        assert not list(root.glob("not_written_*"))
        if not reject:
            assert f"read_driver={read}" in log and f"write_driver={write}" in log

    def corrupt_payload(name, driver):
        block = next(archives(root / name))
        file = block.file
        with open_archive(file) as archive:
            position = archive["AA"].id.get_offset() + block.offset
        shard = file
        if driver == "subfiling":
            from block_archive import subfiles

            with subfiles()["Stripes"](file) as layout:
                shard, position = layout.locate(position)
        with shard.open("r+b") as stream:
            stream.seek(position)
            byte = stream.read(1)
            stream.seek(position)
            stream.write(bytes([byte[0] ^ 1]))
        solve(2, "bad", 4, f"restart.path={name}", reject="Invalid archive checksum")
        return file

    if "integrity" in selected:
        preflight("base_1")
        level = "AA_2" if refined else "AA_0"
        state = root / "base_1" / level / "State.h5"
        held = state.rename(state.with_suffix(".held"))
        try:
            preflight("base_1", f"{level}/State.h5")
            state.touch()
            preflight("base_1", f"{level}/State.h5")
        finally:
            held.replace(state)
        # An ambiguous signature at byte zero cannot identify a new archive.
        with state.open("r+b") as stream:
            prefix = stream.read(520)
            assert prefix[512:] == b"\x89HDF\r\n\x1a\n"
            try:
                stream.seek(0)
                stream.write(prefix[512:])
                stream.flush()
                preflight("base_1", "HDF5")
            finally:
                stream.seek(0)
                stream.write(prefix[:8])
        preflight("base_1")
    if "subfiling" in selected:
        log = solve(
            2,
            "striped",
            2,
            "checkpoint.interval=1",
            driver="subfiling",
        )
        assert "LBM_HDF5 write driver=subfiling" in log
        assert (
            (root / "striped_1/Header")
            .read_text()
            .splitlines()[0]
            .endswith(" subfiling")
        )
        for step, ranks in [(1, reader), (2, 1)]:
            target = f"from_striped{step}"
            result = solve(
                ranks,
                target,
                4,
                f"restart.path=striped_{step}",
                "lbm3d.mapping=weighted_sfc",
                "lbm3d.metrics_interval=3",
                driver="subfiling",
            )
            # Absolute step 1 is not repeated on restart. Final step 4 is off cadence.
            tag = "LBM_COMPOSITE_METRICS" if refined else "LBM_METRICS"
            assert re.findall(rf"^{tag} step=(\d+) ", result, re.M) == ["3", "4"]
            assert "LBM_HDF5 read driver=subfiling" in result
            compare("base_4", target + "_4")
        # Read and write drivers are independent, including an odd-step
        # restart followed by an asynchronous periodic write and a final save.
        preflight("striped_1", read="subfiling")
        preflight("base_1", write="subfiling", options="io.hdf5_driver = subfiling\n")
        for source, read, write in (
            ("striped_1", "subfiling", "mpio"),
            ("base_1", "mpio", "subfiling"),
        ):
            target = f"to_{write}"
            result = solve(
                reader,
                target,
                3,
                f"restart.path={source}",
                "checkpoint.interval=2",
                f"io.hdf5_driver={read}",
                driver="auto" if write == "mpio" else write,
            )
            assert f"LBM_HDF5 read driver={read} " in result
            assert f"LBM_HDF5 write driver={write} " in result
            for end in (2, 3):
                compare(f"base_{end}", f"{target}_{end}")
        corrupt_payload("striped_2", "subfiling")
        directory = root / "striped_1/AA_0"
        shard = next(
            f
            for f in directory.iterdir()
            if ".subfile_" in f.name and not f.name.endswith(".config")
        )
        config = next(directory.glob("*.config"))
        saved = config.read_bytes()
        config.write_bytes(saved.replace(shard.name.encode(), b"wrong_shard"))
        preflight("striped_1", "HDF5")
        config.write_bytes(saved)
        moved = shard.rename(directory / "saved_payload")
        shard.symlink_to(moved.name)
        preflight("striped_1", "HDF5")
        shard.unlink()
        preflight("striped_1", "HDF5")
        solve(2, "bad", 4, "restart.path=striped_1", reject="HDF5")
        assert not (root / "bad_4/Complete").exists(), "Incomplete restart published"
        print(
            f"refined={refined} subfiling 2->{reader}/1 and both cross-driver restarts exact, missing shard rejected",
            flush=True,
        )
    if not refined and "integrity" in selected:
        for removed in ("mpi_io", "hdf5"):
            solve(
                1,
                "removed",
                1,
                f"checkpoint.format={removed}",
                reject="Remove checkpoint.format",
            )
        retired = root / "retired"
        retired.mkdir()
        for name in ("Header", "Complete"):
            (retired / name).write_text("LBM3D_RESTART_2 1 1\n")
        solve(
            1, "removed", 2, "restart.path=retired", reject="MPI-IO checkpoint retired"
        )
        assert not (root / "removed_1").exists() and not (root / "removed_2").exists()
        make_hdf5_v1(root / "base_1", root / "v1")
        solve(
            reader,
            "upgrade",
            2,
            "restart.path=v1",
            reject="HDF5 V2 checkpoint required",
        )
        assert not list(root.glob("upgrade_*"))
        print("MPI-IO and HDF5 V1 checkpoints rejected", flush=True)
    if "restart" in selected:
        if refined:
            assert sorted(reference) == [2, 4]
            check_plane(root / "actual.h5", root / "volume.h5")
        for step, ranks, mode in [
            (1, reader, "weighted_sfc"),
            (2, 1, "weighted_knapsack"),
            (3, 2, "automatic"),
        ]:
            name = f"resume{step}"
            resumed = solve(
                ranks,
                name,
                4,
                f"restart.path=base_{step}",
                f"lbm3d.mapping={mode}",
                "checkpoint.interval=1",
            )
            samples = loads(resumed)
            assert sorted(samples) == [i for i in sorted(reference) if i > step]
            for i, values in samples.items():
                assert len(values) == len(reference[i]) == 6
                for value, expected in zip(values, reference[i]):
                    assert math.isclose(
                        value, expected, rel_tol=1e-10, abs_tol=1e-12
                    ), (
                        i,
                        value,
                        expected,
                    )
            for end in range(step + 1, 5):
                compare(f"base_{end}", f"{name}_{end}")
            print(f"refined={refined} step={step} 2->{ranks} {mode} exact", flush=True)
        solve(reader, "copy", 1, "restart.path=base_1")
        compare("base_1", "copy_1")
    if "integrity" not in selected:
        return
    # Recompute a valid marker after changing only the numerical contract.
    # A generic checksum failure would not demonstrate version enforcement.
    checkpoint = root / "base_1"
    header = (checkpoint / "Header").read_bytes()
    contract = b" coarse_fine=chen2006_v1"
    assert (contract in header) == refined
    marker = (checkpoint / "Complete").read_bytes()
    mutations = [(b" mpio storage=1\n", b" mpio\n", "Unsupported historical MPIO")]
    if refined:
        mutations.extend(
            (contract, replacement, "coarse_fine=chen2006_v1")
            for replacement in (b"", b" coarse_fine=unknown")
        )
    try:
        for token, replacement, reject in mutations:
            modified = header.replace(token, replacement, 1)
            assert modified != header
            checksum = digest(modified, 0)
            (checkpoint / "Header").write_bytes(modified)
            (checkpoint / "Complete").write_text(f"LBM3D_RESTART_HDF5_2 {checksum}\n")
            solve(2, "incompatible", 2, "restart.path=base_1", reject=reject)
    finally:
        (checkpoint / "Header").write_bytes(header)
        (checkpoint / "Complete").write_bytes(marker)
    solve(2, "base", 4, reject="existing directories are protected")
    solve(
        2,
        "bad",
        4,
        "restart.path=base_2",
        "physics.nu=0.03",
        reject="Incompatible or incomplete checkpoint",
    )
    odd = root / "base_1/AA_0"
    other = root / "base_3/AA_0"
    odd.rename(root / "saved")
    other.rename(odd)
    solve(
        2,
        "bad",
        4,
        "restart.path=base_1",
        reject="Incompatible or incomplete checkpoint",
    )
    odd.rename(other)
    (root / "saved").rename(odd)
    data_file = corrupt_payload("base_1", "mpio")
    with data_file.open("r+b") as stream:
        stream.truncate(0)
    solve(
        2,
        "bad",
        4,
        "restart.path=base_1",
        reject=f"Missing or empty HDF5 checkpoint {data_file.relative_to(root)}",
    )
    (root / "base_3/Complete").write_text("incomplete")
    solve(
        2,
        "bad",
        4,
        "restart.path=base_3",
        reject="Incompatible or incomplete checkpoint",
    )
    if (root / "bad_4/Complete").exists():
        raise AssertionError("Incomplete restart published")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--only", action="append", choices=("single", "refined"))
    parser.add_argument(
        "--core-only", action="store_true", help="Only laminar, resolved-wall restarts"
    )
    parser.add_argument(
        "--subfiling",
        action="store_true",
        help="Include HDF5 Subfiling remapping and missing-shard checks",
    )
    parser.add_argument(
        "--mpio-only",
        action="store_true",
        help="Require rejection of explicit Subfiling without checkpoint output",
    )
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use 2->1 restart instead of 2->4"
    )
    parser.add_argument(
        "--section",
        action="append",
        choices=("restart", "model", "integrity", "subfiling", "mpio-only"),
    )
    args = parser.parse_args()
    try:
        selected = selected_sections(
            args.section, args.core_only, args.subfiling, args.mpio_only
        )
    except ValueError as exc:
        parser.error(str(exc))
    for refined in (False, True):
        target = "refined" if refined else "single"
        if args.only and target not in args.only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            check(
                Path(tmp),
                args.writer.resolve(),
                args.solver.resolve(),
                refined,
                args.subfiling,
                core_only=args.core_only,
                two_gpu=args.two_gpu,
                sections=selected,
            )
    if args.section:
        print(
            "CHECKPOINT_SECTIONS_PASS",
            *sorted(selected),
            "grids",
            *sorted(set(args.only or ("single", "refined"))),
        )
        return
    if args.core_only:
        print("CHECKPOINT_CORE_PASS laminar resolved")
    if args.only:
        print("CHECKPOINT_SELECTED_PASS", *sorted(set(args.only)))


if __name__ == "__main__":
    main()
