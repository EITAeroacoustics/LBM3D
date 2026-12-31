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
    assert lines[0] == b"LBM3D_RESTART_HDF5_3 1 1 mpio storage=2\n"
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


def aa_records(path: Path):
    """Decode the small FP32 IArrayBox test fixtures independently of the solver."""
    header = (path / "Header").read_bytes()
    lines = header.splitlines()
    magic, step, levels, driver, storage = lines[0].split()
    if magic == b"LBM3D_RESTART_HDF5_3":
        yield from checked_records(path)
        return
    if (magic, driver, storage) != (b"LBM3D_RESTART_IFAB_2", b"ifab", b"storage=2"):
        raise ValueError(f"Unexpected AA format {path}")
    assert (
        path / "Complete"
    ).read_bytes() == magic + f" {digest(header, 0)}\n".encode()
    count = int(levels)
    for level in sorted(range(count), key=str):
        clock = int(step) << level
        assert lines[1 + count + level] == f"{level} {clock}".encode()
        directory = path / f"AA_{level}"
        manifest = (directory / "Manifest").read_bytes()
        assert int(lines[1 + level]) == digest(manifest)
        rows = iter(manifest.splitlines())
        tag, saved, blocks, budget, lanes = next(rows).split()
        assert tag == b"LBM3D_IFAB_INDEX_4"
        assert int(saved) == clock and int(blocks) > 0
        width = int(lanes)
        assert width in (1, 4, 8) and width <= int(blocks)
        assert 0 < int(budget) <= 128 << 20
        if width > 1:
            assert int(budget) == 128 << 20
        # Derive the expected run boundaries independently of the archive's
        # block IDs. Store only offsets for these small regression fixtures.
        rows_per_run, extra = divmod(int(blocks), width)
        starts = [0]
        for i in range(width):
            starts.append(starts[-1] + rows_per_run + (i < extra))
        records = {}
        index = batch = 0
        while index < int(blocks):
            number, first, end, expected = map(int, next(rows).split())
            assert number == batch and first == index < end <= int(blocks)
            assert end - first <= 1024
            stem = f"Batch_{number}"
            meta = (directory / (stem + "_H")).read_bytes()
            assert digest(meta) == expected
            refs = re.findall(r"^FabOnDisk: (\S+) (\d+)$", meta.decode(), re.M)
            assert len(refs) == end - first
            total = 0
            for name, offset in refs:
                assert re.fullmatch(stem + r"_D_\d+", name)
                box, size, expected = map(int, next(rows).split())
                row, lane = divmod(index, width)
                assert box == starts[lane] + row and box not in records
                assert 0 < size <= 256 << 20 and size % 4 == 0
                assert size <= 32 << 20 or len(refs) == 1
                records[box] = (directory / name, int(offset), size, expected)
                total += size
                index += 1
            assert total <= int(budget) or len(refs) == 1
            batch += 1
        assert next(rows, None) is None
        for box in range(int(blocks)):
            file, offset, size, expected = records[box]
            with file.open("rb") as data:
                data.seek(offset)
                assert (
                    data.readline(128)
                    == (
                        f"IFAB (4,2)((0,{box},0) ({size // 4 - 1},{box},0) (0,0,0)) 1\n"
                    ).encode()
                )
                raw = data.read(size)
            assert len(raw) == size and digest(raw) == expected
            yield Path(directory.name) / f"Box_{box}", raw


def singleton_fixture(source, target, width):
    """Repack the eight tiny periodic boxes independently of the writer."""
    head = (source / "Header").read_bytes().splitlines(keepends=True)
    assert head[0] == b"LBM3D_RESTART_IFAB_2 1 1 ifab storage=2\n"
    level = target / "AA_0"
    level.mkdir(parents=True)
    # Exercise both a sub-block window and interleaved physical
    # ordinals, with a global ID for the payload stored at each ordinal.
    if width == 1:
        rows = ["LBM3D_IFAB_INDEX_4 1 8 4096 1\n"]
        order = range(8)
    else:
        assert width == 4
        rows = ["LBM3D_IFAB_INDEX_4 1 8 134217728 4\n"]
        order = (0, 2, 4, 6, 1, 3, 5, 7)
    records = dict(aa_records(source))
    assert len(records) == 8
    for n, box in enumerate(order):
        payload = records[Path("AA_0") / f"Box_{box}"]
        assert len(payload) == 8**3 * 19 * 4
        bounds = f"((0,{box},0) ({len(payload) // 4 - 1},{box},0) (0,0,0))"
        stem = f"Batch_{n}"
        name = f"{stem}_D_00000"
        meta = (
            "amrex::FabArray<amrex::IArrayBox> v1.0\n1\n(0,0,0)\n(1 0\n"
            f"{bounds}\n)\n1\nFabOnDisk: {name} 0\n"
        ).encode()
        (level / name).write_bytes(f"IFAB (4,2){bounds} 1\n".encode() + payload)
        (level / f"{stem}_H").write_bytes(meta)
        rows.append(
            f"{n} {n} {n + 1} {digest(meta)}\n{box} {len(payload)} {digest(payload)}\n"
        )
    index = "".join(rows).encode()
    (level / "Manifest").write_bytes(index)
    head[1] = f"{digest(index)}\n".encode()
    header = b"".join(head)
    (target / "Header").write_bytes(header)
    (target / "Complete").write_text(f"LBM3D_RESTART_IFAB_2 {digest(header, 0)}\n")


def compare_checkpoints(left: Path, right: Path):
    """Keep a single pair of checked AA blocks instead of two complete states."""
    with closing(aa_records(left)) as a, closing(aa_records(right)) as b:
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


def selected_sections(only, core_only):
    sections = set(only or ("restart", "integrity"))
    if not only and not core_only:
        sections.add("model")
    if core_only and "model" in sections:
        raise ValueError("--section model is incompatible with --core-only")
    return sections


def check(
    root,
    writer,
    solver,
    refined,
    core_only=False,
    two_gpu=False,
    sections=None,
    native_aa=False,
    default_mapping_only=False,
):
    selected = sections or selected_sections(None, core_only)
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

    if native_aa and not refined and "restart" in selected:
        # 125 equal FABs fit in one distributed window but exceed 32 MiB
        # on a single reader. Recovery must not allocate the whole window.
        fixture = (ROOT / "Tests/Core/inputs_contract_16").read_text()
        (root / "wide.inputs").write_text(
            fixture.replace("16 16 16", "80 80 80")
            + "\ncase.kind=tgv\ntgv.U0=0.02\npackage.path=wide_package\n"
        )
        run(2, "wide.inputs", cpu=True)
        opts = (
            "package.path=wide_package",
            "physics.nu=0.06",
            "max_step=2",
            "amrex.the_arena_init_size=0",
        )
        log = run(2, *opts, "checkpoint.interval=1", "checkpoint.prefix=wide")
        writes = re.findall(
            r"^LBM_NATIVE_AA phase=write .*? batches=1 peak_payload_bytes=(\d+)",
            log,
            re.M,
        )
        assert len(writes) == 4 and max(map(int, writes)) <= 32 << 20, log
        log = run(1, *opts, "restart.path=wide_1", "checkpoint.prefix=remapped")
        assert re.search(
            rf"^LBM_NATIVE_AA phase=read .*? batches=1 peak_payload_bytes={16**3 * 19 * 4} "
            r".*? streamed_batches=1 ",
            log,
            re.M,
        ), log
        # A single writer needs two batches for the same 125 FABs.
        # Group only their metadata and still verify every byte.
        [rewrite] = [
            dict(item.split("=", 1) for item in line.split()[1:])
            for line in log.splitlines()
            if line.startswith("LBM_NATIVE_AA phase=write ")
        ]
        assert int(rewrite["batches"]) == 2 and int(rewrite["sync_groups"]) == 1
        assert int(rewrite["peak_payload_bytes"]) <= 32 << 20
        assert int(rewrite["reread_bytes"]) == 80**3 * 19 * 4
        compare_checkpoints(root / "wide_2", root / "remapped_2")
        print("Distributed AA window restored one FAB at a time", flush=True)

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

    if "integrity" in selected:
        log = solve(
            2,
            "unavailable",
            1,
            driver="subfiling",
            reject="hdf5_driver must be auto or mpio",
        )
        assert "LBM_CHECKPOINT path=" not in log
        assert not list(root.glob("unavailable*")), "Rejected request produced output"
        print(f"refined={refined} rejected retired driver without output", flush=True)
    if selected == {"model"}:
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
    driver = "ifab" if native_aa else "mpio"
    tag = "LBM_NATIVE_AA phase=" if native_aa else "LBM_HDF5 "
    assert (tag + "write " if native_aa else "LBM_HDF5 write driver=mpio ") in base_log
    assert f"LBM_CHECKPOINT_DRIVER requested=inherit driver={driver}" in base_log
    reference = loads(base_log)
    if not refined and "restart" in selected:
        if native_aa:
            for width in (1, 4):
                prefix = f"singletons_{width}"
                singleton_fixture(root / "base_1", root / prefix, width)
                compare("base_1", prefix)
                solve(reader, prefix, 2, f"restart.path={prefix}")
                compare("base_2", f"{prefix}_2")
            print("V4 narrow and interleaved recovery exact", flush=True)

        # Verify periodic and final writes with different diagnostic cadence.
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
    magic = "LBM3D_RESTART_IFAB_2" if native_aa else "LBM3D_RESTART_HDF5_3"
    first_line = (root / "base_1/Header").read_text().splitlines()[0]
    assert first_line.startswith(magic + " ")
    assert first_line.endswith(f" {driver} storage=2")
    if not native_aa:
        assert (root / "base_1/AA_0/State.h5").exists()
        for directory in (root / "base_1").glob("AA_*"):
            assert [f.name for f in directory.iterdir()] == ["State.h5"], directory
    else:
        # The same binary must still honour explicit MPIO requests.
        solve(2, "explicit_mpio", 1, driver="mpio")
        assert (root / "explicit_mpio_1/AA_0/State.h5").exists()
        compare("base_1", "explicit_mpio_1")
        solve(reader, "upgraded", 2, "restart.path=explicit_mpio_1")
        assert (root / "upgraded_2/AA_0/Manifest").exists()
        compare("base_2", "upgraded_2")

    inlet = b" inlet=local_regularized_velocity"
    outlet = b" outlet=moment_corrected_pressure"

    def check_boundaries(record):
        # The refined sphere has both planes. The single-level TGV is periodic.
        fields = re.findall(rb" (?:inlet|outlet)=\S*", record)
        if refined:
            assert fields == [inlet, outlet] and inlet + outlet in record, fields
        else:
            assert not fields, fields

    def preflight(path, reject=""):
        (root / "restore.inputs").write_text(
            "package.directory = package\nfluid.kinematic_viscosity = 0.02\n"
            f"restart.path = {path}\nrun.max_steps = 4\ncheckpoint.prefix = not_written\n"
        )
        log = run(2, "--check-config", "restore.inputs", reject=reject)
        assert ("CONFIG_OK solve" in log) == (not reject), log
        assert not list(root.glob("not_written_*"))
        if not reject:
            assert f"read_driver={driver}" in log and f"write_driver={driver}" in log
            model = next(
                line
                for line in log.splitlines()
                if line.startswith("# model_identity ")
            )
            check_boundaries(model.encode())

    # Re-sign the preceding generation to isolate rejection from checksum errors.
    previous = root / "previous"
    previous.mkdir()
    old = "LBM3D_RESTART_IFAB_1" if native_aa else "LBM3D_RESTART_HDF5_2"
    raw = (root / "base_1/Header").read_bytes()
    raw = raw.replace(magic.encode(), old.encode(), 1).replace(
        b"storage=2", b"storage=1", 1
    )
    (previous / "Header").write_bytes(raw)
    (previous / "Complete").write_text(f"{old} {digest(raw, 0)}\n")
    preflight("previous", "HDF5 V3 checkpoint required")

    def corrupt_payload(name):
        if native_aa:
            file = next((root / name / "AA_0").glob("Batch_0_D_*"))
            with file.open("r+b") as stream:
                stream.seek(-1, 2)
                flipped = stream.read(1)[0] ^ 1
                stream.seek(-1, 2)
                stream.write(bytes([flipped]))
            solve(2, "bad", 4, f"restart.path={name}", reject="payload checksum")
            return file
        block = next(archives(root / name))
        file = block.file
        with open_archive(file) as archive:
            position = archive["AA"].id.get_offset() + block.offset
        with file.open("r+b") as stream:
            stream.seek(position)
            byte = stream.read(1)
            stream.seek(position)
            stream.write(bytes([byte[0] ^ 1]))
        solve(2, "bad", 4, f"restart.path={name}", reject="Invalid archive checksum")
        return file

    if "integrity" in selected:
        preflight("base_1")
    if "integrity" in selected and native_aa:
        index = root / "base_1/AA_0/Manifest"
        held = index.rename(index.with_suffix(".held"))
        try:
            preflight("base_1", "missing file")
            index.write_bytes(held.read_bytes()[:-1])
            preflight("base_1", "manifest checksum")
        finally:
            held.replace(index)
    if "integrity" in selected and not native_aa:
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
    if not native_aa and not refined and "integrity" in selected:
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
            reject="HDF5 V3 checkpoint required",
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
            mapping = () if default_mapping_only else (f"lbm3d.mapping={mode}",)
            resumed = solve(
                ranks,
                name,
                4,
                f"restart.path=base_{step}",
                *mapping,
                "checkpoint.interval=1",
            )
            if native_aa:
                assert tag + "read " in resumed and tag + "write " in resumed
            else:
                assert "LBM_HDF5 read driver=mpio " in resumed
                assert "LBM_HDF5 write driver=mpio " in resumed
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
            label = "default" if default_mapping_only else mode
            print(f"refined={refined} step={step} 2->{ranks} {label} exact", flush=True)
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
    old_inlet = b" inlet=regularized_v1"
    old_outlet = b" outlet=moment_v2"
    check_boundaries(header)
    marker = (checkpoint / "Complete").read_bytes()
    mutations = []
    if not native_aa:
        mutations.append(
            (b" mpio storage=2\n", b" mpio\n", "Unsupported historical MPIO")
        )
    if refined:
        mutations.extend(
            (inlet, replacement, "velocity inlet closure")
            for replacement in (b"", b" inlet=unknown", old_inlet)
        )
        mutations.extend(
            (outlet, replacement, "density outlet closure")
            for replacement in (b"", b" outlet=unknown", old_outlet)
        )
        mutations.append(
            (
                inlet + outlet,
                old_inlet + b" outlet=research_mixed_eq3",
                "density outlet closure",
            )
        )
        mutations.extend(
            (contract, replacement, "coarse_fine=chen2006_v1")
            for replacement in (b"", b" coarse_fine=unknown")
        )

    def resign(token, replacement):
        modified = header.replace(token, replacement, 1)
        assert modified != header
        checksum = digest(modified, 0)
        (checkpoint / "Header").write_bytes(modified)
        (checkpoint / "Complete").write_text(f"{magic} {checksum}\n")

    try:
        if refined:
            resign(inlet + outlet, old_inlet + old_outlet)
            preflight("base_1")
            solve(reader, "renamed", 2, "restart.path=base_1")
            compare("base_2", "renamed_2")
            check_boundaries((root / "renamed_2/Header").read_bytes())
            print("legacy boundary names restored and rewritten exactly", flush=True)
        for token, replacement, reject in mutations:
            resign(token, replacement)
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
        reject=(
            "manifest checksum"
            if native_aa
            else "Incompatible or incomplete checkpoint"
        ),
    )
    odd.rename(other)
    (root / "saved").rename(odd)
    data_file = corrupt_payload("base_1")
    with data_file.open("r+b") as stream:
        stream.truncate(0)
    solve(
        2,
        "bad",
        4,
        "restart.path=base_1",
        reject=(
            "invalid IFAB extent"
            if native_aa
            else f"Missing or empty HDF5 checkpoint {data_file.relative_to(root)}"
        ),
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
        "--two-gpu", action="store_true", help="Use 2->1 restart instead of 2->4"
    )
    parser.add_argument(
        "--section",
        action="append",
        choices=("restart", "model", "integrity"),
    )
    parser.add_argument(
        "--native-aa",
        action="store_true",
        help="Require native FP32 AA and explicit MPIO recovery",
    )
    parser.add_argument(
        "--default-mapping-only",
        action="store_true",
        help="Keep all rank counts but omit explicit solver mapping overrides",
    )
    args = parser.parse_args()
    try:
        selected = selected_sections(args.section, args.core_only)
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
                core_only=args.core_only,
                two_gpu=args.two_gpu,
                sections=selected,
                native_aa=args.native_aa,
                default_mapping_only=args.default_mapping_only,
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
