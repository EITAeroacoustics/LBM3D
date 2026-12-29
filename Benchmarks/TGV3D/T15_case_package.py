"""Verify distributed HDF5 packages against a one-rank reference package."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import struct
import subprocess
import tempfile
from pathlib import Path

from T11_mpi_bitwise import run

if __package__:
    from .rank_gpu import launch_prefix
else:
    from rank_gpu import launch_prefix


HERE = Path(__file__).resolve().parent


def check_uniform_blocks(writer, root, logs, env, archive):
    # Eight equal blocks span two batches. One large block spans both batches.
    for side in (64, 128):
        folder = root / f"uniform-{side}"
        with (logs / f"uniform-{side}.log").open("w") as log:
            subprocess.run(
                [
                    str(writer),
                    str(HERE / "inputs_dns_re1600_128"),
                    "case.kind=uniform",
                    "case.ux=-0.0",
                    "case.uy=0.01",
                    "case.uz=-0.01",
                    f"amr.max_grid_size={side}",
                    f"package.path={folder}",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        with archive(folder / "InitialMacros/Blocks.h5") as data:
            index = data["Index"][:].reshape(-1, 6)
            values = data["Values"]
            cells = side**3
            if len(index) != (128 // side) ** 3 or values.size != 4 * 128**3:
                raise ValueError("unexpected uniform archive size")
            for i, row in enumerate(index):
                if (
                    tuple(row[:4]) != (i + 1, 0, i * cells * 32, cells * 32)
                    or row[4] != index[0, 4]
                ):
                    raise ValueError("unexpected uniform block index or digest")
                checksum = 14695981039346656037
                for byte in struct.pack("=5Q", *row[:5]):
                    checksum = ((checksum ^ byte) * 1099511628211) & ((1 << 64) - 1)
                if checksum != int(row[5]):
                    raise ValueError("uniform index checksum differs")
                for component, value in enumerate((1.0, -0.0, 0.01, -0.01)):
                    start = (4 * i + component) * cells
                    # Include the sign bit of zero, including at batch boundaries.
                    for offset in range(start, start + cells, 64**3):
                        if (
                            values[offset : offset + 64**3].tobytes()
                            != struct.pack("=d", value) * 64**3
                        ):
                            raise ValueError("uniform field component differs")


def main() -> None:
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument(
        "--two-gpu", action="store_true", help="Use at most two allocated GPUs"
    )
    args = parser.parse_args()
    args.preprocess = args.preprocess.resolve(strict=True)
    ranks_to_test = (1, 2) if args.two_gpu else (1, 2, 3, 4)
    args.run_root.mkdir(parents=True, exist_ok=False)
    direct_logs = args.run_root / "direct"
    package_logs = args.run_root / "package"
    viscosity_logs = args.run_root / "viscosity"
    direct_logs.mkdir()
    package_logs.mkdir()
    viscosity_logs.mkdir()
    report = {"status": "running", "runs": [], "negative_cases": {}}
    report["rank_counts"] = ranks_to_test
    with tempfile.TemporaryDirectory(prefix="lbm3d-package-") as temporary:
        package = Path(temporary) / "case"
        baseline_package = Path(temporary) / "reference"
        preprocess_env = os.environ.copy()
        preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
        preprocess_env.pop("LBM_GPU_MAP", None)
        preprocess_env["OMP_NUM_THREADS"] = "1"
        # Header and option rejection should not preallocate most of the selected GPU.
        negative_solver = [str(args.solver.resolve()), "amrex.the_arena_init_size=0"]

        def reject_solver(name, case, *settings, message=None, ranks=1):
            prefix, env = launch_prefix(os.environ, ranks, gpu=True, unbound=True)
            log_path = args.run_root / f"{name}.log"
            with log_path.open("w") as log:
                result = subprocess.run(
                    [
                        *prefix,
                        *negative_solver,
                        f"package.path={case}",
                        *settings,
                        "max_step=0",
                    ],
                    cwd=temporary,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=90,
                )
            if not result.returncode or (
                message and message not in log_path.read_text()
            ):
                raise ValueError(
                    f"{name} expected rejection {message!r}, see {log_path}"
                )
            report["negative_cases"][name] = "passed"

        with (args.run_root / "preprocess-reference.log").open("w") as log:
            subprocess.run(
                [
                    str(args.preprocess),
                    str(HERE / "inputs_dns_re1600_128"),
                    "case.kind=tgv",
                    f"package.path={baseline_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if "|CPU|" in (baseline_package / "Header").read_text():
            raise ValueError("Case package must not save preprocessing hardware")
        baseline_header = baseline_package / "Header"
        valid_header = baseline_header.read_text()
        incomplete_boxes = valid_header.splitlines()
        box_header = next(
            index for index, line in enumerate(incomplete_boxes) if line.startswith("(")
        )
        box_count = int(incomplete_boxes[box_header].split()[0][1:])
        if box_count < 2:
            raise ValueError("Base coverage test requires at least two grid boxes")
        incomplete_boxes[box_header] = f"({box_count - 1} 0"
        del incomplete_boxes[box_header + 1]
        baseline_header.write_text("\n".join(incomplete_boxes) + "\n")
        try:
            reject_solver(
                "missing_base_box",
                baseline_package,
                message="Case package base boxes must cover their complete domain.",
            )
        finally:
            baseline_header.write_text(valid_header)
        command = [
            "mpirun",
            "--map-by",
            "ppr:1:numa",
            "--bind-to",
            "numa",
            "-np",
            "2",
            str(args.preprocess),
            str(HERE / "inputs_dns_re1600_128"),
            "case.kind=tgv",
            f"package.path={package}",
            "amrex.the_arena_init_size=0",
        ]
        with (args.run_root / "preprocess.log").open("w") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=preprocess_env,
                check=True,
            )
        if (package / "inputs").exists():
            raise ValueError("Case package must not contain runtime inputs")
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V25":
            raise ValueError("Case package is missing its completion marker")
        header_lines = (package / "Header").read_text().splitlines()
        if (
            header_lines[0] != "LBM3D_CASE_V25"
            or header_lines[1] != "dimensionless"
            or header_lines[2].split() != ["0"] * 6
        ):
            raise ValueError("Case package Header must not contain viscosity")
        if any("|CPU|" in line for line in header_lines):
            raise ValueError("Case package saved preprocessing rank metadata")
        if header_lines[-1] != "0":
            raise ValueError("Case package reserved rank mapping slot must be zero")
        for steps in (0, 2):
            direct, baseline = run(
                args.solver,
                direct_logs,
                steps,
                1,
                None,
                baseline_package,
            )
            report["runs"].append({"mode": "reference_package", **direct})
            assert baseline is not None
            if (
                "CASE PACKAGE mapping=weighted_sfc"
                not in Path(direct["log"]).read_text()
            ):
                raise ValueError("Solver did not use the default weighted SFC")
            for ranks in ranks_to_test:
                result, _ = run(
                    args.solver,
                    package_logs,
                    steps,
                    ranks,
                    baseline,
                    package,
                    expected_boxes=box_count if steps == 0 else None,
                    two_gpu=args.two_gpu,
                )
                report["runs"].append({"mode": "package", **result})
                log = Path(result["log"]).read_text()
                if "CASE PACKAGE mapping=weighted_sfc" not in log:
                    raise ValueError(f"Unexpected mapping selection: {result['log']}")
            del baseline
        # Corrupt a single bound, index word or FP64 value independently.
        files = runpy.run_path(str(HERE.parents[1] / "Postprocess/FWH/mpio.py"))

        check_uniform_blocks(
            args.preprocess,
            Path(temporary),
            args.run_root,
            preprocess_env,
            files["archive"],
        )
        # One 64 MiB macro FAB, two transfer slices and an empty peer.
        large = Path(temporary) / "uniform-128"
        assert not (package / "InitialMacros_H").exists()
        for case, key in (
            (package, "Boxes"),
            (package, "Index"),
            (package, "Values"),
            (large, "Values"),
        ):
            field = case / "InitialMacros" / "Blocks.h5"
            with files["archive"](field) as archive:
                position = archive[key].id.get_offset()
                if case == large:
                    position += archive[key].nbytes - 1
            with field.open("r+b") as stream:
                stream.seek(position)
                original = stream.read(1)
                stream.seek(position)
                stream.write(bytes([original[0] ^ 1]))
            try:
                reject_solver(
                    "corrupt_tail" if case == large else "corrupt_" + key,
                    case,
                    "physics.nu=0.06",
                    ranks=2 if case == large else 1,
                    message="Invalid archive checksum"
                    if key == "Values"
                    else "invalid HDF5 Index",
                )
            finally:
                with field.open("r+b") as stream:
                    stream.seek(position)
                    stream.write(original)
        header_path = package / "Header"
        valid_header = header_path.read_text()
        header_path.write_text(valid_header.rsplit("\n0\n", 1)[0] + "\n2\n")
        try:
            reject_solver(
                "saved_rank_mapping",
                package,
                "physics.nu=0.06",
                message="Case package contains a saved rank mapping",
            )
        finally:
            header_path.write_text(valid_header)
        changed_viscosity, _ = run(
            args.solver,
            viscosity_logs,
            2,
            1,
            None,
            baseline_package,
            nu=0.06,
            capture_reference=False,
        )
        if changed_viscosity["sha256"] == direct["sha256"]:
            raise ValueError("Solver did not use the runtime viscosity")
        report["runs"].append({"mode": "changed_viscosity", **changed_viscosity})
        reject_solver("missing_dimensionless_viscosity", package, message="physics.nu")
        header_path.write_text(valid_header.replace("\ndimensionless\n", "\nsi\n", 1))
        try:
            reject_solver(
                "invalid_units",
                package,
                "physics.nu=0.000025",
                message="Case package requires dimensionless units.",
            )
        finally:
            header_path.write_text(valid_header)
        invalid_package = Path(temporary) / "invalid"
        with (args.run_root / "invalid_initial_field.log").open("w") as log:
            invalid_result = subprocess.run(
                [
                    str(args.preprocess),
                    str(HERE / "inputs_smoke_64"),
                    "case.kind=tgv",
                    "tgv.U0=1.e200",
                    f"package.path={invalid_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if invalid_result.returncode == 0 or invalid_package.exists():
            raise ValueError("Preprocessing accepted a nonfinite initial field")
        report["negative_cases"]["invalid_initial_field"] = "passed"
        blocked_parent = Path(temporary) / "not_a_directory"
        blocked_parent.write_text("occupied\n")
        blocked_package = blocked_parent / "case"
        blocked_log = args.run_root / "invalid_package_path.log"
        with blocked_log.open("w") as log:
            blocked_result = subprocess.run(
                [
                    "mpirun",
                    "-np",
                    "2",
                    str(args.preprocess),
                    str(HERE / "inputs_smoke_64"),
                    "case.kind=uniform",
                    f"package.path={blocked_package}",
                ],
                env=preprocess_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=30,
            )
        blocked_output = blocked_log.read_text()
        if (
            blocked_result.returncode == 0
            or "exaflow preprocess rank" not in blocked_output
            or str(blocked_package) not in blocked_output
        ):
            raise ValueError(
                "Preprocessing did not report the failed MPI package write"
            )
        report["negative_cases"]["invalid_package_path"] = "passed"
        open_inputs = Path(temporary) / "open_inputs"
        open_inputs.write_text(
            (HERE / "inputs_smoke_64")
            .read_text()
            .replace("geometry.is_periodic = 1 1 1", "geometry.is_periodic = 0 1 1")
        )
        for name, settings, message in (
            (
                "invalid_inlet_velocity",
                ("case.boundary_x=inlet_outlet", "case.ux=0.4"),
                "Open boundaries require finite |velocity| < 0.3 and positive density.",
            ),
            (
                "reversed_inherited_inlet",
                ("case.boundary_x=inlet_outlet", "case.ux=-0.02"),
                "boundary.x_min.velocity must point inward",
            ),
            (
                "invalid_outlet_density",
                ("case.boundary_x=inlet_outlet", "case.outlet_rho=-1"),
                "Open boundaries require finite |velocity| < 0.3 and positive density.",
            ),
            (
                "open_boundary_force",
                ("case.boundary_x=inlet_outlet", "case.force_x=1"),
                "open boundaries require zero force",
            ),
            (
                "boundary_geometry_mismatch",
                (),
                "Case boundary must match geometry.is_periodic",
            ),
        ):
            rejected_package = Path(temporary) / name
            log_path = args.run_root / f"{name}.log"
            with log_path.open("w") as log:
                rejected = subprocess.run(
                    [
                        str(args.preprocess),
                        str(open_inputs),
                        "case.kind=uniform",
                        *settings,
                        f"package.path={rejected_package}",
                    ],
                    env=preprocess_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if rejected.returncode == 0 or rejected_package.exists():
                raise ValueError(f"Preprocessing accepted {name}: {log_path}")
            if message not in log_path.read_text():
                raise ValueError(
                    f"Unexpected rejection of {name}, expected {message!r} in {log_path}"
                )
            report["negative_cases"][name] = "passed"
        for record in ("Header", "Complete"):
            path = package / record
            original = path.read_bytes()
            name = f"extra_{record.lower()}"
            try:
                path.write_bytes(original + b"EXTRA\n")
                reject_solver(
                    name,
                    package,
                    "physics.nu=0.06",
                    message=f"Case package {record} has extra records",
                )
            finally:
                path.write_bytes(original)
        (package / "Complete").unlink()
        reject_solver("incomplete_package", package, "physics.nu=0.06")
    report["status"] = "passed"
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"passed: {args.run_root / 'result.json'}")


if __name__ == "__main__":
    main()
