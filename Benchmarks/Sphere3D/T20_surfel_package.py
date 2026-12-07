"""Check distributed Surfel packages, sparse MPI, sampling and volume bounce.

This test creates temporary 24^3 packages and no flow-field output. It
checks static I/O and sparse Surfel routes; T23 checks actual AA writeback.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

from T21_surfel_transport import check_transport, load_transport
from T22_surfel_step import check_step


SUMMARY = re.compile(
    r"SURFEL_PACKAGE ranks=(\d+) boxes=(\d+) fluid_cells=(\d+) directions=(\d+) "
    r"supports=(\d+) hash=([0-9a-f]+).* remote_supports=(\d+) "
    r"remapped_remote_supports=(\d+).* bounce_hash=([0-9a-f]+) "
    r"swept_hash=([0-9a-f]+) direct_hash=([0-9a-f]+) "
    r"direct_records=(\d+)"
)
WRAPPER = Path(__file__).resolve().parents[1] / "TGV3D" / "rank_gpu.py"


def run(
    ranks: int,
    program: Path,
    arguments: list[str],
    timeout: int | None = None,
    gpu_inspector: bool = False,
) -> str:
    env = os.environ.copy()
    if ranks == 1:
        if gpu_inspector:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        command = [str(program), *arguments]
    else:
        placement = "ppr:1:numa" if ranks == 2 else "ppr:2:numa"
        command = [
            "mpirun",
            "--map-by",
            placement,
            "--bind-to",
            "numa",
            "-np",
            str(ranks),
        ]
        if gpu_inspector:
            env["LBM_GPU_MAP"] = ",".join(str(rank) for rank in range(ranks))
            command.extend(("python3", str(WRAPPER)))
        command.extend((str(program), *arguments))
    if not gpu_inspector:
        env["OMP_NUM_THREADS"] = "1"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
    result = subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed:\n{result.stdout}")
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("inspector", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)

    reference = None
    for writer_ranks in [1, 2, 4]:
        package = args.run_root / f"package_{writer_ranks}"
        inputs = args.run_root / f"inputs_{writer_ranks}"
        inputs.write_text(
            "geometry.prob_lo = 0 0 0\n"
            "geometry.prob_hi = 24 24 24\n"
            "geometry.is_periodic = 1 1 1\n"
            "amr.n_cell = 24 24 24\n"
            "amr.max_level = 0\n"
            "amr.blocking_factor = 8\n"
            "amr.max_grid_size = 8\n"
            "case.kind = sphere_static\n"
            "sphere.radius = 5\n"
            "sphere.subdivisions = 1\n"
            f"package.path = {package}\n"
            "amrex.the_arena_init_size = 0\n"
        )
        run(writer_ranks, args.preprocess, [str(inputs)])
        if (package / "Complete").read_text().strip() != "LBM3D_CASE_V6":
            raise ValueError("Sphere package has the wrong completion version")
        box_files = list((package / "Surfels").glob("Box_*"))
        if len(box_files) != 27:
            raise ValueError("Sphere package is missing a block-local Surfel file")
        if not any(
            path.read_text().splitlines()[0].endswith(" 0 0") for path in box_files
        ):
            raise ValueError("Expected at least one empty Surfel box file")
        active_boxes, balance_residual, expected_direct_records = check_transport(
            package, 24
        )
        print(
            f"writer={writer_ranks} active_boxes={active_boxes} "
            f"max_balance_residual={balance_residual:.3e}"
        )
        if writer_ranks == 1:
            mass_residual, momentum_residual = check_step(package, 24)
            print(
                f"writer=1 dynamic_mass_residual={mass_residual:.3e} "
                f"dynamic_momentum_residual={momentum_residual:.3e}"
            )
        for reader_ranks in [1, 2, 4]:
            output = run(
                reader_ranks,
                args.inspector,
                [f"package.path={package}", "amrex.the_arena_init_size=0"],
                gpu_inspector=True,
            )
            match = SUMMARY.search(output)
            if match is None:
                raise ValueError("Surfel inspector did not report a summary")
            observed = match.group(2, 3, 4, 5, 6, 9, 10, 11, 12)
            if int(match.group(12)) != expected_direct_records:
                raise ValueError("Distributed direct plan omits affected populations")
            if reference is None:
                reference = observed
            if observed != reference:
                raise ValueError(
                    f"writer={writer_ranks}, reader={reader_ranks}: "
                    f"{observed} differs from {reference}"
                )
            remote = int(match.group(7))
            remapped_remote = int(match.group(8))
            if reader_ranks > 1 and (remote == 0 or remapped_remote == 0):
                raise ValueError("Multi-rank Surfel support routes were not exercised")
            print(
                f"writer={writer_ranks} reader={reader_ranks} "
                f"boxes={observed[0]} fluid_cells={observed[1]} "
                f"directions={observed[2]} supports={observed[3]} "
                f"hash={observed[4]} bounce_hash={observed[5]} "
                f"swept_hash={observed[6]} direct_hash={observed[7]} "
                f"direct_records={observed[8]} remote={remote} "
                f"remapped_remote={remapped_remote}"
            )

    # A complete final overlap record does not require a trailing newline.
    active_box = next(
        path
        for path in box_files
        if int(path.read_text().splitlines()[0].split()[3]) > 0
    )
    complete_box = active_box.read_bytes()
    if not complete_box.endswith(b"\n"):
        raise ValueError("Surfel writer omitted the final newline")
    active_box.write_bytes(complete_box[:-1])
    try:
        output = run(
            1,
            args.inspector,
            [f"package.path={package}", "amrex.the_arena_init_size=0"],
            gpu_inspector=True,
        )
        match = SUMMARY.search(output)
        if match is None or match.group(2, 3, 4, 5, 6, 9, 10, 11, 12) != reference:
            raise ValueError("Surfel box without trailing newline changed its data")
    finally:
        active_box.write_bytes(complete_box)

    header, records = complete_box.split(b"\n", 1)
    header_fields = header.split()
    header_fields[2] = b"1000000000000"
    active_box.write_bytes(b" ".join(header_fields) + b"\n" + records)
    try:
        try:
            run(
                1,
                args.inspector,
                [f"package.path={package}", "amrex.the_arena_init_size=0"],
                gpu_inspector=True,
            )
        except RuntimeError as error:
            if "Surfel fluid-cell record" not in str(error) or str(
                active_box
            ) not in str(error):
                raise
        else:
            raise ValueError("Oversized Surfel fluid-cell count was accepted")
    finally:
        active_box.write_bytes(complete_box)

    missing_box = box_files[0]
    renamed_box = missing_box.with_suffix(".missing")
    missing_box.rename(renamed_box)
    try:
        try:
            run(
                1,
                args.inspector,
                [f"package.path={package}", "amrex.the_arena_init_size=0"],
                gpu_inspector=True,
            )
        except RuntimeError as error:
            if "Could not read Surfel box file" not in str(error) or str(
                missing_box
            ) not in str(error):
                raise
        else:
            raise ValueError("Missing Surfel box was accepted")
    finally:
        renamed_box.rename(missing_box)

    original_box = missing_box.read_bytes()
    missing_box.write_bytes(original_box + b"X\n")
    try:
        try:
            run(
                1,
                args.inspector,
                [f"package.path={package}", "amrex.the_arena_init_size=0"],
                gpu_inspector=True,
            )
        except RuntimeError as error:
            if "Surfel box file has extra records" not in str(error) or str(
                missing_box
            ) not in str(error):
                raise
        else:
            raise ValueError("Extra Surfel box record was accepted")
    finally:
        missing_box.write_bytes(original_box)

    # One grid box leaves three ranks with no geometry work. All ranks must
    # still participate in package writing and its MPI barriers.
    one_box_records = []
    for writer_ranks in [1, 4]:
        one_box_package = args.run_root / f"one_box_package_{writer_ranks}"
        one_box_inputs = args.run_root / f"one_box_inputs_{writer_ranks}"
        one_box_inputs.write_text(
            "geometry.prob_lo = 0 0 0\n"
            "geometry.prob_hi = 24 24 24\n"
            "geometry.is_periodic = 1 1 1\n"
            "amr.n_cell = 24 24 24\n"
            "amr.max_level = 0\n"
            "amr.blocking_factor = 8\n"
            "amr.max_grid_size = 24\n"
            "case.kind = sphere_static\n"
            "sphere.radius = 5\n"
            "sphere.subdivisions = 1\n"
            f"package.path = {one_box_package}\n"
            "amrex.the_arena_init_size = 0\n"
        )
        run(writer_ranks, args.preprocess, [str(one_box_inputs)], timeout=120)
        if (one_box_package / "Complete").read_text().strip() != "LBM3D_CASE_V6":
            raise ValueError("One-box sphere package is incomplete")
        one_box_records.append((one_box_package / "Surfels" / "Box_0").read_bytes())
    if not one_box_records[0]:
        raise ValueError("One-box sphere has no Surfel record")
    if one_box_records[0] != one_box_records[1]:
        raise ValueError("One-box Surfel data changed with empty MPI ranks")
    print("one_box writer_ranks=1/4 surfel_bytes_equal=true")

    offset_package = args.run_root / "package_offset"
    offset_inputs = args.run_root / "inputs_offset"
    offset_inputs.write_text(
        "geometry.prob_lo = 0 0 0\n"
        "geometry.prob_hi = 24 24 24\n"
        "geometry.is_periodic = 1 1 1\n"
        "amr.n_cell = 24 24 24\n"
        "amr.max_level = 0\n"
        "amr.blocking_factor = 8\n"
        "amr.max_grid_size = 8\n"
        "case.kind = sphere_static\n"
        "sphere.radius = 4.7\n"
        "sphere.subdivisions = 2\n"
        f"package.path = {offset_package}\n"
        "amrex.the_arena_init_size = 0\n"
    )
    run(1, args.preprocess, [str(offset_inputs)])
    active_boxes, balance_residual, _ = check_transport(offset_package, 24)
    print(
        f"offset_sphere active_boxes={active_boxes} "
        f"max_balance_residual={balance_residual:.3e}"
    )
    mass_residual, momentum_residual = check_step(offset_package, 24)
    print(
        f"offset_sphere dynamic_mass_residual={mass_residual:.3e} "
        f"dynamic_momentum_residual={momentum_residual:.3e}"
    )

    shifted_package = args.run_root / "package_shifted"
    shifted_inputs = args.run_root / "inputs_shifted"
    shifted_inputs.write_text(
        offset_inputs.read_text()
        .replace("sphere.radius = 4.7\n", "sphere.radius = 4.7\nsphere.center_x = 9\n")
        .replace(str(offset_package), str(shifted_package))
    )
    run(1, args.preprocess, [str(shifted_inputs)])
    check_transport(shifted_package, 24)
    original_volumes, _, _ = load_transport(offset_package)
    shifted_volumes, _, _ = load_transport(shifted_package)
    if len(original_volumes) != len(shifted_volumes):
        raise ValueError("Translated sphere changed the number of fluid cells")
    for cell, volume in original_volumes.items():
        translated = (cell[0] - 3, cell[1], cell[2])
        if abs(shifted_volumes.get(translated, -1.0) - volume) > 1e-9:
            raise ValueError(f"Translated sphere changed fluid volume at {cell}")
    print(f"shifted_sphere fluid_cells={len(shifted_volumes)} center_x=9")


if __name__ == "__main__":
    main()
