"""Check V23 multiple returns, AA slot ownership and the periodic body impulse ledger."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from make_l_shape_stl import triangles

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks" / "RefinedSphere3D"))
from block_archive import digest as metadata_digest  # noqa: E402
from sphere_test_common import (  # noqa: E402
    RANK_WRAPPER,
    REFINED_CHECK,
    REFINED_LOAD,
    IBM_LOAD,
    eb_solid_volume,
    parse_loads,
    same_loads,
)
from T58_fluid_routing import write_layout  # noqa: E402
from T27_fixed_refinement import run_stream  # noqa: E402

TARGETS = ("rest", "limiter", "transport", "mapping")


def cases_for(feedback, only=None):
    # A mapping comparison needs the 10-step impulse reference. Reuse that
    # trajectory when transport and mapping are selected together.
    if only and "limiter" in only and not feedback:
        raise ValueError("--only limiter requires --wall-feedback")
    targets = set(only or TARGETS)
    cases = []
    if "rest" in targets:
        cases.append((0.0, (2,)))
    if feedback and "limiter" in targets:
        cases.append((0.10, (1,)))
    if "transport" in targets:
        cases.append((0.02, (1, 2, 10)))
    elif "mapping" in targets:
        cases.append((0.02, (10,)))
    return cases


def axial_initial_density(speed: float) -> float:
    # For axial flow the cubic terms cancel for cx in {-1,0,1}.
    # Round the equilibrium deviation once per D3Q19 direction. At u=0.10
    # this initial density differs from unity by more than the step tolerance.
    def deviation(weight: int, cx: int) -> float:
        cu = cx * speed
        value = weight / 36 * (3 * cu + 4.5 * cu**2 - 1.5 * speed**2)
        return struct.unpack("f", struct.pack("f", value))[0]

    return (
        1
        + deviation(12, 0)
        + sum(
            (4 if cx == 0 else 1) * deviation(2, cx) + 4 * deviation(1, cx)
            for cx in (-1, 0, 1)
        )
    )


def check_mapping_report(log: str, ranks: int) -> None:
    # write_layout defines eight equal 16^3 boxes on each of four levels.
    rows = re.findall(
        r"CASE_MAPPING (?:level=(\d+) )?rank=(\d+) boxes=(\d+) cells=(\d+) box_ids=([\d,]*)(?=\s|$)",
        log,
    )
    seen = set()
    levels = [[] for _ in range(4)]
    for level, rank, boxes, cells, ids in rows:
        key = int(level or 0), int(rank)
        if key in seen:
            raise AssertionError(f"Duplicate mapping row {key}")
        seen.add(key)
        owned = list(map(int, ids.split(","))) if ids else []
        if (
            owned != sorted(owned)
            or len(owned) != int(boxes)
            or int(cells) != len(owned) * 16**3
        ):
            raise AssertionError(f"Invalid mapping row {key}: {ids}")
        levels[key[0]].extend(owned)
    if seen != {(level, rank) for level in range(4) for rank in range(ranks)}:
        raise AssertionError(f"Incomplete mapping report: {seen}")
    if any(sorted(ids) != list(range(8)) for ids in levels):
        raise AssertionError(f"Expected one owner per block: {levels}")


def exercise(
    root: Path,
    cpu: Path,
    gpu: Path,
    smagorinsky_cs=None,
    wall_guard=False,
    wall_sampling=False,
    feedback=False,
    only=None,
) -> None:
    model = []
    if smagorinsky_cs is not None:
        model = ["turbulence.model=smagorinsky", f"turbulence.cs={smagorinsky_cs}"]

    if feedback:
        model.append("wall.model=eb_spalding")
    layout = root / "layout"
    write_layout(layout)
    # Same concave geometry in transport-cell units as the T70 corner.
    faces = triangles()
    with (root / "corner.stl").open("wb") as stream:
        stream.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            vertices = [
                14 + (value * 2 + (6.11, 6.13, 7.04)[d]) / 4
                for point in face
                for d, value in enumerate(point)
            ]
            stream.write(struct.pack("<12fH", 0, 0, 0, *vertices, 0))
    env = dict(os.environ, OMP_NUM_THREADS="2", LBM_GPU_MAP="0,1,2,3")

    def run(ranks: int, binary: Path, *args: str, device: bool = False) -> str:
        command = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if device:
            command += ["python3", str(RANK_WRAPPER)]
        result = subprocess.run(
            [*command, str(binary), *args],
            cwd=root,
            env=env,
            timeout=180,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode:
            raise RuntimeError(result.stdout)
        return result.stdout

    for speed, steps_to_check in cases_for(feedback, only):
        package = root / f"case_{speed}"
        inputs = root / "inputs"
        inputs.write_text(f"""geometry.prob_lo = 0 0 0
geometry.prob_hi = 32 32 32
geometry.is_periodic = 1 1 1
amr.n_cell = 32 32 32
amr.max_level = 0
amr.max_grid_size = 16
amr.blocking_factor = 8
refinement.n_levels = 4
refinement.layout_file = {layout}
case.kind = uniform
case.ux = {speed}
surface.eb_wall_guard = {int(wall_guard)}
surface.eb_wall_sampling = {int(wall_sampling)}
surface.stl_file = {root / "corner.stl"}
package.path = {package}
amrex.the_arena_init_size = 0
""")
        run(2, cpu / "lbm3d_preprocess_contract", str(inputs))
        audit = run(4, cpu / "lbm3d_eb_package_contract", f"package.path={package}")
        if wall_guard and not re.search(
            r"guard rows=[1-9]\d* singles=[1-9]\d* chains=[1-9]\d*", audit
        ):
            raise AssertionError(audit)
        if not re.search(r"multiple=[1-9]\d* ", audit):
            raise AssertionError(audit)
        if feedback and speed == 0.0:
            try:
                run(
                    1,
                    gpu / "lbm3d_refined_surfel_contract",
                    str(inputs),
                    "physics.nu=0.02",
                    "test.steps=1",
                    "test.wall_feedback=1",
                    "test.invalid_wall_sample=1",
                    f"test.smagorinsky_cs={smagorinsky_cs}",
                    device=True,
                )
            except RuntimeError as exc:
                if (
                    "Wall preparation failed: Invalid Spalding sample at EB2 facet"
                    not in str(exc)
                ):
                    raise
                print("Invalid wall sample rejected during Prepare", flush=True)
            else:
                raise AssertionError("Invalid wall sample reached the AA write")
        expected = 32**3 - eb_solid_volume(package, layout, 1.0)
        expected_mass = expected
        if speed == 0.10:
            expected_mass *= axial_initial_density(speed)
        for steps in steps_to_check:
            reference = None
            target_reference = None
            response_reference = None
            for ranks in (1, 2, 4):
                log_path = root / f"stream_{ranks}.log"
                field_bytes = 4 * 32**3 * 19 * 4
                command = [
                    "mpirun",
                    "--bind-to",
                    "none",
                    "-np",
                    str(ranks),
                    "python3",
                    str(RANK_WRAPPER),
                    str(gpu / "lbm3d_refined_surfel_contract"),
                    str(inputs),
                    "physics.nu=0.02",
                    f"test.steps={steps}",
                ]
                if feedback:
                    command.append("test.wall_feedback=1")
                if smagorinsky_cs is not None:
                    command.append(f"test.smagorinsky_cs={smagorinsky_cs}")
                try:
                    code, log, field = run_stream(
                        command,
                        ",".join(str(i) for i in range(ranks)),
                        field_bytes,
                        log_path,
                        180,
                        "LBM_REFINEMENT_FIELD_FIFO",
                    )
                except RuntimeError as error:
                    raise RuntimeError(log_path.read_text()) from error
                check = REFINED_CHECK.search(log)
                if (
                    code
                    or not check
                    or len(field) != field_bytes
                    or log.count("REFINED_SURFEL_LEDGER step=") != steps
                ):
                    raise RuntimeError(log)
                if (
                    abs(float(check[6]) - expected) > 1.0e-9
                    or abs(float(check[7]) - expected_mass) > 1.0e-9 * expected_mass
                ):
                    raise AssertionError("Incorrect periodic EB2 volume or mass")
                loads = parse_loads(log, REFINED_LOAD, steps)
                if speed == 0 and max(abs(x) for row in loads for x in row) > 1.0e-11:
                    raise AssertionError("Unexpected body load at rest")
                if speed > 0 and loads[0][0] <= 0:
                    raise AssertionError("First impulse is not downstream")
                if wall_sampling:
                    live = re.findall(
                        r"WALL_LIVE step=(\d+) peak=(\S+) digest=(\d+) error=(\S+) theta=(\S+)",
                        log,
                    )
                    if [int(item[0]) for item in live] != list(range(8 * steps)):
                        raise AssertionError(
                            "Missing live wall response. Enable test hooks."
                        )
                    if feedback and ranks == 1:
                        checks = re.findall(
                            r"WALL_FEEDBACK step=(\d+) error=(\S+) factor=(\S+)", log
                        )
                        if [int(item[0]) for item in checks] != list(range(8 * steps)):
                            raise AssertionError("Missing limited reaction audit")
                        errors = [float(item[1]) for item in checks]
                        factors = [float(item[2]) for item in checks]
                        if not all(0 <= e < 1e-10 for e in errors) or not all(
                            0 < f <= 1 for f in factors
                        ):
                            raise AssertionError("Invalid limited reaction")
                        if speed == 0.10 and any(
                            min(factors[p::2]) >= 1 for p in (0, 1)
                        ):
                            raise AssertionError("Missing limited AA parity")
                        print(
                            f"feedback steps={len(checks)} max_error={max(errors):.5g} "
                            f"min_factor={min(factors)}",
                            flush=True,
                        )
                    peaks = [float(item[1]) for item in live]
                    residuals = [float(item[3]) for item in live]
                    if not all(0 <= error < 1e-10 for error in residuals) or not all(
                        math.isfinite(peak) for peak in peaks
                    ):
                        raise AssertionError("Unbalanced wall response")
                    if speed == 0 and max(peaks) > 1e-11:
                        raise AssertionError("Nonzero wall response at rest")
                    if speed > 0 and (peaks[0] <= 0 or peaks[0] == peaks[-1]):
                        raise AssertionError("Wall response did not evolve")
                    theta = min(float(item[4]) for item in live)
                    if not 0 < theta <= 1:
                        raise AssertionError("Invalid live wall group limit")
                    signature = [(item[1], item[2], item[4]) for item in live]
                    if response_reference is None:
                        response_reference = signature
                    if signature != response_reference:
                        raise AssertionError(
                            "Wall response changed across MPI partitions"
                        )
                    print(
                        f"live ranks={ranks} steps={len(live)} first={peaks[0]:.16g} "
                        f"last={peaks[-1]:.16g} max={max(peaks):.16g} "
                        f"max_error={max(residuals):.4g} theta={theta} digest={live[-1][2]}",
                        flush=True,
                    )
                    rows = re.findall(r"WALL_SAMPLE old_step=(\d+) sums=(\S+)", log)
                    if [int(step) for step, _ in rows] != list(range(steps * 8)):
                        raise AssertionError("Missing AA wall sampling substep")
                    targets = [tuple(map(float, line.split(","))) for _, line in rows]
                    if not all(
                        len(row) == 4 and all(map(math.isfinite, row))
                        for row in targets
                    ):
                        raise AssertionError("Invalid wall target")
                    if speed == 0 and any(
                        abs(v) > 1.0e-12 for row in targets for v in row
                    ):
                        raise AssertionError("Nonzero wall target at rest")
                    if speed > 0 and not (
                        targets[0][0] < 0
                        and targets[0][3] > 0
                        and targets[0] != targets[-1]
                    ):
                        raise AssertionError("Wall target did not respond to flow")
                    if target_reference is None:
                        target_reference = targets
                    if any(
                        not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)
                        for u, v in zip(targets, target_reference)
                        for a, b in zip(u, v)
                    ):
                        raise AssertionError("AA wall target differs after remapping")
                    print(
                        f"sample ranks={ranks} substeps={len(targets)} first={targets[0]} last={targets[-1]}",
                        flush=True,
                    )
                digest = hashlib.sha256(field).hexdigest()
                del field
                if reference is None:
                    reference = digest, loads
                elif reference[0] != digest or not same_loads(loads, reference[1]):
                    raise AssertionError(
                        "V23 AA state or loads changed after remapping"
                    )
                print(
                    f"speed={speed} steps={steps} ranks={ranks} sha256={digest} Fx={loads[-1][0]:.12g}",
                    flush=True,
                )
            if feedback and speed == 0.10:
                # The last fine substep is limited. Count each group only at
                # its root even if it has deposits on several ranks.
                limit_reference = None
                for ranks in (1, 2, 4):
                    log = run(
                        ranks,
                        gpu / "lbm3d_solver_contract",
                        str(inputs),
                        "physics.nu=0.02",
                        "max_step=1",
                        "ibm.load_interval=1",
                        *model,
                        device=True,
                    )
                    ((groups, limited, requested, withheld),) = re.findall(
                        r"LBM_IBM_WALL_LIMIT step=1 fine_step=8 groups=(\d+) limited=(\d+) requested_l1=(\S+) withheld_l1=(\S+)",
                        log,
                    )
                    values = (
                        int(groups),
                        int(limited),
                        float(requested),
                        float(withheld),
                    )
                    if not (
                        0 < values[1] <= values[0]
                        and 0 < values[3] <= values[2] < math.inf
                    ):
                        raise AssertionError(values)
                    if limit_reference is not None and not all(
                        math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-14)
                        for a, b in zip(values, limit_reference)
                    ):
                        raise AssertionError((values, limit_reference))
                    limit_reference = values
                    print(f"limits ranks={ranks} values={values}", flush=True)
            if steps != 10 or (only and "mapping" not in only):
                continue

            def mapped_run(mode: str, *mapping_args: str) -> str:
                return run(
                    2,
                    gpu / "lbm3d_solver_contract",
                    str(inputs),
                    "physics.nu=0.02",
                    "max_step=10",
                    "ibm.load_interval=2",
                    f"lbm3d.mapping={mode}",
                    "package.mapping_detail=1",
                    *mapping_args,
                    *model,
                    device=True,
                )

            try:
                mapped_run("weighted_sfc", "DistributionMapping.node_size=2")
            except RuntimeError as error:
                if "DistributionMapping.node_size=0" not in str(error):
                    raise
            else:
                raise AssertionError("Solver accepted node grouping")

            for mode in ("automatic", "weighted_sfc", "weighted_knapsack"):
                log = mapped_run(mode)
                check_mapping_report(log, 2)
                if log.count(f"mapping={mode}") != 4:
                    raise AssertionError(f"Mapping not applied: {mode}")
                selected = [
                    (int(k), tuple(float(x) for x in (f + "," + t).split(",")))
                    for k, f, t in IBM_LOAD.findall(log)
                ]
                if [k for k, _ in selected] != [2, 4, 6, 8, 10] or not same_loads(
                    [values for _, values in selected], reference[1][1::2]
                ):
                    raise AssertionError(
                        f"{mode}: sampled loads differ from full coarse-step impulses"
                    )

            # Every mapping checks the seal. Reseal synthetic records only
            # when testing the weighted reader beyond that first check.
            path = package / "EbWork"
            valid = path.read_text()
            manifest = package / "Manifest"
            original = manifest.read_text()

            def write_work(text):
                path.write_text(text)
                checksum = metadata_digest(b"EbWork" + path.read_bytes())
                sealed, count = re.subn(
                    r"(?m)^EbWork \d+$", f"EbWork {checksum}", original
                )
                if count != 1:
                    raise AssertionError("Expected one EbWork manifest entry")
                manifest.write_text(sealed)

            def require_failure(mapping, *expected):
                try:
                    mapped_run(mapping)
                except RuntimeError as error:
                    if any(token not in str(error) for token in expected):
                        raise
                else:
                    raise AssertionError(
                        f"{mapping} accepted invalid EbWork: {expected}"
                    )

            path.write_text(valid + "\n")
            for mapping in ("automatic", "weighted_knapsack"):
                require_failure(mapping, "Missing or inconsistent Manifest")

            # Give one block more work than all other finest boxes combined.
            # Knapsack must isolate it, irrespective of rank numbering.
            count = len(valid.splitlines())
            heavy = count - 1
            write_work("".join(f"{i} {int(i == heavy)} 0\n" for i in range(count)))
            log = mapped_run(
                "weighted_knapsack", f"lbm3d.mapping_weights=0 0 {count * 16**3} 0"
            )
            check_mapping_report(log, 2)
            if not re.search(
                rf"CASE_MAPPING level=3 rank=\d+ boxes=1 cells=\d+ box_ids={heavy}(?=\s|$)",
                log,
            ):
                raise AssertionError("Knapsack did not isolate the dominant EB2 block")

            for text, expected_error in (
                ("1 0 0\n", "Invalid EB2 work counts for box 0"),
                ("0 0 0\n", "Invalid EB2 work counts for box 1"),
                ("0 -1 0\n", "Invalid EB2 work counts for box 0"),
                (valid + "0 0 0\n", "Unexpected records in"),
            ):
                write_work(text)
                require_failure("weighted_sfc", expected_error, "EbWork")
            path.unlink()
            for mapping in ("automatic", "weighted_knapsack"):
                require_failure(mapping, "Cannot read package metadata", "EbWork")
            write_work(valid)
            if "CASE PACKAGE completed step=10" not in mapped_run("automatic"):
                raise AssertionError("Automatic mapping failed after restoring EbWork")
            print("V23 mapping and EbWork validation passed", flush=True)
        # This speed is complete. Never retain two HDF5 packages at once.
        shutil.rmtree(package)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_build", type=Path)
    parser.add_argument("gpu_build", type=Path)
    parser.add_argument("--smagorinsky-cs", type=float)
    parser.add_argument("--wall-guard", action="store_true")
    parser.add_argument("--wall-sampling", action="store_true")
    parser.add_argument("--wall-feedback", action="store_true")
    parser.add_argument(
        "--only",
        action="append",
        choices=TARGETS,
        help="repeatable, mapping includes its 10-step reference",
    )
    args = parser.parse_args()
    if args.only and "limiter" in args.only and not args.wall_feedback:
        parser.error("--only limiter requires --wall-feedback")
    if args.wall_feedback and not (args.smagorinsky_cs and args.smagorinsky_cs > 0):
        parser.error("--wall-feedback requires positive --smagorinsky-cs")
    with tempfile.TemporaryDirectory(prefix="lbm3d-eb-gpu-") as location:
        exercise(
            Path(location),
            args.cpu_build.resolve(strict=True),
            args.gpu_build.resolve(strict=True),
            args.smagorinsky_cs,
            args.wall_guard or args.wall_sampling or args.wall_feedback,
            args.wall_sampling or args.wall_feedback,
            args.wall_feedback,
            args.only,
        )


if __name__ == "__main__":
    main()
