"""Run the all-fine EB2 validation hook. Reuse a private, immutable case per inflow."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from wall_guard_package import prepare_inputs, run
from wall_feedback_window import combine, compare_totals, compare_windows, read_windows
from block_archive import archives
from sphere_test_common import RANK_WRAPPER, RUN, sha256_file
from T27_fixed_refinement import run_stream

MODEL = ["turbulence.model=smagorinsky", "turbulence.cs=0.16", "wall.model=eb_spalding"]


def verify_launch(text, ranks, width, loads):
    (run,) = RUN.findall(text)
    if int(run[2]) != ranks or int(run[3]) != 4:
        raise AssertionError("Unexpected partition or level count")
    if width:
        settings = re.findall(
            r"^LBM_IBM_WINDOW_START coarse=\d+ fine=\d+ width=(\d+) loads=(\d+)$",
            text,
            re.M,
        )
        if settings != [(str(width), str(loads))]:
            raise AssertionError(f"Unexpected window configuration: {settings}")
    elif "LBM_IBM_WINDOW" in text:
        raise AssertionError("Unexpected disabled window")


def feedback(text):
    rows = re.findall(
        r"^WALL_FEEDBACK step=(\d+) error=(\S+) factor=(\S+) groups=(\d+) "
        r"limited=(\d+) requested_l1=(\S+) withheld_l1=(\S+)$",
        text,
        re.M,
    )
    if [int(row[0]) for row in rows] != list(range(8)):
        raise AssertionError(
            "Missing independent AA audit. Rebuild the verification target."
        )
    return rows


def audit(text, record):
    phases = [[], []]
    for step, error, factor, groups, limited, r, w in feedback(text):
        if not 0 <= float(error) < 1e-10:
            raise AssertionError(f"Wall reaction mismatch at {step}")
        phases[int(step) % 2].append(
            dict(
                steps=1,
                groups=int(groups),
                limited=int(limited),
                first=int(step) + 1 if int(limited) else 0,
                minimum=float(factor),
                requested=float(r),
                withheld=float(w),
            )
        )
    for phase, actual in zip(phases, record["windows"][0]["parity"]):
        compare_totals(actual, combine(phase))
        if actual["limited"] == 0:
            raise AssertionError("Strong startup did not exercise both AA parities")


def readback(text, fine_steps):
    rows = re.findall(
        r"^WALL_READBACK completed=(\d+) receivers=(\d+) digest=(\d+) min_f=(\S+) max_df=(\S+) "
        r"dm=(\S+) dj=(\S+) dl=(\S+)$",
        text,
        re.M,
    )
    if [int(row[0]) for row in rows] != list(range(1, fine_steps + 1)):
        raise AssertionError("Missing or duplicate post-halo AA readback")
    result = []
    for step, count, digest, *values in rows:
        minimum, peak, mass, impulse, torque = map(float, values)
        if not (
            int(count) > 0
            and minimum > 0
            and min(peak, impulse, torque) >= 0
            and all(math.isfinite(float(v)) for v in values)
        ):
            raise AssertionError(f"Invalid decoded wall state at {step}")
        result.append((int(count), int(digest), minimum, peak, mass, impulse, torque))
    if len({row[0] for row in result}) != 1:
        raise AssertionError("Changed fixed wall receiver count")
    return result


def check_shear(text, repeated):
    readings = readback(text, 8)
    rows = re.findall(
        r"^WALL_SHEAR step=(\d+) area=(\S+) single=(\S+) independent=(\S+) "
        r"limited=(\S+) target_l1=(\S+) baseline_l1=(\S+) applied_l1=(\S+) "
        r"loss_l1=(\S+) increment_l1=(\S+) multiple_loss=(\S+) rms=(\S+) peak=(\S+) free_peak=(\S+) normal=(\S+) "
        r"worst=-?\d+,-?\d+,-?\d+$",
        text,
        re.M,
    )
    loads = re.findall(
        r"^WALL_REACTION step=(\d+) correction=(\S+) couple=(\S+) total=(\S+) "
        r"moment=(\S+) loads=1 error=(\S+)$",
        text,
        re.M,
    )
    constraints = re.findall(
        r"^WALL_CONSTRAINT step=(\d+) first_hit=(\d+) later_hit=(\d+) "
        r"receiver=(\d+) both=(\d+) min_room=(\S+)$",
        text,
        re.M,
    )
    for series in (rows, loads, constraints):
        if [int(row[0]) for row in series] != list(range(8)):
            raise AssertionError("Incomplete fine-step wall shear or load ledger")
        if not all(0 <= float(value) < math.inf for row in series for value in row[1:]):
            raise AssertionError("Invalid wall shear or load magnitude")
    hit = [False, False]
    for (step, *values), limit, constraint in zip(rows, feedback(text), constraints):
        _, error, factor, groups, count, request, w = limit
        first, later, receiver, both = map(int, constraint[1:5])
        hit[int(step) % 2] |= int(count) > 0
        (
            area,
            single,
            independent,
            limited,
            target,
            base,
            actual,
            loss,
            increment,
            multiple_loss,
            rms,
            peak,
            free,
            normal,
        ) = map(float, values)
        if not (
            0 < single <= area
            and 0 < independent <= area
            and limited <= area
            and repeated == (single < area)
            and 0 <= float(error) < 1e-10
            and 0 < float(factor) <= 1
            and 0 <= int(count) <= int(groups)
            and bool(limited) == bool(int(count)) == (float(factor) < 1)
            and int(count) == first + later + receiver - both
            and both <= min(first + later, receiver)
            and bool(first + later) == (float(constraint[-1]) > 0)
            and 0 <= float(w) <= float(request) < math.inf
            and bool(limited) == (float(w) > 0)
            and multiple_loss <= loss
            and (repeated or multiple_loss == 0)
            and math.isclose(loss, float(w), rel_tol=1e-11, abs_tol=1e-14)
            and math.isclose(
                increment + float(w), float(request), rel_tol=1e-11, abs_tol=1e-14
            )
            and min(target, base, actual) > 0
            and rms <= peak + 1e-14
            and max(free, normal) < 1e-10
            and abs(target - actual) <= loss + 1e-12
            and (limited > 0 or peak < 1e-10)
        ):
            raise AssertionError(f"Invalid wall traction at {step}: {values}")
    if hit != [repeated, repeated]:
        raise AssertionError(
            "Expected an unlimited control and both limited AA phases on the corner"
        )
    if max(float(row[-1]) for row in loads) >= 1e-10:
        raise AssertionError("Unbalanced accumulated body reaction")
    return readings


def body_load(text):
    rows = re.findall(
        r"^REFINED_SURFEL_LOAD step=1 force=(\S+) torque=(\S+)$", text, re.M
    )
    if len(rows) != 1:
        raise AssertionError("Expected one coarse load")
    values = tuple(float(x) for vector in rows[0] for x in vector.split(","))
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise AssertionError("Invalid signed force or torque")
    return values


def state(folder, reference=None):
    # Compare one checksummed HDF5 block at a time. No dump of full fields.
    digest = hashlib.sha256()
    baseline = (
        {b.relative_to(reference): b for b in archives(reference)} if reference else {}
    )
    n = 0
    for block in archives(folder):
        data = block.read_bytes()
        name = block.relative_to(folder)
        if reference and data != baseline.pop(name).read_bytes():
            raise AssertionError(f"AA mismatch in {folder.name}/{name}")
        digest.update(hashlib.sha256(data).digest())
        n += 1
    if baseline or not n:
        raise AssertionError(f"Invalid restart archive in {folder}")
    return digest.hexdigest()


def exercise(args, work, shape, speed, targets):
    config = work / "pre.inputs"
    if shape == "D48":
        from T33_sparse_sphere import DEFAULT_LAYOUT, input_text
        from sphere_test_common import write_sphere_stl

        shutil.copy(DEFAULT_LAYOUT, work / "layout.txt")
        write_sphere_stl(work / "body.stl", (96.0, 96.0, 96.0), 6.0, 5)
        config.write_text(
            input_text(
                Path("package"), Path("layout.txt"), 5, stl_file=Path("body.stl")
            )
            + "surface.eb_wall_guard=1\nsurface.eb_wall_sampling=1\n"
        )
        run(work, args.cpu, 4, "lbm3d_preprocess_contract", "pre.inputs")
    else:
        prepare_inputs(work, "NonconvexSTL" if shape == "empty" else shape, True)
        prefix = "initial.velocity = 0.02 0 0"
        text = config.read_text()
        if shape == "empty":
            from T58_fluid_routing import write_single_base_box_layout

            write_single_base_box_layout(work / "layout.txt")
            text = text.replace(
                "grid.max_block_size_cells = 16", "grid.max_block_size_cells = 32"
            )
        if text.count(prefix) != 1:
            raise ValueError("Unexpected initial state in " + shape)
        config.write_text(text.replace(prefix, f"initial.velocity = {speed} 0 0"))
        run(work, args.cpu, 2, "exaflow_preprocess", "--config", "pre.inputs")
    output = args.output / f"{shape}-{speed}"
    output.mkdir(parents=True)
    solver = args.gpu / "lbm3d_solver_contract"
    nu = 0.0048 if shape == "D48" else 0.02
    model = ["package.path=package", f"physics.nu={nu}", *MODEL]
    if shape == "empty":
        model.append("package.mapping_detail=1")
    identity = hashlib.sha256((" ".join(model) + args.binary_sha256).encode())
    for path in (
        config,
        work / "body.stl",
        work / "layout.txt",
        work / "package/Manifest",
    ):
        identity.update(path.read_bytes())
    case = identity.hexdigest()

    def launch(name, ranks, binary, params, reject=""):
        path = output / (name + ".log")
        command = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            sys.executable,
            str(RANK_WRAPPER),
            str(binary),
            "amrex.the_arena_init_size=0",
            *params,
        ]
        start = time.monotonic()
        with path.open("x") as log:
            print(f"WINDOW_CASE sha256={case}", file=log, flush=True)
            result = subprocess.run(
                command,
                cwd=work,
                env=dict(os.environ, LBM_GPU_MAP="0,1,2,3"),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=360,
            )
        print(shape, speed, name, ranks, round(time.monotonic() - start, 3), flush=True)
        if bool(result.returncode) != bool(reject) or (
            reject and reject not in path.read_text()
        ):
            raise RuntimeError(
                f"Expected {reject or 'success'} in {path}\n{path.read_text()[-900:]}"
            )
        return path

    def solve(name, ranks, steps, loads, width, *, checkpoint=False, resume=""):
        params = [
            *model,
            f"max_step={steps}",
            "lbm3d.metrics_interval=0",
            f"ibm.load_interval={loads}",
        ]
        if width:
            params.append(f"ibm.limit_window={width}")
        if checkpoint:
            params += ["checkpoint.hdf5_driver=mpio", f"checkpoint.prefix={name}"]
        if resume:
            params.append(f"restart.path={resume}")
        path = launch(name, ranks, solver, params)
        verify_launch(path.read_text(), ranks, width, loads)
        return path

    def check(paths, steps, reference=None):
        result = read_windows(paths, steps)
        if reference:
            compare_windows(result, reference)
        paths[-1].with_suffix(".json").write_text(
            json.dumps(result[0], indent=2, allow_nan=False) + "\n"
        )
        return result

    if "input" in targets:
        native = [*model, "max_step=60", "lbm3d.metrics_interval=0"]
        launch(
            "invalid",
            1,
            solver,
            [*native, "ibm.limit_window=0"],
            "ibm.limit_window requires",
        )
        launch(
            "timing",
            1,
            solver,
            [*native, "lbm3d.timing=1", "ibm.limit_window=1"],
            "ibm.limit_window requires",
        )
        launch(
            "resolved",
            1,
            solver,
            [*model[:-1], "max_step=1", "ibm.limit_window=1"],
            "ibm.limit_window requires",
        )
        if args.production:
            launch(
                "production",
                1,
                args.production,
                [*native, "ibm.limit_window=1"],
                "ibm.limit_window requires LBM_ENABLE_TEST_HOOKS",
            )
    if targets & {"smoke", "shear"}:
        # One package, one coarse step per rank layout. Consume T71's
        # existing FIFO in memory. Do not create any full-field files.
        size = 4 * 32**3 * 19 * 4
        contract = args.gpu / "lbm3d_refined_surfel_contract"
        reference = None
        multi = shape == "NonconvexSTL"
        for ranks in (1, 2, 4) if multi and "shear" in targets else (1,):
            path = output / (
                "independent.log" if ranks == 1 else f"independent{ranks}.log"
            )
            code, text, field = run_stream(
                [
                    "mpirun",
                    "--bind-to",
                    "none",
                    "-np",
                    str(ranks),
                    sys.executable,
                    str(RANK_WRAPPER),
                    str(contract),
                    f"package.path={work / 'package'}",
                    model[1],
                    "amrex.the_arena_init_size=0",
                    "test.steps=1",
                    "test.wall_feedback=1",
                    "test.smagorinsky_cs=0.16",
                ],
                ",".join(map(str, range(ranks))),
                size,
                path,
                180,
                "LBM_REFINEMENT_FIELD_FIFO",
            )
            if code or len(field) != size:
                raise RuntimeError(text[-900:])
            if ranks == 1:
                serial = text
                reference = check_shear(serial, multi)
                load = body_load(text)
                canonical = field
                print(shape, "AA", hashlib.sha256(field).hexdigest(), flush=True)
            else:
                if field != canonical:
                    raise AssertionError(f"Different AA state on {ranks} ranks")
                if any(abs(a - b) > 1e-11 for a, b in zip(body_load(text), load)):
                    raise AssertionError(
                        f"Different signed force or torque on {ranks} ranks"
                    )
                for actual, expected in zip(readback(text, 8), reference):
                    if actual[:4] != expected[:4] or any(
                        not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-15)
                        for a, b in zip(actual[4:], expected[4:])
                    ):
                        raise AssertionError(
                            f"Different wall readback on {ranks} ranks"
                        )
            del field
        del canonical
    if "smoke" in targets:
        first = check([solve("first", 1, 1, 0, 1)], 1)
        audit(serial, first[0])
        for ranks in (2, 4):
            check([solve(f"first{ranks}", ranks, 1, 0, 1)], 1, first)
    if "short" in targets:
        solve("disabled", 1, 2, 0, 0, checkpoint=True)
        disabled = work / "disabled_2"
        digest = state(disabled)
        reference = None
        for ranks in (1, 2, 4):
            for interval in (1, 0, 2):
                name = f"short{ranks}-{interval}"
                path = solve(name, ranks, 2, interval, 1, checkpoint=True)
                result = check([path], 2, reference)
                if not reference:
                    reference = result
                archive = work / (name + "_2")
                if state(archive) != digest:
                    raise AssertionError(f"AA or mapping mismatch {name}")
                shutil.rmtree(archive)
        shutil.rmtree(disabled)
        print("short AA", digest, flush=True)
    if "empty" in targets:
        solo = check([solve("solo", 1, 2, 0, 1)], 2)
        path = solve("empty", 4, 2, 0, 1)
        owners = re.findall(
            r"^CASE_MAPPING level=3 rank=(\d+) boxes=(\d+) ", path.read_text(), re.M
        )
        if {int(r) for r, n in owners} != set(range(4)) or sorted(
            int(n) for r, n in owners
        ) != [0, 0, 0, 1]:
            raise AssertionError(
                f"Expected three ranks without a finest block: {owners}"
            )
        check([path], 2, solo)
    if "d48" in targets:
        reference = check([solve("d48-1", 1, 10, 1, 16)], 10)
        check([solve("d48-4", 4, 10, 1, 16)], 10, reference)
        print("D48", reference[0]["totals"], flush=True)
    if "long" in targets or "general" in targets:
        baseline = None
        for ranks in (1, 4) if "general" in targets else (1, 2, 4):
            for interval in (
                (1, 0, 2) if (ranks == 1 or args.full) and "long" in targets else (1,)
            ):
                name = f"continuous{ranks}-{interval}"
                path = solve(
                    name,
                    ranks,
                    200,
                    interval,
                    16,
                    checkpoint="long" in targets and baseline is None,
                )
                record = check([path], 200, baseline)
                if not baseline:
                    baseline = record
        if "long" in targets:
            left = solve("left", 1, 73, 1, 16, checkpoint=True)
            right = solve("right", 4, 200, 1, 16, checkpoint=True, resume="left_73")
            check([left, right], 200, baseline)
            print(
                "restart AA",
                state(work / "right_200", work / "continuous1-1_200"),
                flush=True,
            )
        print("200 steps", baseline[0]["totals"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "output"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--production", type=lambda p: Path(p).resolve())
    options = ("input", "smoke", "shear", "short", "empty", "long", "general", "d48")
    parser.add_argument("--only", choices=options, action="append")
    parser.add_argument(
        "--full", action="store_true", help="all nine long rank/load combinations"
    )
    args = parser.parse_args()
    args.binary_sha256 = sha256_file(args.gpu / "lbm3d_solver_contract")
    targets = set(args.only or options)
    cases = []
    primary = targets - {"general", "d48", "empty"}
    fixed = targets & {"general", "shear"}
    if fixed:
        cases.append(("FixedSTL", 0.02, fixed))
    if primary:
        cases.append(("NonconvexSTL", 0.10, primary))
    if "empty" in targets:
        cases.append(("empty", 0.10, {"empty"}))
    if "general" in targets:
        cases.append(("NonconvexSTL", 0.02, {"general"}))
    if "d48" in targets:
        cases.append(("D48", 0.10, {"d48"}))
    for shape, speed, selected in cases:
        with tempfile.TemporaryDirectory(prefix="wall-window-") as work:
            exercise(args, Path(work), shape, speed, selected)


if __name__ == "__main__":
    main()
