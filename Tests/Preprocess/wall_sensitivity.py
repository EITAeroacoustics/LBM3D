"""Run a serial, paired EB2 wall-sampling study on private V23 cases."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from wall_guard_package import prepare_inputs
from wall_window_contract import body_load, check_shear, feedback, readback
from sphere_test_common import REFINED_CHECK, sha256_file, write_sphere_stl
from T33_sparse_sphere import DEFAULT_LAYOUT, input_text


# Only the preferred candidate changes within a sweep. The optional 24-cell
# case has h=1/6, so its first choice matches 2h at 32 cells (h=1/8).
CASES = {
    "rest": ("NonconvexSTL", 0.0, 32, ("base", "2.5")),
    "corner": ("NonconvexSTL", 0.1, 32, ("base", "1", "2", "2.5", "fallback")),
    "sphere": ("FixedSTL", 0.02, 32, ("base", "1", "2", "2.5")),
    "coarse": ("FixedSTL", 0.02, 24, ("base",)),
    "d48": ("D48", 0.1, 192, ("base", "2.5")),
}
PRIORITY = "LBM_TEST_WALL_FIRST"
REGIONS = ("single", "multiple", "corner_single", "corner_multiple")


def records(text, name):
    for line in text.splitlines():
        if not line.startswith(name + " "):
            continue
        row = {}
        for pair in line.split()[1:]:
            key, value = pair.split("=")
            if key == "worst" and name == "WALL_SHEAR":
                continue
            if key in row:
                raise ValueError(f"Duplicate {name} field {key}")
            row[key] = float(value)
        if any(not math.isfinite(v) or v < 0 for v in row.values()):
            raise ValueError(f"Invalid {name} record")
        yield row


def summary(rows):
    area = math.fsum(r["area"] for r in rows)
    sums = {
        k: math.fsum(r[k] for r in rows)
        for k in ("height", "interpolation", "combined", "loss", "target")
    }
    return dict(
        area=area / len({r["step"] for r in rows}),
        **{
            key: math.fsum(r[key] for r in rows) / area
            for key in (
                "limited",
                "distance",
                "y_plus",
                "support",
                "cross",
                "shifted",
                "changed",
            )
        },
        peak=max(r["peak"] for r in rows),
        **sums,
        mean_stress=sums["target"] / area / rows[0]["dx"],
        relative_loss=sums["loss"] / sums["target"] if sums["target"] else None,
    )


def close(a, b):
    return math.isclose(a, b, rel_tol=1.0e-10, abs_tol=1.0e-14)


def reduce_study(text, baseline):
    (plan,) = records(text, "WALL_SUPPORT")
    if not (
        all(v.is_integer() for k, v in plan.items() if k != "dx")
        and 0 < plan["sources"] <= plan["links"] <= 8 * plan["facets"]
        and plan["links"] >= plan["facets"]
        and plan["cross_sources"] <= plan["cross_links"] <= plan["links"]
        and plan["dx"] > 0
    ):
        raise ValueError("Invalid stencil dependency counts")
    areas = {}
    for r in records(text, "WALL_DISTANCE"):
        y = r["cells"]
        if y in areas or y not in (1, 1.25, 1.5, 1.75, 2, 2.25, 2.5) or r["area"] <= 0:
            raise ValueError("Invalid EB2 distance histogram")
        areas[y] = r["area"]
    total = math.fsum(areas.values())
    expected = math.fsum(y * a for y, a in areas.items())
    by_step = defaultdict(list)
    regions = defaultdict(list)
    for r in records(text, "WALL_SENSITIVITY"):
        if not (
            r["step"] in range(8)
            and r["region"] in range(4)
            and r["area"] > 0
            and r["facets"] >= 1
            and r["facets"].is_integer()
        ):
            raise ValueError("Invalid region or old fine step")
        if not (
            r["area"] <= r["distance"] <= 2.5 * r["area"] + 1.0e-10
            and r["area"] <= r["support"] <= 8 * r["area"] + 1.0e-10
            and r["y_plus"] <= r["area"] * r["peak"] + 1.0e-10
            and all(
                r[k] <= r["area"] + 1.0e-12
                for k in ("limited", "shifted", "cross", "changed")
            )
        ):
            raise ValueError("Invalid area-weighted wall statistic")
        if not (
            abs(r["height"] - r["interpolation"]) - 1.0e-12
            <= r["combined"]
            <= r["height"] + r["interpolation"] + 1.0e-12
        ):
            raise ValueError("Inconsistent fixed-state shear differences")
        if (
            baseline
            and max(r[k] for k in ("height", "interpolation", "combined", "changed"))
            > 1.0e-12
        ):
            raise ValueError("Self-replay changed the target")
        r["dx"] = plan["dx"]
        regions[REGIONS[int(r["region"])]].append(r)
        by_step[int(r["step"])].append(r)
    if set(by_step) != set(range(8)):
        raise ValueError("Expected all eight old fine states")
    for rows in regions.values():
        if [r["step"] for r in rows] != list(range(8)) or any(
            r[key] != rows[0][key]
            for r in rows
            for key in (
                "area",
                "distance",
                "facets",
                "support",
                "cross",
                "shifted",
                "changed",
            )
        ):
            raise ValueError("Duplicated or changing static region")
    for rows in by_step.values():
        if not (
            close(sum(r["area"] for r in rows), total)
            and close(sum(r["distance"] for r in rows), expected)
            and sum(r["facets"] for r in rows) == plan["facets"]
        ):
            raise ValueError("Missing or duplicated facet area")
    return dict(
        plan=plan,
        area_by_distance=areas,
        regions={k: summary(rows) for k, rows in regions.items()},
        all=summary([r for rows in by_step.values() for r in rows]),
        steps=[summary(by_step[t]) for t in range(8)],
    )


def reference_errors(text):
    rows = list(records(text, "WALL_REFERENCE"))
    if [r["step"] for r in rows] != list(range(8)) or any(
        r["failures"] or r["peak"] >= 1.0e-10 for r in rows
    ):
        raise ValueError("Incomplete or unbalanced extended-precision replay")
    return max(r["peak"] for r in rows)


def check_d48_response(rows):
    # This particular eight-step baseline was unlimited at both distances.
    # Do not mask a bad contact split by letting the positivity guard clip it.
    for step, _, factor, _, limited, _, withheld in rows:
        if int(limited) or float(factor) != 1.0 or float(withheld) != 0.0:
            raise ValueError(f"New D48 limiter activity at fine step {step}")


def analyze(text, case, choice):
    if text.count("REFINED_SURFEL_PASS") != 1 or "HIERARCHY_FIELD_BITS" in text:
        raise ValueError("Expected a completed sparse audit")
    data = reduce_study(text, choice == "base")
    (origin,) = records(text, "WALL_ORIGIN")
    (check,) = REFINED_CHECK.findall(text)
    if not (
        origin["error_cells"] < 1.0e-11
        and check[:3] == ("1", "1", "1,2,4,8")
        and close(float(check[3]), 8 * data["plan"]["dx"])
        and close(float(check[4]), float(check[3]))
        and all(0 < float(v) < math.inf for v in check[5:])
    ):
        raise ValueError("Invalid moment center, partition or elapsed time")
    readings = readback(text, 8)
    if case in ("sphere", "corner"):
        check_shear(text, case == "corner")
    rows = feedback(text)
    if case == "d48":
        check_d48_response(rows)
    shear = list(records(text, "WALL_SHEAR"))
    if [r["step"] for r in shear] != list(range(8)):
        raise ValueError("Missing detailed contact replay")
    reactions = list(records(text, "WALL_REACTION"))
    if [r["step"] for r in reactions] != list(range(8)) or any(
        r["error"] >= 1.0e-10 or r["loads"] != 1 for r in reactions
    ):
        raise ValueError("Missing or unbalanced reaction")
    for step, ledger, (_, error, factor, groups, limited, request, loss) in zip(
        data["steps"], shear, rows
    ):
        if not (
            0 <= float(error) < 1.0e-10
            and 0 < float(factor) <= 1
            and 0 <= int(limited) <= int(groups)
            and close(step["loss"], float(loss))
            and close(step["loss"], ledger["loss_l1"])
            and close(step["target"], ledger["target_l1"])
            and close(step["area"], ledger["area"])
            and close(step["area"] * step["limited"], ledger["limited"])
            and max(ledger["free_peak"], ledger["normal"]) < 1.0e-10
            and 0 <= float(loss) <= float(request) < math.inf
            and bool(step["limited"]) == bool(int(limited)) == (float(factor) < 1)
        ):
            raise ValueError("Mismatch with independent contact balance")
    # At rest, y+ takes a square root of roundoff and relative shear
    # errors divide by roundoff. Gate the actual impulses and loads.
    if case == "rest" and (
        max(map(abs, body_load(text))) > 1.0e-10
        or data["all"]["loss"] > 1.0e-13
        or data["all"]["target"] > 1.0e-13
        or data["all"]["limited"]
    ):
        raise ValueError("Stationary wall generated shear")
    if case == "rest":
        for row in (data["all"], *data["regions"].values(), *data["steps"]):
            row["relative_loss"] = None
    if choice != "base" and data["all"]["changed"] == 0:
        raise ValueError("No candidate changed. Check CPU test hooks.")
    if case != "d48" and data["steps"][0]["interpolation"] > 1.0e-12:
        raise ValueError("Unexpected change in a uniform initial sample")
    data.update(
        origin=origin,
        reference_error=reference_errors(text),
        peak_shear_error=max(r["peak"] for r in shear),
        peak_free=max(r["free_peak"] for r in shear),
        peak_normal=max(r["normal"] for r in shear),
        load=body_load(text),
        min_f=min(r[2] for r in readings),
        reaction_error=max(r["error"] for r in reactions),
        groups=sum(int(r[3]) for r in rows),
        limited_groups=sum(int(r[4]) for r in rows),
        minimum_factor=min(float(r[2]) for r in rows),
        requested=math.fsum(float(r[5]) for r in rows),
        withheld=math.fsum(float(r[6]) for r in rows),
    )
    return data


def inputs(work, case):
    shape, speed, size, _ = CASES[case]
    config = work / "pre.inputs"
    if shape == "D48":
        shutil.copy(DEFAULT_LAYOUT, work / "layout.txt")
        write_sphere_stl(work / "body.stl", (96.0, 96.0, 96.0), 6.0, 5)
        config.write_text(
            input_text(
                Path("package"), Path("layout.txt"), 5, stl_file=Path("body.stl")
            )
            + "surface.eb_wall_guard=1\nsurface.eb_wall_sampling=1\n"
        )
        return ["pre.inputs"]
    prepare_inputs(work, shape, True)
    text = config.read_text().replace(
        "initial.velocity = 0.02 0 0", f"initial.velocity = {speed} 0 0"
    )
    if size == 24:
        # Scale the existing four-level test fixture, preserving every box's
        # physical extent and the same STL. Adjacent levels remain 2:1.
        layout = work / "layout.txt"
        lines = layout.read_text().splitlines()
        for j, line in enumerate(lines[2:], 2):
            level, *coords = map(int, line.split())
            if any(x % 4 for x in coords):
                raise ValueError("Expected the aligned 32-cell test layout")
            lines[j] = " ".join(map(str, [level, *[3 * x // 4 for x in coords]]))
        layout.write_text("\n".join(lines) + "\n")
        text = text.replace(
            "grid.cell_counts = 32 32 32", "grid.cell_counts = 24 24 24"
        ).replace("grid.blocking_factors = 8 8 8", "grid.blocking_factors = 4 4 4")
    config.write_text(text)
    return ["--config", "pre.inputs"]


REJECTED = "REFINED_SURFEL_REJECTED wall_balance"


def execute(cmd, work, env, log, *, paired=False):
    start = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run(
            cmd, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=480
        )
    # Only a *completed* negative balance check may finish the pair. A crash,
    # timeout or preprocessor error must stop the sweep immediately.
    if result.returncode and not (
        paired and result.returncode == 1 and REJECTED in log.read_text().splitlines()
    ):
        raise RuntimeError(f"{log}\n{log.read_text()[-1200:]}")
    return time.monotonic() - start


def sweep(args, case, root):
    base = root / "base"
    shape, speed, size, choices = CASES[case]
    ranks = 4 if case == "d48" else 2
    nu = 0.0048 if case == "d48" else 0.02
    directory = args.output / case
    directory.mkdir(parents=True)
    result = dict(
        shape=shape,
        speed=speed,
        size=size,
        writer_ranks=ranks,
        nu=nu,
        cs=0.16,
        cpu=sha256_file(args.cpu / "lbm3d_preprocess_contract"),
        gpu=sha256_file(args.gpu / "lbm3d_refined_surfel_contract"),
        runs={},
        rejected={},
    )
    for choice in choices:
        if args.first and choice != "base" and choice not in args.first:
            continue
        work = root / choice
        work.mkdir()
        options = inputs(work, case)
        if work != base:
            for file in ("body.stl", "pre.inputs", "layout.txt"):
                if sha256_file(base / file) != sha256_file(work / file):
                    raise ValueError("Different geometry or initialization")
        env = dict(os.environ, OMP_NUM_THREADS="2")
        env.pop(PRIORITY, None)
        if choice != "base":
            env[PRIORITY] = choice
        pre = execute(
            [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                args.cpu / "lbm3d_preprocess_contract",
                *options,
            ],
            work,
            env,
            directory / f"{choice}.pre.log",
        )
        package = work / "package"
        if not (package / "Complete").is_file():
            raise ValueError("Incomplete case package")
        log = directory / f"{choice}.log"
        env.pop(PRIORITY, None)
        env["CUDA_VISIBLE_DEVICES"] = str(args.device)
        solve = execute(
            [
                args.gpu / "lbm3d_refined_surfel_contract",
                "package.path=package",
                "test.wall_reference="
                + ("package" if choice == "base" else str(base / "package")),
                "test.steps=1",
                "test.wall_feedback=1",
                "test.smagorinsky_cs=0.16",
                f"physics.nu={nu}",
                "amrex.the_arena_init_size=0",
            ],
            work,
            env,
            log,
            paired=True,
        )
        raw = log.read_text()
        metadata = dict(
            pre_s=pre,
            solve_s=solve,
            log_sha256=sha256_file(log),
            manifest_sha256=sha256_file(package / "Manifest"),
            eb_sha256=sha256_file(package / "EB2/Blocks.h5"),
            inputs={
                name: sha256_file(work / name)
                for name in ("body.stl", "pre.inputs", "layout.txt")
            },
        )
        if REJECTED in raw.splitlines():
            # No rejected trajectory enters the accepted comparison.
            result["rejected"][choice] = metadata
            print(case, choice, REJECTED, log, flush=True)
        else:
            row = analyze(raw, case, choice)
            result["runs"][choice] = dict(row, **metadata)
            print(
                case,
                choice,
                round(pre, 2),
                round(solve, 2),
                row["limited_groups"],
                row["all"]["relative_loss"],
                flush=True,
            )
        (directory / "result.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
        if work != base:
            shutil.rmtree(work)
    if result["rejected"]:
        raise RuntimeError(
            f"Wall balance rejected {list(result['rejected'])} in {directory}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "gpu", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--only", choices=CASES, action="append")
    parser.add_argument(
        "--first",
        choices=("1", "2", "2.5", "fallback"),
        action="append",
        help="run only these promotions plus the default for a single case",
    )
    args = parser.parse_args()
    if args.first and (
        not args.only
        or len(args.only) != 1
        or not set(args.first) <= set(CASES[args.only[0]][3])
    ):
        parser.error("select one compatible --only case when using --first")
    args.cpu, args.gpu, args.output = (
        p.resolve() for p in (args.cpu, args.gpu, args.output)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        if not args.only or case in args.only:
            with tempfile.TemporaryDirectory(dir=args.output) as temp:
                sweep(args, case, Path(temp))
