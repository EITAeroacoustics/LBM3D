"""Ten-coarse-step D48 WMLES comparison on the fixed T33 layout."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import wall_feedback_window as windows
from wall_sensitivity import PRIORITY, execute, inputs, records
from wall_window_contract import (
    MODEL,
    RANK_WRAPPER,
    sha256_file,
    verify_launch,
    readback,
    state,
)
from sphere_test_common import (
    DONE,
    FLUID_MASS,
    REFINED_CHECK,
    REFINED_LOAD,
    same_loads,
    parse_loads,
)
from T36_near_wall import cell_center, read_fluid_cells

STEPS = 10
H = 0.25
U = 0.1
REGIONS = {"front": (-0.9, -0.2), "side": (-0.2, 0.2), "rear": (0.2, 0.9)}
LAYERS = ("cut", 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
POLAR = 4
AZIMUTH = 16


@dataclass(frozen=True)
class Probe:
    region: str
    layer: str | float
    cell: tuple
    normal: tuple
    gap: float

    @property
    def position(self):
        return cell_center(self.cell, (0, 0, 0), H)

    def velocity(self, u):
        # Positive tangent points along the projection of the incident flow.
        nx = self.normal[0]
        radial = math.fsum(a * b for a, b in zip(u, self.normal))
        return (u[0] - nx * radial) / (U * math.sqrt(1 - nx * nx)), radial / U


def probes(work):
    """One cell per solid-angle tile and band, independent of sample priority."""
    level, special = read_fluid_cells(work / "package")
    if level != 3:
        raise ValueError("Expected a four-level D48 case")
    best = {}
    # Use the actual AMReX boxes and V23 fluid centroids. An absent special
    # record inside a finest valid box denotes an ordinary full fluid cell.
    for line in (work / "layout.txt").read_text().splitlines()[2:]:
        lev, *box = map(int, line.split())
        if lev != level:
            continue
        for cell in itertools.product(*(range(box[i], box[i + 3]) for i in range(3))):
            if cell in special:
                volume, *point = special[cell]
                if not 0.01 <= volume / H**3 < 1 - 1e-12:
                    continue
            else:
                point = cell_center(cell, (0, 0, 0), H)
            offset = tuple(v - 96 for v in point)
            radius = math.hypot(*offset)
            gap = (radius - 6) / H
            if cell in special:
                layer = "cut"
            else:
                layer = min(LAYERS[1:], key=lambda h: abs(gap - h))
                if abs(gap - layer) > 0.25:
                    continue
            normal = tuple(x / radius for x in offset)
            nx, ny, nz = normal
            phi = math.atan2(nz, ny) % math.tau * AZIMUTH / math.tau
            for region, (lo, hi) in REGIONS.items():
                if lo <= nx < hi:
                    polar = POLAR * (nx - lo) / (hi - lo)
                    key = (region, layer, int(polar), int(phi))
                    score = (polar % 1 - 0.5) ** 2 + (phi % 1 - 0.5) ** 2
                    if layer != "cut":
                        score += (gap - layer) ** 2
                    if key not in best or (score, cell) < best[key][:2]:
                        best[key] = score, cell, Probe(region, layer, cell, normal, gap)
    keys = list(itertools.product(REGIONS, LAYERS, range(POLAR), range(AZIMUTH)))
    missing = [key for key in keys if key not in best]
    if missing:
        raise ValueError(f"Missing {len(missing)} D48 probe tiles, first {missing[0]}")
    return [best[key][2] for key in keys]


def write_points(path, plan):
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("x", "y", "z"))
        writer.writerows(p.position for p in plan)


def launch(work, out, solver, ranks, case):
    name = f"r{ranks}"
    path = out / f"{name}.log"
    command = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        str(ranks),
        sys.executable,
        RANK_WRAPPER,
        solver,
        "package.path=package",
        "physics.nu=0.0048",
        *MODEL,
        "amrex.the_arena_init_size=0",
        "package.mapping_detail=1",
        f"max_step={STEPS}",
        "lbm3d.metrics_interval=0",
        "ibm.load_interval=1",
        "ibm.limit_window=1",
        "lbm3d.probe_groups=wall",
        "lbm3d.probe.wall.fields=rho ux uy uz",
        "lbm3d.probe.wall.input=points.csv",
        f"lbm3d.probe.wall.output={name}.csv",
        "lbm3d.probe.wall.interval_steps=1",
        "checkpoint.hdf5_driver=mpio",
        f"checkpoint.prefix={name}",
    ]
    env = dict(os.environ, LBM_GPU_MAP="0,1,2,3")
    env.pop(PRIORITY, None)
    start = time.monotonic()
    with path.open("x") as log:
        print(f"WINDOW_CASE sha256={case}", file=log, flush=True)
        subprocess.run(
            command,
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
            timeout=360,
        )
    seconds = time.monotonic() - start
    print(work.name, ranks, round(seconds, 2), flush=True)
    return seconds


def identify(work, solver):
    files = ("pre.inputs", "body.stl", "layout.txt", "points.csv", "package/Manifest")
    hashes = {p: sha256_file(work / p) for p in files}
    signature = (hashes, sha256_file(solver), MODEL, 0.0048, STEPS)
    return hashes, hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def check_case(work, baseline, plan):
    if (work / "package/Complete").read_text().strip() != "LBM3D_CASE_V23" or (
        work != baseline and probes(work) != plan
    ):
        raise ValueError("D48 geometry or probes changed")
    if work != baseline:
        for name in (
            "pre.inputs",
            "body.stl",
            "layout.txt",
            "package/Header",
            "package/EbWork",
        ):
            if (work / name).read_bytes() != (baseline / name).read_bytes():
                raise ValueError(f"D48 input mismatch at {name}")

        def for_manifest(p):
            return (p / "package/Manifest").read_text().splitlines()

        diff = [
            a.split()[0]
            for a, b in zip(for_manifest(work), for_manifest(baseline), strict=True)
            if a != b
        ]
        if diff != ["EB2/Identity"]:
            raise ValueError(f"Expected a distinct sampled EB2 plan, got {diff}")
    write_points(work / "points.csv", plan)


def samples(path, plan):
    """Reject shifts in probe identity, finest-level time or coordinates."""
    frames = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for step in range(1, STEPS + 1):
            frame = []
            for index, point in enumerate(plan):
                row = next(reader, None)
                if not row or (
                    tuple(
                        int(row[k])
                        for k in ("coarse_step", "level", "level_step", "point")
                    )
                    != (step, 3, 8 * step, index)
                    or float(row["time"]) != 2 * step
                    or tuple(int(row[k]) for k in "ijk") != point.cell
                    or tuple(float(row[k]) for k in "xyz") != point.position
                ):
                    raise ValueError(f"Unexpected sample at step {step}, point {index}")
                u = tuple(float(row[k]) for k in ("ux", "uy", "uz"))
                if not 0 < float(row["rho"]) < math.inf or not all(
                    map(math.isfinite, u)
                ):
                    raise ValueError(f"Invalid sample at step {step}, point {index}")
                frame.append(point.velocity(u))
            frames.append(frame)
        if next(reader, None) is not None:
            raise ValueError("Trailing D48 samples")
    return frames


def profiles(plan, base, far):
    def mean(x):
        return math.fsum(x) / len(x)

    for step, (a, b) in enumerate(zip(base, far, strict=True), 1):
        for region, layer in itertools.product(REGIONS, LAYERS):
            indices = [
                i for i, p in enumerate(plan) if (p.region, p.layer) == (region, layer)
            ]
            if len(indices) != POLAR * AZIMUTH:
                raise ValueError("Incomplete angular coverage")
            gaps = [plan[i].gap for i in indices]
            row = dict(
                step=step,
                time=2 * step,
                region=region,
                layer=layer,
                n=len(gaps),
                gap_mean=mean(gaps),
                gap_min=min(gaps),
                gap_max=max(gaps),
            )
            for k, name in enumerate(("tangent", "radial")):
                x = [a[i][k] for i in indices]
                y = [b[i][k] for i in indices]
                diff = [v - u for u, v in zip(x, y)]
                row[name + "_base"] = mean(x)
                row[name + "_far"] = mean(y)
                row[name + "_delta"] = mean(diff)
                row[name + "_rms_delta"] = math.sqrt(mean([d * d for d in diff]))
                row[name + "_peak_delta"] = max(map(abs, diff))
            yield row


def check_log(path, case, ranks):
    text = path.read_text()
    verify_launch(text, ranks, 1, 1)
    record, loads = windows.read_windows([path], STEPS)
    (finish,) = DONE.findall(text)
    (mass,) = FLUID_MASS.findall(text)
    if (
        record["case"] != case
        or record["roots"] != 173480
        or float(finish[1]) != 2 * STEPS
        or int(mass[0]) != STEPS
        or not all(0 < float(v) < math.inf for v in mass[1:])
    ):
        raise ValueError(f"Invalid D48 package, clock or mass in {path}")
    return record, loads


def combine_bins(rows):
    if [r["bin"] for r in rows] != list(range(20)) or len(
        {r["fine"] for r in rows}
    ) != 1:
        raise ValueError("Expected one complete fine step")
    step = rows[0]["fine"]
    result = {
        k: sum(r[k] for r in rows)
        for k in ("groups", "limited", "incident", "receiver", "both", "small", "tiny")
    }
    for key in ("requested", "withheld", "area", "clipped_area"):
        result[key] = math.fsum(r[key] for r in rows)
    result.update(
        steps=1,
        first=step if result["limited"] else 0,
        minimum=min(r["minimum"] for r in rows),
    )
    return result


def check_bands(text, record, loads, *, ranks=4):
    """Check independent per-root spatial totals against all 20 AA windows."""
    (finish,) = REFINED_CHECK.findall(text)
    if (
        text.splitlines().count("REFINED_SURFEL_PASS") != 1
        or finish[:3] != (str(ranks), "1", "10,20,40,80")
        or float(finish[3]) != 2 * STEPS
        or not same_loads(parse_loads(text, REFINED_LOAD, STEPS), list(loads.values()))
    ):
        raise ValueError("D48 band replay diverged from measured trajectory")
    rows = []
    for line in text.splitlines():
        if not line.startswith("WALL_BAND "):
            continue
        row = {}
        for field in line.split()[1:]:
            key, val = field.split("=")
            if key in row:
                raise ValueError(f"Duplicate band field {key}")
            row[key] = (
                float(val)
                if key in ("area", "clipped_area", "requested", "withheld", "minimum")
                else int(val)
            )
        fine, band = divmod(len(rows), 20)
        if (
            (row["fine"], row["bin"]) != (fine + 1, band)
            or not all(0 <= v < math.inf for v in row.values())
            or row["incident"] + row["receiver"] - row["both"] != row["limited"]
            or row["both"] > min(row["incident"], row["receiver"])
            or row["tiny"] > min(row["small"], row["limited"])
            or row["small"] > row["groups"]
            or row["clipped_area"] > row["area"]
            or bool(row["limited"]) != bool(row["clipped_area"])
            or (
                fine
                and any(row[k] != rows[band][k] for k in ("groups", "small", "area"))
            )
        ):
            raise ValueError(f"Invalid spatial count or time at {row}")
        windows.check_row(dict(row, first=row["fine"] if row["limited"] else 0))
        rows.append(row)
    if len(rows) != STEPS * 8 * 20:
        raise ValueError("Incomplete band replay")
    for window in record["windows"]:
        for parity, ref in enumerate(window["parity"]):
            selected = [
                r
                for r in rows
                if window["begin"] * 8 < r["fine"] <= window["end"] * 8
                and (r["fine"] - 1) % 2 == parity
            ]
            totals = windows.combine(
                combine_bins(selected[j : j + 20]) for j in range(0, len(selected), 20)
            )
            windows.compare_totals(totals, ref)
    return rows


def dump_rows(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def anchor(name, record, loads, readings):
    """Tie the first coarse window to the independently audited 5.2 case."""
    archive = (
        Path(__file__).resolve().parents[2]
        / "Benchmarks/ChannelWMLES/small_facets_20261215/results.json"
    )
    ref = json.loads(archive.read_text())["runs"][{"base": "base", "far": "2.5"}[name]]
    expected = dict(
        steps=8,
        groups=ref["groups"],
        limited=ref["limited_groups"],
        first=0,
        minimum=ref["minimum_factor"],
        requested=ref["requested"],
        withheld=ref["withheld"],
    )
    windows.compare_totals(windows.combine(record["windows"][0]["parity"]), expected)
    if not same_loads([loads[1]], [ref["load"]]) or [
        str(r[1]) for r in readings[:8]
    ] != [r["readback_digest"] for r in ref["per_step"]]:
        raise ValueError("First D48 window differs from the archived fine-step audit")


def report(out, case):
    one, four = (check_log(out / f"r{r}.log", case, r) for r in (1, 4))
    windows.compare_windows(four, one)
    last = windows.compare([out / "r1.log", out / "r4.log"], STEPS)
    record, loads = one
    replay = (out / "bands.log").read_text()
    bands = check_bands(replay, record, loads)
    readings = readback(replay, STEPS * 8)
    anchor(out.name, record, loads, readings)
    mach = list(records(replay, "WALL_RECEIVER_MACH"))
    if [r["fine"] for r in mach] != list(range(1, STEPS * 8 + 1)):
        raise ValueError("Missing receiver Mach observations")
    by_step = []
    for k, obs in enumerate(mach):
        row = combine_bins(bands[k * 20 : k * 20 + 20])
        if (
            not obs["over"].is_integer()
            or obs["over"] > readings[k][0]
            or (obs["maximum"] >= 0.3) != bool(obs["over"])
            or not math.isclose(row["area"], 451.9892684408359, rel_tol=1e-11)
            or row["small"] != 144
        ):
            raise ValueError(f"Unexpected D48 coverage at fine step {k + 1}")
        by_step.append(
            dict(
                fine=k + 1,
                **row,
                min_f=readings[k][2],
                receiver_mach=obs["maximum"],
                over=int(obs["over"]),
            )
        )
    dump_rows(out / "fine.csv", by_step)
    dump_rows(out / "bands.csv", bands)
    over_steps = [int(x["fine"]) for x in mach if x["over"]]
    record.update(
        partitions=[1, 4],
        mach_target_met=not over_steps,
        steps_over=over_steps,
        loads=loads,
        mean_load=[math.fsum(x) / STEPS for x in zip(*loads.values())],
        receiver_count=readings[0][0],
        min_f=min(row["min_f"] for row in by_step),
        peak_receiver_mach=max(obs["maximum"] for obs in mach),
        over=sum(int(obs["over"]) for obs in mach),
        area_fraction=math.fsum(d["clipped_area"] for d in by_step)
        / math.fsum(d["area"] for d in by_step),
        max_load_difference=last["max_abs_load_difference"],
        resources=last["partitions"],
        counts={
            k: sum(r[k] for r in by_step)
            for k in ("incident", "receiver", "both", "tiny")
        },
    )
    return record


def run_case(args, root, name, plan):
    work, out = root / name, args.output / name
    work.mkdir()
    out.mkdir()
    env = dict(os.environ, OMP_NUM_THREADS="2")
    env.pop(PRIORITY, None)
    if name == "far":
        env[PRIORITY] = "2.5"
    prep = execute(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "4",
            args.cpu / "lbm3d_preprocess_contract",
            *inputs(work, "d48"),
        ],
        work,
        env,
        out / "pre.log",
    )
    env.pop(PRIORITY, None)
    if plan is None:
        plan = probes(work)
    check_case(work, root / "base", plan)
    solver = args.gpu / "lbm3d_solver_contract"
    hashes, case = identify(work, solver)
    times = {}
    for ranks in (1, 4):
        times[ranks] = launch(work, out, solver, ranks, case)
        check_log(out / f"r{ranks}.log", case, ranks)
    if sha256_file(work / "r1.csv") != sha256_file(work / "r4.csv"):
        raise ValueError("D48 MPI probe sequence mismatch")
    frames = samples(work / "r1.csv", plan)
    # Compare exact final AA blocks using the existing indexed reader. Never
    # keep the two temporary checkpoints across the next sampling case.
    result = state(work / f"r4_{STEPS}", work / f"r1_{STEPS}")
    for ranks in (1, 4):
        shutil.rmtree(work / f"r{ranks}_{STEPS}")
    env["LBM_GPU_MAP"] = "0,1,2,3"
    audit = execute(
        [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            "4",
            sys.executable,
            RANK_WRAPPER,
            args.gpu / "lbm3d_refined_surfel_contract",
            "package.path=package",
            "physics.nu=0.0048",
            "test.wall_feedback=1",
            "test.wall_bands=1",
            "test.smagorinsky_cs=0.16",
            f"test.steps={STEPS}",
            "amrex.the_arena_init_size=0",
        ],
        work,
        env,
        out / "bands.log",
    )
    if identify(work, solver) != (hashes, case):
        raise ValueError("Changed D48 inputs during replay")
    row = report(out, case)
    row.update(
        hashes=hashes,
        pre_s=prep,
        solver_s=times,
        audit_s=audit,
        aa_sha256=result,
        probe_sha256=sha256_file(work / "r1.csv"),
    )
    return plan, frames, row


def check_mach(result):
    blocked = [name for name, row in result.items() if not row["mach_target_met"]]
    if blocked:
        raise SystemExit(
            f"D48 receiver Ma >= 0.3 in {blocked}. Retained diagnostic results."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cpu", "gpu", "output"):
        parser.add_argument(key, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        plan, base, reference = run_case(args, Path(tmp), "base", None)
        _, far, promoted = run_case(args, Path(tmp), "far", plan)
        dump_rows(args.output / "profiles.csv", profiles(plan, base, far))
        result = dict(base=reference, far=promoted)
        (args.output / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        for name, row in result.items():
            print(name, row["totals"], row["mean_load"], row["peak_receiver_mach"])
        check_mach(result)


if __name__ == "__main__":
    main()
