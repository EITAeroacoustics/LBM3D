"""Replay matched D24 half-way wall runs against the uncut reference."""

import argparse
import json
import math
from pathlib import Path

from . import qualification as q
from . import run

STEPS = q.STEPS["sphere"]


def wall_motion(log, spin, wall_spin):
    with log.open() as stream:
        rows = [
            list(map(float, fields[1:]))
            for line in stream
            if (fields := line.split()) and fields[0] == "SI_WALL_SPIN"
        ]
    # Before the independent wall control, the wall inherited SI_CONFIG spin.
    if (rows or [[spin]]) != [[wall_spin]] or not math.isfinite(wall_spin):
        raise ValueError(f"{log}: mismatched or duplicate wall speed")


def compare(reference, baseline, candidate):
    report = q.compare_traces([reference, baseline, candidate])
    # The original new-peak screen excludes peaks shared by the two methods.
    absolute = q.compare_traces([reference, reference, candidate])
    control = q.compare_traces([reference, reference, baseline])
    persistent = {k: p["persistent"] for k, p in absolute["probes"].items()}
    windows = []
    limit = q.LIMITS["sphere_db"]
    for i, start in enumerate(q.WINDOWS):
        window = dict(start=start, end=start + q.N - 1)
        # A vanishing band in the other method cannot invalidate an
        # independent comparison against the uncut reference.
        for label, data in (
            ("baseline_vs_ref", control),
            ("candidate_vs_ref", absolute),
            ("candidate_vs_baseline", report),
        ):
            bands = [
                (name, band)
                for name, p in data["probes"].items()
                for band in p["windows"][i]["bands"]
                if band["visible"]
            ]
            window["visible"] = len(bands)
            values = [
                (abs(b["delta_db"]), name, b["bins"], b["delta_db"])
                for name, b in bands
                if b["delta_db"] is not None
            ]
            worst = max(values, default=(None, None, None, None))
            window[label] = dict(
                failed=len(bands) - sum(v[0] <= limit for v in values),
                max_abs_db=worst[0],
                probe=worst[1],
                bins=worst[2],
                signed_db=worst[3],
            )
        windows.append(window)
    return dict(
        passed=absolute["passed"],
        limit_db=limit,
        windows=windows,
        persistent_vs_ref=persistent,
        comparison_vs_baseline=report,
    )


def analyze(
    reference,
    baseline,
    candidate,
    *,
    wall_spin=0.001,
    baseline_spin=0.001,
    candidate_spin=0.001,
    tau=0.500144,
    cs=0.16,
    inflow=0.04,
    surface=1,
    no_filter=False,
):
    runs = {}
    traces = []
    for name, log, spin, mode, filtered in (
        ("reference", reference, wall_spin, 0, False),
        ("baseline", baseline, baseline_spin, 1, True),
        ("candidate", candidate, candidate_spin, surface, not no_filter),
    ):
        config = [6, STEPS, spin, int(bool(mode)), 0, 1, 0, 18, 1, inflow]
        wall_motion(log, spin, wall_spin)
        data = run._measure(
            log, config, False, surface=mode, ring_filter=filtered, tau=tau, cs=cs
        )
        run.side_plan(log, 40, 18)
        run.disk_links(log, 0, 18)
        runs[name] = dict(
            path=str(log),
            sha256=run._sha256(log),
            config=config,
            wall_spin=wall_spin,
            **data,
        )
        traces.append(q.trace(log, STEPS, len(q.SENSORS)))
    return dict(runs=runs, **compare(*traces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("reference", "baseline", "candidate"):
        parser.add_argument(role, type=Path)
    for role in ("wall", "baseline", "candidate"):
        parser.add_argument(f"--{role}-spin", type=float, default=0.001)
    parser.add_argument("--tau", type=float, default=0.500144)
    parser.add_argument("--cs", type=float, default=0.16)
    parser.add_argument("--inflow", type=float, default=0.04)
    parser.add_argument("--surface", type=int, choices=(1, 2), default=1)
    parser.add_argument("--no-filter", action="store_true")
    result = analyze(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(1)
