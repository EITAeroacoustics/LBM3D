"""Long SI01/02 sampled stability screen for single-box sliding interfaces.

python3 -B -m Benchmarks.SlidingInterface.stability DIRECTORY

Outputs JSON before returning a nonzero exit code on failure. The trace has
two consecutive samples every 512 steps, not an extrema history for all steps.
"""

import argparse
import json
import math
from pathlib import Path


STEPS = 62832
SPIN = 0.001
LIMIT = 1e-6  # development screen in lattice units, c=1 and rho_ref=1
DEFAULT = (STEPS, SPIN, 32)
SLOW = (56556, 1 / 9000, 54)
WIDTHS = dict(
    SI_ARCS=1,
    SI_CONFIG=10,
    SI_COMPLETE=6,
    SI_STATE=7,
    SI_TRACE=12,
    SI_RAW=5,
    SI_STORED=5,
    SI_CUMULATIVE=6,
)


def check_initial_speed(case, inflow, speed):
    # The driver initializes and audits against the same reference function.
    # Check the requested inertial state independently of its reported error.
    target = (
        math.hypot(0.01, 0.026, -0.013) if case == 2 and not inflow else abs(inflow)
    )
    if abs(speed - target) > LIMIT:
        raise ValueError(
            f"case {case}: expected initial speed {target}, observed {speed}"
        )


def _read(
    log, case, profile, disk=False, side=None, surface=0, ring_filter=False, tau=1, cs=0
):
    if ring_filter and not surface:
        raise ValueError("Ring filter requires sphere mode")
    if (tau, cs) != (1, 0) and surface not in (1, 2):
        raise ValueError("Variable relaxation requires a sphere")
    steps, spin, radius = profile
    expected = [t + j for t in range(0, steps, 512) for j in (0, 1)]
    rows = {tag: [] for tag in WIDTHS}
    with log.open() as stream:
        for line in stream:
            fields = line.split()
            if (
                not surface
                and fields
                and fields[0] in ("SI_RELAXATION", "SI_TAU", "SI_PACKED")
            ):
                raise ValueError("Unexpected relaxation experiment")
            if not fields or fields[0] not in rows:
                continue
            tag = fields[0]
            values = list(map(float, fields[1:]))
            if len(values) != WIDTHS[tag] or not all(map(math.isfinite, values)):
                raise ValueError(f"invalid {tag}")
            rows[tag].append(values)
    if not rows["SI_TRACE"]:
        raise ValueError("missing SI_TRACE, endpoint-only logs cannot pass")
    if [t[0] for t in rows["SI_TRACE"]] != expected:
        raise ValueError("missing, repeated or out-of-order SI_TRACE samples")
    if [s[0] for s in rows["SI_STATE"]] != [0, steps]:
        raise ValueError("expected initial and final SI_STATE")
    for tag in ("SI_CONFIG", "SI_COMPLETE", "SI_RAW", "SI_STORED", "SI_CUMULATIVE"):
        if len(rows[tag]) != 1:
            raise ValueError(f"missing or repeated {tag}")
        rows[tag] = rows[tag][0]
    if surface:
        from .run import _measure, disk_links, side_plan

        if disk or side is not None:
            raise ValueError("Do not combine sphere and cylinder controls")
        disk_links(log, 0, radius)
        side_plan(log, 40, radius)
        spatial = _measure(
            log,
            [case, steps, spin, 1, 0, 1, 0, radius, 1, 0],
            False,
            surface=surface,
            ring_filter=ring_filter,
            tau=tau,
            cs=cs,
        )
        if "SI_PACKED" in spatial:
            rows["SI_PACKED"] = spatial["SI_PACKED"]
        if "SI_RELAXATION" in spatial:
            for tag in ("SI_RELAXATION", "SI_TAU", "SI_STRESS_FIT"):
                rows[tag] = spatial[tag]
        if ring_filter:
            rows["SI_RING_FILTER"] = spatial["SI_RING_FILTER"]
        for tag in ("SI_SURFACE", "SI_SURFACE_FIT"):
            rows[tag] = spatial[tag]
    elif any(line.startswith("SI_SURFACE ") for line in log.read_text().splitlines()):
        raise ValueError("Unexpected spatial reconstruction")
    if disk:
        from .run import disk_links

        disk_links(log, 20, radius)
        # Historic cap-only logs predate SI_SIDE. New runs must identify
        # the 40-point baseline unless 20 was explicitly requested.
        if side is None and any(
            s.startswith("SI_SIDE ") for s in log.read_text().splitlines()
        ):
            side = 40
    if side is not None:
        from .run import side_plan

        side_plan(log, side, radius, None if disk else 4)
    cubic = int(not disk and not surface and side is None)
    cfg = [
        case,
        steps,
        spin,
        1,
        cubic,
        1,
        0,
        radius,
        1 if surface else 2 if disk else 0,
        0,
    ]
    done = rows["SI_COMPLETE"]
    if (
        rows["SI_ARCS"] != [[cubic]]
        or rows["SI_CONFIG"] != cfg
        or done[:3] != cfg[:3]
        or min(done[3:5]) <= 0
        or done[5] < 0
    ):
        raise ValueError("mismatched SI_CONFIG or SI_COMPLETE")
    if any(
        s[1] != (48 * 96 * 96 if disk or surface else 4 * 192 * 160)
        or s[2] <= 0
        or min(s[3:6]) < 0
        for s in rows["SI_STATE"]
    ):
        raise ValueError("invalid SI_STATE")
    if min(*rows["SI_RAW"], *rows["SI_STORED"]) < 0:
        raise ValueError("invalid SI balance peaks")
    for t in rows["SI_TRACE"]:
        if min(*t[1:4], *t[5:8]) < 0 or t[2] > (
            math.hypot(48, 48) if disk or surface else math.hypot(96, 80)
        ):
            raise ValueError("invalid SI_TRACE radius, energy or deviation")
    t, s = rows["SI_TRACE"][0], rows["SI_STATE"][0]
    check_initial_speed(case, 0, s[3])
    if (t[1], t[3], t[4]) != (s[5], s[4], s[6]):
        raise ValueError("inconsistent step-zero SI_STATE and SI_TRACE")
    return rows


def measure(
    log,
    case,
    profile=DEFAULT,
    disk=False,
    side=None,
    surface=0,
    ring_filter=False,
    tau=1,
    cs=0,
):
    steps, _, radius = profile
    rows = _read(log, case, profile, disk, side, surface, ring_filter, tau, cs)
    trace = rows["SI_TRACE"]
    initial, end = rows["SI_STATE"]
    # SI_STATE provides only the maximum speed, maximum velocity error and
    # maximum density error at each endpoint. It has no location information.
    maxima = [(int(t[0]), t[1], t[2], t[3]) for t in trace]
    located = max(maxima, key=lambda x: x[1])
    maxima.append((steps, end[5], None, end[4]))
    velocity = max(maxima, key=lambda x: x[1])
    density = max(maxima, key=lambda x: x[3])
    exceeded = [t for t, du, _, drho in maxima if max(du, drho) > LIMIT]
    energy = {}
    lo, hi = radius - 4, radius + 4
    for i, name in enumerate(
        (f"inner_r_lt_{lo}", f"seam_{lo}_to_{hi}", f"outer_r_gt_{hi}"), 5
    ):
        row = max(trace, key=lambda x: x[i])
        energy[name] = dict(step=int(row[0]), peak=row[i])

    # SI_TRACE sums each region's checkerboard projection divided by the
    # total cell count. Pair differencing isolates the period-two component.
    flips = {}
    for i, name in enumerate(("outer_y", "outer_z", "inner_y", "inner_z"), 8):
        pairs = [(a, b) for a, b in zip(trace[::2], trace[1::2]) if a[i] * b[i] < 0]
        if pairs:
            a, b = max(pairs, key=lambda p: abs(p[0][i] - p[1][i]))
            flips[name] = dict(
                count=len(pairs),
                even_step=int(a[0]),
                peak_half_difference=abs(0.5 * a[i] - 0.5 * b[i]),
            )
        else:
            flips[name] = dict(count=0, even_step=None, peak_half_difference=0)

    failures = []
    if exceeded:
        failures.append(
            "sampled velocity or density deviation exceeds development limit"
        )
    if not 0 <= rows["SI_CUMULATIVE"][-1] <= 1:
        failures.append("storage residual exceeded rounding budget")
    return dict(
        complete=True,
        passed=not failures,
        failures=failures,
        config=rows["SI_CONFIG"],
        **{
            k: rows[k]
            for k in (
                "SI_SURFACE",
                "SI_SURFACE_FIT",
                "SI_STRESS_FIT",
                "SI_RING_FILTER",
                "SI_RELAXATION",
                "SI_PACKED",
                "SI_TAU",
            )
            if k in rows
        },
        trace_count=len(trace),
        initial_speed=initial[3],
        final_speed=end[3],
        final_velocity_error=end[5],
        final_density_error=end[4],
        max_velocity_error=velocity[1],
        velocity_step=velocity[0],
        velocity_radius=velocity[2],
        trace_velocity_peak=dict(step=located[0], error=located[1], radius=located[2]),
        max_density_error=density[3],
        density_step=density[0],
        first_excess_step=exceeded[0] if exceeded else None,
        mean_density_drift=(end[2] - initial[2]) / initial[1],
        trace_energy=energy,
        sign_flips=flips,
        raw=rows["SI_RAW"],
        stored=rows["SI_STORED"],
        cumulative=rows["SI_CUMULATIVE"],
    )


def analyze(
    directory,
    slow=False,
    disk=False,
    side=None,
    surface=0,
    ring_filter=False,
    tau=1,
    cs=0,
):
    profile = SLOW if slow else DEFAULT
    cases = {}
    for case, name in enumerate(
        ("rest1", "uniform1") if slow else ("rest10", "uniform10"), 1
    ):
        try:
            if disk or surface:
                profile = (STEPS, SPIN if case == 1 else -SPIN, 18)
            elif side is not None and not slow and case == 2:
                profile = (STEPS, -SPIN, 32)
            cases[name] = measure(
                directory / name / "run.log",
                case,
                profile,
                disk,
                side,
                surface,
                ring_filter,
                tau,
                cs,
            )
        except (OSError, ValueError) as exc:
            cases[name] = dict(complete=False, passed=False, failures=[str(exc)])
    return dict(
        passed=all(r["passed"] for r in cases.values()),
        cases=cases,
        development_limit=LIMIT,
        turns=profile[0] * abs(profile[1]) / math.tau,
        coverage="512m, 512m+1 and final step, lattice c=1, rho_ref=1. "
        "Only trace steps supply velocity radius, energy and parity.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--surface",
        type=int,
        choices=(1, 2),
        default=0,
        help="sphere R18: normal or full spatial reconstruction",
    )
    modes.add_argument(
        "--disk",
        action="store_true",
        help="R18 compressed caps; reverse uniform flow rotation",
    )
    modes.add_argument(
        "--slow", action="store_true", help="R54 at omega=1/9000 for one turn"
    )
    parser.add_argument(
        "--side",
        type=int,
        choices=(20, 40),
        help="two-node sides; reverse uniform rotation for ten turns",
    )
    parser.add_argument("--ring-filter", action="store_true")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--cs", type=float, default=0.0)
    report = analyze(**vars(parser.parse_args()))
    print(json.dumps(report, allow_nan=False, indent=2), flush=True)
    if not report["passed"]:
        raise SystemExit(1)
