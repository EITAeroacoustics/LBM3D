"""Reconstruct mean plane flux from production endpoints and wall impulses."""

import argparse
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np

if __package__:
    from . import (
        channel_flux as flux,
        channel_gradient as grad,
        channel_height as height,
    )
else:
    import channel_flux as flux
    import channel_gradient as grad
    import channel_height as height

prod = height.prod
DRIVE = prod.stats.DRIVE
HERE = Path(__file__).resolve().parent


def faces(change, wall, steps):
    """Return inward shear starting independently from either wall, in wall units."""
    if (
        change.ndim != 2
        or change.shape[1] != 2
        or not len(change)
        or len(change) % 2
        or wall.shape != (4,)
        or steps <= 0
        or not np.isfinite(change).all()
        or not np.isfinite(wall).all()
    ):
        raise ValueError("Invalid momentum endpoint or wall impulse")
    half = len(change) // 2
    # For the upper wall reverse y, leaving both tangential directions unchanged.
    increments = change / (steps * DRIVE) - np.array([1 / half, 0.0])
    seeds = wall.reshape(2, 2).T / DRIVE
    values = np.stack(
        [
            seeds[i] + np.vstack((np.zeros(2), np.cumsum(seq, axis=0)))
            for i, seq in enumerate((increments, increments[::-1]))
        ]
    )
    mismatch = flux.peak(values[0] + values[1, ::-1])
    if mismatch / 2 > 0.01:
        raise ValueError("Global momentum imbalance")
    return values, mismatch


def check_arrivals(folder, half):
    saved = json.loads((HERE / f"v31_flux_20261216/h{half}.json").read_text())
    report, frames = flux.read_frames(
        folder / f"h{half}.log", half, saved["layer"], saved["first"], saved["steps"]
    )
    if report != saved:
        raise ValueError("Different flux reference")
    m, _, up, down, up_post, down_post, *_ = np.moveaxis(frames, -1, 0)
    # Last axis is x,z. The first and last face are boundary links.
    actual = np.concatenate(
        (
            (up[1:, :1] - down_post[:-1, :1]),
            up[1:, 1:] - down[1:, :-1],
            up_post[:-1, -1:] - down[1:, -1:],
        ),
        axis=1,
    )
    peaks = []
    for first, last in ((0, 1), (1, 2), (0, len(m) - 1)):
        direct = actual[first:last].mean(axis=0)
        wall = np.array([-direct[0], direct[-1]]).T.ravel()
        recovered, gap = faces(m[last] - m[first], wall, last - first)
        error = max(
            flux.peak(recovered[0] + direct / DRIVE),
            flux.peak(recovered[1] - direct[::-1] / DRIVE),
        )
        # Only short fixtures expose the signed per-plane collision rounding.
        corrected, _ = faces(
            m[last] - m[first] - frames[first:last, :, :, 10].sum(axis=0),
            wall,
            last - first,
        )
        remaining = max(
            flux.peak(corrected[0] * DRIVE + direct),
            flux.peak(corrected[1] * DRIVE - direct[::-1]),
        )
        if error > 0.01 or remaining > 1e-12:
            raise ValueError("Reconstruction disagrees with direct arrivals")
        peaks.append(
            dict(
                begin=first,
                end=last,
                face_error=error,
                corrected_absolute=remaining,
                opposite_wall_gap=gap,
            )
        )
    return peaks


def band(rows, wall_faces, table, lower, upper):
    """Integrate on clipped links using the same linear U as the height study."""
    if not rows[0]["y"] <= lower < upper <= rows[-1]["y"]:
        raise ValueError("Band outside available centers")
    ref = [(r[0], -r[6]) for r in table]
    links = []
    for j, (left, right) in enumerate(zip(rows, rows[1:]), 1):
        lo = max(lower, left["y"])
        hi = min(upper, right["y"])
        if hi <= lo:
            continue
        width = (hi - lo) * grad.RE_TAU
        slope = (right["u_plus"] - left["u_plus"]) / (
            (right["y"] - left["y"]) * grad.RE_TAU
        )
        dns_du = grad.interpolate(table, hi) - grad.interpolate(table, lo)
        dns_t = grad.cell_average(ref, lo, hi)
        target = 1 - (lo + hi) / 2
        midpoint_target = 1 - j / len(rows)

        def mean(key):
            return (left[key] + right[key]) / 2

        # One constant slope per link, even if an endpoint cuts that link.
        terms = dict(
            face=width * (wall_faces[j] - midpoint_target),
            clipping=width * (midpoint_target - target),
            center_minus_face=width * (mean("total_plus") - wall_faces[j]),
            resolved=width * (dns_t + mean("uv_plus")),
            sgs=-width * mean("sgs_plus"),
            molecular_residual=width * (slope - mean("molecular_plus")),
            reference_residual=width * (target - dns_t) - dns_du,
        )
        excess = width * slope - dns_du
        if not isclose(fsum(terms.values()), excess, abs_tol=1e-11, rel_tol=0):
            raise ValueError("Velocity increment does not close")
        links.append(dict(excess=excess, **terms))
    if not links:
        raise ValueError("No overlapping channel links")
    return {key: fsum(link[key] for link in links) for key in links[0]}


def averaged_reference(rows, table, layer, lower=height.LOWER, upper=height.UPPER):
    """Sensitivity only: compare U with a wall-normal cell average of DNS."""
    bias = grad.velocity_bias(table, [row["u_plus"] for row in rows], layer)
    cells = [
        (row["y"], error)
        for row, error in zip(rows[:layer], bias["cell_bias"], strict=True)
    ]

    def delta(lo, hi):
        return grad.interpolate(cells, hi) - grad.interpolate(cells, lo)

    return dict(
        links=[b[1] - a[1] for a, b in zip(cells, cells[1:])],
        common=delta(lower, upper),
    )


def analyze_window(profiles, impulses, endpoints, table, layer, start, stop, origin):
    half = profiles.shape[1] // 2
    steps = (stop - start) * 500 * half
    return decompose(
        profiles[start:stop].mean(axis=0),
        impulses[start:stop].mean(axis=0),
        endpoints[stop] - endpoints[start],
        steps,
        table,
        layer,
        origin + 2 * start,
        origin + 2 * stop,
        height.LOWER,
        height.UPPER,
    )


def decompose(
    profile, wall_mean, change, steps, table, layer, begin, end, lower, upper
):
    half = len(profile) // 2
    if not (3 <= layer <= half and 0.5 / half <= lower < upper <= (layer - 0.5) / half):
        raise ValueError(
            "Need layer >= 3 and a band between first and sampling centers"
        )
    shear, gap = faces(change, wall_mean, steps)
    result = dict(begin=begin, end=end, opposite_wall_gap=gap)
    for i, wall in enumerate(("low", "high")):
        rows = prod.stress.side(profile[:, :12], table, layer, 1 - 2 * i)["rows"]
        f = shear[i, :, 0]
        # Retain the actual link midpoints for each grid, including the first.
        links = [
            band(rows, f, table, a["y"], b["y"])
            for a, b in zip(rows[: layer - 1], rows[1:layer])
        ]
        # Distinguish clipped observation intervals from full lattice links.
        intervals = {}
        for label, lo, hi in (
            ("common", lower, upper),
            ("inner", lower, (lower + upper) / 2),
            ("outer", (lower + upper) / 2, upper),
        ):
            intervals[label] = band(rows, f, table, lo, hi)
        result[wall] = dict(
            wall_shear=f[0],
            link_faces=f[1:layer].tolist(),
            links=links,
            averaged_reference=averaged_reference(rows, table, layer, lower, upper),
            **intervals,
        )
    return result


def snapshots(log, start, stop, stride, profiles):
    # Only the last ten friction times are needed for the resampling study.
    # Check actual scheduled steps, not just the number of frames.
    frames = []
    for kind, event in prod.events(log):
        if kind == "frame" and start < event[0] <= stop:
            if event[0] != start + (len(frames) + 1) * stride:
                raise ValueError("Missing scheduled snapshot")
            frames.append(event[1])
    if len(frames) * stride != stop - start or not np.allclose(
        np.mean(frames, axis=0), profiles.mean(axis=0), atol=1e-13, rtol=0
    ):
        raise ValueError("Incomplete cadence coverage")
    return np.asarray(frames)


def cadence(frames, impulses, endpoints, table, layer, phases):
    # All offsets use the same wall integrals and momentum endpoints.
    # Group raw plane snapshots before forming velocity covariances.
    if phases < 1 or len(frames) % phases or not len(frames):
        raise ValueError("Expected equal sample sizes")
    half = frames.shape[1] // 2
    shear, _ = faces(endpoints[-1] - endpoints[0], impulses.mean(axis=0), 2500 * half)
    data = {}
    for i, wall in enumerate(("low", "high")):
        records = []
        for offset in range(phases):
            # First column is phase zero, i.e. the final frame of each period.
            profile = frames[(offset - 1) % phases :: phases].mean(axis=0)
            rows = prod.stress.side(profile[:, :12], table, layer, 1 - 2 * i)["rows"]
            terms = band(rows, shear[i, :, 0], table, height.LOWER, height.UPPER)
            records.append(
                {
                    k: terms[k]
                    for k in ("excess", "center_minus_face", "resolved", "sgs")
                }
            )
        data[wall] = records
    return data


def mature(log, table):
    record = json.loads((HERE / "v31_reuse_20261216/window.json").read_text())
    start, stop = 720000, 840000
    if prod.analyze([log], table, start, stop, 100, 5) != record:
        raise ValueError("Mature H48 record differs from the archived production run")
    layer, profiles, impulses, endpoints = prod.reduce_planes(
        [log], start, stop, 100, 5
    )
    frames = snapshots(log, start, stop, 100, profiles)
    return dict(
        full=analyze_window(profiles, impulses, endpoints, table, layer, 0, 5, 60),
        spacing={
            str(100 * k): cadence(frames, impulses, endpoints, table, layer, k)
            for k in (2, 4, 10)
        },
    )


def run(folder, archive, continuation):
    source = json.loads((HERE / "height_20261216/results.json").read_text())
    table = prod.stress.reference(archive)
    results = {
        "arrival_checks": {
            str(h): check_arrivals(archive / "flux_final", h) for h in (32, 48)
        }
    }
    for half in (28, 36):
        name = f"h{half}"
        saved = source[name]
        log = folder / name / "resume.log"
        digest = sha256()
        with log.open("rb") as stream:
            for data in iter(lambda: stream.read(1048576), b""):
                digest.update(data)
        if digest.hexdigest() != saved["health"][1]["log_sha256"]:
            raise ValueError("Expected the matched-height continuation")
        layer, profiles, impulses, endpoints = prod.reduce_planes(
            [log], 20 * 250 * half, 60 * 250 * half, 200, 20
        )
        if len(profiles[0]) != 2 * half or (layer - 0.5) / half != height.HEIGHT:
            raise ValueError("Unexpected production grid")

        def measure(first, last, reference):
            data = analyze_window(
                profiles, impulses, endpoints, table, layer, first, last, 20
            )
            if data["end"] * 250 * half != reference["end"]:
                raise ValueError("Window misalignment")
            for wall in ("low", "high"):
                if (
                    abs(
                        data[wall]["common"]["excess"]
                        - reference[wall]["excess_increment"]
                    )
                    > 1e-11
                ):
                    raise ValueError("Common-height velocity mismatch")
            return data

        results[name] = dict(
            long_blocks=[
                measure(i, i + 5, w)
                for i, w in zip((5, 10, 15), saved["long_blocks"], strict=True)
            ],
            windows=[measure(i, i + 1, w) for i, w in enumerate(saved["windows"], 15)],
        )
        frames = snapshots(
            log, 50 * 250 * half, 60 * 250 * half, height.INTERVAL, profiles[15:]
        )
        decimated = cadence(
            frames,
            impulses[15:],
            endpoints[15:],
            table,
            layer,
            50 * half // height.INTERVAL,
        )
        for wall in ("low", "high"):
            if (
                abs(
                    decimated[wall][0]["excess"]
                    - saved["common_times"][wall]["excess_increment"]
                )
                > 1e-11
            ):
                raise ValueError("Decimated velocity mismatch")
        results[name]["cadence"] = decimated
    results["h48"] = mature(continuation, table)
    return results


def window(logs, reference, begin, end, interval, lower, upper):
    table = prod.stress.reference(reference)
    layer, profiles, impulses, endpoints = prod.reduce_planes(
        logs, begin, end, interval, 1
    )
    half = profiles.shape[1] // 2
    unit = half / prod.stats.FRICTION
    result = decompose(
        profiles[0],
        impulses[0],
        endpoints[1] - endpoints[0],
        end - begin,
        table,
        layer,
        begin / unit,
        end / unit,
        lower,
        upper,
    )
    return dict(
        half=half,
        layer=layer,
        begin_step=begin,
        end_step=end,
        interval=interval,
        samples=(end - begin) // interval,
        lower=lower,
        upper=upper,
        friction_times=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    analyze = commands.add_parser(
        "window", help="Analyze a production V3.1 channel window"
    )
    analyze.set_defaults(action=window)
    analyze.add_argument("logs", nargs="+", type=Path)
    analyze.add_argument("--reference", required=True, type=Path)
    for name in ("begin", "end", "interval"):
        analyze.add_argument("--" + name, type=int, required=True)
    analyze.add_argument("--lower", type=float, default=height.LOWER)
    analyze.add_argument("--upper", type=float, default=height.UPPER)
    check = commands.add_parser(
        "replay", help="Repeat archived production and short-window checks"
    )
    check.set_defaults(action=run)
    check.add_argument("folder", type=Path)
    check.add_argument("archive", type=Path)
    check.add_argument("continuation", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    print(json.dumps(action(**args), indent=2, allow_nan=False))
