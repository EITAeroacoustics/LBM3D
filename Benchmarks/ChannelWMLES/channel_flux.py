"""Check AA arrivals, collision, wall impulses and face-to-center identities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .statistics_window import DRIVE
else:
    from statistics_window import DRIVE


def peak(x):
    return float(np.max(np.abs(x)))


def audit(frames, layer, first):
    # Plane arrays are indexed by completed step, global y, x/z.
    if frames.ndim != 4 or frames.shape[2:] != (2, 11) or not np.isfinite(frames).all():
        raise ValueError("Incomplete or nonfinite plane data")
    count, ny = frames.shape[:2]
    if count < 3 or ny % 2 or not 1 <= layer <= ny // 2:
        raise ValueError("Need both AA transitions and a valid sample layer")
    m, post, up, down, up_post, down_post, round_xy, conv, shear, request, round_m = (
        np.moveaxis(frames, -1, 0)
    )
    dt = 2 / ny
    source = np.array([DRIVE * dt, 0.0])
    # Interior transport from actual arrivals, with positive flux toward +y.
    # At a wall the missing exterior departure is the encoded population
    # leaving the end cell before the wall correction.
    flux = np.empty((count - 1, ny + 1, 2))
    flux[:, 1:-1] = up[1:, 1:] - down[1:, :-1]
    flux[:, 0] = up[1:, 0] - down_post[:-1, 0]
    flux[:, -1] = up_post[:-1, -1] - down[1:, -1]
    wall = flux[:, [0, -1]] * np.array([-1, 1])[None, :, None]
    requested = request[:-1, [layer - 1, -layer]]
    residual = np.diff(m, axis=0) + np.diff(flux, axis=1) - source
    source_error = post[:-1] - m[:-1] - source
    # The two adjacent face fluxes average to half the sum of the
    # departure and next arrival xy/zy moments. The Guo-corrected
    # stress uses current arrivals, giving an endpoint term.
    incoming = up - down
    endpoint = 0.5 * np.diff(incoming, axis=0)
    centered = (conv - shear)[:-1]
    face_average = (flux[:, 1:] + flux[:, :-1]) * 0.5
    correction = 0.5 * round_xy[:-1]
    checks = dict(
        up=up[1:, 1:] - up_post[:-1, :-1],
        down=down[1:, :-1] - down_post[:-1, 1:],
        transport=residual - source_error,
        collision=source_error - round_m[:-1],
        wall=wall - requested,
        source=source_error,
        cell=residual,
        center=face_average - centered - endpoint - correction,
    )
    result = {}
    for parity in (0, 1):
        mask = (np.arange(count - 1) + first) % 2 == parity
        result[str(parity)] = {k: peak(a[mask]) for k, a in checks.items()}
    for key, values in checks.items():
        tolerance = {
            "wall": DRIVE * 0.01,
            "source": source[0] * 0.01,
            "cell": source[0] * 0.01,
        }.get(key, 1.0e-12)
        if peak(values) > tolerance:
            raise ValueError(f"{key} residual {peak(values)} above {tolerance}")
    gap = face_average - centered
    location = np.unravel_index(np.argmax(np.abs(gap)), gap.shape)
    t, j, d = map(int, location)
    return dict(
        parity_max=result,
        worst_gap=dict(
            step=first + t,
            j=j,
            tangent="xz"[d],
            gap=gap[location] / DRIVE,
            endpoint=endpoint[location] / DRIVE,
            encoding=correction[location] / DRIVE,
        ),
        peak_momentum_rounding=peak(round_m[:-1]) / source[0],
        wall_over_drive=(wall.mean(axis=0) / DRIVE).tolist(),
        peak_cell_over_source=peak(residual) / source[0],
        peak_wall_over_drive=peak(wall - requested) / DRIVE,
        instantaneous_face_gap=peak(face_average - centered) / DRIVE,
        mean_face_gap=peak((face_average - centered).mean(axis=0)) / DRIVE,
        mean_endpoint=peak((incoming[-1] - incoming[0]) / (2 * (count - 1))) / DRIVE,
        mean_rounding=peak(correction.mean(axis=0)) / DRIVE,
        plane_mean_gap=((face_average - centered).mean(axis=0) / DRIVE).tolist(),
    )


def fields(line):
    return dict(pair.split("=", 1) for pair in line.split()[1:])


def read(log, half, layer, first, steps):
    return read_frames(log, half, layer, first, steps)[0]


def read_frames(log, half, layer, first, steps):
    """Expose validated short sequences for independent balance checks."""
    if first < 0 or steps < 2 or half < 4 or half > 256 or steps > 1024:
        raise ValueError("Expected a short channel window")
    frames = np.full((steps + 1, 2 * half, 2, 11), np.nan)
    n = 0
    config = None
    resume = None
    digest = sha256()
    metrics = {}
    walls = {}
    samples = {}
    with log.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            line = raw.decode()
            if line.startswith("FLUX "):
                _, t, j, *rest = line.split()
                if (
                    (int(t) - first, int(j)) != divmod(n, 2 * half)
                    or len(rest) != 22
                    or n >= len(frames) * 2 * half
                ):
                    raise ValueError("Missing, duplicate or unordered flux plane")
                frames[int(t) - first, int(j)] = np.array(rest, dtype=float).reshape(
                    2, 11
                )
                n += 1
            elif line.startswith("SHEAR "):
                _, t, j, *parts = line.split()
                key = (int(t), int(j))
                if key in samples or len(parts) != 7:
                    raise ValueError("Duplicate or malformed shear row")
                samples[key] = float(parts[-1]) + float(parts[-2])
            elif line.startswith("CHANNEL_RESUME "):
                if resume is not None:
                    raise ValueError("Duplicate restart")
                resume = fields(line)
            elif line.startswith("CHANNEL step="):
                row = fields(line)
                t = int(row["step"])
                if t in metrics:
                    raise ValueError("Duplicate endpoint")
                metrics[t] = float(row["peak_Ma"])
            elif line.startswith("CHANNEL_WALL "):
                row = fields(line)
                t = int(row["end"])
                if t in walls:
                    raise ValueError("Duplicate integral")
                walls[t] = row
            elif line.startswith("CHANNEL_OK "):
                if config is not None:
                    raise ValueError("Repeated completion")
                config = fields(line)
    if (
        not config
        or (int(resume["step"]) if resume else 0) != first
        or [
            int(config[k])
            for k in (
                "layer",
                "contract",
                "integrate",
                "box_mode",
                "asymmetric",
                "wide",
            )
        ]
        != [layer, 0, 1, 1, 1, 0]
        or sorted(metrics) != [first, *sorted(walls)]
        or not walls
        or max(walls) != first + steps
        or not all(0 <= v < 0.3 for v in metrics.values())
    ):
        raise ValueError("Unexpected channel pilot or sampling")
    if set(samples) != {(t, j) for t in walls for j in range(2 * half)}:
        raise ValueError("Missing or unexpected shear records")
    for (t, j), value in samples.items():
        if not abs(value - frames[t - first, j, 0, 8]) < 1.0e-12:
            raise ValueError("Cannot reproduce the molecular plus SGS shear")
    report = audit(frames, layer, first)
    # Compare end samples with the full right-closed time average.
    # The convective term includes density and the full mean flow.
    indices = np.array(sorted(walls)) - first
    cadence = {}
    if np.all(np.diff(np.r_[0, indices]) == indices[0]):
        for name, series in (
            ("shear", frames[:, :, 0, 8]),
            ("net", frames[:, :, 0, 7] - frames[:, :, 0, 8]),
        ):
            delta = (series[indices].mean(axis=0) - series[1:].mean(axis=0)) / DRIVE
            near = np.r_[delta[:layer], delta[-layer:]]
            cadence[name] = dict(
                peak=peak(delta),
                near_peak=peak(near),
                rms=float(np.sqrt(np.mean(delta**2))),
            )

    begin = first
    errors = []
    for t, r in sorted(walls.items()):
        if int(r["begin"]) != begin or not 0 < float(r["min_f"]) < 1:
            raise ValueError("Invalid integral or population")
        sums = frames[begin - first : t - first][..., 9][:, [layer - 1, -layer]].sum(
            axis=0
        )
        recorded = np.array(
            [float(r[k]) for k in ("low_x", "low_z", "high_x", "high_z")]
        ).reshape(2, 2)
        if not np.isfinite(recorded).all() or peak(sums - recorded) > 1.0e-12:
            raise ValueError("Inconsistent independent wall integral")
        errors.append(peak(sums - recorded))
        begin = t
    result = dict(
        half=half,
        layer=layer,
        first=first,
        steps=steps,
        log_sha256=digest.hexdigest(),
        resume=resume,
        cadence=cadence,
        peak_sampled_ma=max(metrics.values()),
        minimum_sampled_f=min(float(w["min_f"]) for w in walls.values()),
        integral_error=max(errors),
        **report,
    )
    return result, frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    for name in ("half", "layer", "first", "steps"):
        parser.add_argument(name, type=int)
    print(json.dumps(read(**vars(parser.parse_args())), indent=2, allow_nan=False))
