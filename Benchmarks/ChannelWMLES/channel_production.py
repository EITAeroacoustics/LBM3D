"""Fixed-drive analysis of production profile snapshots and wall integrals."""

import argparse
from dataclasses import dataclass
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

if __package__:
    from . import channel_stresses as stress, statistics_window as stats
else:
    import channel_stresses as stress
    import statistics_window as stats

FIELDS = "u v uv vv rho w uu ww uw vw mol_xy sgs_xy rho_u rho_w mol_zy sgs_zy".split()
WALL = "low_x high_x low_z high_z".split()


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def sampled_state(row, half, *, domain=(6, 2, 3)):
    """Validate one fixed-drive channel sample before any time subsampling."""
    values = [
        float(row[key])
        for key in ("max_ma", "min_f", "min_rho", "mean_rho", "mean_kinetic")
    ]
    ma, minimum, rho, mean, energy = values
    if (
        not all(map(isfinite, values))
        or int(row["cells"]) != domain[0] * domain[1] * domain[2] * half**3
        or int(row["nonfinite"])
        or not 0 <= ma < 0.3
        or min(minimum, rho, mean, energy) <= 0
    ):
        raise ValueError("Invalid sampled channel state")
    return ma, minimum, mean


@dataclass(frozen=True)
class Reference:
    re_tau: float = 587.19
    bulk_plus: float = stats.BULK_PLUS
    cf: float = stats.CF
    name: str = "mkm"
    domain: tuple[int, int, int] = (6, 2, 3)


def events(path, *, reference=Reference()):
    """Read a single complete run, buffering at most one profile."""
    header = {}
    plane = []
    previous = None
    frame = None
    wall_end = None
    finished = False
    with path.open() as source:
        for line in source:
            tag = line.partition(" ")[0]
            if tag in ("TURBULENCE", "CLOSURE", "SPALDING", "LBM_RUN"):
                if tag in header or ("LBM_RUN" in header):
                    raise ValueError("Duplicate run header")
                header[tag] = fields(line)
                if tag == "LBM_RUN":
                    if not {"TURBULENCE", "CLOSURE", "SPALDING"} <= header.keys():
                        raise ValueError("Missing channel model header")
                    run = header[tag]
                    nx, ny, nz = map(int, run["cells"].split(","))
                    half = ny // 2
                    dt = float(run["dt"])
                    if (
                        not half
                        or (nx, ny, nz) != tuple(n * half for n in reference.domain)
                        or not isclose(dt * half, 1)
                        or not isclose(
                            float(run["nu"]), stats.FRICTION / reference.re_tau
                        )
                        or tuple(map(float, run["force"].split(",")))
                        != (stats.DRIVE, 0.0, 0.0)
                        or header["TURBULENCE"]["model"] != "smagorinsky"
                        or header["TURBULENCE"]["wall"] != "spalding"
                        or float(header["TURBULENCE"]["cs"]) != 0.1
                        or float(header["SPALDING"]["kappa"]) != 0.4
                        or float(header["SPALDING"]["B"]) != 5.5
                        or float(header["CLOSURE"]["filter_width_ratio"]) != 1.0
                        or not 1 <= int(header["SPALDING"]["sample_layer"]) <= half
                    ):
                        raise ValueError("Expected the selected fixed-drive channel")
                    yield (
                        "setup",
                        (
                            half,
                            int(header["SPALDING"]["sample_layer"]),
                            header["CLOSURE"],
                            header["SPALDING"],
                            run["prob_lo"],
                            run["prob_hi"],
                        ),
                    )
            elif tag == "PLANAR_PROFILE":
                row = fields(line)
                step = int(row["step"])
                if (
                    "LBM_RUN" not in header
                    or finished
                    or int(row["j"]) != len(plane)
                    or (plane and step != frame)
                    or (previous is not None and step <= previous)
                ):
                    raise ValueError("Unordered channel profile")
                frame = step
                plane.append([float(row[key]) for key in FIELDS])
                if len(plane) == ny:
                    data = np.array(plane)
                    if not np.isfinite(data).all() or np.min(data[:, 4]) <= 0:
                        raise ValueError("Invalid profile moments")
                    if previous is None:
                        wall_end = step
                    previous = step
                    yield "frame", (step, data)
                    plane = []
            elif tag == "PLANAR_WALL_ACTUAL":
                row = fields(line)
                a, b = int(row["begin"]), int(row["end"])
                values = np.array([float(row[key]) for key in WALL])
                if (
                    finished
                    or plane
                    or wall_end != a
                    or b <= a
                    or not isclose(float(row["duration"]), dt * (b - a))
                    or not np.isfinite(values).all()
                ):
                    raise ValueError("Missing or overlapping wall impulse")
                wall_end = b
                yield "wall", (a, b, values)
            elif line.startswith("# completed step="):
                if (
                    finished
                    or plane
                    or int(fields(line)["step"]) != previous
                    or previous != wall_end
                ):
                    raise ValueError("Incomplete final profile or wall window")
                finished = True
    if not finished:
        raise ValueError("Missing completion record")


def reduce_runs(logs, begin, end, interval, blocks, *, reference=Reference()):
    layer, means, walls, planes = reduce_planes(
        logs, begin, end, interval, blocks, reference=reference
    )
    return layer, means, walls, planes.mean(axis=1)


def reduce_planes(logs, begin, end, interval, blocks, *, reference=Reference()):
    """Preserve rho*u and rho*w per plane at window boundaries only."""
    if (
        begin < 0
        or end <= begin
        or min(interval, blocks) <= 0
        or begin % interval
        or (end - begin) % (interval * blocks)
    ):
        raise ValueError("Select aligned complete windows")
    width = (end - begin) // blocks
    previous = last = setup = None
    expected = begin
    for path in logs:
        first = True
        for kind, event in events(path, reference=reference):
            if kind == "setup":
                if setup is None:
                    setup = event
                    half, layer = event[:2]
                    sums = np.zeros((blocks, 2 * half, len(FIELDS)))
                    impulse = np.zeros((blocks, 4))
                    endpoints = np.zeros((blocks + 1, 2 * half, 2))
                if setup != event:
                    raise ValueError("Channel configuration changed")
            elif kind == "frame":
                t, frame = event
                if first and previous is not None:
                    if previous != t or not np.allclose(
                        last, frame, rtol=0, atol=1e-12
                    ):
                        raise ValueError(
                            "Restart profile does not match previous final state"
                        )
                    first = False
                    continue
                first = False
                previous, last = t, frame
                # Additional off-cadence checkpoint frames must not bias statistics.
                if not begin <= t <= end or t % interval:
                    continue
                if t != expected:
                    raise ValueError("Missing scheduled profile")
                expected += interval
                if (t - begin) % width == 0:
                    endpoints[(t - begin) // width] = frame[:, 12:14]
                if t > begin:
                    sums[(t - begin - 1) // width] += frame
            else:
                a, b, values = event
                if b <= begin or a >= end:
                    continue
                index = (a - begin) // width
                if a < begin or b > begin + (index + 1) * width:
                    raise ValueError("A wall integral straddles a statistics boundary")
                impulse[index] += (b - a) * values
    if expected != end + interval:
        raise ValueError("Incomplete statistics window")
    return layer, sums / (width // interval), impulse / width, endpoints


def analyze(logs, table, begin, end, interval, blocks, *, reference=Reference()):
    layer, means, walls, ends = reduce_runs(
        logs, begin, end, interval, blocks, reference=reference
    )
    return summarize(table, begin, end, interval, layer, means, walls, ends, reference)


def summarize(table, begin, end, interval, layer, means, walls, ends, reference):
    """Compute stress from pooled raw moments, retaining endpoint momentum."""
    blocks = len(means)
    half = means.shape[1] // 2

    def report(profile, wall, start, stop, steps, detail):
        bulk = float(profile[:, 0].mean())
        if bulk <= 0:
            raise ValueError("Expected a positive fixed-drive bulk speed")
        slope = half * (stop - start) / steps
        tx, tz = wall.reshape(2, 2).mean(axis=1)
        result = dict(
            bulk=bulk,
            bulk_error=bulk / (reference.bulk_plus * stats.FRICTION) - 1,
            wall=wall.tolist(),
            cf=2 * tx / bulk**2,
            cf_error=2 * tx / bulk**2 / reference.cf - 1,
            balance=(slope[0] + tx) / stats.DRIVE - 1,
            balance_z=(slope[1] + tz) / stats.DRIVE,
        )
        for label, sign in (("low", 1), ("high", -1)):
            side = stress.side(
                profile[:, :12],
                table,
                layer,
                sign,
                bulk_plus=reference.bulk_plus,
                name=reference.name,
            )
            if detail:
                for j, row in enumerate(side["rows"]):
                    values = profile[j if sign == 1 else -1 - j]
                    row["molecular_zy_plus"] = sign * values[14] / stats.DRIVE
                    row["sgs_zy_plus"] = sign * values[15] / stats.DRIVE
            else:
                del side["rows"]
            result[label] = side
        return result

    width = (end - begin) // blocks
    return dict(
        begin=begin,
        end=end,
        interval=interval,
        half=half,
        layer=layer,
        friction_times=(end - begin) * stats.FRICTION / half,
        wall_order=WALL,
        windows=[
            dict(
                end=begin + (n + 1) * width,
                **report(means[n], walls[n], ends[n], ends[n + 1], width, False),
            )
            for n in range(blocks)
        ],
        full=report(
            means.mean(axis=0), walls.mean(axis=0), ends[0], ends[-1], end - begin, True
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    for option in ("begin", "end", "interval"):
        parser.add_argument("--" + option, type=int, required=True)
    parser.add_argument("--blocks", type=int, default=5)
    args = parser.parse_args()
    result = analyze(
        args.logs,
        stress.reference(args.reference),
        args.begin,
        args.end,
        args.interval,
        args.blocks,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
