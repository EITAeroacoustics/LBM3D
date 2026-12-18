"""Offline V3.1 velocity increments and stress partition in wall units."""

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path

if __package__:
    from . import channel_stresses as stress
else:
    import channel_stresses as stress

HERE = Path(__file__).resolve().parent
RE_TAU = 587.19


def interpolate(table, y):
    if not table[0][0] <= y <= table[-1][0]:
        raise ValueError("Outside reference")
    i = bisect_left(table, (y,))
    if table[i][0] == y:
        return table[i][1]
    a, b = table[i - 1 : i + 1]
    return a[1] + (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0])


def cell_average(table, lo, hi):
    if not lo < hi:
        raise ValueError("Invalid cell")
    nodes = [(lo, interpolate(table, lo))]
    nodes.extend((r[0], r[1]) for r in table if lo < r[0] < hi)
    nodes.append((hi, interpolate(table, hi)))
    return fsum((b - a) * (u + v) / 2 for (a, u), (b, v) in zip(nodes, nodes[1:])) / (
        hi - lo
    )


def velocity_bias(table, profile, layer):
    half = len(profile)
    if not 3 <= layer <= half or not all(map(isfinite, profile)):
        raise ValueError("Invalid profile or sample")
    point = [
        u - interpolate(table, (i + 0.5) / half) for i, u in enumerate(profile[:layer])
    ]
    box = [
        u - cell_average(table, i / half, (i + 1) / half)
        for i, u in enumerate(profile[:layer])
    ]
    return dict(
        sample_y=(layer - 0.5) / half,
        point_bias=point,
        cell_bias=box,
        point_excess=point[-1] - point[1],
        cell_excess=box[-1] - box[1],
    )


def matched_band(table, profile):
    # From H32 layer 2 to H64 layer 9. Also project DNS onto the same
    # grid before interpolation to isolate the observation error.
    half = len(profile)
    cells = [((i + 0.5) / half, u) for i, u in enumerate(profile)]
    sampled = [(y, interpolate(table, y)) for y, _ in cells]
    limits = (1.5 / 32, 8.5 / 64)

    def pair(points):
        return [interpolate(points, x) for x in limits]

    actual = pair(cells)
    direct = pair(table)
    projected = pair(sampled)

    def excess(ref):
        return (actual[1] - actual[0]) - (ref[1] - ref[0])

    return dict(
        y=limits,
        velocity=actual,
        dns=direct,
        projected_dns=projected,
        excess=excess(direct),
        projected_excess=excess(projected),
    )


def increment(a, b):
    # J = integral by endpoint trapezoid in y+. T = M + S - uv.
    # The identity retains the quadrature residual on BOTH profiles.
    width = RE_TAU * (b["y"] - a["y"])
    if not width > 0:
        raise ValueError("Unordered planes")

    def integral(fn):
        return 0.5 * width * (fn(a) + fn(b))

    du = b["u_plus"] - a["u_plus"]
    dns = b["mkm_u_plus"] - a["mkm_u_plus"]
    mol = integral(lambda r: r["molecular_plus"])
    dns_mol = integral(lambda r: r["mkm_total_plus"] + r["mkm_uv_uw_vw_plus"][0])
    terms = dict(
        total=integral(lambda r: r["total_plus"] - r["mkm_total_plus"]),
        resolved=integral(lambda r: r["uv_plus"] - r["mkm_uv_uw_vw_plus"][0]),
        sgs=-integral(lambda r: r["sgs_plus"]),
        pilot_remainder=du - mol,
        reference_correction=dns_mol - dns,
    )
    if not isclose(fsum(terms.values()), du - dns, rel_tol=0, abs_tol=1e-11):
        raise ValueError("Inconsistent shear partition")
    return dict(du=du, dns=dns, excess=du - dns, **terms)


def budget(rows, layer):
    if not 3 <= layer <= len(rows):
        raise ValueError("Need at least two intervals")
    links = [increment(a, b) for a, b in zip(rows[: layer - 1], rows[1:layer])]
    result = {k: fsum(row[k] for row in links[1:]) for k in links[0]}
    return dict(links=links, second_to_sample=result)


def replay(log, table, run):
    digest = sha256()
    with log.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            digest.update(data)
    if digest.hexdigest() != run["log_sha256"]:
        raise ValueError("Different trajectory")
    half, layer = run["half"], run["layer"]
    end = run["tail"]["end"]
    start = run["tail"]["integral"]["begin"]
    interval = run["interval"]
    windows = [w["end"] for w in run["windows"]]
    width = round(2 * half / stress.stats.FRICTION)
    if windows != list(range(start + width, end + 1, width)) or len(windows) != 5:
        raise ValueError("Expected five two-time windows")
    totals = [[0.0] * 12 for _ in range(2 * half)]
    result = {k: [] for k in ("low", "high")}
    count = 0
    for t, planes in stress.frames(log, half, interval, end):
        if t <= start:
            continue
        count += 1
        for sums, plane in zip(totals, planes):
            for i, val in enumerate(plane):
                sums[i] += val
        if t not in windows:
            continue
        profile = [[v / count for v in row] for row in totals]
        for label, sign in (("low", 1), ("high", -1)):
            rows = stress.side(profile, table, layer, sign)["rows"]
            values = budget(rows, layer)["second_to_sample"]
            probes = run["walls"][label]["windows"][len(result[label])]["delta_u_plus"]
            if abs(values["excess"] - (probes[2] - probes[1])) > 1e-11:
                raise ValueError("Inconsistent sample window")
            result[label].append(dict(end=t, **values))
        totals = [[0.0] * 12 for _ in range(2 * half)]
        count = 0
    return result


def analyze(log, folder, report=HERE / "v31_20261216/h32l5.json"):
    run = json.loads(report.read_text())
    archive = (HERE / "control_20261215/channel.json").read_bytes()
    if (
        sha256(archive).hexdigest() != run["archive_sha256"]
        or run["dns_sha256"] != stress.compare_mkm.CHECKSUMS
        or (run["half"], run["layer"]) not in ((32, 5), (48, 7))
        or run["interval"] != 100
        or run["wide"]
        or not run["asymmetric"]
        or not run["box_mode"]
        or run["tail"]["end"] < round(60 * run["half"] / stress.stats.FRICTION)
        or run["tail"]["end"] % round(10 * run["half"] / stress.stats.FRICTION)
    ):
        raise ValueError("Unexpected pilot or archive")
    table = stress.reference(folder)
    windows = replay(log, table, run)
    current = {}
    for key, w in run["walls"].items():
        rows = w["rows"]
        if len(rows) != run["half"]:
            raise ValueError("Unexpected plane count")
        profile = [r["u_plus"] for r in rows]
        check = velocity_bias(table, profile, run["layer"])
        values = budget(rows, run["layer"])
        if run["half"] == 48:
            values["band"] = matched_band(table, profile)
        if abs(check["point_excess"] - values["second_to_sample"]["excess"]) > 1e-11:
            raise ValueError("Inconsistent MKM reference")
        current[key] = dict(**values, **check, windows=windows[key])
    old = {}
    for name, r in json.loads(archive)["runs"].items():
        half = r["last"]["half"]
        layer = r["last"]["layer"]
        old[name] = {}
        for period in ("time_10_20", "last"):
            if period not in r:
                continue
            data = r[period]
            rows = data["folded_y_u_minus_uv_vrms"]
            if len(rows) != half or any(
                abs(row[0] - (i + 0.5) * RE_TAU / half) > 1e-9
                for i, row in enumerate(rows)
            ):
                raise ValueError("Different archive coordinates")
            end = data["tail"]["end"] * stress.stats.FRICTION / half
            if end not in (20, 60) or str(int(end)) in old[name]:
                raise ValueError("Unexpected observation time")
            profile = [row[1] for row in rows]
            old[name][str(int(end))] = dict(
                **velocity_bias(table, profile, layer),
                band=matched_band(table, profile),
            )
    return dict(
        report_sha256=sha256(report.read_bytes()).hexdigest(),
        log_sha256=run["log_sha256"],
        walls=current,
        archive_by_end_time=old,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("mkm", type=Path)
    parser.add_argument("--report", type=Path, default=HERE / "v31_20261216/h32l5.json")
    args = parser.parse_args()
    print(
        json.dumps(analyze(args.log, args.mkm, args.report), indent=2, allow_nan=False)
    )
