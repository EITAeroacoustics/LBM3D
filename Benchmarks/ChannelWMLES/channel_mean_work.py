"""Screen channel mean shear work using wall-local, time-averaged plane records."""

import argparse
from bisect import bisect_left
import json
from math import isclose, isfinite
from pathlib import Path

if __package__:
    from . import compare_mkm
else:
    import compare_mkm

HALF = 48
LAYER = 7
H_PLUS = 587.19 / HALF


def components(row):
    # Wall-local uv is negative for positive momentum transport to the wall.
    turbulent = row["sgs_plus"] - row["uv_plus"]
    molecular = row["molecular_plus"]
    reference_t = -row["mkm_uv_uw_vw_plus"][0]
    reference_m = row["mkm_total_plus"] - reference_t
    for a, b in (
        (turbulent + molecular, row["total_plus"]),
        (row["u_plus"] - row["mkm_u_plus"], row["delta_u_plus"]),
        (
            molecular - reference_m + turbulent - reference_t,
            row["delta_mkm_total_plus"],
        ),
    ):
        if not isfinite(a) or not isclose(a, b, rel_tol=0.0, abs_tol=1e-13):
            raise ValueError("Inconsistent plane moments")
    return molecular, turbulent, reference_m, reference_t


def clipped_work(table, lower, upper):
    # Retain all interior knots and clip both endpoints by linear interpolation.
    ends = []
    for y in (lower, upper):
        index = bisect_left(table, (y,))
        if not 0 < index < len(table):
            raise ValueError("Interval out of range")
        a, b = table[index - 1 : index + 1]
        f = (y - a[0]) / (b[0] - a[0])
        u, t = [a[k] + f * (b[k] - a[k]) for k in (1, 2)]
        ends.append((y, u, t))
    if lower >= upper:
        raise ValueError("Unordered endpoints")
    nodes = [ends[0], *(r for r in table if lower < r[0] < upper), ends[1]]
    return sum(
        (a[2] + b[2]) * (b[1] - a[1]) / 2 for a, b in zip(nodes, nodes[1:])
    ), ends


def dns_segment(table, left, right):
    value, ends = clipped_work(table, left["y"], right["y"])
    for row, (_, u, t) in zip((left, right), ends):
        if not isclose(u, row["mkm_u_plus"], rel_tol=0, abs_tol=1e-13) or not isclose(
            t, -row["mkm_uv_uw_vw_plus"][0], rel_tol=0, abs_tol=1e-13
        ):
            raise ValueError("Different MKM endpoint")
    return value


def matched_work(folder, table):
    # Intersection of second-cell to sampling-cell heights over all three runs.
    lower, upper = 1.5 / 32, 3.5 / 32
    ref, _ = clipped_work(table, lower, upper)
    result = dict(lower=lower, upper=upper, native_reference_work=ref)
    for half, layer, path in (
        (32, 4, "v31_sampling_20261216/h32l4.json"),
        (32, 5, "v31_20261216/h32l5.json"),
        (48, 7, "v31_resume_20261216/h48t60.json"),
    ):
        data = json.loads((folder / path).read_text())
        if (
            data["half"],
            data["layer"],
            data["interval"],
            data["tail"]["integral"]["begin"],
            data["tail"]["end"],
        ) != (half, layer, 100, 50 * 250 * half, 60 * 250 * half):
            raise ValueError("Wrong trajectory or averaging window")
        walls = {}
        for wall in ("low", "high"):
            rows = data["walls"][wall]["rows"]
            if len(rows) != half or any(
                r["y"] != (i + 0.5) / half for i, r in enumerate(rows)
            ):
                raise ValueError("Invalid grid")
            samples = [(r["y"], r["u_plus"], components(r)[1]) for r in rows]
            coarse = [(r["y"], r["mkm_u_plus"], components(r)[3]) for r in rows]
            value, _ = clipped_work(samples, lower, upper)
            aligned, _ = clipped_work(coarse, lower, upper)
            walls[wall] = dict(
                work=value,
                aligned_reference_work=aligned,
                relative_error=value / ref - 1,
            )
        result[f"h{half}l{layer}"] = walls
    return result


def side(rows, table):
    if len(rows) != HALF or any(r["y"] != (i + 0.5) / HALF for i, r in enumerate(rows)):
        raise ValueError("Expected ordered half-channel profile")
    values = [components(r) for r in rows]
    cells = []
    for i, (m, t, m_ref, t_ref) in enumerate(values[:LAYER]):
        cells.append(
            dict(
                layer=i + 1,
                delta_u=rows[i]["delta_u_plus"],
                molecular_difference=m - m_ref,
                turbulent_difference=t - t_ref,
                total_difference=m + t - m_ref - t_ref,
                mean_work=t * m,
                reference_work=t_ref * m_ref,
            )
        )
    # Segment work integrates the trapezoidal turbulent shear against dU.
    # Repeat with the mean of the two molecular shear values as gradient.
    segments = []
    for i in range(LAYER - 1):
        a, b = rows[i : i + 2]
        m, t, m_ref, t_ref = [(x + y) / 2 for x, y in zip(values[i], values[i + 1])]
        du = b["u_plus"] - a["u_plus"]
        du_ref = b["mkm_u_plus"] - a["mkm_u_plus"]
        # Exact symmetric decomposition of the product difference.
        segments.append(
            dict(
                start=i + 1,
                native_reference_work=dns_segment(table, a, b),
                work=t * du,
                reference_work=t_ref * du_ref,
                velocity_term=(t + t_ref) * (du - du_ref) / 2,
                shear_term=(t - t_ref) * (du + du_ref) / 2,
                moment_work=t * m * H_PLUS,
                reference_moment_work=t_ref * m_ref * H_PLUS,
            )
        )
    return dict(
        cells=cells,
        segments=segments,
        integrals={
            f"{i + 1}_to_{LAYER}": {
                key: sum(s[key] for s in segments[i:])
                for key in (
                    "work",
                    "native_reference_work",
                    "reference_work",
                    "velocity_term",
                    "shear_term",
                    "moment_work",
                    "reference_moment_work",
                )
            }
            for i in (0, 1)
        },
    )


def evaluate(mkm):
    table = compare_mkm.reference(mkm)
    folder = Path(__file__).resolve().parent
    prod = json.loads((folder / "v31_reuse_20261216/window.json").read_text())
    pilot = json.loads((folder / "v31_uncertainty_20261216/h48t90.json").read_text())
    for data, start, end in ((prod, 720000, 840000), (pilot, 960000, 1080000)):
        if (data["half"], data["layer"], data["interval"]) != (HALF, LAYER, 100) or [
            w["end"] for w in data["windows"]
        ] != list(range(start + 24000, end + 1, 24000)):
            raise ValueError("Unexpected window, sampling interval or layer")
    if (
        prod["begin"] != 720000
        or prod["end"] != 840000
        or pilot["tail"]["integral"]["begin"] != 960000
        or pilot["tail"]["end"] != 1080000
    ):
        raise ValueError("Invalid full-window endpoints")
    result = {
        name: {wall: side(data[wall]["rows"], table) for wall in ("low", "high")}
        for name, data in (
            ("production_60_70", prod["full"]),
            ("pilot_80_90", pilot["walls"]),
        )
    }
    result["matched_50_60"] = matched_work(folder, table)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mkm", type=Path)
    print(json.dumps(evaluate(parser.parse_args().mkm), indent=2, allow_nan=False))
