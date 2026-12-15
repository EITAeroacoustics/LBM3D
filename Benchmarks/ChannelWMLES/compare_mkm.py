"""Compare complete channel windows to the pinned MKM half-channel profiles."""

import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import fmean

if __package__:
    from .statistics_window import DRIVE
else:
    from statistics_window import DRIVE

CHECKSUMS = {
    "means": "1dfe3ffc6de411c8c137add2e7276d7f8f96f5506266fe1d484d456a66bd5972",
    "reystress": "b721acac981f8e095e54213ceb623a59a84e3085e1027917c09722a9084bb112",
}


def reference(folder):
    tables = {}
    for kind, checksum in CHECKSUMS.items():
        data = (folder / f"chan590.{kind}").read_bytes()
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f"unexpected MKM profile checksum for {kind}")
        tables[kind] = [
            list(map(float, line.split()))
            for line in data.decode().splitlines()
            if line.strip() and not line.startswith("#")
        ]
    means, stresses = tables["means"], tables["reystress"]
    if len(means) != 129 or [r[:2] for r in means] != [r[:2] for r in stresses]:
        raise ValueError("mismatched DNS coordinates")
    return [(m[0], m[2], -s[5], sqrt(s[3])) for m, s in zip(means, stresses)]


def first_cell_average(table, half):
    # Sensitivity to the observation operator only. The primary comparison
    # remains the value interpolated at the lattice point.
    end = 1 / half
    hi = bisect_left(table, (end,))
    left, right = table[hi - 1], table[hi]
    last = left[1] + (right[1] - left[1]) * (end - left[0]) / (right[0] - left[0])
    points = [row[:2] for row in table[:hi]] + [(end, last)]
    return (
        sum((v + u) * (b - a) / 2 for (a, u), (b, v) in zip(points, points[1:])) / end
    )


def compare(run, table):
    profile = run["profile"]
    half = run["half"]
    if len(profile) != 2 * half or [row["j"] for row in profile] != list(
        range(2 * half)
    ):
        raise ValueError("expected an ordered two-wall profile")
    folded = []
    errors = []
    for j in range(half):
        distance = (j + 0.5) / half
        hi = bisect_left(table, (distance,))
        a, b = table[hi - 1], table[hi]
        fraction = (distance - a[0]) / (b[0] - a[0])
        target = [a[i] + fraction * (b[i] - a[i]) for i in range(1, 4)]
        lo, up = profile[j], profile[-1 - j]
        values = [
            (lo["u_plus"] + up["u_plus"]) / 2,
            (lo["minus_uv_plus"] - up["minus_uv_plus"]) / 2,
            sqrt((lo["v_rms_plus"] ** 2 + up["v_rms_plus"] ** 2) / 2),
        ]
        errors.append([v - t for v, t in zip(values, target)])
        folded.append([distance * 587.19, *values])
    summary = {k: v for k, v in run.items() if k != "profile"}
    summary["rms_plus"] = {
        k: sqrt(fmean(row[i] ** 2 for row in errors))
        for i, k in enumerate(("u", "resolved_minus_uv", "resolved_v_rms"))
    }
    summary["sample_y_plus_from_mean_tx"] = [
        run["nominal_y_plus"] * sqrt(abs(s) / DRIVE) for s in run["tail"]["stress"]
    ]
    summary["folded_y_u_minus_uv_vrms"] = folded
    if "integral" in run["tail"]:
        summary["sample_y_plus_integrated"] = [
            run["nominal_y_plus"] * sqrt(abs(s) / DRIVE)
            for s in run["tail"]["integral"]["stress"]
        ]
        # Keep individual wall velocities. Fold the upper Reynolds stress
        # with opposite sign before comparison in lower-wall coordinates.
        probes = {}
        for name, j in (
            ("first", 0),
            ("second", 1),
            ("sample", run["layer"] - 1),
            ("center", half - 1),
        ):
            y, u, uv, _ = folded[j]
            du, duv, _ = errors[j]
            probes[name] = dict(
                y_plus=y,
                u_plus=u,
                mkm_u_plus=u - du,
                lower_u_plus=profile[j]["u_plus"],
                upper_u_plus=profile[-1 - j]["u_plus"],
                resolved_minus_uv=uv,
                mkm_minus_uv=uv - duv,
            )
        summary["probes"] = probes
        summary["mkm_first_cell_average"] = first_cell_average(table, half)
        summary["outer_u_rms"] = sqrt(
            fmean(e[0] ** 2 for j, e in enumerate(errors) if (j + 0.5) / half >= 0.2)
        )
        squared = [e[0] ** 2 for e in errors]
        total = sum(squared)
        summary["first_u_squared_error_share"] = squared[0] / total if total else None
        summary["first_two_u_squared_error_share"] = (
            sum(squared[:2]) / total if total else None
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mkm", type=Path)
    parser.add_argument("windows", type=Path, nargs="+")
    args = parser.parse_args()
    table = reference(args.mkm)
    runs = [
        compare(run, table)
        for path in args.windows
        for run in json.loads(path.read_text())
    ]
    print(json.dumps(dict(dns_sha256=CHECKSUMS, runs=runs), indent=2, allow_nan=False))
