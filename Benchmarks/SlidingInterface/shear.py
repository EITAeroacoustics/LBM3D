"""Shear-wave metrics for Pgram and archived SI runs."""

import math

from .run import (
    DISK_POINTS,
    SIDE_METHODS,
    SURFACE_MODES,
    side_options,
    polar_options,
    _measure,
    disk_links,
    relaxation_options,
    side_plan,
    side_points,
)


ZONES = ("all", "side", "disk", "rim", "bulk")
MIN_ORDER = 1.8


def _disk_points(mode, periodic):
    if periodic and mode not in ("ref", "pair", "unified", *SIDE_METHODS):
        raise ValueError("Periodic runs have no end disks")
    return (
        0
        if periodic or mode in SURFACE_MODES
        else (20 if polar_options(mode) else DISK_POINTS[mode])
    )


def surface_shape(mode, periodic, shape, tau=1, cs=0):
    if relaxation_options(tau, cs):
        if periodic or shape not in (None, 1) or mode not in ("ref", *SURFACE_MODES):
            raise ValueError("Variable relaxation requires a sphere or its reference")
        return 1
    if mode == "ref" and shape == 1 and not periodic:
        return 1
    if shape is not None and (mode not in SURFACE_MODES or shape not in range(1, 6)):
        raise ValueError("Select a spatial surface method for an explicit meridian")
    if mode in SURFACE_MODES and periodic:
        raise ValueError("Spatial surface reconstruction requires a closed profile")
    return shape or (0 if periodic else 2)


def _wave_rms(scale, periodic, shear_windows, tau, cs):
    k2 = (math.tau / 48) ** 2 + (0 if periodic else (math.tau / 36) ** 2)
    if (tau, cs) == (1, 0):
        return 0.02 / scale * math.exp(-k2 * 96 * shear_windows / 6) / math.sqrt(2)
    nu = (tau - 0.5) / 3
    exponent = -k2 * 96 * shear_windows * nu
    amplitude = 0.02 / scale
    decayed = amplitude * math.exp(exponent)
    if not cs:
        return decayed / math.sqrt(2)
    # The circular wave has constant speed amplitude and |S| = |k| A.
    # Integrate A' = -k² (nu + Cs² |k| A) A with the scaled wave number.
    wave_number = math.sqrt(k2) / scale
    return decayed / (1 - cs**2 * wave_number * amplitude * math.expm1(exponent) / nu)


def measure(
    log,
    mode,
    scale,
    periodic=False,
    shape=None,
    shear_windows=1,
    ring_filter=False,
    tau=1,
    cs=0,
):
    geometry = surface_shape(mode, periodic, shape, tau, cs)
    zones = (
        ("all", "equator", "poles", "transition", "bulk")
        if geometry in (1, 4)
        else ZONES
    )
    if shear_windows not in (1, 2):
        raise ValueError("Expected one or two shear windows")
    steps = 96 * shear_windows * scale**2
    links = disk_links(
        log,
        _disk_points(mode, periodic),
        12 * scale,
        **({} if periodic else polar_options(mode)),
    )
    result = _measure(
        log,
        [
            7,
            steps,
            0.001 / scale**2,
            int(mode != "ref"),
            0,
            1,
            0,
            12 * scale,
            geometry,
            0,
        ],
        False,
        surface=SURFACE_MODES.get(mode, 0),
        ring_filter=ring_filter,
        tau=tau,
        cs=cs,
    )
    # Relative to the exact wave RMS in the periodic box, not the
    # constant base flow. The same denominator is used for every subset.
    ref = _wave_rms(scale, periodic, shear_windows, tau, cs)
    per_step = {0: {}, steps: {}}
    with log.open() as stream:
        for line in stream:
            if not line.startswith("SI_SHEAR "):
                continue
            _, step, zone, count, rms, peak = line.split()
            rows = per_step[int(step)]
            z, n, e, m = int(zone), int(count), float(rms), float(peak)
            if (
                not 0 <= z < len(ZONES)
                or z in rows
                or n <= 0
                or not 0 <= e <= m
                or not math.isfinite(m)
            ):
                raise ValueError(f"{log}: invalid shear norm")
            rows[z] = (n, e, m)
    for row in per_step.values():
        size = (4 if periodic else 36) * 48**2 * scale**3
        if (
            set(row) != ({0, 1, 4} if periodic else {0, 1, 2, 3, 4})
            or row[0][0] != size
            or sum(v[0] for k, v in row.items() if k) != size
            or not math.isclose(
                row[0][1] ** 2 * size,
                sum(n * v**2 for k, (n, v, _) in row.items() if k),
                rel_tol=1e-9,
            )
        ):
            raise ValueError(f"{log}: incomplete or inconsistent shear data")
    result["disk_links"] = links
    layout = side_plan(
        log,
        side_points(mode),
        12 * scale,
        4 * scale if periodic else None,
        **side_options(mode),
    )
    if mode not in SURFACE_MODES:
        result["side"] = layout
    result["zones"] = {
        zones[k]: dict(cells=n, relative_rms=v / ref, peak=m)
        for k, (n, v, m) in per_step[steps].items()
    }
    return result


def summarize(rows):
    if len(rows) != 3:
        raise ValueError("Expected three grid resolutions")
    if len({tuple(row.get("SI_RELAXATION", [])[:2]) for row in rows}) != 1:
        raise ValueError("Cannot combine different relaxation settings")
    if len({"SI_PACKED" in row for row in rows}) != 1:
        raise ValueError("Cannot combine packed and legacy kinetic layouts")
    orders = {}
    for key in rows[0]["zones"]:
        values = [row["zones"][key]["relative_rms"] for row in rows]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Unresolved order")
        orders[key] = [
            math.log(a / b, ratio) for a, b, ratio in zip(values, values[1:], [2, 1.5])
        ]
    return dict(
        runs=rows, orders=orders, passed=all(p[1] >= MIN_ORDER for p in orders.values())
    )


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
