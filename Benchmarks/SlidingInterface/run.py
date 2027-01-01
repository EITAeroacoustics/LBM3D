"""Shared Pgram utilities and read-only checks for SI01–06 logs."""

import hashlib
import math

import numpy as np

from .stability import check_initial_speed


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stress_accuracy(lines):
    frame, moments, rings = [], [], []
    for line in lines:
        if line.startswith("SI_FRAME_BALANCE "):
            _, worst = line.split()
            frame.append(float(worst))
        if line.startswith("SI_STRESS_MOMENTS "):
            _, count, worst = line.split()
            moments.append((int(count), float(worst)))
        if line.startswith("SI_STRESS_RINGS "):
            _, scale, links, error, order = line.split()
            rings.append((int(scale), int(links), float(error), float(order)))
    if len(frame) != 1 or not 0 <= frame[0] < 1e-12:
        raise ValueError("Missing or inaccurate frame balance")
    if len(moments) != 1 or moments[0][0] != 12 or not 0 <= moments[0][1] < 1e-12:
        raise ValueError("Missing or inaccurate kinetic moment check")
    if [(r, n) for r, n, _, _ in rings] != [(1, 20736), (2, 82992), (3, 186768)]:
        raise ValueError("Incomplete stress transfer study")
    for scale, _, error, order in rings:
        if not math.isfinite(error) or error <= 0:
            raise ValueError("Invalid stress transfer error")
        expected = (
            0
            if scale == 1
            else math.log(rings[scale - 2][2] / error) / math.log(scale / (scale - 1))
        )
        if not math.isclose(order, expected, abs_tol=1e-7) or (
            scale == 3 and expected < 1.8
        ):
            raise ValueError("Inconsistent or insufficient stress convergence")
    return dict(
        SI_FRAME_BALANCE=frame[0], SI_STRESS_MOMENTS=moments[0], SI_STRESS_RINGS=rings
    )


def _accuracy(log):
    cases, orders, ratios = {}, {}, {}
    surface_errors = []
    arc_orders, arc_ratios, arcs = {}, {}, {}
    lines = log.read_text().splitlines()
    for line in lines:
        if line.startswith("SI_SURFACE_ERROR "):
            _, count, error = line.split()
            surface_errors.append((int(count), float(error)))
        if not line.startswith("SI_ACCURACY"):
            continue
        tag, *fields = line.split()
        data = dict(item.split("=") for item in fields)
        donor = data.pop("donor")
        if not all(math.isfinite(float(v)) for v in data.values()):
            raise ValueError(f"{log}: nonfinite {tag}")
        radius = int(data["radius"])
        if tag == "SI_ACCURACY":
            key = donor, radius, float(data["shift"])
            if key in cases or float(data["affine_max"]) > 1e-12:
                raise ValueError(f"{log}: duplicate or inaccurate affine prediction")
            cases[key] = float(data["cubic_over_linear"])
            arcs[key] = float(data["arc_over_linear"])
        elif tag == "SI_ACCURACY_ORDER":
            orders[f"{donor}_{radius}"] = float(data["order"])
            arc_orders[f"{donor}_{radius}"] = float(data["arc_order"])
    for side in ("inner", "outer"):
        phases = (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75)
        for r in (16, 32, 64):
            ratios[f"{side}_{r}"] = max(cases[side, r, shift] for shift in phases)
            arc_ratios[f"{side}_{r}"] = max(arcs[side, r, shift] for shift in phases)
        if (
            min(orders[f"{side}_64"], arc_orders[f"{side}_64"]) < 1.8
            or max(ratios[f"{side}_64"], arc_ratios[f"{side}_64"]) >= 1
        ):
            raise ValueError(f"{log}: fine-grid convergence or relative error failed")
    if len(cases) != 36 or len(orders) != 4:
        raise ValueError(f"{log}: incomplete accuracy study")
    if (
        len(surface_errors) != 1
        or surface_errors[0][0] != 237936
        or not 0 <= surface_errors[0][1] < 1e-9
    ):
        raise ValueError(f"{log}: incomplete or inaccurate spatial fit")
    return dict(
        **_stress_accuracy(lines),
        surface_error=surface_errors[0][1],
        orders=orders,
        worst_cubic_over_linear=ratios,
        arc_orders=arc_orders,
        worst_arc_over_linear=arc_ratios,
    )


def _load_range(loads, diameter):
    """Report excursions after the short reference run, even if the mean recovers."""
    window = [r for r in loads if r[0] > 512 * (diameter / 24) ** 2]
    if not window:
        return None
    return dict(
        first_step=window[0][0],
        count=len(window),
        min_torque=min(window, key=lambda r: r[4]),
        max_torque=max(window, key=lambda r: r[4]),
        peak_axial_force=max(window, key=lambda r: abs(r[1])),
    )


# All coupled modes here are two-node.
DISK_POINTS = {"ref": 0, "pair": 0, "rings": 40, "compact": 20, "unified": 20}


# End-disk isolation. "polar" samples 20 same-side cells per virtual node.
CAP_POINTS = {"ref": 0, "rings": 40, "compact": 20, "polar": 20}
GRADIENT_POINTS = {**CAP_POINTS, "gradient": 20}


SIDE_METHODS = ("side20", "side_curvature")
SIDE_CASES = {"ref": 0, "rings": 40, "gradient": 20, **dict.fromkeys(SIDE_METHODS, 20)}


def side_options(method):
    if method == "side_gradient":
        raise ValueError("Pure side gradient is retired")
    return dict(side_curvature=1) if method == "side_curvature" else {}


def polar_options(method):
    if method == "gradient" or method in SIDE_METHODS:
        return dict(polar=1, gradient=1)
    return dict(polar=1) if method == "polar" else {}


def side_points(mode):
    return 20 if mode == "unified" or mode in SIDE_METHODS else 40


def side_plan(log, points, radius, pitch=None, *, side_curvature=False):
    with log.open() as stream:
        rows = [line.split()[1:] for line in stream if line.startswith("SI_SIDE ")]
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError(f"{log}: missing or duplicate SI_SIDE")
    actual, templates, fits, size = map(int, rows[0])
    if actual != points or points not in (20, 40):
        raise ValueError(f"{log}: mismatched side support")
    if points == 40:
        if templates or fits or size:
            raise ValueError(f"{log}: unexpected compact side plan")
    elif min(templates, fits, size) <= 0 or fits % 4 or fits < 4 * templates:
        raise ValueError(f"{log}: incomplete side quadrants")
    elif pitch is not None and (
        templates != 2 * math.ceil(math.pi * radius / 2)
        or fits != 4 * pitch * templates
    ):
        raise ValueError(f"{log}: wrong periodic cylinder layout")
    with log.open() as stream:
        markers = [
            line.split()[1:] for line in stream if line.startswith("SI_SIDE_GRADIENT ")
        ]
    check_side_gradients(log, markers, (actual, templates, fits, size), side_curvature)
    return dict(points=points, templates=templates, fits=fits, bytes=size)


def check_side_gradients(log, markers, layout, side_curvature):
    points, templates, fits, size = layout
    if len(markers) != int(side_curvature):
        raise ValueError(f"{log}: unexpected or missing side gradient data")
    if side_curvature:
        n, m, g, k, v, c = map(int, markers[0])
        if (
            points != 20
            or (n, m) != (templates, fits)
            or (k, v) != (templates, fits)
            or g <= 0
            or c <= 0
            or g + c >= size
        ):
            raise ValueError(f"{log}: inconsistent side gradient plan")


def disk_links(log, points, radius, *, polar=False, gradient=False):
    with log.open() as stream:
        flags = [row.split()[1:] for row in stream if row.startswith("SI_DISK ")]
    if len(flags) != 1 or len(flags[0]) != 2:
        raise ValueError(f"{log}: missing or repeated end-disk header")
    flag, count = map(int, flags[0])
    # Count the five possible outward x velocities independently in
    # doubled lattice units. Two ends, two traversal directions.
    r = 2 * radius
    expected = 0
    if points:
        expected = 4 * sum(
            (j + dy) ** 2 + (k + dz) ** 2 < r * r
            for j in range(1 - r, r, 2)
            for k in range(1 - r, r, 2)
            if j * j + k * k < r * r
            for dy, dz in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))
        )
    if flag != points or count != expected:
        raise ValueError(f"{log}: inconsistent end-disk selection")
    with log.open() as stream:
        sizes = [row.split()[1:] for row in stream if row.startswith("SI_QUADRANT ")]
    if len(sizes) != 1 or len(sizes[0]) != 3:
        raise ValueError(f"{log}: missing or repeated quadrant header")
    templates, nodes, size = map(int, sizes[0])
    quarter = sum(math.ceil(math.pi * (i + 0.5) / 2) for i in range(radius))
    with log.open() as stream:
        plans = [row.split()[1:] for row in stream if row.startswith("SI_POLAR ")]
    with log.open() as stream:
        derivatives = [
            row.split()[1:] for row in stream if row.startswith("SI_GRADIENT ")
        ]
    if len(derivatives) != int(gradient) or (gradient and not polar):
        raise ValueError(f"{log}: unexpected or missing gradient data")
    if polar:
        # One additional outer ring brackets the oblique predecessors.
        quarter += math.ceil(math.pi * (radius + 0.5) / 2)
        if points != 20 or len(plans) != 1 or any((templates, nodes, size)):
            raise ValueError(f"{log}: polar disk mixed with another plan")
        bands, weights, values, memory = map(int, plans[0])
        if (bands, weights, values) != (
            4 * radius,
            2 * quarter,
            16 * quarter,
        ) or memory <= 0:
            raise ValueError(f"{log}: incomplete polar disk")
        if gradient:
            count_weights, count_nodes, extra = map(int, derivatives[0])
            if (count_weights, count_nodes) != (
                weights,
                values,
            ) or not 0 < extra < memory:
                raise ValueError(f"{log}: inconsistent gradient plan")
    elif plans:
        raise ValueError(f"{log}: unexpected polar disk")
    elif points == 20:
        if (templates, nodes) != (2 * quarter, 16 * quarter) or size <= 0:
            raise ValueError(f"{log}: incomplete disk quadrants")
    elif templates or nodes or size:
        raise ValueError(f"{log}: unexpected compressed disk storage")
    return count


SURFACE_MODES = {"normal": 1, "spatial": 2}


def check_surface(markers, surface, count, stress=False):
    if surface not in (0, 1, 2) or len(markers) != int(bool(surface)):
        raise ValueError("Unexpected or missing SI_SURFACE")
    if not surface:
        return
    flag, n, p, values, size = markers[0]
    rows = 5 if surface == 1 else 10
    # The kinetic plan adds 64 cell indices and four stress rows per node.
    minimum = (
        n * (32 + 64 * 12 + 64 * (rows + 4) * 8) + 40 * p
        if stress
        else 20 * rows * n * 8
    )
    if (
        flag != surface
        or min(n, p) <= 0
        or any(not float(x).is_integer() for x in markers[0])
        or count != 4 * n
        or values != 4 * n * rows
        or size < values * 32 + minimum
    ):
        raise ValueError("Inconsistent SI_SURFACE")


def check_ring_filter(rows, enabled, points):
    if not enabled:
        if rows:
            raise ValueError("Unexpected SI_RING_FILTER")
        return
    if len(rows) != len(points) or sorted(r[0] for r in rows) != list(
        range(len(points))
    ):
        raise ValueError("Missing or duplicate SI_RING_FILTER")
    for row in rows:
        if (
            row[1:5] != [1, 16, 8, 3]
            or not all(math.isfinite(x) and x == int(x) for x in row)
            or not 0 < 4 * row[5] <= row[6]
            or row[6] % 4
            or row[7] <= 0
        ):
            raise ValueError("Invalid SI_RING_FILTER")
    if sorted(r[6] for r in rows) != sorted(points):
        raise ValueError("SI_RING_FILTER does not cover all donor slots")


def relaxation_options(tau, cs):
    if not (0.5 < tau <= 1 and 0 <= cs <= 0.16):
        raise ValueError("Expected 0.5 < tau <= 1 and 0 <= cs <= 0.16")
    # The original driver emits neither marker in the default experiment.
    return {} if (tau, cs) == (1, 0) else dict(tau=float(tau), cs=float(cs))


def _sphere_cells(radius):
    """Count cell centres in eight octants with doubled integer coordinates."""
    odd = range(1, 2 * radius, 2)
    return 8 * sum(
        (math.isqrt(max(0, 4 * radius**2 - y * y - z * z)) + 1) // 2
        for y in odd
        for z in odd
    )


def _measure(
    log, expected, eb, *, surface=0, ring_filter=False, transverse=None, tau=1, cs=0
):
    widths = dict(
        SI_RELAXATION=4,
        SI_PACKED=3,
        SI_STRESS_FIT=3,
        SI_TAU=3,
        SI_TRANSVERSE=2,
        SI_RING_FILTER=8,
        SI_SURFACE=5,
        SI_SURFACE_FIT=2,
        SI_SURFACE_SUPPORT=1,
        SI_PLANE_NODES=1,
        SI_ARCS=1,
        SI_CONFIG=10,
        SI_COMPLETE=6,
        SI_STATE=7,
        SI_RAW=5,
        SI_STORED=5,
        SI_EB_MIN=1,
        SI_EB_VOLUME=1,
        SI_EB_LOAD=5,
        SI_CUMULATIVE=6,
        SI_COST=8,
        SI_EB_MEAN=5,
        SI_DIAMETER=1,
        SI_CENTROID=2,
    )
    records = {tag: [] for tag in widths}
    with log.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0] not in widths:
                continue
            tag = fields[0]
            row = list(map(float, fields[1:]))
            if len(row) != widths[tag] or not all(map(math.isfinite, row)):
                raise ValueError(f"{log}: invalid {tag}")
            records[tag].append(row)

    def one(tag):
        if len(records[tag]) != 1:
            raise ValueError(f"{log}: missing or repeated {tag}")
        return records[tag][0]

    steps, coupled = expected[1], expected[3]
    end = one("SI_COMPLETE")
    states = records["SI_STATE"]
    if (
        one("SI_CONFIG") != expected
        or end[:3] != expected[:3]
        or one("SI_ARCS") != [int(expected[4] and not expected[6])]
        or [s[0] for s in states] != [0, steps]
        or states[0][1] != states[1][1]
        or any(min(s[1:3]) <= 0 for s in states)
        or any((v > 0) != bool(coupled) for v in end[3:5])
    ):
        raise ValueError(f"{log}: incomplete or mismatched run")
    if records["SI_TRANSVERSE"] != ([] if transverse is None else [transverse]):
        raise ValueError("Unexpected or missing SI_TRANSVERSE")
    if transverse is not None:
        wave, amplitude = transverse
        if (
            expected[0] != 2
            or states[0][1] != 48 * 96**2
            or wave not in (16, 24, 32, 96)
            or abs(amplitude) != 0.0001
        ):
            raise ValueError("Wrong transverse wave fixture")
        # The largest |cos| occurs half a cell from a crest.
        peak = abs(expected[9]) + abs(amplitude) * math.cos(math.pi / wave) / math.sqrt(
            3
        )
        check_initial_speed(2, peak, states[0][3])
    elif expected[0] in (1, 2, 6):
        check_initial_speed(expected[0], expected[9], states[0][3])
    if not eb:
        if any(
            rows
            for tag, rows in records.items()
            if tag.startswith("SI_EB_") or tag in ("SI_CENTROID", "SI_DIAMETER")
        ):
            raise ValueError(f"{log}: unexpected EB data")
        if expected[0] == 6 and states[0][1] != 435160:
            raise ValueError(f"{log}: invalid D24 half-way sphere domain")
    result = dict(
        SI_STATE=states,
        SI_COMPLETE=end,
        mean_density_drift=(states[1][2] - states[0][2]) / states[0][1],
    )
    stress = bool(surface and relaxation_options(tau, cs))
    check_surface(records["SI_SURFACE"], surface, end[3], stress)
    samples = records["SI_TAU"]
    if relaxation_options(tau, cs):
        if eb or expected[8] != 1 or bool(coupled) != bool(surface):
            raise ValueError(f"{log}: expected a sphere or its uncut reference")
        radius = math.ceil(expected[7])
        side = 2 * (radius + 6)
        if records["SI_PACKED"]:
            pops = _sphere_cells(radius + 3)
            tensors = (
                _sphere_cells(radius + 5) - _sphere_cells(radius - 5) if coupled else 0
            )
            if one("SI_PACKED") != [pops, tensors, side**2]:
                raise ValueError(f"{log}: mismatched SI_PACKED")
            result["SI_PACKED"] = one("SI_PACKED")
            # Full tau box, 5 int32 fields per row, double precision scratch.
            scratch = 8 * (side**3 + 19 * pops + 6 * tensors) + 20 * side**2
        else:
            # SI10 archived control stored 26 full components.
            scratch = side**3 * 26 * 8
        fits = end[3] * 4 * 6 * 8 * (2 if ring_filter else 1)
        marker = one("SI_RELAXATION")
        if marker != [tau, cs, scratch, fits]:
            raise ValueError(f"{log}: mismatched SI_RELAXATION")
        times = sorted({0, 1, steps, *range(512, steps, 512)})
        molecular = 3 * ((tau - 0.5) / 3) + 0.5
        if [row[0] for row in samples] != times or any(
            not molecular <= low <= high or (not cs and high != molecular)
            for _, low, high in samples
        ):
            raise ValueError(f"{log}: invalid or incomplete SI_TAU")
        if (
            cs
            and expected[0] == 7
            and not any(high > molecular and high > low for _, low, high in samples)
        ):
            raise ValueError(f"{log}: shear study did not exercise local relaxation")
        result.update(SI_RELAXATION=marker, SI_TAU=samples)
    elif records["SI_RELAXATION"] or records["SI_PACKED"] or samples:
        raise ValueError(f"{log}: unexpected relaxation experiment")
    if records["SI_SURFACE_SUPPORT"] or records["SI_PLANE_NODES"]:
        raise ValueError("Retired spatial trial, replay using its archived scripts")
    if records["SI_STRESS_FIT"] != ([[64, 4, 3]] if stress else []):
        raise ValueError("Mismatched kinetic stress reconstruction")
    if stress:
        result["SI_STRESS_FIT"] = one("SI_STRESS_FIT")
    fit = [64, 10] if stress else [20, 13]
    if records["SI_SURFACE_FIT"] != ([fit] if surface else []):
        raise ValueError("Mismatched spatial support or fit basis")
    if surface:
        result["SI_SURFACE_FIT"] = one("SI_SURFACE_FIT")
        result["SI_SURFACE"] = one("SI_SURFACE")
        if result["SI_SURFACE"][-1] > one("SI_COST")[5]:
            raise ValueError("Surface size exceeds total")
    cost = one("SI_COST")
    if cost[:2] != [0, 20] or min(cost[2:]) < 0:
        raise ValueError(f"{log}: incomplete step timings")
    result["SI_COST"] = cost
    if transverse is not None:
        result["SI_TRANSVERSE"] = one("SI_TRANSVERSE")
    check_ring_filter(records["SI_RING_FILTER"], ring_filter, [end[3]])
    if ring_filter:
        marker = one("SI_RING_FILTER")
        if marker[-1] + (result["SI_SURFACE"][-1] if surface else 0) > cost[5]:
            raise ValueError("SI_RING_FILTER exceeds plan bytes")
        result["SI_RING_FILTER"] = marker
    if coupled:
        cumulative = one("SI_CUMULATIVE")
        if not 0 <= cumulative[-1] <= 1:
            raise ValueError(f"{log}: exchange residual exceeds storage error estimate")
        result.update(
            SI_RAW=one("SI_RAW"), SI_STORED=one("SI_STORED"), SI_CUMULATIVE=cumulative
        )
    if eb:
        loads = records["SI_EB_LOAD"]
        if [row[0] for row in loads] != sorted(
            {1, 2, steps, *range(16, steps + 1, 16)}
        ):
            raise ValueError(f"{log}: incomplete EB loads")
        result.update(
            diameter=one("SI_DIAMETER")[0],
            mean_load=one("SI_EB_MEAN"),
            centroid=one("SI_CENTROID"),
            SI_EB_MIN=one("SI_EB_MIN")[0],
            SI_EB_VOLUME=one("SI_EB_VOLUME")[0],
            final_load=loads[-1],
            after_startup=_load_range(loads, one("SI_DIAMETER")[0]),
            mean_last_8_loads=np.mean(loads[-8:], axis=0)[1:].tolist(),
        )
        if result["SI_EB_MIN"] <= 0:
            raise ValueError(f"{log}: nonpositive EB population")
    return result


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
