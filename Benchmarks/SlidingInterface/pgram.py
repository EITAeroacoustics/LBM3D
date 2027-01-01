"""Single-GPU Pgram shear convergence, tensor transfer, or ten-turn stability study."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from . import shear
from .run import _sha256, relaxation_options
from .stability import LIMIT, SPIN, STEPS, check_initial_speed

STABILITY_STEPS = tuple(
    sorted({96, STEPS} | {t + j for t in range(0, STEPS, 512) for j in (0, 1)})
)


# Independent R18 reference for the two supported end-disk partitions.
R18_RINGS = (4, 20, 20, 60, 60, 60, 60, 120, 120)


def ring_fragments(widths):
    if not widths:
        return 267056
    if tuple(widths) != R18_RINGS:
        raise ValueError("Unexpected R18 end disk")
    return 239600


def check_allocation(
    count, storage, geometry_bytes, shared_basis=None, state_inbox=None
):
    """Check allocated capacity, including any AMReX arena padding."""
    if state_inbox is None and geometry_bytes < 4 * count:
        raise ValueError("Undersized all-direction slot table")
    if state_inbox is not None:
        a = state_inbox
        if not (
            shared_basis is not None
            and a["states"] == (count + 1) // 2
            and a["nodes"] > 0
            and a["origins"] > 0
            and (a["offsets"] >= count or (a["offsets"] == 0 and a["origins"] >= count))
            and geometry_bytes >= a["slot_bytes"] >= 4 * a["origins"] + 2 * a["offsets"]
            and (
                shared_basis["ticket_bytes"] == 0
                if a["states"] <= a["nodes"]
                else shared_basis["ticket_bytes"] >= 32 * a["states"]
            )
        ):
            raise ValueError("Invalid all-direction inbox or native slots")
    if shared_basis is None:
        if storage < geometry_bytes + 40 * count:
            raise ValueError("Undersized dense all-direction workspace")
        return
    b = shared_basis
    if not (
        0 < b["beams"] <= count
        and 0 < b["rows"] <= count
        and b["index_bytes"] >= 4 * b["beams"]
        and b["mode_bytes"] >= 24 * b["rows"]
        and (state_inbox is not None or b["ticket_bytes"] >= 16 * count)
        and storage
        == geometry_bytes + b["index_bytes"] + b["mode_bytes"] + b["ticket_bytes"]
    ):
        raise ValueError("Invalid shared all-direction workspace")


class VolumeAudit:
    """Accept the additional study identity only in explicit remap replays."""

    def __init__(self, method=1, *, swept_rings=False):
        if method not in (1, 2, 3):
            raise ValueError("Unknown volume remap method")
        if swept_rings and method != 2:
            raise ValueError("Matched swept rings require the side-only remap")
        self.swept_rings = swept_rings
        self.name = {1: "fragment_volume", 2: "swept_volume", 3: "all_volume"}[method]
        self.swept = method == 2
        self.count = self.storage = 0
        self.geometry = {}
        self.rings = ()
        self.closure = self.peak = None

    def consume(self, fields):
        if fields[0] == "PG_RINGS":
            widths = tuple(map(int, fields[1:]))
            if (
                (self.name != "all_volume" and not self.swept_rings)
                or self.rings
                or self.count
                or not widths
                or any(x < 4 or x % 4 for x in widths)
                or any(
                    b % a or b // a not in (1, 2, 3, 5)
                    for a, b in zip(widths, widths[1:])
                )
            ):
                raise ValueError("Invalid concentric ring layout")
            self.rings = widths
            return True
        if fields[:2] == ["PG_STUDY", self.name]:
            if self.count:
                raise ValueError("Repeated volume remap identity")
            _, _, count, storage, *extra = fields
            self.count, self.storage = int(count), int(storage)
            if self.count <= 0 or (
                self.name != "all_volume" and self.storage < 20 * self.count
            ):
                raise ValueError("Invalid volume remap storage")
            if self.name == "all_volume":
                tiles, pieces, size, setup, *layout = extra
                if not (
                    0 < int(tiles) < self.count
                    and int(pieces) > 0
                    and 0 < float(setup) < math.inf
                ):
                    raise ValueError("Invalid all-direction geometry storage or timing")
                self.geometry = dict(
                    templates=int(tiles),
                    pieces=int(pieces),
                    geometry_bytes=int(size),
                    setup_seconds=float(setup),
                )
                if layout:
                    if layout[0] != "shared_basis" or len(layout) not in (6, 12):
                        raise ValueError("Unknown all-direction basis layout")
                    beams, rows, index, modes, tickets = map(int, layout[1:6])
                    self.geometry["shared_basis"] = dict(
                        beams=beams,
                        rows=rows,
                        index_bytes=index,
                        mode_bytes=modes,
                        ticket_bytes=tickets,
                    )
                    if len(layout) == 12:
                        if layout[6] != "state_inbox":
                            raise ValueError("Unknown all-direction inbox layout")
                        states, nodes, origins, offsets, slot_bytes = map(
                            int, layout[7:]
                        )
                        self.geometry["state_inbox"] = dict(
                            states=states,
                            nodes=nodes,
                            origins=origins,
                            offsets=offsets,
                            slot_bytes=slot_bytes,
                        )
                check_allocation(
                    self.count,
                    self.storage,
                    int(size),
                    self.geometry.get("shared_basis"),
                    self.geometry.get("state_inbox"),
                )
            elif extra:
                raise ValueError("Unexpected volume geometry metadata")
            return True
        if fields[0] == "PG_REMAP":
            if not self.count or self.closure is not None:
                raise ValueError("Unexpected volume remap audit")
            _, closure, peak = fields
            self.closure, self.peak = float(closure), float(peak)
            if not (0 <= self.closure < 1e-12 and 0 <= self.peak < math.inf):
                raise ValueError("Invalid volume remap closure")
            return True
        return False

    def result(self, fragments=None, *, nodes=None):
        inbox = self.geometry.get("state_inbox")
        if inbox is not None and nodes is not None and inbox["nodes"] != nodes:
            raise ValueError("Unmatched macro field size")
        if self.swept_rings and not self.rings:
            raise ValueError("Missing matched swept rings")
        if (self.name == "all_volume" or self.swept_rings) and fragments is None:
            # The disturbance and open D24 traces both use R18, 120 sectors.
            fragments = ring_fragments(self.rings)
        if self.closure is None or (
            fragments is not None
            and (
                not 0 < self.count < fragments
                if self.swept
                else fragments != self.count
            )
        ):
            raise ValueError("Missing or unmatched volume remap")
        return dict(
            fragments=self.count,
            bytes=self.storage,
            closure=self.closure,
            peak=self.peak,
            **self.geometry,
            **({"rings": self.rings} if self.rings else {}),
        )


def disturbance(log, case, steps=STEPS, *, remap=False):
    """Replay the seeded R18 diagnostic separately from uniform-flow acceptance."""
    spin, angle = {
        "aligned": (0, 0),
        "half": (0, math.pi / 120),
        "rotating": (SPIN, 0),
    }[case]
    identity = {
        "PG_CASE": (1, 2, 2, INCIDENT_PHASE, 1, spin),
        "PG_INPUT": (1, 1, angle),
        "PG_GRID": (48, 96, 96, 18, 120),
        "PG_DISTURB": (1,),
        "PG_RELAX": (0.500144, 0.16),
        "PG_COMPLETE": (steps,),
    }
    if not 1 <= steps <= STEPS:
        raise ValueError("Invalid disturbance duration")
    ticks = sorted({t for t in STABILITY_STEPS if t < steps} | {steps})
    required = set(identity)
    norms, modes, bands = {}, {}, {}
    readings = {"PG_BAND": bands, "PG_MODE": modes, "PG_POP_NORM2": norms}
    aa = 0
    study = VolumeAudit(remap) if remap else None
    with log.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or not fields[0].startswith("PG_"):
                continue
            tag = fields[0]
            if "PG_COMPLETE" not in identity or (
                "PG_CASE" in identity and tag != "PG_CASE"
            ):
                raise ValueError("Disturbance record outside run")
            if study and aa > 0 and study.consume(fields):
                continue
            if tag in required:
                data = fields[1:]
                if tag == "PG_RELAX" and (len(data) != 3 or int(data.pop()) <= 0):
                    raise ValueError("Expected allocated stress")
                if tuple(map(float, data)) != identity.pop(tag, None):
                    raise ValueError(f"Unexpected disturbance {tag}")
            elif tag in readings:
                _, time, *data = fields
                t = int(time)
                rows = readings[tag]
                values = tuple(map(float, data))
                if t in rows or not all(map(math.isfinite, values)):
                    raise ValueError(f"Invalid disturbance sample {tag} at {t}")
                rows[t] = values
            elif tag != "PG_LOCAL":
                aa = _variant(fields, True, aa, True, 2, 0.500144, True)
    if (
        identity
        or aa <= 0
        or list(norms) != ticks
        or list(bands) != ticks
        or list(modes) != ticks[1:]
    ):
        raise ValueError("Incomplete disturbance diagnostic")
    for t in ticks:
        (q,) = norms[t]
        volume, rms, peak, density = bands[t]
        if not (
            q > 0 and volume == bands[0][0] > 0 and 0 < rms <= peak and density >= 0
        ):
            raise ValueError("Invalid disturbance norm")
        if t:
            _, _, _, _, _, _, top, l2, lag, _ = modes[t]
            # PG_MODE uses momentum, PG_BAND uses velocity. Bound the
            # difference by the measured maximum absolute density offset.
            if (
                not (top > 0 and l2 > 0 and abs(lag) <= 1 + 1e-12)
                or abs(top / peak - 1) > density + 1e-12
                or abs(l2 / (rms * math.sqrt(volume)) - 1) > density + 1e-12
            ):
                raise ValueError(f"Inconsistent interface momentum at {t}")
    return dict(
        diagnostic=case,
        **({"remap": study.result()} if study else {}),
        sha256=_sha256(log),
        steps=steps,
        samples=len(ticks),
        initial_q=norms[0][0],
        final_q=norms[steps][0],
        min_q_step=min(norms, key=norms.get),
        min_q=min(norms.values())[0],
        initial_l2=modes[1][7],
        final_l2=modes[steps][7],
        max_l2_step=max(modes, key=lambda t: modes[t][7]),
        max_l2=max(row[7] for row in modes.values()),
        peak_momentum=max(row[6] for row in modes.values()),
    )


def _zones(rows, shape, scale, window, tau=1, cs=0):
    names = (
        ("all", "equator", "poles", "transition", "bulk")
        if shape in (1, 4)
        else shear.ZONES
    )
    if set(rows) != set(range(len(names))):
        raise ValueError("Incomplete Pgram zone coverage")
    total, rms, peak = rows[0]
    parts = [rows[z] for z in range(1, len(names))]
    if not (
        math.isclose(
            total,
            48 * 96**2 if window is None else 36 * 48**2 * scale**3,
            rel_tol=1e-11,
        )
        and math.isclose(total, sum(v for v, _, _ in parts), rel_tol=1e-11)
        and math.isclose(
            total * rms**2, sum(v * e**2 for v, e, _ in parts), rel_tol=1e-9
        )
        and peak == max(p for _, _, p in parts)
    ):
        raise ValueError("Inconsistent Pgram volume, RMS or peak")
    if window is None:
        # There is no travelling-wave amplitude for the uniform runs.
        return
    ref = shear._wave_rms(scale, False, window, tau, cs)
    return {
        name: dict(fluid_volume=v, absolute_rms=e, relative_rms=e / ref, peak=p)
        for name, (v, e, p) in zip(names, [rows[0], *parts])
    }


def _metadata(fields, paired, uniform, scale, angle=0.0):
    tag = fields[0]
    if tag == "PG_TANGENT":
        _, error = fields
        if not 0 <= float(error) < 1e-12:
            raise ValueError("Invalid population derivative")
        return float(error)
    if tag == "PG_LAYOUT":
        _, nodes, rows, patches, fragments, minimum, error, seconds = fields
        sizes = tuple(map(int, (nodes, rows, patches, fragments)))
        cells = 48 * 96**2 if uniform else 36 * 48**2 * scale**3
        if not (
            0 < float(minimum) <= 1
            and 0 <= float(seconds) < math.inf
            and 0 <= float(error) <= 1e-11
        ):
            raise ValueError("Invalid Pgram layout")
        if paired:
            if not (
                cells < sizes[0] <= 2 * cells
                and min(sizes[1:]) > 0
                and float(minimum) < 1
            ):
                raise ValueError("Empty or inconsistent paired Pgram layout")
        elif sizes != (cells, 0, 0, 0) or float(minimum) != 1:
            raise ValueError("Unexpected single-domain layout")
        return dict(
            nodes=sizes[0],
            rows=sizes[1],
            panels=sizes[2],
            fragments=sizes[3],
            minimum=float(minimum),
            volume_error=float(error),
            seconds=float(seconds),
        )
    if tag == "PG_PROJECTION":
        if fields[1:] != ["pair5"]:
            raise ValueError("Expected a five-moment solve on each Pgram pair")
        return "pair5"
    if tag == "PG_INPUT":
        _, case, trace, initial = fields
        if (int(case), int(trace), float(initial)) != (uniform, 1, angle):
            raise ValueError("Unexpected Pgram input")
        return dict(uniform=uniform, trace=1, initial=angle)
    if tag == "PG_GRID":
        _, nx, ny, nz, radius, pitch = fields
        grid = (int(nx), int(ny), int(nz), float(radius), int(pitch))
        expected = (
            (48, 96, 96, 18, 120)
            if uniform
            else tuple(n * scale for n in (36, 48, 48, 12, 80))
        )
        if grid != expected:
            raise ValueError("Unexpected Pgram grid, radius or sector count")
        return dict(size=grid[:3], radius=grid[3], sectors=grid[4])
    if tag == "PG_CLOSURE":
        volume, first, scaled = map(float, fields[1:])
        if not (
            0 <= volume <= 1e-11
            and 0 <= first <= 1e-11
            and 0 <= scaled < 1e-8
            and (paired or volume == first == scaled == 0)
        ):
            raise ValueError("Invalid Pgram geometry closure")
        return dict(volume_error=volume, first_error=first, scaled_error=scaled)
    if tag == "PG_DIRECT":
        raw, negative = map(float, fields[1:])
        if not (
            0 <= raw < math.inf
            and 0 <= negative < 1e-8
            and (paired or raw == negative == 0)
        ):
            raise ValueError("Invalid Pgram direct link")
        return dict(raw_scaled=raw, negative_scaled=negative)
    _, number, amount = fields
    count, volume = int(number), float(amount)
    if paired:
        if not (count > 0 and 0 < volume < math.inf):
            raise ValueError("Missing Pgram transit volume")
    elif count != 0 or volume != 0:
        raise ValueError("Unexpected single-domain transit")
    return dict(count=count, volume=volume)


TENSOR_ANGLE = 1.731


INCIDENT_STUDY = "surfel_incident_volume"
INCIDENT_PHASE = 1  # Instantaneous overlap at the middle of the step.
_STUDY_SEEN = -2
# EB and flow runs have different valid PG_STUDY records.
DIAGNOSTIC_TAGS = {
    "PG_RINGS",
    "PG_REMAP",
    "PG_DISTURB",
    "PG_POP_NORM2",
    "PG_MODE",
    "PG_MODE_STUDY",
    "PG_FORK",
    "PG_LOCAL",
    "PG_AA",
    "PG_MIX",
    "PG_FILTER",
    "PG_SMOOTH",
    "PG_SPLIT",
    "PG_DECOMP",
    "PG_CE_DIAG",
    "PG_FRAGMENT",
    "PG_BETA",
    "PG_POLE",
    "PG_RIM",
    "PG_TEST_PITCH",
}


def _variant(fields, bgk, current, paired, shape, tau, incident=False):
    if incident and fields[0] == "PG_STUDY":
        if (
            current
            or fields[1:] != [INCIDENT_STUDY]
            or not (paired and bgk and tau < 1)
        ):
            raise ValueError("Unexpected incident study identity")
        return _STUDY_SEEN
    if fields[0] == "PG_STUDY" or fields[0] in DIAGNOSTIC_TAGS:
        raise ValueError("Diagnostic Pgram run cannot certify production data")
    if fields[0] == "PG_COUPLING":
        active = paired and tau != 1
        smooth = shape in (1, 4)
        pole = 2 if paired and smooth else 3 if active and shape == 5 else 1
        rates = (0.03, 0.025 if smooth else 0.1) if active else (0, 0)
        if incident:
            rates = (0, 0)
        if (
            not bgk
            or current != (_STUDY_SEEN if incident else 0)
            or tuple(map(float, fields[1:])) != (pole, *rates)
        ):
            raise ValueError("Mismatched AA interface")
        return -1
    if fields[0] == "PG_BGK":
        _, size = fields
        if not bgk or current != -1 or int(size) <= 0:
            raise ValueError("Unexpected AA storage record")
        return int(size)
    return current


def measure(
    log,
    scale,
    shape,
    scatter,
    phase,
    paired,
    uniform=0,
    tau=1.0,
    cs=0.0,
    tensor=False,
    bgk=False,
    incident=False,
    remap=False,
    *,
    swept_rings=False,
):
    aa = 0
    if remap and not (incident and phase == INCIDENT_PHASE):
        raise ValueError("Volume remap requires midpoint incident transport")
    study = (
        VolumeAudit(remap, swept_rings=swept_rings) if remap or swept_rings else None
    )
    sides = {}
    if incident and (not bgk or not paired or tau >= 1 or phase not in range(3)):
        raise ValueError(
            "Expected paired incident AA with active stress and a valid overlap phase"
        )
    if tensor and (uniform or not paired or tau == 1 or (phase != 2 and not incident)):
        raise ValueError(
            "Tensor test requires coupled stress transfer at a supported phase"
        )
    variable = relaxation_options(tau, cs)
    law = None
    kinetic = None
    sampled = None
    if variable and (scatter != 2 or tau == 1):
        raise ValueError("Variable relaxation requires S2 and tau below one")
    if uniform and (uniform not in (1, 2) or scale != 1 or not paired):
        raise ValueError("Invalid stability configuration")
    steps = STABILITY_STEPS if uniform else (0, 96 * scale**2, 192 * scale**2)
    expected_spin = -SPIN if uniform == 2 else SPIN / scale**2
    zones = {step: {} for step in steps}
    audit, readback, metadata, states = {}, {}, {}, {}
    band, crossing = {}, {}
    required = {
        "PG_TANGENT": "tangent",
        "PG_LAYOUT": "layout",
        "PG_INPUT": "input",
        "PG_PROJECTION": "projection",
        "PG_GRID": "grid",
        "PG_CLOSURE": "closure",
        "PG_DIRECT": "direct",
        "PG_TRANSIT": "transit",
    }
    previous = -1
    started = complete = False
    with log.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] in {"PG_COUPLING", "PG_BGK", "PG_STUDY"} and (
                not started or complete
            ):
                raise ValueError("AA allocation outside run")
            if study and aa > 0 and not complete and study.consume(fields):
                continue
            aa = _variant(fields, bgk, aa, paired, shape, tau, incident)
            if fields[0] not in {
                *required,
                "PG_CASE",
                "PG_TAU",
                "PG_RELAX",
                "PG_KINETIC",
                "PG_PULSE",
                "PG_WAVE",
                "PG_TENSOR",
                "PG_TENSOR_COMPLETE",
                "PG_PACKET",
                "PG_UNIFORM",
                "PG_BAND",
                "PG_CROSS",
                "PG_ERROR",
                "PG_AUDIT",
                "PG_READBACK",
                "PG_COMPLETE",
            }:
                continue
            tag = fields[0]
            if complete or (not started and tag != "PG_CASE"):
                raise ValueError("Unexpected Pgram record outside case")
            if tag in {"PG_UNIFORM", "PG_ERROR", "PG_AUDIT", "PG_READBACK", "PG_BAND"}:
                _, time, *values = fields
                step = int(time)
                if step not in zones or step < previous:
                    raise ValueError(f"Unexpected Pgram time {step}")
                previous = step
            if tag == "PG_CASE":
                _, s, geometry, method, timing, coupled, spin = fields
                if (
                    started
                    or tuple(map(int, (s, geometry, method, timing, coupled)))
                    != (scale, shape, scatter, phase, paired)
                    or not math.isclose(float(spin), expected_spin, rel_tol=1e-12)
                ):
                    raise ValueError("Unexpected Pgram case")
                started = True
            elif tag == "PG_RELAX":
                _, base, coeff, size = fields
                if (
                    law is not None
                    or (float(base), float(coeff)) != (tau, cs)
                    or (
                        int(size) <= 0
                        if variable and (paired or not bgk)
                        else int(size) != 0
                    )
                ):
                    raise ValueError("Incorrect Pgram relaxation or stress allocation")
                law = dict(tau=tau, cs=cs, stress_bytes=int(size))
            elif tag == "PG_TAU":
                _, lo, hi = fields
                low, high = float(lo), float(hi)
                if (
                    sampled is not None
                    or not variable
                    or not tau <= low <= high < math.inf
                    or (cs == 0 and high != tau)
                    or (cs > 0 and not uniform and low == high)
                ):
                    raise ValueError("Invalid sampled relaxation")
                sampled = (low, high)
            elif tag == "PG_KINETIC":
                _, error = fields
                if kinetic is not None or not variable or not 0 <= float(error) < 1e-12:
                    raise ValueError("Incorrect Pgram collision projection")
                kinetic = float(error)
            elif tag == "PG_TENSOR" and tensor:
                _, side, count, rms, peak = fields
                if (
                    side not in ("0", "1")
                    or side in sides
                    or int(count) != metadata.get("layout", {}).get("fragments")
                    or not 0 < float(rms) < math.inf
                    or not 0 < float(peak) < math.inf
                ):
                    raise ValueError("Invalid Pgram tensor trace")
                sides[side] = dict(
                    count=int(count), relative_rms=float(rms), peak=float(peak)
                )
            elif tag == "PG_PACKET" and tensor:
                _, side, rms, local, read = fields
                name = "packet" + side
                if (
                    side not in ("0", "1")
                    or side not in sides
                    or name in sides
                    or not 0 < float(rms) < math.inf
                    or not 0 <= float(local) < 1e-12
                    or not 0 <= float(read) < 1e-12
                ):
                    raise ValueError("Invalid Pgram packet transfer")
                sides[name] = dict(
                    relative_rms=float(rms), local=float(local), readback=float(read)
                )
            elif tag == "PG_TENSOR_COMPLETE" and tensor:
                if fields[1:] != [str(scale)] or set(sides) != {
                    "0",
                    "1",
                    "packet0",
                    "packet1",
                }:
                    raise ValueError("Invalid tensor completion")
                complete = True
            elif tag in (
                "PG_PULSE",
                "PG_WAVE",
                "PG_PACKET",
                "PG_TENSOR",
                "PG_TENSOR_COMPLETE",
            ) or (tensor and tag not in required):
                raise ValueError("Not a Pgram flow study")
            elif tag in required:
                key = required[tag]
                if key in metadata:
                    raise ValueError(f"Duplicate {tag}")
                metadata[key] = _metadata(
                    fields, paired, uniform, scale, TENSOR_ANGLE if tensor else 0.0
                )
            elif tag == "PG_CROSS":
                _, side, *data = fields
                outflow, inflow, expected, peak, difference = map(float, data)
                if (
                    uniform != 2
                    or scatter != 2
                    or side not in ("0", "1")
                    or side in crossing
                    or not (
                        0 < expected < math.inf
                        and abs(outflow / expected - 1) < 1e-6
                        and abs(inflow / expected - 1) < 1e-6
                        and 0 <= peak < 1e-6
                        and 0 <= difference < 1e-12
                    )
                ):
                    raise ValueError("Invalid or missing signed through-flow")
                crossing[side] = dict(
                    outflow=outflow,
                    inflow=inflow,
                    expected=expected,
                    peak=peak,
                    readback=difference,
                )
            elif tag == "PG_BAND":
                volume, rms, peak, density = map(float, values)
                if (
                    not paired
                    or step in band
                    or not (
                        0 < volume < math.inf
                        and 0 <= rms <= peak < math.inf
                        and 0 <= density < math.inf
                    )
                    or (step == 0 and (peak or density))
                ):
                    raise ValueError("Invalid Pgram band")
                band[step] = dict(
                    volume=volume, rms=rms, peak=peak, density_peak_all=density
                )
            elif tag == "PG_UNIFORM":
                du, drho, speed = map(float, values)
                if (
                    not uniform
                    or step in states
                    or not all(0 <= v < math.inf for v in (du, drho, speed))
                    or (step == 0 and drho != 0)
                ):
                    raise ValueError(f"Invalid Pgram uniform state at step {step}")
                if not step:
                    check_initial_speed(uniform, 0, speed)
                states[step] = dict(velocity=du, density=drho, max_speed=speed)
            elif tag == "PG_ERROR":
                zone, volume, rms, peak = values
                z = int(zone)
                v, e, p = map(float, (volume, rms, peak))
                if (
                    z in zones[step]
                    or not (0 < v < math.inf and 0 <= e <= p < math.inf)
                    or (step == 0 and p != 0)
                ):
                    raise ValueError(f"Invalid Pgram norm at step {step}, zone {z}")
                zones[step][z] = v, e, p
            elif tag == "PG_AUDIT":
                residual, dm, dp, dl = map(float, values)
                if (
                    step in audit
                    or not 0 <= residual < 1e-12
                    or not 0 <= dm < 1e-11
                    or not 0 <= dp < 1e-11
                    or not abs(dl) < 1e-11
                ):
                    raise ValueError(
                        f"Pgram audit failed at step {step}: {line.strip()}"
                    )
                audit[step] = dict(local=residual, mass=dm, momentum=dp, axial=dl)
            elif tag == "PG_READBACK":
                error, periodic, total, axial = map(float, values)
                # The solver subtracts the periodic flux in extended precision.
                # Allow only rounding of the reported terms to binary64.
                if (
                    step in readback
                    or not 0 <= error < 1e-12
                    or not all(map(math.isfinite, (total, periodic, axial)))
                    or not math.isclose(
                        total - periodic,
                        axial,
                        rel_tol=0,
                        abs_tol=math.ulp(total) + math.ulp(periodic) + math.ulp(axial),
                    )
                ):
                    raise ValueError(f"Invalid Pgram readback at step {step}")
                readback[step] = dict(
                    error=error, periodic=periodic, total=total, axial=axial
                )
            elif tag == "PG_COMPLETE":
                _, last = fields
                if int(last) != steps[-1]:
                    raise ValueError("Wrong Pgram end time")
                complete = True
    if not complete or len(metadata) != len(required):
        raise ValueError("Incomplete Pgram run")
    if bgk and aa < 19 * 8 * metadata["layout"]["nodes"]:
        raise ValueError("Missing or undersized AA populations")
    if bgk:
        metadata.update(aa_bytes=aa)
    if incident:
        metadata.update(research=INCIDENT_STUDY)
    if study:
        if study.rings:
            grid = metadata["grid"]
            r = int(grid["radius"])
            n = grid["sectors"]
            if (
                len(study.rings) != r // 2
                or study.rings[-1] != n
                or metadata["layout"]["panels"] != 2 * r * n + 2 * sum(study.rings)
                or (
                    r == 18
                    and metadata["layout"]["fragments"] != ring_fragments(study.rings)
                )
            ):
                raise ValueError("Mismatched ring layout")
        layout = metadata["layout"]
        metadata.update(remap=study.result(layout["fragments"], nodes=layout["nodes"]))
    if not tensor and (
        not audit.keys() == readback.keys() == zones.keys()
        or (uniform and states.keys() != zones.keys())
        or (paired and band.keys() != zones.keys())
        or (uniform == 2 and scatter == 2 and set(crossing) != {"0", "1"})
    ):
        raise ValueError("Incomplete Pgram run")
    if variable and (
        law is None or kinetic is None or (not tensor and sampled is None)
    ):
        raise ValueError("Missing relaxation or collision audit")
    if law is not None:
        metadata.update(relaxation=law, kinetic_error=kinetic, sampled_tau=sampled)
    if metadata["layout"]["volume_error"] != metadata["closure"]["volume_error"]:
        raise ValueError("Pgram layout does not match closure")
    if tensor:
        return dict(scale=scale, zones=sides, **metadata)
    for t, row in band.items():
        if (
            row["volume"] != band[0]["volume"]
            or row["volume"] > zones[t][0][0]
            or row["peak"] > zones[t][0][2]
            or (uniform and row["density_peak_all"] != states[t]["density"])
        ):
            raise ValueError("Pgram band disagrees with full field")
    if any(readback[t]["axial"] != audit[t]["axial"] for t in steps):
        raise ValueError("Inconsistent Pgram axial residual")
    if uniform:
        expected = states[0]["max_speed"]
        for t in steps:
            _zones(zones[t], shape, scale, None)
            if zones[t][0][2] != states[t]["velocity"]:
                raise ValueError(f"Pgram velocity disagreement at step {t}")
            speed = states[t]["max_speed"]
            if abs(speed - expected) > states[t]["velocity"] + 8 * math.ulp(
                max(speed, expected)
            ):
                raise ValueError(f"Inconsistent Pgram speed at step {t}")
        return _stability(dict(**metadata, crossing=crossing), states, audit, readback)
    frames = [
        dict(
            scale=scale,
            step=step,
            audit=audit[step],
            readback=readback[step],
            band=band.get(step),
            zones=_zones(zones[step], shape, scale, window, tau, cs),
        )
        for window, step in enumerate(steps)
    ]
    frames[0].update(metadata)
    return frames


def _stability(metadata, states, audit, readback):
    def peaks(rows):
        result = {}
        for name in rows[0]:
            t = max(rows, key=lambda t: abs(rows[t][name]))
            result[name] = dict(step=t, peak=abs(rows[t][name]))
        return result

    exceeded = [
        t for t, row in states.items() if max(row["velocity"], row["density"]) > LIMIT
    ]
    return dict(
        **metadata,
        samples=len(states),
        initial=states[0],
        final=states[STEPS],
        sampled=peaks(states),
        audit=peaks(audit),
        readback=peaks(readback),
        exceeded=exceeded,
        passed=not exceeded,
    )


def run(
    build,
    output,
    shape=1,
    scatter=2,
    phase=None,
    reference=False,
    stability=False,
    tau=1.0,
    cs=0.0,
    tensor=False,
    bgk=False,
    incident=False,
):
    if phase is None:
        phase = INCIDENT_PHASE if incident else 2
    variable = relaxation_options(tau, cs)
    if variable and (scatter != 2 or tau == 1):
        raise ValueError("Variable relaxation requires S2 and tau below one")
    if incident and (not bgk or reference or not variable or phase not in range(3)):
        raise ValueError("Incident study needs paired BGK stress and phase 0, 1 or 2")
    if tensor and (
        reference or stability or not variable or (phase != 2 and not incident)
    ):
        raise ValueError(
            "Tensor test requires paired variable relaxation at a supported phase"
        )
    if bgk and scatter != 2:
        raise ValueError("Full AA requires an S2 flow run")
    if stability and reference:
        raise ValueError("Stability requires the paired interface")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit():
        raise ValueError("Select one GPU")
    exe = (build / "lbm3d_pgram_flow").resolve(strict=True)
    digest = _sha256(exe)
    output.mkdir(parents=True, exist_ok=False)
    case = dict(shape=shape, scatter=scatter, phase=phase, paired=int(not reference))
    report = dict(
        binary_sha256=digest, gpu=gpu, bgk=bgk, tau=tau, cs=cs, **case, passed=False
    )
    if incident:
        report.update(research=INCIDENT_STUDY)
    grids = []
    if stability:
        report.update(steps=STEPS, limit=LIMIT, runs={})
        cases = [("rest10", 1, 1), ("uniform10", 1, 2)]
    else:
        cases = [(str(s), s, 0) for s in (1, 2, 3)]
    try:
        for name, scale, uniform in cases:
            work = output / name
            work.mkdir()
            args = [
                str(exe),
                "amrex.the_arena_init_size=134217728",
                f"pg.scale={scale}",
                *(f"pg.{k}={v}" for k, v in (case | variable).items()),
            ]
            if bgk:
                args.append("pg.bgk=1")
            if incident:
                args.append("pg.incident=1")
            if tensor:
                args.extend(["pg.tensor=1", f"pg.initial={TENSOR_ANGLE}"])
            if stability:
                args.extend(
                    [
                        "pg.stability=1",
                        f"pg.uniform={uniform}",
                        f"pg.spin={SPIN if uniform == 1 else -SPIN}",
                        f"pg.steps={STEPS}",
                    ]
                )
                report["runs"][name] = dict(argv=args, passed=False)
            log = work / "run.log"
            with log.open("x") as stream:
                print(
                    json.dumps(dict(argv=args, gpu=gpu, binary_sha256=digest)),
                    file=stream,
                    flush=True,
                )
                subprocess.run(
                    args, cwd=work, stdout=stream, stderr=subprocess.STDOUT, check=True
                )
            result = measure(
                log,
                scale,
                **case,
                uniform=uniform,
                tau=tau,
                cs=cs,
                tensor=tensor,
                bgk=bgk,
                incident=incident,
            )
            if stability:
                report["runs"][name].update(result)
            else:
                grids.append(result)
        if _sha256(exe) != digest:
            raise ValueError("Binary changed during Pgram study")
        if stability:
            summary = {k: v["sampled"] for k, v in report["runs"].items()}
            report["passed"] = all(r["passed"] for r in report["runs"].values())
        elif tensor:
            report["tensor"] = shear.summarize(grids)
            report["passed"] = report["tensor"]["passed"]
            summary = report["tensor"]["orders"]
        else:
            report["initial"] = [grid[0] for grid in grids]
            windows = {
                str(i): shear.summarize([grid[i] for grid in grids]) for i in (1, 2)
            }
            report["windows"] = windows
            report["passed"] = all(row["passed"] for row in windows.values())
            summary = {key: value["orders"] for key, value in windows.items()}
    except (ArithmeticError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        report["error"] = str(exc)
        raise
    finally:
        filename = "stability.json" if stability else "summary.json"
        (output / filename).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(summary))
    if not report["passed"]:
        if stability:
            raise SystemExit(f"Pgram stability deviation exceeds {LIMIT}")
        raise SystemExit(f"Pgram middle-to-fine order below {shear.MIN_ORDER}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--scatter", type=int, choices=range(3), default=2)
    parser.add_argument(
        "--phase",
        type=int,
        choices=range(3),
        help="Default 1 for --incident, 2 for the historical controls",
    )
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--cs", type=float, default=0.0)
    parser.add_argument("--bgk", action="store_true")
    parser.add_argument(
        "--incident",
        action="store_true",
        help="Research only: unfiltered Surfel incoming residual",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tensor", action="store_true")
    mode.add_argument("--reference", action="store_true")
    mode.add_argument("--stability", action="store_true")
    run(**vars(parser.parse_args()))
