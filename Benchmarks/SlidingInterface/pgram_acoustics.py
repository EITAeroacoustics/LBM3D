"""R18 pulses, tones and rotating sphere. Omit --build for offline replay."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from . import acoustics, axial, tail, qualification, sphere_pressure
from .pgram import INCIDENT_PHASE, INCIDENT_STUDY, VolumeAudit, _variant
from .run import _sha256, relaxation_options


def _read(
    log,
    amplitude,
    paired,
    tau,
    cs,
    wave=0,
    bgk=False,
    sphere=False,
    shape=1,
    incident=False,
    phase=INCIDENT_PHASE,
    *,
    cap=None,
    spot=False,
):
    volume = None
    if cap is not None:
        if not (shape == 2 and incident and not (sphere or wave) and phase == 1):
            raise ValueError("Expected axial incident remap on the capped cylinder")
        volume = VolumeAudit(
            {"S": 2, "SR": 2, "U": 3, "F": 3}[cap], swept_rings=cap == "SR"
        )
    steps = (
        qualification.STEPS["sphere"]
        if sphere
        else (qualification.STEPS["transverse"] if wave else axial.STEPS)
    )
    if incident and not (paired and bgk and tau < 1 and phase in range(3)):
        raise ValueError("Expected paired low-tau AA incident study")
    headers = {
        "PG_CASE": (
            1,
            shape,
            2,
            phase if incident else 2,
            paired,
            0.0 if sphere and not paired else 0.001,
        ),
        "PG_INPUT": (0, 1, 0),
        "PG_GRID": (48 if wave or sphere else 192, 96, 96, 18, 120),
    }
    ledger = {}
    times = {0, 96, steps}
    if sphere:
        if wave or not bgk:
            raise ValueError("Sphere requires a full AA pressure trace")
        headers["PG_SPHERE"] = (7208, 10368, 0.001, 0.04)
        times.update(range(512, steps, 512))
    else:
        headers["PG_PULSE"] = (amplitude,)
    if wave:
        headers["PG_WAVE"] = (wave,)
    if spot:
        headers["PG_SPOT"] = (6, 6)
    expected = set(headers)
    rows, audit, readback = [], {}, {}
    stress = None
    kinetic = None
    sampled = None
    aa = 0
    complete = False
    with log.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields or not fields[0].startswith("PG_"):
                continue
            if fields[0] == "PG_STUDY" and "PG_CASE" in headers:
                raise ValueError("Study before acoustic case")
            tag, *values = fields
            if complete:
                raise ValueError(f"{log}: data after completion")
            if volume and aa > 0 and volume.consume(fields):
                continue
            aa = _variant(fields, bgk, aa, paired, shape, tau, incident)
            if tag in expected:
                if tuple(map(float, values)) != headers.pop(tag, None):
                    raise ValueError(f"{log}: unexpected {tag}")
            elif tag in {"PG_SPHERE", "PG_PULSE", "PG_SPOT"}:
                raise ValueError("Wrong pressure experiment")
            elif tag == "PG_WALL":
                t = int(values[0])
                v = np.asarray(values[1:], dtype=float)
                if (
                    not sphere
                    or t in ledger
                    or v.shape != (10,)
                    or not np.isfinite(v).all()
                    or np.max(np.abs(v[:5] - v[5:])) / 435160 >= 1.0e-11
                    or abs(v[5]) / 435160 >= 1.0e-11
                    or (t == 0 and v.any())
                ):
                    raise ValueError(f"Invalid wall impulse at {t}")
                ledger[t] = v.tolist()
            elif tag == "PG_RELAX":
                base, coefficient, size = values
                if (
                    stress is not None
                    or (float(base), float(coefficient)) != (tau, cs)
                    or (
                        int(size) != 0
                        if (tau, cs) == (1, 0) or (bgk and not paired)
                        else int(size) <= 0
                    )
                ):
                    raise ValueError(f"{log}: unexpected relaxation or stress storage")
                stress = int(size)
            elif tag == "PG_KINETIC":
                (error,) = values
                if (
                    kinetic is not None
                    or (tau, cs) == (1, 0)
                    or not 0 <= float(error) < 1e-12
                ):
                    raise ValueError("Invalid collision projection")
                kinetic = float(error)
            elif tag == "PG_TAU":
                low, high = map(float, values)
                if (
                    sampled is not None
                    or tau == 1
                    or not tau <= low <= high < math.inf
                    or (cs == 0 and high != tau)
                    or (cs > 0 and low == high)
                ):
                    raise ValueError("Invalid acoustic relaxation sample")
                sampled = (low, high)
            elif tag in ("PG_TENSOR", "PG_UNIFORM") or (tag == "PG_WAVE" and not wave):
                raise ValueError("Mismatched acoustic study")
            elif tag in ("PG_AXIAL", "PG_PORTS"):
                if (tag == "PG_PORTS") != bool(wave or sphere):
                    raise ValueError("Wrong acoustic study")
                t, *data = values
                row = list(map(float, data))
                if (
                    headers
                    or stress is None
                    or int(t) != len(rows)
                    or len(row) != (6 if wave or sphere else 12)
                    or not all(map(math.isfinite, row))
                    or (not wave and not sphere and min(row[::2]) <= 0)
                ):
                    raise ValueError(f"{log}: invalid probe record at {len(rows)}")
                rows.append(row)
            elif tag in ("PG_AUDIT", "PG_READBACK"):
                t = int(values[0])
                a, b, c, d = map(float, values[1:])
                if tag == "PG_AUDIT":
                    target = audit
                    valid = 0 <= b < 1e-11 and 0 <= c < 1e-11
                else:
                    target = readback
                    valid = (
                        math.isfinite(b)
                        and math.isfinite(c)
                        and math.isclose(
                            c - b,
                            d,
                            rel_tol=0,
                            abs_tol=math.ulp(b) + math.ulp(c) + math.ulp(d),
                        )
                    )
                if t in target or not (valid and 0 <= a < 1e-12 and abs(d) < 1e-11):
                    raise ValueError(f"{log}: invalid {tag} at {t}")
                target[t] = (a, b, c, d)
            elif tag == "PG_COMPLETE":
                if values != [str(steps)]:
                    raise ValueError(f"{log}: unexpected last step")
                complete = True
    if (
        not complete
        or headers
        or stress is None
        or (bgk and aa < 19 * 8 * (48 if wave or sphere else 192) * 96**2)
        or ((tau, cs) != (1, 0) and (kinetic is None or sampled is None))
        or len(rows) != steps + 1
        or not audit.keys() == readback.keys() == times
        or (sphere and (ledger.keys() != times or any(rows[0])))
        or any(audit[t][-1] != readback[t][-1] for t in audit)
    ):
        raise ValueError(f"{log}: incomplete or inconsistent pressure run")
    data = np.array(rows)
    diagnostics = dict(
        wall_impulse=ledger,
        kinetic_error=kinetic,
        sampled_tau=sampled,
        stress_bytes=stress,
        aa_bytes=aa,
        audit=audit,
        readback=readback,
    )
    if volume:
        info = volume.result(267056 if cap == "S" else None)
        if bool(volume.rings) != (cap in ("F", "SR")) or info["peak"] <= 0:
            raise ValueError("Wrong disk partition or inactive remap")
        diagnostics["remap"] = info
    return (data if wave or sphere else data.reshape(-1, 2, 6)), diagnostics


def cap_response(directory, *, spot=False, matched_rings=False):
    """Record first arrivals for matched R18 axial pulses, without acoustic gates."""
    results = {"scope": "record_only", "spot": spot, "runs": {}, "probes": {}}
    results["reference"] = {}
    probes = {"axis": {}, "radius9": {}}
    modes = ("ref", "SR", "F") if matched_rings else ("ref", "S", "U", "F")
    for mode in modes:
        pair = []
        for sign, amp in tail._pulses(tail.AMPLITUDE).items():
            name = f"{mode}_{sign}"
            path = directory / name / "run.log"
            values, audit = _read(
                path,
                amp,
                int(mode != "ref"),
                0.500144,
                0.16,
                bgk=True,
                shape=2,
                incident=mode != "ref",
                cap=None if mode == "ref" else mode,
                spot=spot,
            )
            pair.append(values)
            results["runs"][name] = dict(audit, sha256=_sha256(path))
        if mode != "ref":
            plus, minus = (
                results["runs"][f"{mode}_{s}"]["remap"]
                for s in ("positive", "negative")
            )
            if any(plus[key] != minus[key] for key in ("fragments", "bytes")):
                raise ValueError("Different axial remap layouts across signs")
        for index, cases in enumerate(probes.values()):
            cases[mode] = axial._signals(pair[0][:, index], pair[1][:, index])
    for station, cases in probes.items():
        # The displaced packet is three-dimensional. Compare the same
        # axial characteristics to the uncut run, never to D1Q3.
        ref = cases["ref"]
        reports = results["probes"][station] = {}
        incoming = acoustics._norm(ref[0], acoustics.INCIDENT)
        if not incoming > 0:
            raise ValueError("Empty axial reference")
        results["reference"][station] = dict(
            incoming_l2=incoming,
            incoming_window=acoustics._window(ref[0], acoustics.INCIDENT),
            B_l2=acoustics._norm(ref[2], acoustics.ARRIVAL),
            C_l2=acoustics._norm(ref[3], axial.EXIT),
        )
        for mode, signals in cases.items():
            echo = np.subtract(signals[1], ref[1])
            row = reports[mode] = dict(
                return_l2=acoustics._norm(echo, acoustics.ARRIVAL) / incoming,
                return_window=acoustics._window(echo.tolist(), acoustics.ARRIVAL),
            )
            for key, i, window in (("B", 2, acoustics.ARRIVAL), ("C", 3, axial.EXIT)):
                baseline = acoustics._norm(ref[i], window)
                if not baseline > 0:
                    raise ValueError("Empty transmission reference")
                row[key] = dict(
                    relative_l2=acoustics._norm(np.subtract(signals[i], ref[i]), window)
                    / baseline,
                    amplitude_l2=acoustics._norm(signals[i], window) / baseline,
                    window=acoustics._window(signals[i], window),
                )
    return results


def _wall_comparison(runs):
    """The acoustic gate cannot certify mean loads on a voxelized wall."""
    ref, pair = (runs[f"{name}_sphere"]["wall_impulse"] for name in ("ref", "pgram"))
    if ref.keys() != pair.keys():
        raise ValueError("Wall impulse times differ")
    result = {}
    previous = None
    for t in sorted(ref):
        if not t:
            previous = t
            continue
        result[t] = {"from_step": previous}
        for index, (key, a, b) in enumerate(
            zip(("y", "z", "axial_moment"), ref[t][7:], pair[t][7:], strict=True),
            start=7,
        ):
            result[t][key] = dict(
                reference=a,
                paired=b,
                difference=b - a,
                relative=(b - a) / a if a != 0 else None,
                interval_difference=(
                    (b - pair[previous][index]) - (a - ref[previous][index])
                    if previous is not None
                    else None
                ),
            )
        previous = t
    return result


def run(
    build,
    output,
    tau=1.0,
    cs=0.0,
    wave=0,
    bgk=False,
    sphere=False,
    shape=1,
    incident=False,
    phase=None,
):
    if shape not in (1, 2) or (shape == 2 and not (wave or sphere)):
        raise ValueError("Capped cylinder needs a transverse wave or rotating sphere")
    variable = relaxation_options(tau, cs)
    if variable and tau == 1:
        raise ValueError("Variable Pgram relaxation requires tau below one")
    if sphere and (wave or not bgk):
        raise ValueError("Sphere requires --bgk without --wave")
    report = dict(
        tau=tau, cs=cs, wave=wave, bgk=bgk, sphere=sphere, shape=shape, runs={}
    )
    steps = (
        qualification.STEPS["sphere"]
        if sphere
        else (qualification.STEPS["transverse"] if wave else axial.STEPS)
    )
    if phase is not None and (not incident or phase not in range(3)):
        raise ValueError("Explicit phase requires --incident and phase 0, 1 or 2")
    if incident:
        if phase is None:
            phase = INCIDENT_PHASE
        if not bgk or not variable:
            raise ValueError("Incident acoustic study requires low-tau BGK")
        report.update(research=INCIDENT_STUDY, phase=phase)
    signals_by_case = {}
    if build is not None:
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdigit():
            raise ValueError("Select one GPU")
        exe = (build / "lbm3d_pgram_flow").resolve(strict=True)
        report.update(binary_sha256=_sha256(exe), gpu=gpu)
        output.mkdir(parents=True, exist_ok=False)
    try:
        probes = {"axis": {}, "radius9": {}}
        for paired, name in enumerate(("ref", "pgram")):
            pair = []
            excitations = (
                {"sphere": 0.0}
                if sphere
                else tail._pulses(0.0001 if wave else tail.AMPLITUDE)
            )
            for sign, amp in excitations.items():
                key = f"{name}_{sign}"
                log = output / f"{key}.log"
                entry = report["runs"][key] = {}
                if build is not None:
                    work = output / key
                    work.mkdir()
                    args = [
                        str(exe),
                        "amrex.the_arena_init_size=134217728",
                        f"pg.shape={shape}",
                        f"pg.pulse={amp}",
                        f"pg.paired={paired}",
                        f"pg.tau={tau}",
                        f"pg.cs={cs}",
                        f"pg.steps={steps}",
                        f"pg.wave={wave}",
                    ]
                    if sphere:
                        args.extend(
                            ["pg.sphere=1", f"pg.spin={0.001 if paired else 0}"]
                        )
                    if bgk:
                        args.append("pg.bgk=1")
                    if paired and incident:
                        args.extend(["pg.incident=1", f"pg.phase={phase}"])
                    entry["argv"] = args
                    with log.open("x") as stream:
                        subprocess.run(
                            args,
                            cwd=work,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            check=True,
                        )
                values, diagnostics = _read(
                    log,
                    amp,
                    paired,
                    tau,
                    cs,
                    wave,
                    bgk,
                    sphere,
                    shape,
                    incident=bool(paired and incident),
                    phase=phase,
                )
                entry.update(diagnostics, sha256=_sha256(log))
                pair.append(values)
            if sphere:
                signals_by_case[name] = pair[0]
                continue
            if wave:
                signals_by_case[name] = (pair[0] - pair[1]) / 2
                y = np.array([32.5, -32.5, 0.5, 0.5, 0.5, 0.5])
                if not np.allclose(
                    signals_by_case[name][0],
                    0.0001 * np.cos(math.tau * y / wave) / 3,
                    atol=1e-8,
                    rtol=0,
                ):
                    raise ValueError("Unexpected incident pressure at Pgram ports")
                continue
            for i, station in enumerate(probes.values()):
                station[name] = axial._signals(pair[0][:, i], pair[1][:, i])
        if build is not None and _sha256(exe) != report["binary_sha256"]:
            raise ValueError("Binary changed during Pgram pulse study")
        if sphere or wave:
            metric = (
                sphere_pressure.compare(
                    signals_by_case["ref"],
                    signals_by_case["ref"],
                    signals_by_case["pgram"],
                )
                if sphere
                else qualification.wave_response(
                    signals_by_case["ref"], signals_by_case["pgram"], wave
                )
            )
            if sphere:
                report["wall_comparison"] = _wall_comparison(report["runs"])
                report["scope"] = "pressure_spectrum_only"
                report["passed"] = metric["passed"]
            else:
                report["scope"] = "record_only"
            report["response"] = metric
            if build is not None:
                (output / "summary.json").write_text(
                    json.dumps(report, allow_nan=False) + "\n"
                )
            return report
        if not variable:
            exact = np.array(
                axial._signals(
                    axial._d1q3(tail.AMPLITUDE), axial._d1q3(-tail.AMPLITUDE)
                )
            )
        # _compare always computes a D1Q3 field. Keep only matched-domain
        # diagnostics when the independent tau=1 reference is inapplicable.
        report["scope"] = "record_only"
        result = report["probes"] = {}
        for station, signals in probes.items():
            if variable:
                comparison = axial._compare(signals, np.asarray(signals["ref"]))
                del comparison["d1q3_max_abs_error"]
            else:
                comparison = axial._compare(signals, exact)
            result[station] = comparison
        summary = json.dumps(report, allow_nan=False)
        if build is not None:
            (output / "summary.json").write_text(summary + "\n")
    except BaseException as exc:
        if build is not None:
            failure = dict(report, error=str(exc))
            (output / "failure.json").write_text(json.dumps(failure) + "\n")
        raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", type=int, choices=(1, 2), default=1)
    parser.add_argument("--sphere", action="store_true")
    parser.add_argument("--bgk", action="store_true")
    parser.add_argument(
        "--incident",
        action="store_true",
        help="Research only: unfiltered Surfel exchange",
    )
    parser.add_argument(
        "--phase",
        type=int,
        choices=range(3),
        help="Research overlap: 0 start, 1 midpoint (default), 2 integrated",
    )
    parser.add_argument("--tau", type=float, default=1)
    parser.add_argument("--cs", type=float, default=0)
    parser.add_argument(
        "--wave", type=int, choices=(*qualification.TONES, 96), default=0
    )
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result, allow_nan=False))
    if result.get("passed") is False:
        raise SystemExit("Pgram pressure comparison outside acceptance limits")
