"""Offline verification of archived paired 20/40 studies."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from . import acoustics, flow_metrics, run

CASES = ("ref", "linear", "unified")
TONES = (16, 24, 32)
STEPS = {
    "transverse": 256,
    "vortex": 1850,
    "tones": 768,
    "sphere": 6284,
    "caps": 6284,
    "gradient": 12568,
    "curvature": 12568,
    "meridian": 12568,
    "meridian_filtered": 12568,
}
SENSORS = ("y+", "y-", "z+", "z-", "x+", "x-")
WINDOWS = (513, 4237)
N = 2048
BANDS = ((4, 16), (16, 43), (43, 86))
# Development screens, not physical acceptance limits.
LIMITS = dict(
    vortex_fraction=0.01,
    centroid_cells=0.1,
    pressure_fraction=0.01,
    sphere_db=0.5,
)


# Older inputs include these fields in every run header. They
# identify archived evidence only and do not participate in evaluation.
_ARCHIVED_LIMITS = dict(LIMITS, tone_db=0.1, tone_phase_deg=1.0, return_l2=0.001)
_WAVES = ("tones", "transverse")

STUDIES = {
    "gradient": run.GRADIENT_POINTS,
    "caps": run.CAP_POINTS,
    "curvature": run.SIDE_CASES,
    "meridian": dict.fromkeys(("ref", "pair", "spatial", "normal"), 0),
    "meridian_filtered": dict.fromkeys(("ref", "pair", "spatial", "normal"), 0),
}


def transverse_jobs(tau=1, cs=0):
    relaxation = run.relaxation_options(tau, cs)
    # The same two sign runs isolate the linear response for every method.
    for wave in (*TONES, 96):
        for label, sign in (("plus", 1), ("minus", -1)):
            for case in ("ref", "normal", "filtered"):
                paired = case != "ref"
                cfg = dict(
                    case=2,
                    steps=STEPS["transverse"],
                    spin=0.001,
                    coupled=int(paired),
                    cubic=0,
                    signal=1,
                    direct=0,
                    radius=18,
                    shape=1,
                    inflow=0.04,
                )
                extra = dict(
                    disk_points=0,
                    surface=int(paired),
                    ring_filter=int(case == "filtered"),
                    pressure_trace=1,
                    wavelength=wave,
                    amplitude=0.0001 * sign,
                    **relaxation,
                )
                yield f"w{wave}-{label}", case, cfg, extra


def _relaxation(study, tau, cs):
    relaxation = run.relaxation_options(tau, cs)
    if relaxation and study != "transverse":
        raise ValueError("Variable relaxation only supported for transverse waves")
    return relaxation


def jobs(study, tau=1, cs=0):
    _relaxation(study, tau, cs)
    if study == "transverse":
        yield from transverse_jobs(tau, cs)
        return
    methods = STUDIES.get(study)
    sphere = study == "sphere" or methods is not None
    tones = study == "tones"
    for wave in TONES if tones else (0,):
        for sign in (1, -1) if tones else (1, 0) if study == "vortex" else (1,):
            group = (
                f"w{wave}-{'plus' if sign > 0 else 'minus'}"
                if tones
                else "signal"
                if sign
                else "background"
            )
            for case in methods or CASES:
                paired = case != "ref"
                points = run.side_points(case)
                # SI04's reference has no cuts. Match the historical probe parser.
                config = dict(
                    case=6 if sphere else {"vortex": 3, "tones": 4}[study],
                    steps=STEPS[study],
                    spin=0.001,
                    coupled=int(paired),
                    cubic=int(tones and not paired),
                    signal=int(bool(sign)),
                    direct=0,
                    radius=18 if sphere else 32,
                    shape=1
                    if study in ("meridian", "meridian_filtered")
                    else 2
                    if sphere
                    else 0,
                    inflow=0.04 if sphere else 0,
                )
                extra = dict(
                    side_points=points, disk_points=points if sphere and paired else 0
                )
                if methods is not None:
                    extra.update(
                        disk_points=methods[case],
                        **run.polar_options(case),
                        **run.side_options(case),
                    )
                if case in run.SURFACE_MODES:
                    del extra["side_points"]
                    extra["surface"] = run.SURFACE_MODES[case]
                if study == "meridian_filtered" and paired:
                    extra["ring_filter"] = 1
                if tones:
                    extra.update(wide=1, wavelength=wave, amplitude=0.001 * sign)
                else:
                    extra.update(pressure_trace=1)
                yield group, case, config, extra


def options(cfg, extra):
    return [
        "amrex.the_arena_init_size=134217728",
        *(f"si.{k}={v}" for k, v in (cfg | extra).items()),
    ]


def trace(log, count, width, *, first=0):
    with log.open() as f:
        x = np.array(
            [
                [float(v) for v in s.split()[1:]]
                for s in f
                if s.startswith("SI_PRESSURE ")
            ]
        )
    if (
        not 0 <= first <= count
        or x.shape != (count + 1 - first, width + 1)
        or not np.isfinite(x).all()
        or not np.array_equal(x[:, 0], np.arange(first, count + 1))
    ):
        raise ValueError(f"{log}: incomplete or invalid pressure trace")
    return x[:, 1:]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def db(x):
    if not np.isfinite(x) or x <= 0:
        raise ValueError("Unresolved amplitude")
    return 20 * math.log10(x)


def vortex(root):
    # z rows +48.5, -48.5, +64.5, -64.5. Each row has line pressure,
    # outward velocity, and point pressures at y=-31.5 and y=+31.5.
    series = {}
    metrics = {}
    for case in CASES:
        on, off = [
            trace(root / group / f"{case}.log", STEPS["vortex"], 16).reshape(-1, 4, 4)
            for group in ("signal", "background")
        ]
        series[case] = on - off
        data = np.loadtxt(root / "signal" / case / "sample.tsv")
        if data.shape != (192 * 160, 6) or not np.isfinite(data).all():
            raise ValueError("Invalid vortex slice")
        z, y = np.indices((160, 192))
        grid = np.column_stack((y.ravel() - 95.5, z.ravel() - 79.5))
        outside = np.sum(grid**2, axis=1) >= 32**2
        if not np.array_equal(data[outside, :2], grid[outside]):
            raise ValueError("Vortex observation disk moved")
        metrics[case] = flow_metrics.vortex(data)
    ref = metrics["ref"]
    # Initial centreline pressure deficit, cs^2 * 1.5 * .016^2.
    p0 = 0.5 * 0.016**2
    out = {}
    for case in CASES[1:]:
        d = series[case] - series["ref"]
        delta = {
            k: metrics[case][k] / ref[k] - 1 for k in ("energy", "peak", "circulation")
        }
        shift = math.hypot(
            *(metrics[case][k] - ref[k] for k in ("centroid_y", "centroid_z"))
        )
        windows = {}
        for k, a, b in (("entry", 250, 775), ("exit", 1100, 1800), ("all", 0, 1850)):
            x = d[a : b + 1]
            plus = (x[:, :, 0] + x[:, :, 1] / math.sqrt(3)) / 2
            minus = x[:, :, 0] - plus
            ports = [rms(row) for row in x[:, :, 2:].reshape(len(x), -1).T]
            windows[k] = dict(
                steps=[a, b],
                point_rms=ports,
                peak=float(np.abs(x[:, :, 2:]).max()),
                outgoing_rms=[rms(t) for t in plus.T],
                incoming_rms=[rms(t) for t in minus.T],
                max_point_fraction=max(ports) / p0,
            )
        out[case] = dict(
            delta=delta,
            shift_cells=shift,
            windows=windows,
            passed=shift <= LIMITS["centroid_cells"]
            and max(map(abs, delta.values())) <= LIMITS["vortex_fraction"]
            and max(q["max_point_fraction"] for q in windows.values())
            <= LIMITS["pressure_fraction"],
        )
    return dict(passed=out["unified"]["passed"], disk=metrics, p0=p0, cases=out)


def phasor(series, window, period):
    state = acoustics._window(series, window)
    a = np.asarray(series)[window]
    v = np.dot(a, np.exp(-2j * np.pi * np.array(window) / period))
    if not state["resolved"] or abs(v) < 0.01 * np.abs(a).sum():
        return None
    return v


def tone_metric(ref, candidate, wavelength):
    # y=-108 -> A=-46, B=-18. Approximately steps 107 and 156.
    incident, through = range(25, 192), range(68, 239)
    sweep = range(32, 769)
    ia, ra, ta = ref
    _, rb, tb = candidate
    period = wavelength * math.sqrt(3)
    source = phasor(ia, incident, period)
    direct = phasor(ta, through, period)
    tested = phasor(tb, through, period)
    echo = rb - ra
    state = acoustics._window(echo, sweep)
    denom = acoustics._norm(ia, incident)
    if not denom > 0:
        raise ValueError("Empty incident packet")
    ratio = acoustics._norm(echo, sweep) / denom
    valid = all(s is not None for s in (source, direct, tested))
    gain = db(abs(tested / direct)) if valid else None
    phase = float(np.angle(tested / direct, deg=True)) if valid else None
    return dict(
        period=period,
        transmission_db=gain,
        phase_deg=phase,
        reflection_l2=ratio,
        return_resolved=bool(state["resolved"]),
        return_edge=state.get("edge_fraction"),
        transmission_resolved=valid,
    )


def tones(root):
    results = {}
    for wave in TONES:
        data = {p: {} for p in acoustics.PROBES}
        for case in CASES:
            signs = []
            for tag, amp in (("plus", 0.001), ("minus", -0.001)):
                folder = root / f"w{wave}-{tag}"
                with (folder / f"{case}.log").open() as stream:
                    values = [
                        int(s.split()[1])
                        for s in stream
                        if s.startswith("SI_WAVELENGTH ")
                    ]
                if values != [wave]:
                    raise ValueError("Incorrect wavelength")
                signs.append(
                    acoustics._samples(folder, case, True, amp, steps=768, wide=True)
                )
            for p in data:
                _, i, r, t = acoustics._signals(signs[0][p], signs[1][p])
                data[p][case] = np.array([i, r, t]) / 2
        for probe, signals in data.items():
            results[f"{wave}/{probe}"] = {
                k: tone_metric(signals["ref"], signals[k], wave) for k in CASES[1:]
            }
    return dict(scope="record_only", cases=results)


def spectrum(x):
    if x.shape != (N,) or not np.isfinite(x).all():
        raise ValueError("Incomplete pressure window")
    w = np.hanning(N)
    y = w * (x - x.mean())
    psd = abs(np.fft.rfft(y)) ** 2 / np.dot(w, w)
    psd[1:-1] *= 2
    if not np.isclose(psd.sum() / N, np.dot(y, y) / np.dot(w, w), rtol=1e-11, atol=0):
        raise ValueError("Parseval check failed")
    return np.sqrt(psd / N)


def band_metrics(spec):
    ref, old, new = spec
    floor = 0.01 * ref[1:].max()
    if floor <= 0:
        raise ValueError("No reference pressure")
    bands = []
    for lo, hi in BANDS:
        values = np.array([np.linalg.norm(v[lo:hi]) for v in spec])
        visible = bool(max(ref[lo:hi]) >= floor)
        resolved = visible and min(values) > 0
        bands.append(
            dict(
                bins=[lo, hi - 1],
                rms=values.tolist(),
                visible=visible,
                old_db=db(values[1] / values[0]) if resolved else None,
                new_db=db(values[2] / values[0]) if resolved else None,
                delta_db=db(values[2] / values[1]) if resolved else None,
            )
        )
    # Report new peaks separately. Do not divide by weak reference bins.
    # Nyquist has only one neighbour. A persistent alternating signal at
    # this endpoint must be screened just like an interior peak.
    peak = new[1:] > new[:-1]
    peak[:-1] &= new[1:-1] >= new[2:]
    extra = (
        np.flatnonzero(
            peak & (new[1:] >= floor) & (old[1:] < floor) & (ref[1:] < floor)
        )
        + 1
    )
    return dict(
        bands=bands,
        reference_floor=floor,
        extra_bins=extra.tolist(),
        nyquist=[float(v[-1]) for v in spec],
        node_passing=[float(np.linalg.norm(v[37:40])) for v in spec],
    )


def sphere(root, cases=CASES):
    return compare_traces(
        [trace(root / "signal" / f"{name}.log", STEPS["sphere"], 6) for name in cases]
    )


def compare_traces(traces, offset=0):
    result = {}
    for i, port in enumerate(SENSORS):
        curves = [x[offset : offset + STEPS["sphere"] + 1, i] for x in traces]
        windows = []
        for start in WINDOWS:
            data = [x[start : start + N] for x in curves]
            ref, old, new = data
            s = band_metrics([spectrum(x) for x in data])
            w = np.hanning(N)

            def centered(x):
                return (x - x.mean()) * w

            scale = np.linalg.norm(centered(ref))
            errors = [
                float(np.linalg.norm(centered(x)) / scale)
                for x in (old - ref, new - ref, new - old)
            ]
            windows.append(dict(start=start + offset, relative_error=errors, **s))
        result[port] = dict(
            rms=[rms(x - x.mean()) for x in curves],
            mean=[float(x.mean()) for x in curves],
            windows=windows,
            persistent=sorted(
                set(windows[0]["extra_bins"]) & set(windows[1]["extra_bins"])
            ),
        )
    bands = [
        b
        for port in result.values()
        for w in port["windows"]
        for b in w["bands"]
        if b["visible"]
    ]
    bad = [
        b
        for b in bands
        if b["delta_db"] is None or abs(b["delta_db"]) > LIMITS["sphere_db"]
    ]
    covered = all(
        any(b["visible"] for b in w["bands"])
        for p in result.values()
        for w in p["windows"]
    )
    return dict(
        passed=covered
        and not bad
        and not any(p["persistent"] for p in result.values()),
        probes=result,
        valid_bands=len(bands),
        failed_bands=len(bad),
        covered=covered,
    )


def caps(root, study="caps"):
    methods = STUDIES[study]
    traces = {
        name: trace(root / "signal" / f"{name}.log", STEPS[study], 6)
        for name in methods
    }
    turns = []
    for offset in range(0, STEPS[study], STEPS["sphere"]):
        pairs = {}
        for old, new in combinations((k for k in methods if k != "ref"), 2):
            pairs[f"{new}_vs_{old}"] = compare_traces(
                [traces["ref"], traces[old], traces[new]], offset
            )
        turns.append(dict(passed=all(p["passed"] for p in pairs.values()), pairs=pairs))
    if study == "caps":
        return turns[0]
    report = dict(passed=all(turn["passed"] for turn in turns), turns=turns)
    if study == "curvature":
        # Preserve the all-pairs gate, including negative controls. Report each
        # candidate against the fixed-disk control and the original 40/40.
        report["against_controls"] = {
            case: all(
                turn["pairs"][f"{case}_vs_{base}"]["passed"]
                for turn in turns
                for base in ("gradient", "rings")
            )
            for case in run.SIDE_METHODS
        }
    return report


def wave_response(reference, signal, wave):
    # Six pressure ports share the window. The phasor is the downstream +y port.
    interval = slice(24, 128)
    angle = np.arange(interval.start, interval.stop) * (
        math.tau * (0.04 + 1 / math.sqrt(3)) / wave
    )
    matrix = np.column_stack((np.cos(angle), np.sin(angle), np.ones_like(angle)))

    def fit(trace):
        c, s, _ = np.linalg.lstsq(matrix, trace[interval, 0], rcond=None)[0]
        return complex(c, -s)

    direct = fit(reference)
    if abs(direct) < 1.0e-12:
        raise ValueError("Unresolved transverse reference")
    ratio = fit(signal) / direct
    if abs(ratio) == 0:
        raise ValueError("Missing transverse signal")
    gain = 20 * math.log10(abs(ratio))
    phase = float(np.angle(ratio, deg=True))
    error = float(
        np.linalg.norm((signal - reference)[interval])
        / np.linalg.norm(reference[interval])
    )
    return dict(
        gain_db=gain,
        phase_deg=phase,
        relative_l2=error,
    )


def transverse(root):
    reports = {}
    for wave in (*TONES, 96):

        def read(case):
            plus, minus = (
                trace(root / f"w{wave}-{sign}" / f"{case}.log", STEPS["transverse"], 6)
                for sign in ("plus", "minus")
            )
            signal = (plus - minus) / 2
            expected = (
                0.0001
                * np.cos(math.tau * np.array([32.5, -32.5, 0.5, 0.5, 0.5, 0.5]) / wave)
                / 3
            )
            if not np.allclose(signal[0], expected, atol=1e-8, rtol=0):
                raise ValueError("Wrong initial wave at pressure ports")
            return signal

        reference = read("ref")
        reports[str(wave)] = {
            k: wave_response(reference, read(k), wave) for k in ("normal", "filtered")
        }
    return dict(scope="record_only", waves=reports)


def analyze(study, output, tau=1, cs=0):
    relaxation = _relaxation(study, tau, cs)
    record = json.loads((output / "complete.json").read_text())
    if (
        record != json.loads((output / "input.json").read_text())
        or record["study"] != study
        or record["limits"] not in (LIMITS, _ARCHIVED_LIMITS)
        or {k: record[k] for k in ("tau", "cs") if k in record} != relaxation
    ):
        raise ValueError("Mismatched study")
    runs = {}
    for group, case, cfg, extra in jobs(study, tau, cs):
        log = output / group / f"{case}.log"
        with log.open() as stream:
            header = json.loads(next(stream))
        if any(header[k] != v for k, v in record.items()) or header["argv"][
            1:
        ] != options(cfg, extra):
            raise ValueError("Run identity mismatch")
        path = f"{group}/{case}"
        d = run._measure(
            log,
            list(cfg.values()),
            False,
            tau=tau,
            cs=cs,
            surface=extra.get("surface", 0),
            ring_filter=extra.get("ring_filter", False),
            transverse=[extra["wavelength"], extra["amplitude"]]
            if study == "transverse"
            else None,
        )
        run.side_plan(
            log,
            extra.get("side_points", 40),
            cfg["radius"],
            None if cfg["shape"] else 4,
            **run.side_options(case),
        )
        run.disk_links(
            log, extra["disk_points"], cfg["radius"], **run.polar_options(case)
        )
        if study == "tones" and d["SI_STATE"][0][1] != 4 * 512 * 512:
            raise ValueError("Invalid wave domain")
        if study == "vortex" and group == "signal":
            d["slice_sha256"] = run._sha256(output / path / "sample.tsv")
        runs[path] = dict(sha256=run._sha256(log), **d)
    if study in STUDIES:
        report = caps(output, study)
    else:
        report = {
            "transverse": transverse,
            "tones": tones,
            "sphere": sphere,
            "vortex": vortex,
        }[study](output)
    return dict(**record, **report, runs=runs)


def check_replay(saved, current):
    # Preserve original files and compare measured values, inputs and hashes.
    study = current["study"]
    if study in _WAVES and current["limits"] == _ARCHIVED_LIMITS and "passed" in saved:
        saved = dict(saved)
        saved.pop("passed")
        saved["scope"] = "record_only"
        key = "waves" if study == "transverse" else "cases"

        def measured(row):
            row = dict(row)
            row.pop("passed")
            if study == "tones":
                row["transmission_resolved"] = row["transmission_db"] is not None
            return row

        saved[key] = {
            k: {case: measured(row) for case, row in group.items()}
            for k, group in saved[key].items()
        }
    if saved != current:
        raise ValueError("Replay differs from the recorded report")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=tuple(STEPS))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--cs", type=float, default=0.0)
    args = p.parse_args()
    r = analyze(args.study, args.output, args.tau, args.cs)
    report = args.output / "report.json"
    if report.exists():
        check_replay(json.loads(report.read_text()), r)
    else:
        with report.open("x") as f:
            json.dump(r, f, indent=2, allow_nan=False)
            f.write("\n")
    if args.study in _WAVES:
        print(args.study, r["scope"])
        raise SystemExit(0)
    print(args.study, r["passed"])
    if not r["passed"]:
        raise SystemExit(1)
