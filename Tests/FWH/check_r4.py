"""R4 single-GPU pulse chain and independent 3D harmonic monopole."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

import check_pulse as pulse
from check_frequency import complex_signal, reference
from check_geometry import check

BIN = 4
OMEGA = 2 * np.pi * BIN / 32
POSITIONS = np.vstack((pulse.POSITIONS, [[-8, 8, 8], [8, 24, 8]]))
GRIDS = (48, 64)


def monopole(x, stream):
    # Stationary potential source. Solve |x-U*tau|=c*tau, then differentiate
    # the convected Green function analytically. No surface integral here.
    velocity = np.array([stream, 0, 0])
    a = pulse.SOUND**2 - stream**2
    b = x @ velocity
    root = np.sqrt(b * b + a * np.sum(x * x, axis=1))
    delay = (root - b) / a
    grad = (b[:, None] * velocity + a * x) / root[:, None]
    potential = pulse.AMPLITUDE * pulse.SOUND * np.exp(-1j * OMEGA * delay) / root
    perturbation = potential[:, None] * (
        -grad / root[:, None] - 1j * OMEGA * (grad - velocity) / a
    )
    pressure = -(1j * OMEGA * potential + perturbation @ velocity)
    return np.column_stack((pressure, perturbation))


def harmonic(x, t, stream):
    return (np.exp(1j * OMEGA * t[:, None, None]) * monopole(x, stream)).real.copy()


def tone_metrics(folder, key, n, position, stream):
    exact = monopole(position[None, :] - 8, stream)[0, 0]
    terms = reference(
        folder / "pulse/wave", key.split("/")[0], position, np.array([BIN])
    )[:, 0]
    metrics = {}
    values = {}
    for method in pulse.METHODS:
        with h5py.File(folder / (method + ".h5")) as archive:
            g = archive[key]
            check(
                archive.attrs["complete"] == 1
                and archive.attrs["source_frames"] == 2 * n
                and np.array_equal(g.attrs["position"], position),
                key,
            )
            if method == "frequency":
                check(
                    np.array_equal(g["bin"][:], pulse.BINS)
                    and np.array_equal(g["frequency"][:], pulse.BINS / 32),
                    key,
                )
                components = complex_signal(g)[:, BIN - 1]
                for label, err in zip(
                    ("thickness", "loading"), components[:2] - terms, strict=True
                ):
                    metrics[label + "_fft"] = abs(err / exact)
                value = components[2]
            else:
                times = g["time"][:]
                pressure = g["p_total"][:]
                count = 2 * n // BIN
                check(len(times) >= count and np.allclose(np.diff(times), 16 / n), key)
                phase = np.exp(1j * OMEGA * times)
                target = (exact * phase).real
                metrics[method + "_wave"] = pulse.relative(pressure - target, target)
                value = 2 * np.vdot(phase[:count], pressure[:count]) / count
            values[method] = value
            ratio = value / exact
            metrics[method + "_complex"] = abs(ratio - 1)
            metrics[method + "_gain_error"] = abs(ratio) - 1
            metrics[method + "_phase_deg"] = np.angle(ratio, deg=True)
    for method in pulse.METHODS[:2]:
        metrics[method + "_vs_frequency"] = abs(
            (values[method] - values["frequency"]) / exact
        )
    return metrics


def measure(folder, args, n):
    pulse.generate(folder, args, n)
    pulse.integrate(folder, args)
    row = {}
    support = pulse.Support(folder, n)
    for face in ("cube", "ball"):
        row[face] = pulse.samples(folder, face, n, args.stream, support)
    check(support.used.all(), "unreferenced support cell")
    del support
    control = pulse.analytical_copy(folder, args.stream)
    pulse.integrate(control, args)
    tone = pulse.analytical_copy(
        folder, args.stream, evaluator=harmonic, destination="tone"
    )
    pulse.integrate(tone, args)
    for face in ("cube", "ball"):
        for index, position in enumerate(POSITIONS):
            key = f"{face}/{index}"
            row[key] = pulse.observer(folder, key, n, position, args.stream)
            row["control/" + key] = pulse.observer(
                control, key, n, position, args.stream
            )
            row["tone/" + key] = tone_metrics(tone, key, n, position, args.stream)
    return row


def validate(rows):
    failures = []
    for name, fine in rows[1].items():
        tone = name.startswith("tone/")
        control = name.startswith("control/")
        limits = (
            (0.05, 0.03, 0.02)
            if tone
            else (0.06, 0.04, 0.02)
            if control
            else (0.12, 0.11, 0.10)
        )
        for metric, value in fine.items():
            coarse = rows[0][name][metric]
            if metric.endswith("_fft"):
                ok = max(abs(value), abs(coarse)) < 1e-9
            elif metric.endswith(("_p", "_u")):
                ok = value < coarse and value < (
                    0.03 if metric.startswith("interp_") else 0.11
                )
            elif metric.endswith("_vs_frequency"):
                ok = (tone or control or value < coarse) and (
                    not metric.startswith("central4") or control or value < 0.02
                )
            elif metric.endswith(("_wave", "_complex")) or (
                tone and metric.endswith("_gain_error")
            ):
                limit = limits[pulse.METHODS.index(metric.split("_")[0])]
                ok = abs(value) < limit and (tone or value < coarse)
            elif tone and metric.endswith("_phase_deg"):
                ok = abs(value) < 2
            else:
                continue
            if not ok:
                failures.append([name, metric, coarse, value])
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.positions = POSITIONS
    for key in ("preprocess", "solver", "post"):
        setattr(args, key, getattr(args, key).resolve())
    report = dict(
        grids=GRIDS,
        positions=POSITIONS.tolist(),
        bins=pulse.BINS.tolist(),
        tone_bin=BIN,
        cases=[],
    )
    for stream in (0.0, 0.04):
        args.stream = stream
        args.convected = bool(stream)
        rows = []
        for n in GRIDS:
            with TemporaryDirectory() as tmp:
                rows.append(measure(Path(tmp), args, n))
            print(stream, n, "completed", flush=True)
        failures = validate(rows)
        report["cases"].append(dict(stream=stream, results=rows, failures=failures))
        print(failures, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    check(not any(case["failures"] for case in report["cases"]), "R4 gates failed")


if __name__ == "__main__":
    main()
