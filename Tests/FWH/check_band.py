"""Joint FW-H frequency-band sensitivity at fixed dx and fixed sample time."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

import check_pulse as pulse
from check_geometry import check
from check_r4 import POSITIONS

STRIDES = {64: (1, 2, 4), 96: (1, 3, 6), 128: (1, 2, 4, 8)}


def digest(folder, n, stride):
    root = folder / "pulse/wave"
    frames = []
    with h5py.File(root / "geometry.h5") as mesh:
        check(mesh.attrs["interval_steps"] == stride, "sampling interval")
    for file in sorted(root.glob("samples_*.h5")):
        with h5py.File(file) as archive:
            times = archive["time"][:]
            steps = (len(frames) + np.arange(len(times))) * stride
            check(np.array_equal(times, steps * (16 / n)), (n, stride, times))
            for frame in archive["samples"]:
                frames.append(hashlib.sha256(frame).digest())
    check(len(frames) * stride == 2 * n, (n, stride, len(frames)))
    return frames


def analyze(folder, args, n, stride):
    pulse.integrate(folder, args)
    data = {}
    for surface in ("cube", "ball"):
        for index, position in enumerate(POSITIONS):
            key = f"{surface}/{index}"
            # The same 32-unit source window has 2N/stride samples.
            result = pulse.observer(folder, key, n // stride, position, args.stream)
            data[key] = {
                k: v
                for k, v in result.items()
                if k.endswith(("_gain_error", "_phase_deg"))
            }
    return data


def envelope(data, method):
    gain, phase = [
        np.max(np.abs([row[method + suffix] for row in data.values()]), axis=0)
        for suffix in ("_gain_error", "_phase_deg")
    ]

    def last(limit):
        valid = (gain * 100 <= limit) & (phase <= limit)
        return int(np.logical_and.accumulate(valid).sum())

    return dict(
        gain_percent=(100 * gain).tolist(),
        phase_deg=phase.tolist(),
        k10=last(10),
        k5=last(5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "post", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--stream", type=float, choices=(0.0, 0.04), required=True)
    args = parser.parse_args()
    args.positions = POSITIONS
    for key in ("preprocess", "solver", "post"):
        setattr(args, key, getattr(args, key).resolve())
    cases = []
    report = dict(bins=pulse.BINS.tolist(), positions=POSITIONS.tolist(), cases=cases)
    stream = args.stream
    args.convected = bool(stream)
    for n, strides in STRIDES.items():
        for stride in strides:
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                pulse.generate(folder, args, n, interval=stride)
                frames = digest(folder, n, stride)
                if stride == 1:
                    baseline = frames
                check(
                    frames == baseline[::stride],
                    (n, stream, stride, "sample mismatch"),
                )
                wave = analyze(folder, args, n, stride)
                control = analyze(
                    pulse.analytical_copy(folder, stream), args, n, stride
                )
            summaries = {
                name: {method: envelope(data, method) for method in pulse.METHODS}
                for name, data in (("wave", wave), ("control", control))
            }
            cases.append(
                dict(
                    n=n,
                    stream=stream,
                    stride=stride,
                    dt=16 * stride / n,
                    frames=len(frames),
                    sha256=hashlib.sha256(b"".join(frames)).hexdigest(),
                    summary=summaries,
                    wave=wave,
                    control=control,
                )
            )
            print(
                n,
                stream,
                stride,
                [s["k10"] for s in summaries["wave"].values()],
                flush=True,
            )
            args.output.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
