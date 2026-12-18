"""Manufactured unsteady contra-rotors. Independent continuous sideband reference."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import h5py
import numpy as np
from check_hanson import (
    ALPHA,
    ANGLES,
    C,
    DIST,
    H,
    OBS,
    OM,
    PSI,
    bessel,
    mesh,
    write_h5,
    xdmf,
)

BASE = OM / 3
# signed shaft order, axial position, pose at t=0, modulation order, load phase
ROTORS = {"fore": (2, -0.42, 0.23, 2, 0.36), "aft": (-3, 0.42, -0.31, 1, -0.57)}
ORDERS = np.array([1, 2, 4, 6, 8, 9, 10, 12, 18])
SCALE = 0.45


def reference(name, mach):
    spin, x0, initial, q, phase = ROTORS[name]
    u, w = np.polynomial.legendre.leggauss(64)
    r = 0.7 + 0.3 * u
    values = np.zeros((len(ANGLES), len(ORDERS)), complex)
    for j, theta in enumerate(np.deg2rad(ANGLES)):
        b = 1 + mach * np.cos(theta)
        for i, k in enumerate(ORDERS):
            omega = k * BASE
            wave = omega / (C * b)
            mu = wave * np.cos(theta)
            depth = 2 * H * np.sinc(mu * H / np.pi)
            # Pressure sidebands shift the temporal order, not the spatial mode.
            for shift in (-1, 0, 1):
                carrier = k - shift * q
                if carrier < 0 or carrier % (3 * abs(spin)):
                    continue
                n = carrier // abs(spin)
                az = n * np.sign(spin)
                chord = 2 * ALPHA * np.sinc(n * ALPHA / np.pi)
                ring = 0.3 * w * bessel(n, wave * r * np.sin(theta))
                top = (
                    1j
                    * mu
                    * np.exp(1j * mu * H)
                    * chord
                    * sum(ring * r * 0.002 * (1 + 0.4 * r))
                )
                side = (
                    1j
                    * az
                    * np.exp(1j * az * ALPHA)
                    * depth
                    * sum(ring * 0.003 * (1 + 0.4 * r) / r)
                )
                if shift:
                    source = (
                        SCALE
                        / 2
                        * np.exp(1j * shift * phase)
                        * (top + side * np.exp(1j * shift * 0.7))
                    )
                else:
                    source = (
                        top + side - (omega / b) ** 2 * depth * chord * sum(ring * r)
                    )
                arg = az * (initial - PSI) + mu * x0 - omega * DIST / C
                values[j, i] += (
                    6
                    * 1j ** int(n)
                    * np.exp(1j * arg)
                    * source
                    / (4 * np.pi * DIST * b)
                )
    return values


def make(path, n, period):
    surfaces = {}
    motions = {}
    _, top = mesh(n, True, False)
    _, side = mesh(n, False, True)
    for name, (spin, x0, initial, q, phase) in ROTORS.items():
        geo, _ = mesh(n, True, True)
        for point in geo["vertices"]:
            point[0] += x0
        geo.update(body=name, region=name)
        surfaces[name] = geo
        ref = 1.25 * spin
        motions[name] = dict(
            origin=[x0, 0.0, 0.0],
            axis=[1.0, 0.0, 0.0],
            omega=spin * BASE,
            angle=initial + spin * BASE * ref,
            reference_time=ref,
        )
    frames = []
    dt = 2 * np.pi / (BASE * period)
    for step in range(13, 13 + 2 * period):
        t = step * dt
        fields = {}
        for name, (_, _, _, q, phase) in ROTORS.items():
            a = q * BASE * t + phase
            p = top * (1 + SCALE * np.cos(a)) + side * (1 + SCALE * np.cos(a + 0.7))
            vals = np.zeros((len(p), 5))
            vals[:, 0] = 1 + 3 * p
            vals[:, 4] = p
            fields[name] = vals
        frames.append(dict(step=step, time=t, fields=fields))
    with h5py.File(path / "fwh.h5", "w") as h:
        write_h5(h, dict(frames=frames, regions=motions, surfaces=surfaces))
        h["Metadata"].attrs.update(
            start_step=13, end_step=12 + 2 * period, interval_steps=1
        )
        xdmf(h).write(path / "fwh.xdmf")


def solve(path, period, mach, order, swap=False, pair_only=False):
    with (path / "mic.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "z"])
        for key, point in OBS.items():
            w.writerow([key, *(point + [DIST * mach, 0.0, 0.0])])
    cfg = path / "case.inputs"
    cfg.write_text(f"""input.file = {path}/fwh.xdmf
observer.file = {path}/mic.csv
flow.velocity = {C * mach} 0 0
estimate.fore.surfaces = fore
estimate.aft.surfaces = aft
estimate.pair.surfaces = {"aft fore" if swap else "fore aft"}
time.order = {order}
block.frames = {7 if swap else 3}
frequency.bins = {" ".join(map(str, 2 * ORDERS))}
""")
    if pair_only:
        cfg.write_text(
            "".join(
                line
                for line in cfg.read_text().splitlines(True)
                if not line.startswith(("estimate.fore.", "estimate.aft."))
            )
        )
    output = path / "pressure.csv"
    subprocess.run(
        [sys.executable, "-B", "-m", "Postprocess.FWH.acoustic", cfg, output],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
    with output.open() as f:
        rows = list(csv.DictReader(f))
    output.unlink()
    output.with_suffix(".csv.json").unlink()
    results = {}
    times = None
    signals = {}
    for name in ("pair",) if pair_only else ("fore", "aft", "pair"):
        signals[name] = []
        data = []
        for key in OBS:

            def series(kind):
                return np.array(
                    [
                        (
                            float(v["time_or_frequency"]),
                            float(v["real"]),
                            float(v["imag"]),
                        )
                        for v in rows
                        if v["domain"] == kind
                        and v["estimate"] == name
                        and v["id"] == key
                    ]
                )

            t, p, zero = series("time").T
            f, a, b = series("frequency").T
            assert len(t) >= period and not zero.any()
            if times is None:
                times = t
            np.testing.assert_array_equal(times, t)
            signals[name].append(p)
            np.testing.assert_allclose(2 * np.pi * f, BASE * ORDERS, rtol=1e-11)
            z = 2 * p[:period] @ np.exp(-1j * BASE * t[:period, None] * ORDERS) / period
            data.append([z, a + 1j * b])
        results[name] = np.array(data).transpose(1, 0, 2)
    if not pair_only:
        np.testing.assert_array_equal(
            signals["pair"], np.add(signals["fore"], signals["aft"])
        )
    return results, times, signals


def check(path, n, period, mach, order):
    result, times, signals = solve(path, period, mach, order)
    if (n, mach, order) == (12, 0.2, 2):
        for pair_only in (False, True):
            other, grid, traces = solve(path, period, mach, order, True, pair_only)
            np.testing.assert_array_equal(grid, times)
            for label, values in other.items():
                for a, b in [(values, result[label]), (traces[label], signals[label])]:
                    np.testing.assert_allclose(
                        a, b, rtol=0, atol=1e-11 * np.max(np.abs(b))
                    )
        print("PASS reversed declarations, block change and direct combined pressure")
    exact = {name: reference(name, mach) for name in ROTORS}
    exact["pair"] = exact["fore"] + exact["aft"]
    worst = []
    for name, ref in exact.items():
        for j, angle in enumerate(ANGLES):
            for i, k in enumerate(ORDERS):
                e = ref[j, i]
                if not e:
                    continue
                for method, v in zip(("time", "frequency"), result[name][:, j, i]):
                    err = abs(abs(v / e) - 1)
                    phase = np.angle(v / e, deg=True)
                    worst.append((err, abs(phase)))
                    if "--details" in sys.argv:
                        print(
                            "line",
                            n,
                            period,
                            mach,
                            order,
                            name,
                            angle,
                            k,
                            method,
                            e.real,
                            e.imag,
                            v.real,
                            v.imag,
                            err,
                            phase,
                        )
    delta = result["pair"] - result["fore"] - result["aft"]
    relative = np.max(abs(delta), axis=(1, 2)) / np.max(abs(exact["pair"]))
    amp, angle = np.max(worst, axis=0)
    print("case", n, period, mach, order, len(worst), amp, angle, relative, flush=True)
    assert amp <= 0.05 and angle <= 3 and max(relative) < 1e-10


CASES = [
    (12, 384, 0.0, 2),
    (12, 384, 0.2, 2),
    (12, 384, -0.2, 2),
    (18, 576, 0.0, 4),
    (18, 576, 0.2, 4),
    (18, 576, -0.2, 4),
    (18, 576, 0.2, 2),
    (18, 576, 0.0, 2),
    (18, 576, -0.2, 2),
]


def trial(case):
    n, period, mach, order = case
    with TemporaryDirectory() as d:
        path = Path(d)
        make(path, n, period)
        check(path, n, period, mach, order)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    for case in CASES if "--fine" in sys.argv else CASES[:2]:
        trial(case)
