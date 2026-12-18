"""Hanson circumferential force and axial flow, evaluated on continuous blades."""

import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from check_hanson import (
    ALPHA,
    ANGLES,
    BINS,
    C,
    DIST,
    H,
    OM,
    OBS,
    PHI,
    PSI,
    bessel,
    make,
    run,
)


def reference(sign, mach, tunnel_cosines=None):
    u, w = np.polynomial.legendre.leggauss(64)
    r = 0.7 + 0.3 * u
    results = []
    for i, theta in enumerate(np.deg2rad(ANGLES)):
        cosine = np.cos(theta) if tunnel_cosines is None else tunnel_cosines[i]
        factor = 1 + mach * cosine
        modes = []
        for n in BINS:
            omega = n * OM
            k = omega / (C * factor)
            mu = k * np.cos(theta)
            ring = 0.3 * w * bessel(n, k * r * np.sin(theta))
            chord = 2 * np.sin(n * ALPHA) / n
            axial = 2 * H * np.sinc(mu * H / np.pi)
            common = (
                6
                * 1j ** int(n)
                * np.exp(1j * (sign * n * (PHI - PSI) - omega * DIST / C))
                / (4 * np.pi * DIST * factor)
            )
            lift = (
                1j
                * mu
                * np.exp(1j * mu * H)
                * chord
                * sum(ring * r * 0.002 * (1 + 0.4 * r))
            )
            # The positive-angle face has normal e_phi. Its azimuth derivative
            # gives i*s*n and its area is dx dr, without the polar factor r.
            torque = (
                1j
                * sign
                * n
                * np.exp(1j * sign * n * ALPHA)
                * axial
                * sum(ring * 0.003 * (1 + 0.4 * r) / r)
            )
            volume = -((omega / factor) ** 2) * axial * chord * sum(ring * r)
            modes.append(
                common
                * np.array(
                    [lift, torque, lift + torque, volume, volume + lift + torque]
                )
            )
        results.append(modes)
    return np.array(results).transpose(2, 0, 1)


def test(path, n, steps, sign, order, mach):
    values = []
    for top, side in [(False, False), (True, False), (False, True), (True, True)]:
        make(path, n, steps, sign, top, side)
        values.append(run(path, steps, order, mach))
    empty, axial, tangent, total = values
    exact = reference(sign, mach)
    actual = np.stack(
        [axial - empty, tangent - empty, total - empty, empty, total], axis=1
    )
    ratios = actual / exact
    amp = abs(abs(ratios) - 1)
    phase = np.angle(ratios, deg=True)
    print(
        "case",
        mach,
        n,
        steps,
        sign,
        order,
        "amp",
        amp.max(axis=(2, 3)).tolist(),
        "phase",
        abs(phase).max(axis=(2, 3)).tolist(),
        flush=True,
    )
    if "--details" in sys.argv:
        for idx in np.ndindex(actual.shape):
            method, kind, angle, mode = idx
            v = actual[idx]
            e = exact[idx[1:]]
            print(
                "line",
                mach,
                n,
                steps,
                sign,
                order,
                ("time", "frequency")[method],
                ("axial", "tangent", "loading", "thickness", "total")[kind],
                ANGLES[angle],
                BINS[mode],
                e.real,
                e.imag,
                v.real,
                v.imag,
                amp[idx],
                phase[idx],
            )
    np.testing.assert_allclose(total, axial + tangent - empty, rtol=1e-7, atol=1e-19)
    assert amp.max() <= 0.05 and abs(phase).max() <= 3


def installed(path, angle, roll, sign, order, mach):
    """Rotate the physical rotor and radiation directions, keep tunnel flow fixed."""
    a, b = np.deg2rad([angle, roll])
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    basis = np.array([[ca, -sa, 0], [cb * sa, cb * ca, -sb], [sb * sa, sb * ca, cb]])
    rays = np.array(list(OBS.values())) @ basis.T / DIST
    # Rays are defined in the medium. Add convection over the common flight time.
    points = DIST * (rays + [mach, 0, 0])
    with (path / "mic.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "x", "y", "z"])
        for key, point in zip(OBS, points):
            writer.writerow([key, *point])
    cfg = path / "case.inputs"
    cfg.write_text(
        f"input.file = {path}/fwh.xdmf\nobserver.file = {path}/mic.csv\n"
        f"reference.velocity = {mach * C} 0 0\ntime.order = {order}\n"
        "estimate.test.surfaces = blade\n"
    )
    root = Path(__file__).resolve().parents[2]
    values = []
    for loaded in (False, True):
        make(path, 12, 384, sign, loaded, loaded, basis=basis)
        out = path / "result.csv"
        subprocess.run(
            [sys.executable, "-B", "-m", "Postprocess.FWH.acoustic", cfg, out],
            cwd=root,
            check=True,
        )
        with out.open() as f:
            rows = list(csv.DictReader(f))
        out.unlink()
        out.with_suffix(".csv.json").unlink()
        assert rows and all(row["domain"] == "time" for row in rows)
        tones = []
        for key in OBS:
            series = [r for r in rows if r["id"] == key][:128]
            t = np.array([float(r["time_or_frequency"]) for r in series])
            p = np.array([float(r["real"]) for r in series])
            assert len(t) == 128
            tones.append(2 * p @ np.exp(-1j * t[:, None] * (BINS * OM)) / len(t))
        values.append(np.array(tones))
    empty, total = values
    exact = reference(sign, mach, rays[:, 0])
    ratio = np.stack([total - empty, empty, total]) / exact[2:]
    amp = abs(abs(ratio) - 1).max()
    phase = abs(np.angle(ratio, deg=True)).max()
    print("inclined", angle, roll, sign, order, mach, amp, phase, flush=True)
    assert amp <= 0.05 and phase <= 3


def sweep_limits():
    from Postprocess.FWH.rotating import check_sweep

    # Exact 3-4-5 geometry. The axial-only estimate would accept the sonic case.
    mesh = dict(coordinates=np.array([[0.0, 0.0, 1.0]]))
    for sign in (-1, 1):
        for tip, accepted in [(0.34999, True), (0.35, False), (0.35001, False)]:
            motion = dict(
                rotation_axis=[0.8, 0.6, 0],
                rotation_origin=[0, 0, 0],
                angular_velocity=sign * tip,
            )
            try:
                check_sweep(motion, mesh, {}, 1.0, np.array([0.75, 0.0, 0.0]))
            except ValueError as exc:
                assert not accepted and "blade tip Mach" in str(exc)
            else:
                assert accepted
    print("PASS full-revolution tip limits")


CASES = [
    (12, 384, 1, 2, 0.2),
    (12, 384, -1, 4, -0.2),
    (12, 384, 1, 2, 0.0),
    (12, 384, -1, 4, 0.2),
    (12, 384, 1, 2, -0.2),
    (24, 768, 1, 2, 0.2),
    (24, 768, -1, 4, -0.2),
]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    cases = CASES if "--fine" in sys.argv else CASES[:2]
    with TemporaryDirectory() as folder:
        for case in cases:
            test(Path(folder), *case)
        sweep_limits()
        installed(Path(folder), 35, 23, 1, 2, 0.2)
        installed(Path(folder), 90, 0, -1, 4, 0.2)
        installed(Path(folder), 130, -30, -1, 2, -0.2)
        installed(Path(folder), 130, -30, 1, 2, 0.2)
