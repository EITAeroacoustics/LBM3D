"""Hanson axial lift specialization and independent thickness volume transform."""

import math
import csv
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import h5py
import numpy as np
from write_p2b import write_h5, xdmf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


C = 1 / np.sqrt(3)
OM = 0.45 * C
H = 0.01
ALPHA = 0.12
PHI = 0.23
PSI = 0.41
DIST = 100000.0
P0 = 0.002
BINS = np.array([3, 6, 9])
ANGLES = [60, 120]
OBS = {
    str(a): DIST
    * np.array([np.cos(t), np.sin(t) * np.cos(PSI), np.sin(t) * np.sin(PSI)])
    for a in ANGLES
    for t in [np.deg2rad(a)]
}


def bessel(n, x):
    term = (x / 2) ** n / math.factorial(int(n))
    total = term.copy()
    for j in range(1, 32):
        term = term * (-x * x / 4) / (j * (n + j))
        total += term
    return total


def hanson(sign=1):
    # Continuous blade, not the tessellated panels. Positive-time single-sided.
    u, w = np.polynomial.legendre.leggauss(64)
    r = 0.7 + 0.3 * u
    result = []
    for theta in np.deg2rad(ANGLES):
        modes = []
        for n in BINS:
            k = n * OM / C
            mu = k * np.cos(theta)
            azimuth = 2 * np.sin(n * ALPHA) / n
            common = (
                2
                * 3
                * azimuth
                * 1j ** int(n)
                * np.exp(1j * (sign * n * (PHI - PSI) - k * DIST))
                / (4 * np.pi * DIST)
            )
            ring = 0.3 * w * r * bessel(n, k * r * np.sin(theta))
            lift = 1j * mu * np.exp(1j * mu * H) * np.sum(ring * P0 * (1 + 0.4 * r))
            thickness = -((n * OM) ** 2) * 2 * H * np.sinc(mu * H / np.pi) * sum(ring)
            modes.append(
                [common * lift, common * thickness, common * (lift + thickness)]
            )
        result.append(modes)
    return np.array(result).transpose(2, 0, 1)


def mesh(n, loaded=True, tangential=False):
    vertices = []
    faces = []
    pressure = []
    m = n // 2
    for blade in range(3):
        for i in range(n):
            for j in range(m):
                r = 0.4 + i * 0.6 / n
                a = blade * 2 * np.pi / 3 - ALPHA + 2 * ALPHA * j / m
                idx = len(vertices)
                for x in (-H, H):
                    for dr, da in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                        ang = a + da * 2 * ALPHA / m
                        radius = r + dr * 0.6 / n
                        vertices.append([x, radius * np.cos(ang), radius * np.sin(ang)])

                def face(loop, p=0.0):
                    faces.append(
                        dict(surfel_id=len(faces), vertices=[idx + k for k in loop])
                    )
                    pressure.append(p)

                face([4, 5, 6, 7], P0 * (1 + 0.4 * (r + 0.3 / n)) if loaded else 0.0)
                face([3, 2, 1, 0])
                for k, edge in enumerate([j == 0, i == n - 1, j == m - 1, i == 0]):
                    if edge:
                        end = (k + 1) % 4
                        face(
                            [k, end, end + 4, k + 4],
                            0.003 * (1 + 0.4 * (r + 0.3 / n))
                            if tangential and k == 2
                            else 0.0,
                        )
    return dict(
        vertices=vertices, elements=faces, body="blade", region="rotor"
    ), np.array(pressure)


def make(path, n, steps, sign, loaded, tangential=False, *, basis=None):
    surface, p = mesh(n, loaded, tangential)
    motion = dict(
        origin=[0.0, 0.0, 0.0],
        axis=[1.0, 0.0, 0.0],
        angle=PHI,
        omega=sign * OM,
        reference_time=0.0,
    )
    if basis is not None:
        motion["axis"] = basis[:, 0].tolist()
        surface["vertices"] = (np.asarray(surface["vertices"]) @ basis.T).tolist()
    vals = np.zeros((len(p), 5))
    vals[:, 0] = 1 + 3 * p
    vals[:, 4] = p
    dt = 2 * np.pi / OM / steps
    frames = [
        dict(step=i, time=i * dt, fields=dict(blade=vals)) for i in range(1, steps + 1)
    ]
    with h5py.File(path / "fwh.h5", "w") as h:
        write_h5(
            h,
            dict(
                frames=frames, regions=dict(rotor=motion), surfaces=dict(blade=surface)
            ),
        )
        h["Metadata"].attrs.update(start_step=1, end_step=steps, interval_steps=1)
        xdmf(h).write(path / "fwh.xdmf")


def reference_results(cfg, output, bins, block):
    # Exercise the frozen direct rotating reference only in this test harness.
    from Postprocess.FWH import acoustic, job

    pair = acoustic.InputPair()
    options = job.plan(cfg, pair, job.available(), block_frames=block)
    with output.open("x", newline="") as f:
        acoustic.write_results(
            f, acoustic.checked_results((*options[:-1], np.asarray(bins)), pair)
        )


def run(path, steps, order, mach=0.0):
    with (path / "mic.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "x", "y", "z"])
        for key, point in OBS.items():
            writer.writerow([key, *(point + [DIST * mach, 0, 0])])
    cfg = path / "case.inputs"
    cfg.write_text(
        f"reference.velocity = {C * mach} 0 0\ninput.file = {path}/fwh.xdmf\nobserver.file = {path}/mic.csv\nestimate.test.surfaces = blade\ntime.order = {order}\n"
    )
    output = path / "result.csv"
    reference_results(cfg, output, BINS, 3 if order == 2 else 7)
    with output.open() as file:
        rows = list(csv.DictReader(file))
    output.unlink()

    def series(domain):
        data = np.array(
            [
                [
                    (float(r["time_or_frequency"]), float(r["real"]), float(r["imag"]))
                    for r in rows
                    if r["domain"] == domain and r["id"] == name
                ]
                for name in OBS
            ]
        )
        assert np.all(data[:, :, 0] == data[0, :, 0])
        return data[0, :, 0], data[:, :, 1] + 1j * data[:, :, 2]

    t, y = series("time")
    f, z = series("frequency")
    assert not y.imag.any()
    period = steps // 3
    assert len(t) >= period
    np.testing.assert_allclose(f * 2 * np.pi, BINS * OM)
    tone = 2 * y[:, :period] @ np.exp(-2j * np.pi * t[:period, None] * f) / period
    return np.stack([tone, z])


def test(path, n, steps, sign, order):
    values = []
    for loaded in [False, True]:
        make(path, n, steps, sign, loaded)
        values.append(run(path, steps, order))
    empty, total = values
    expected = hanson(sign)
    actual = np.stack([total - empty, empty, total], axis=1)
    ratios = actual / expected
    amp = abs(abs(ratios) - 1).max(axis=(2, 3))
    phase = abs(np.angle(ratios, deg=True)).max(axis=(2, 3))
    print(
        n, steps, sign, order, "amp", amp.tolist(), "phase", phase.tolist(), flush=True
    )
    if "--details" in sys.argv:
        for method, data in zip(("time", "frequency"), actual):
            for kind, result, ref in zip(
                ("loading", "thickness", "total"), data, expected
            ):
                for angle, line, target in zip(ANGLES, result, ref):
                    for mode, value, exact in zip(BINS, line, target):
                        print(
                            "line",
                            n,
                            steps,
                            sign,
                            order,
                            method,
                            kind,
                            angle,
                            mode,
                            exact.real,
                            exact.imag,
                            value.real,
                            value.imag,
                            abs(abs(value / exact) - 1),
                            np.angle(value / exact, deg=True),
                        )
    assert amp.max() < 0.05 and phase.max() < 3


def guards(path):
    cfg = path / "case.inputs"
    original = cfg.read_text().split("\n", 1)[1]
    mic = path / "mic.csv"
    for mode, cause in (
        ("flow", "time-domain only"),
        ("inside", "bounding cylinder"),
        ("relative", "blade tip"),
        ("speed", "blade tip"),
    ):
        cfg.write_text(
            original
            + {
                "flow": "reference.velocity = 0 0.1 0\nfrequency.bins = 3\n",
                "relative": "reference.velocity = 0.53 0 0\n",
            }.get(mode, "reference.velocity = 0 0 0\n")
        )
        if mode == "inside":
            mic.write_text("id,x,y,z\ninside,0,0.7,0\n")
        if mode == "speed":
            mic.write_text("id,x,y,z\nfar,5,0,0\n")
            with h5py.File(path / "fwh.h5", "r+") as h:
                h["Regions/rotor/Motion"].attrs.modify("angular_velocity", 1.0)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "Postprocess.FWH.acoustic",
                "--check-config",
                cfg,
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        assert proc.returncode and cause in proc.stderr, proc.stderr
        print("PASS reject", mode)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    with TemporaryDirectory() as folder:
        test(Path(folder), 12, 384, 1, 2)
        test(Path(folder), 12, 384, -1, 4)
        if "--fine" in sys.argv:
            for order in (2, 4):
                test(Path(folder), 24, 768, 1, order)
        guards(Path(folder))
