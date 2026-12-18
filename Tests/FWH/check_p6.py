"""Two-tone convected potential source, independent of the FW-H surface kernel."""

import sys
import csv
import cmath
import math
import io
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
from write_p2b import write_h5, xdmf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Postprocess.FWH.acoustic import solve, ray, controls  # noqa: E402

C = 1 / np.sqrt(3)
X = np.array([[5.0, 0, 0], [-5.0, 0, 0], [0, 5.0, 0]])
W = np.pi / 6 * np.arange(1, 3)


def source(x, u, w):
    a = C * C - u @ u
    b = x @ u
    root = np.sqrt(b * b + a * (x * x).sum(axis=1))
    grad = (b[:, None] * u + a * x) / root[:, None]
    phi = 1e-7 * C * np.exp(-1j * w * (root - b) / a) / root * (W[0] / w) ** 2
    v = phi[:, None] * (-grad / root[:, None] - 1j * w * (grad - u) / a)
    return np.column_stack((-(1j * w * phi + v @ u), v))


def box(n):
    vertices = []
    elements = []
    centers = []
    for axis in range(3):
        for sign in [-1, 1]:
            for i in range(n):
                for j in range(n):
                    loop = []
                    for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                        loop.append(len(vertices))
                        vertices.append(
                            np.roll(
                                [sign, 2 * (i + a) / n - 1, 2 * (j + b) / n - 1], axis
                            ).tolist()
                        )
                    centers.append(np.mean(vertices[-4:], axis=0))
                    elements.append(
                        dict(surfel_id=len(elements), vertices=loop[::sign])
                    )
    return dict(
        vertices=vertices, elements=elements, body="", region="fixed"
    ), np.array(centers)


def make(w, n, points, u):
    mesh, x = box(n)
    fields = np.array([source(x, u, f) for f in W])
    frames = []
    for i in range(4 * points):
        t = i * 12 / points
        y = np.real((np.exp(1j * W * t)[:, None, None] * fields).sum(axis=0))
        frames.append(
            dict(
                step=i + 1,
                time=t,
                fields=dict(
                    box=np.column_stack((1 + 3 * y[:, 0], u + y[:, 1:], y[:, 0]))
                ),
            )
        )
    with h5py.File(w / "fwh.h5", "w") as h:
        write_h5(
            h, dict(frames=frames, regions=dict(fixed={}), surfaces=dict(box=mesh))
        )
        h["Metadata"].attrs.update(start_step=1, end_step=len(frames), interval_steps=1)
        xdmf(h).write(w / "fwh.xdmf")


def check(w, mach):
    u = np.array([mach * C, 0, 0])
    tau = ray(X, C, -u / C, np.ones(3))[0]
    assert np.max(abs(np.linalg.norm(X - tau[:, None] * u, axis=1) - C * tau)) < 1e-12
    ref = np.column_stack([source(X, u, f)[:, 0] for f in W])
    path = w / "fwh.inputs"
    opts = f"input.file = {w}/fwh.xdmf\nestimate.test.surfaces = box\nflow.velocity = {u[0]} 0 0\nfrequency.bins = 4 8\n"
    for bad in [
        "",
        "observer.positions = 1 2 3\n",
        f"observer.file = {w}/obs.csv\nobserver.positions = 1 2 3\n",
    ]:
        path.write_text(opts + bad)
        try:
            controls(path)
        except ValueError:
            continue
        raise AssertionError(bad)

    def run(order, block):
        path.write_text(
            opts
            + f"observer.file = {w}/obs.csv\ntime.order = {order}\nblock.frames = {block}\n"
        )
        [(name, ids, values)] = solve(path)
        assert ids == ["down", "up", "side"]
        return values

    errors = {}
    for n, points in [(6, 64), (12, 32), (12, 64)]:
        make(w, n, points, u)
        for order in [2, 4]:
            t, p, f, z = run(order, 3)
            np.testing.assert_allclose(f * 2 * np.pi, W)
            assert len(t) >= points
            phase = np.exp(1j * W[:, None] * t[:points])
            exact = np.real(ref @ phase)
            signal = p[:, :points]
            wave = np.linalg.norm(signal - exact, axis=1) / np.linalg.norm(
                exact, axis=1
            )
            tone = 2 * signal @ phase.conj().T / points
            ratios = np.stack([z / ref, tone / ref])
            amp = np.max(abs(abs(ratios) - 1))
            angle = np.max(abs(np.angle(ratios, deg=True)))
            freq = np.max(abs(z / ref - 1))
            diff = np.max(abs((tone - z) / ref))
            errors[n, points, order] = (freq, diff)
            print(
                mach,
                n,
                points,
                order,
                *(f"{x:.6g}" for x in [freq, diff, amp, angle, max(wave)]),
                flush=True,
            )
            if (n, points) == (12, 64):
                assert amp <= 0.05 and angle <= 3 and max(wave) <= 0.05
                assert (
                    freq < errors[6, 64, order][0] and diff < errors[12, 32, order][1]
                )
                for a, b in zip((t, p, f, z), run(order, 7)):
                    np.testing.assert_allclose(
                        a, b, atol=1e-12 * np.max(abs(a)), rtol=0
                    )


def reference_archive():
    # Recheck saved line identities and amplitude/phase without re-running fine meshes.
    with zipfile.ZipFile(Path(__file__).with_name("P6_reference.zip")) as archive:
        for name, count in (
            ("Hanson", 144),
            ("Hanson_axial", 420),
            ("Dual_rotor", 756),
        ):
            with archive.open(name + ".csv") as raw:
                rows = list(csv.reader(io.TextIOWrapper(raw, encoding="utf-8")))[1:]
            assert len(rows) == count == len({tuple(r[:-6]) for r in rows})
            for row in rows:
                a, b, c, d, error, phase = map(float, row[-6:])
                ratio = complex(c, d) / complex(a, b)
                assert abs(abs(abs(ratio) - 1) - error) < 1e-12 and 0 <= error <= 0.05
                assert (
                    abs(math.degrees(cmath.phase(ratio)) - phase) < 1e-10
                    and abs(phase) <= 3
                )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    reference_archive()
    with TemporaryDirectory() as d:
        w = Path(d)
        (w / "obs.csv").write_text("id,x,y,z\ndown,5,0,0\nup,-5,0,0\nside,0,5,0\n")
        for mach in [0, 0.2]:
            check(w, mach)
    print("PASS P6 fixed box")
