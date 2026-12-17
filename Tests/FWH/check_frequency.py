"""Independent NumPy source FFT and analytic receiver tests for EITFWH."""

import shutil
import h5py
import numpy as np

from check_geometry import check


def reference(folder, name, position, bins):
    # Full arrays are confined to this small independent test. Reconstruct
    # normals from the polygon topology, then transform Qn and Li with rfft.
    with h5py.File(folder / "geometry.h5") as h:
        g = h["surfaces"][name]
        center = g["centroid"][:]
        area = g["area"][:]
        xyz = g["vertices"][:][g["connectivity"][:]]
        loops = np.split(xyz, g["offsets"][1:-1])
        normal = np.array(
            [np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) for p in loops]
        )
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        start = int(g.attrs["first_surfel"])
        c = h.attrs["sound_speed"]
        rho0 = h.attrs["reference_density"]
        stream = h.attrs["reference_velocity"]
        dt = h.attrs["level_dt"] * h.attrs["interval_steps"]
    frames = []
    for file in sorted(folder.glob("samples_*.h5")):
        with h5py.File(file) as h:
            frames.append(h["samples"][:, start : start + len(area)])
    data = np.concatenate(frames)
    n = len(data)
    rho = data[:, :, 0]
    u = data[:, :, 1:]
    rho_un = rho * np.einsum("tij,ij->ti", u, normal)
    q = rho_un - rho0 * (normal @ stream)
    force = (rho - rho0)[:, :, None] * normal / 3 + rho_un[:, :, None] * (u - stream)
    factors = np.where((bins == 0) | (2 * bins == n), 1.0, 2.0) / n
    qhat = np.fft.rfft(q, axis=0)[bins] * factors[:, None]
    lhat = np.fft.rfft(force, axis=0)[bins] * factors[:, None, None]
    delta = position - center
    a = c * c - stream @ stream
    projection = delta @ stream
    delay = (np.sqrt(projection**2 + a * (delta**2).sum(axis=1)) - projection) / a
    radius = c * delay
    rhat = (delta - delay[:, None] * stream) / radius[:, None]
    mach = -stream / c
    mr = rhat @ mach
    lr = np.einsum("kij,ij->ki", lhat, rhat)
    lm = lhat @ mach
    iw = 2j * np.pi * np.fft.rfftfreq(n, dt)[bins, None]
    s1 = iw * qhat / radius / (1 - mr) ** 2
    s2 = qhat * c * (mr - mach @ mach) / radius**2 / (1 - mr) ** 3
    s3 = iw * lr / c / radius / (1 - mr) ** 2
    s4 = (lr - lm) / radius**2 / (1 - mr) ** 2
    s5 = lr * (mr - mach @ mach) / radius**2 / (1 - mr) ** 3
    kernel = area * np.exp(-iw * delay) / (4 * np.pi)
    return np.array([(kernel * term).sum(axis=1) for term in (s1 + s2, s3 + s4 + s5)])


def complex_signal(group):
    return np.array(
        [
            group[key + "_real"][:] + 1j * group[key + "_imag"][:]
            for key in ("p_thickness", "p_loading", "p_total")
        ]
    )


def frequency_test(folder, execute):
    bins = np.array([0, 1, 5, 6, 7, 12, 84])
    execute("harmonic", "pre.h5", bins=bins, check_only=True)
    execute("harmonic", "spectrum.h5", bins=bins)
    execute("harmonic", "serial.h5", bins=bins, ranks=1, batch=7)
    execute("harmonic", "pressure.h5")
    report = {}
    with (
        h5py.File(folder / "spectrum.h5") as h,
        h5py.File(folder / "serial.h5") as serial,
        h5py.File(folder / "pressure.h5") as time,
    ):
        check(
            h.attrs["format"] == b"LBM3D_EITFWH_FREQUENCY"
            and h.attrs["complete"] == 1
            and h.attrs["source_frames"] == 168
            and h.attrs["phase_origin"] == 0
            and h.attrs["derivative"] == b"i_omega",
            "spectrum identity",
        )
        check(set(h) == {"cube", "cube_half", "ball", "ball_half"}, "faces")
        for name in h:
            for observer in ("0", "1"):
                key = f"{name}/{observer}"
                g = h[key]
                pos = g.attrs["position"]
                check(
                    np.array_equal(g["bin"][:], bins)
                    and np.allclose(g["frequency"][:], bins / 168, rtol=1e-14, atol=0),
                    key,
                )
                values = complex_signal(g)
                check(np.array_equal(values[0] + values[1], values[2]), "source sum")
                fft = reference(folder / "harmonic/wave", name, pos, bins)
                fft_error = abs(values[:2] - fft).max()
                parallel_error = abs(values - complex_signal(serial[key])).max()
                check(
                    max(fft_error, parallel_error) < 1.0e-16,
                    (key, fft_error, parallel_error),
                )
                distance = np.linalg.norm(pos - 16)
                exact = (
                    1.0e-5 / distance * np.exp(-2j * np.pi * np.sqrt(3) * distance / 28)
                )
                ratio = values[2, 3] / exact
                # Five whole periods inside the common full-support interval.
                p = time[key]["p_total"][:140]
                t = time[key]["time"][:140]
                time_value = (
                    np.fft.rfft(p)[5] * 2 / 140 * np.exp(-2j * np.pi * t[0] / 28)
                )
                relative = values[2, 3] / time_value
                check(
                    abs(abs(ratio) - 1) < 0.03
                    and abs(np.angle(ratio, deg=True)) < 0.5
                    and abs(relative - 1) < 0.025,
                    key,
                )
                report[key] = dict(
                    gain=abs(ratio),
                    phase_deg=np.angle(ratio, deg=True),
                    time_gain=abs(time_value / exact),
                    frequency_over_time=abs(relative),
                    phase_vs_time_deg=np.angle(relative, deg=True),
                    fft_max_error=fft_error,
                    parallel_max_error=parallel_error,
                )
    odd = np.array([0, 2, 24])
    execute("wave", "odd.h5", bins=odd)
    execute("reordered", "restart.h5", bins=odd, batch=3)
    with (
        h5py.File(folder / "odd.h5") as full,
        h5py.File(folder / "restart.h5") as joined,
    ):
        g = full["ball/0"]
        ref = reference(folder / "wave/wave", "ball", g.attrs["position"], odd)
        report["odd_fft_error"] = abs(complex_signal(g)[:2] - ref).max()
        report["restart_error"] = abs(
            complex_signal(g) - complex_signal(joined["ball/0"])
        ).max()
        check(
            max(report["odd_fft_error"], report["restart_error"]) < 1.0e-16,
            "odd bins or restart",
        )
    # Exercise DC, Nyquist, finite mean flow and a nonzero start time.
    shutil.copytree(folder / "harmonic", folder / "tone")
    with h5py.File(folder / "tone/wave/geometry.h5", "r+") as g:
        g.attrs.modify("reference_velocity", np.array([0.08, 0.0, 0.0]))
        g.attrs.modify("start_step", 17)
    path = folder / "tone/Complete"
    path.write_text(
        path.read_text()
        .replace("first_step = 0", "first_step = 17")
        .replace("= 167\n", "= 184\n")
    )
    for path in (folder / "tone/wave").glob("samples_*.h5"):
        with h5py.File(path, "r+") as h:
            steps = h["level_step"][:]
            h["level_step"][:] = steps + 17
            h["time"][:] = steps + 17.0
            h["samples"][:, :, 1] = h["samples"][:, :, 1] + 0.08
            h["samples"][:, :, 0] = h["samples"][:, :, 0] + (1 + (-1.0) ** steps)[
                :, None
            ] * np.linspace(-0.0001, 0.0001, h["samples"].shape[1])
    execute("tone", "endpoints.h5", bins=bins)
    with h5py.File(folder / "endpoints.h5") as h:
        g = h["ball/0"]
        ref = reference(folder / "tone/wave", "ball", g.attrs["position"], bins)
        report["stream_fft_error"] = abs(complex_signal(g)[:2] - ref).max()
        check(
            h.attrs["phase_origin"] == 17
            and min(abs(ref[:, [0, -1]]).max(axis=0)) > 1.0e-10
            and report["stream_fft_error"] < 1.0e-15,
            "endpoints",
        )
    for bad in ([85], [1, 1], [-1]):
        execute("harmonic", "invalid.h5", bins=bad, check_only=True, error="bin")
    return report
