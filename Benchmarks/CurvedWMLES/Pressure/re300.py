"""D48, Re=300. Read completed research logs from the r300 directory.

Pass no arguments for an offline known-signal check. The two windows are
specified in D/U before running. Report drift even for a weak or noisy wake.
"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from measure import metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "RefinedSphere3D"))
import T48_re300_periodic as wake  # noqa: E402


def history(folder):
    """Return force and diameter-based torque coefficients, and t* sampling rate."""
    tags = {"zero": 0.0, "cw05": 0.5, "ccw05": -0.5, "cw10": 0.5, "ccw10": -0.5}
    tag = (folder / "spin").read_text().strip()
    spin = tags[tag]
    options = {}
    for name in ("pre.inputs", "solve.inputs"):
        for s in (folder / name).read_text().splitlines():
            if "=" in s:
                k, v = s.split("=", 1)
                options[k.strip()] = v.strip()
    u = float(options["sphere.ux"])
    rate = round(6 / u)
    assert u in (0.05, 0.1) and float(options["sphere.radius"]) == 6
    assert abs(float(options["fluid.kinematic_viscosity"]) * 300 - 12 * u) < 1e-15
    assert (
        options["wall.model"] == "resolved" and options["turbulence.model"] == "laminar"
    )
    n = int(options["run.max_steps"])
    assert n == 260 * rate
    loads = []
    shifts = []
    with (folder / "run.log").open() as f:
        for line in f:
            if line.startswith("LBM_IBM_LOAD "):
                z = dict(x.split("=", 1) for x in line.split()[1:])
                assert int(z["step"]) == len(loads) + 1
                loads.append(
                    [float(x) for k in ("force", "torque") for x in z[k].split(",")]
                )
            elif line.startswith("R300_SPIN "):
                shifts.append(dict(x.split("=", 1) for x in line.split()[1:]))
    (shift,) = shifts
    assert abs(float(shift["omega"]) + spin * u / 6) < 1e-14
    assert (float(shift["absolute"]) > 0) == (spin != 0)
    assert len(loads) == n
    a = np.asarray(loads) / (0.5 * np.pi * 36 * u * u)
    assert a.shape == (n, 6) and np.isfinite(a).all()
    a[:, 3:] /= 12
    return (
        a,
        rate,
        dict(
            U=u,
            spin=spin,
            dm=float(shift["signed"]),
            abs_dm=float(shift["absolute"]),
            max_mismatch=float(shift["mismatch"]),
        ),
    )


def spectrum(y, rate):
    y = y - y.mean()
    window = np.hanning(len(y))
    power = abs(np.fft.rfft(y * window)) ** 2 / (len(y) * (window @ window))
    power[1:] *= 2
    if len(y) % 2 == 0:
        power[-1] *= 0.5
    np.testing.assert_allclose(
        power.sum(), np.average(y * y, weights=window**2), rtol=1e-10, atol=1e-17
    )
    st = np.fft.rfftfreq(len(y), 1 / rate)
    peak = 1 + np.argmax(power[1:])
    return st[peak], np.sqrt(power[st >= 1].sum())


def summarize(a, rate):
    assert len(a) == 60 * rate
    cd, cy, cz = a[:, :3].T
    rows = [
        dict(tstar=(k + 1) / rate, cd=d, cl_y=y, cl_z=z)
        for k, (d, y, z) in enumerate(a[:, :3])
    ]
    axis = wake.principal_axis(rows)
    lift = (a[:, 1:3] - axis["mean_lift_vector"]) @ axis["oscillation_axis"]
    np.testing.assert_allclose(
        lift.var(), axis["major_variance"], rtol=1e-10, atol=1e-17
    )
    crossings = wake.upward_crossings([r["tstar"] for r in rows], lift)
    cycles = wake.complete_cycles(rows, lift, crossings)
    p = np.diff(crossings)
    amp = np.array([r["cl_half_peak_to_peak"] for r in cycles])
    splits = len(p) // 2
    cl_st, high_l = spectrum(lift, rate)
    cd_st, high_d = spectrum(cd, rate)
    return dict(
        cd=cd.mean(),
        cy=cy.mean(),
        cz=cz.mean(),
        cl=axis["mean_lift_magnitude"],
        cmz=a[:, 5].mean(),
        sd_d=cd.std(),
        sd_l=lift.std(),
        sd_y=cy.std(),
        sd_z=cz.std(),
        half_d=np.ptp(cd) * 0.5,
        half_l=np.ptp(lift) * 0.5,
        alignment=axis["absolute_mean_to_oscillation_axis_alignment"],
        n=len(p),
        st_cross=1 / p.mean() if len(p) else None,
        cv=p.std() / p.mean() if len(p) else None,
        min_samples=p.min() * rate if len(p) else None,
        amp_d=np.mean([r["cd_half_peak_to_peak"] for r in cycles]) if len(p) else None,
        amp_l=amp.mean() if len(p) else None,
        amp_drift=abs(amp[:splits].mean() - amp[splits:].mean()) / amp.mean()
        if splits and amp.mean() > 0
        else None,
        drag_drift=abs(cd[: len(cd) // 2].mean() - cd[len(cd) // 2 :].mean())
        / abs(cd.mean()),
        st_l=cl_st,
        st_d=cd_st,
        high_d=high_d,
        high_l=high_l,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder):
    assert (folder / "status").read_text().split()[0] == "0", folder
    a, rate, info = history(folder)
    sponge = folder.name.startswith(("layer", "sides", "six"))
    prescript = (folder / "pre.inputs").read_text().splitlines()
    for face in ("x_min", "x_max"):
        assert (f"sponge.{face}.thickness_cells = 12" in prescript) == sponge
        assert (f"sponge.{face}.maximum_strength = 0.15" in prescript) == sponge
    far = folder.name.startswith(("far", "sides", "six"))
    for axis in "yz":
        assert (f"sphere.boundary_{axis} = far_field" in prescript) == far
        for end in ("min", "max"):
            active = folder.name.startswith("six")
            assert (f"sponge.{axis}_{end}.thickness_cells = 12" in prescript) == active
            assert (
                f"sponge.{axis}_{end}.maximum_strength = 0.15" in prescript
            ) == active
    g = metrics(folder, sponge=sponge)
    assert g["finished"] == len(a) == g["nrel"] and not g["abort"]
    assert g["rho"] > 0 and g["f"] > 0
    log = digest(folder / "run.log")
    assert log + "  run.log" in (folder / "run.sha256").read_text().splitlines()
    v = np.loadtxt(
        folder / "wake.csv", delimiter=",", skiprows=1, usecols=(0, 2, 11)
    ).reshape(len(a), 4, 3)
    assert np.all(v[:, :, 0] == np.arange(1, len(a) + 1)[:, None]) and np.all(
        v[:, :, 1] == np.arange(4)
    )
    cp = (v[:, :, 2] - 1) / (1.5 * info["U"] ** 2)
    assert np.isfinite(cp).all()
    for start in (140, 200):
        part = slice(start * rate, (start + 60) * rate)
        yield dict(
            model=folder.parent.name,
            case=folder.name,
            **info,
            start=start,
            end=start + 60,
            **summarize(a[part], rate),
            cp=np.sqrt(cp[part].var(0).mean()),
            **g,
            log_sha256=log,
            identity_sha256=digest(folder / "identity"),
        )


def paired(root):
    """Compare synchronous outlet increments, without optimizing lag or scale."""

    def signals(model, prefix=""):
        paths = [root / model / (prefix + k) for k in ("still05", "turn05")]
        rows = []
        for path in paths:
            assert (path / "status").read_text().split()[0] == "0", path
            a, rate, info = history(path)
            assert rate == 120 and info["spin"] == 0.5 * len(rows)
            rows.append(a[200 * rate :, 0])
        return np.array(rows)

    original, modified = signals("spinbase"), signals("spinmix")
    delta = modified - original
    print("Pearson correlation of Cd increments", np.corrcoef(delta)[0, 1])
    groups = {"base": original, "mixed": modified, "delta": delta}
    for model, prefix in (
        ("spinbase", "layer"),
        ("spinmix", "layer"),
        ("spinbase", "far"),
        ("spinbase", "sides"),
        ("spinbase", "six"),
    ):
        if (root / model / (prefix + "still05")).is_dir():
            groups[model + "/" + prefix] = signals(model, prefix)
    for name, y in groups.items():
        print(name, "SD of synchronous still minus spinning Cd", (y[0] - y[1]).std())
        y -= y.mean(axis=1, keepdims=True)
        freq = np.fft.rfftfreq(y.shape[1], 1 / 120)
        f = np.fft.rfft(y * np.hanning(y.shape[1]), axis=1)
        a, b = f[:, freq >= 1]
        print(
            name,
            "high band, cosine similarity",
            np.vdot(a, b).real / (np.linalg.norm(a) * np.linalg.norm(b)),
        )


def check():
    for rate in (60, 120):
        phase = np.arange(60 * rate) * 2 * np.pi / (rate * 7.5)
        a = np.zeros((len(phase), 6))
        a[:, 0] = 0.65 + 0.003 * np.sin(phase)
        a[:, 1] = 0.06 + 0.012 * np.sin(phase - 0.3)
        a[:, 2] = 0.08 + 0.016 * np.sin(phase - 0.3)
        s = summarize(a, rate)
        assert s["n"] == 7
        np.testing.assert_allclose(
            [s["cl"], s["st_cross"], s["st_l"], s["sd_l"], s["amp_l"], s["amp_d"]],
            [0.1, 1 / 7.5, 1 / 7.5, 0.02 / np.sqrt(2), 0.02, 0.003],
            rtol=5e-5,
        )
        assert s["high_d"] < 1e-7 and s["cv"] < 1e-10
    print("Re300 window, phase, amplitude, power and frequency OK")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    elif sys.argv[1] == "--paired":
        paired(Path(sys.argv[2]))
    else:
        results = [row for s in sorted(sys.argv[1:]) for row in read(Path(s))]
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)
