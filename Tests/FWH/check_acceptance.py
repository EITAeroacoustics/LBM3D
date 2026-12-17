"""F6 short acoustic and interpolation checks. Uses at most two workstation GPUs."""

import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import BASE, check, surface
from check_sampling import WRAPPER, group, nested
from check_series import Series, verify


def invoke(folder, ranks, binary, *args, cpu=False):
    check(ranks in (1, 2), ranks)
    cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
    if not cpu:
        cmd += ["python3", WRAPPER]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        LBM_GPU_MAP=os.environ.get("LBM_GPU_MAP", "0,1"),
        CUDA_VISIBLE_DEVICES=os.environ.get("LBM_GPU_MAP", "0,1"),
    )
    result = subprocess.run(
        [*cmd, binary.resolve(), *map(str, args)],
        cwd=folder,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    check(result.returncode == 0, (cmd, args, result.stdout[-2600:]))
    return result.stdout


def prepare(args, folder, text):
    (folder / "pre").write_text(text.replace("unused", "package"))
    return invoke(folder, 2, args.preprocess, "--config", "pre", cpu=True)


def geometry():
    config = BASE + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    names = []
    for suffix, scale in [("", "cell"), ("_half", "half_cell")]:
        config += surface(
            "cube" + suffix,
            "box",
            cut_scale=scale,
            lower_corner="12 12 12",
            upper_corner="20 20 20",
        )
        config += surface(
            "ball" + suffix,
            "sphere",
            cut_scale=scale,
            center="16.2 16.1 16.3",
            radius=4.3,
        )
        names.extend(("cube" + suffix, "ball" + suffix))
    return config, group("wave", " ".join(names), 1, start_step=0)


def phasor(points, kind, wavelength):
    x, y, z = points.T
    r = np.linalg.norm(points - 16, axis=1)
    path = [x, (x + 2 * y + 2 * z) / 3, r][kind]
    return np.exp(2j * np.pi * path / wavelength) / (r if kind == 2 else 1)


def sweep(args, folder):
    invoke(folder, 1, args.test, "package", "groups", 0, "sweep", 0)
    order = (folder / "order.txt").read_text().splitlines()
    names = np.array([line.split()[0] for line in order])
    ids = np.array([int(line.split()[1]) for line in order])
    samples = np.fromfile(folder / "quadrature.bin", dtype="<f8").reshape(
        3, 59, len(ids), 4
    )
    rows = []
    with h5py.File(folder / "package/Fwh/Geometry.h5") as h:
        for name in np.unique(names):
            face = h["surfaces"][name]
            mask = names == name
            index = np.argsort(face["surfel_id"][:])
            check(np.array_equal(face["surfel_id"][:][index], ids[mask]), name)
            xyz = face["centroid"][:][index]
            area = face["area"][:][index]
            v = samples[:, :, mask, :]
            linear = 0.0001 * (xyz[:, 0] - 2 * xyz[:, 1] + xyz[:, 2])
            linear_error = float(abs(v[..., 2] - linear).max())
            constant_error = float(abs(v[..., 3] - 0.001).max())
            check(
                max(linear_error, constant_error) < 1e-8,
                (name, linear_error, constant_error),
            )
            # Build a tensor-product reference directly from physical centers,
            # independent of the solver's stencil and the EB2 vertex list.
            lo = np.floor(xyz - 0.5) + 0.5
            t = xyz - lo
            support = [
                (lo + d, np.prod(np.where(d, t, 1 - t), axis=1))
                for d in map(np.array, product([0, 1], repeat=3))
            ]
            for kind, wave in enumerate(["axial", "oblique", "spherical"]):
                selection = {"all": np.ones(len(xyz), dtype=bool)}
                if name.startswith("cube") and kind == 0:
                    normal = np.isin(xyz[:, 0], [12, 20])
                    selection = {"normal": normal, "tangent": ~normal}
                for wavelength in range(6, 65):
                    data = v[kind, wavelength - 6]
                    observed = (data[:, 0] - 1 + 1j * data[:, 1]) / 0.005
                    target = phasor(xyz, kind, wavelength)
                    reference = sum(w * phasor(p, kind, wavelength) for p, w in support)
                    residual = abs((observed - reference) / target)
                    check(
                        residual.max() < 2e-6, (name, wave, wavelength, residual.max())
                    )
                    for side, select in selection.items():
                        gain = (observed / target)[select]
                        a = area[select]
                        amplitude = abs(gain)
                        phase = np.angle(gain, deg=True)
                        error = abs(observed - target)[select]
                        if name == "cube" and kind == 0:
                            exact = (
                                np.cos(np.pi / wavelength) if side == "normal" else 1
                            )
                            check(abs(gain - exact).max() < 2e-6, (wavelength, side))
                        mean = np.average(amplitude, weights=a)
                        rows.append(
                            dict(
                                surface=name,
                                wave=wave,
                                incidence=side,
                                wavelength=wavelength,
                                rows=len(a),
                                bytes_per_frame=32 * len(a),
                                gain=mean,
                                db=20 * np.log10(mean),
                                gain_min=amplitude.min(),
                                gain_max=amplitude.max(),
                                phase_deg=np.average(phase, weights=a),
                                phase_abs_max_deg=abs(phase).max(),
                                area_rms=np.sqrt(np.average(error**2, weights=a)),
                                max_error=error.max(),
                                relative_stencil_error=residual[select].max(),
                                constant_error=constant_error,
                                linear_error=linear_error,
                                aliased_intervals=" ".join(
                                    str(n)
                                    for n in [1, 2, 5, 10]
                                    if 2 * n >= wavelength * np.sqrt(3)
                                ),
                            )
                        )
    with (args.output / "sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "PASS sweep",
        len(rows),
        max(r["relative_stencil_error"] for r in rows),
        flush=True,
    )


def propagation(args, folder, groups, levels, steps):
    (folder / "groups").write_text(groups)
    logs = {}
    for mode, n in [("off", 1), ("reference", 1), ("wave", 1), ("resume", 2)]:
        log = invoke(folder, n, args.test, "package", "groups", steps, mode, 0)
        logs[mode] = log
        print("PASS driver", levels, mode, flush=True)
    states = [
        [r for r in log.splitlines() if r.startswith("FINAL ")] for log in logs.values()
    ]
    check(
        all(state == states[0] for state in states) and len(states[0]) == levels, states
    )
    ref = [
        line.split()
        for line in logs["reference"].splitlines()
        if line.startswith("FRAME ")
    ]
    expected = {(r[1], int(r[3])): int(r[5]) for r in ref}
    check(len(expected) == len(ref) > 0, "duplicate reference step")
    metrics = dict(
        levels=levels,
        frames=len(ref),
        cpu_max_error=max(float(r[6]) for r in ref),
        state=states[0],
    )
    if levels == 1:
        projection = np.array(
            [
                line.split()[1:]
                for line in logs["reference"].splitlines()
                if line.startswith("MODE ")
            ],
            dtype=float,
        )
        time, real, imag = projection.T
        k = 2 * np.pi / 16
        value = (real + 1j * imag) / (real[0] + 1j * imag[0])
        # Longitudinal hydrodynamic limit of isothermal D3Q19 BGK, not a
        # tolerance on the discrete dispersion relation.
        reference = np.exp((-0.01 * k * k - 1j * k / np.sqrt(3)) * time)
        np.savetxt(
            args.output / "propagation.csv",
            np.column_stack(
                (
                    time,
                    abs(value),
                    abs(reference),
                    np.unwrap(np.angle(value)),
                    -k * time / np.sqrt(3),
                )
            ),
            delimiter=",",
            header="step,amplitude,continuum_amplitude,phase_rad,continuum_phase_rad",
            comments="",
        )
        check(
            len(time) == steps + 1
            and np.isfinite(value).all()
            and 0.5 < abs(value[-1]) < 1,
            "propagation",
        )
        metrics.update(
            gain=float(abs(value[-1])),
            continuum_gain=float(abs(reference[-1])),
            phase_difference_deg=float(np.angle(value[-1] / reference[-1], deg=True)),
        )
    for mode in ("wave", "resume"):
        actual = {}
        for label in sorted({r[1] for r in ref}):
            series = Series(folder / mode, label)
            check(series.total == sum(r[1] == label for r in ref), label)
            actual.update(verify(folder / mode, folder / "package", label)[2])
        check(actual == expected, (mode, expected, actual))
    print("PASS propagation", metrics, flush=True)
    return metrics


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        config, groups = geometry()
        prepare(args, folder, config)
        sweep(args, folder)
        results = [propagation(args, folder, groups, 1, 24)]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        config, _, _ = nested(2)
        prepare(args, folder, config)
        groups = group("outer", "b0", 1, start_step=0) + group(
            "inner", "b1", 1, start_step=0
        )
        results.append(propagation(args, folder, groups, 2, 6))
    (args.output / "accuracy.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "test", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
