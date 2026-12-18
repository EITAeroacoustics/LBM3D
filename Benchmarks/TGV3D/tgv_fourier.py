"""Validate the incompressible Fourier fixture and compare archived LBM spectra."""

import argparse
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from . import tgv_spectrum_compare as archive
else:
    import tgv_spectrum_compare as archive

HERE = Path(__file__).resolve().parent
TARGETS = (5, 9, 10)


def full_cube(n, frequency, steps):
    # Small CPU oracle. No symmetry compression or vorticity product.
    # Use -div(u tensor u) and the explicit Butcher tableau instead of
    # replicating the GPU low-storage recurrence.
    axes = (1, 2, 3)
    x, y, z = np.meshgrid(*([np.arange(n) * 2 * np.pi / n] * 3), indexing="ij")
    velocity = np.array(
        [
            np.sin(x) * np.cos(y) * np.cos(z),
            -np.cos(x) * np.sin(y) * np.cos(z),
            np.zeros_like(x),
        ]
    )
    k = np.array(np.meshgrid(*([np.fft.fftfreq(n) * n] * 3), indexing="ij"))
    k2 = np.sum(k * k, axis=0)
    keep = (np.max(np.abs(k), axis=0) * 3 < n) & (k2 > 0)
    state = np.fft.fftn(velocity, axes=axes) * keep / n**3

    def rhs(u):
        v = np.fft.ifftn(u, axes=axes).real * n**3
        adv = np.empty_like(u)
        for i in range(3):
            product = np.fft.fftn(v[i] * v, axes=axes) / n**3
            adv[i] = -1j * np.sum(k * product, axis=0)
        projection = adv - k * (adv * k).sum(axis=0) / np.maximum(1, k2)
        return (projection - u * k2 / 1600) * keep

    dt = 1 / frequency
    for _ in range(steps):
        a = rhs(state)
        b = rhs(state + dt * a / 3)
        c = rhs(state + dt * (-3 * a + 15 * b) / 16)
        state += dt * (a / 6 + 3 * b / 10 + 8 * c / 15)
    return np.bincount(
        np.floor(np.sqrt(k2) + 0.5).astype(int).ravel(),
        weights=(0.5 * np.sum(np.abs(state) ** 2, axis=0)).ravel(),
        minlength=n + 1,
    ).tolist()


def parse(path, n, frequency, stop=10):
    raw = path.read_bytes()
    lines = raw.decode().splitlines()
    if not lines:
        raise ValueError("Empty Fourier log")
    name, *args = lines[0].split()
    if (
        name != "TGV"
        or len(args) != 4
        or list(map(int, args[:3])) != [n, frequency, frequency * stop]
    ):
        raise ValueError("Different Fourier configuration")
    records = {}
    spectra = {}
    for line in lines[1:]:
        kind, step, *values = line.split()
        time, remainder = divmod(int(step), frequency)
        vals = list(map(float, values))
        if remainder or not all(isfinite(v) and v >= 0 for v in vals):
            raise ValueError("Invalid time or nonfinite/negative diagnostics")
        if kind == "S" and time not in records:
            energy, physical, omega_physical, omega, div2, seconds = vals
            if not (
                energy > 0
                and omega > 0
                and div2 < 1e-18
                and isclose(energy, physical, rel_tol=1.0e-8)
                and isclose(omega, omega_physical, rel_tol=1.0e-8)
            ):
                raise ValueError("Failed Parseval or divergence")
            records[time] = dict(
                energy=energy,
                physical=physical,
                enstrophy=omega,
                physical_enstrophy=omega_physical,
                divergence_squared=div2,
                seconds=seconds,
            )
        elif kind == "E" and time not in spectra and time in records:
            if (
                len(vals) != n + 1
                or vals[0] != 0
                or not isclose(fsum(vals), records[time]["energy"], rel_tol=1.0e-11)
                or any(vals[int(sqrt(3) * ((n - 1) // 3) + 0.5) + 1 :])
            ):
                raise ValueError("Invalid shell support or sum")
            # The enstrophy is a k^2 moment. Rounded shell indices
            # give bounds, not an exact reconstruction of that moment.
            lower = fsum((j - 0.5) ** 2 * e for j, e in enumerate(vals))
            upper = fsum((j + 0.5) ** 2 * e for j, e in enumerate(vals))
            if not lower <= records[time]["enstrophy"] <= upper:
                raise ValueError("Shell distribution inconsistent with enstrophy")
            spectra[time] = vals
        else:
            raise ValueError("Unexpected or duplicate Fourier record")
    if list(records) != list(range(stop + 1)) or set(spectra) != {
        0,
        stop,
        *[t for t in TARGETS if t < stop],
    }:
        raise ValueError("Incomplete Fourier samples")
    if (
        abs(spectra[0][2] - 0.125) > 1e-12
        or abs(records[0]["enstrophy"] - 0.375) > 1e-12
        or any(
            records[t]["energy"] >= records[t - 1]["energy"] for t in range(1, stop + 1)
        )
    ):
        raise ValueError("Unexpected initial state or energy growth")
    return dict(
        n=n,
        frequency=frequency,
        sha256=sha256(raw).hexdigest(),
        device_used_bytes=int(args[3]),
        records=records,
        shells=spectra,
    )


def relative(x, ref, maximum):
    if not 1 <= maximum < min(len(x), len(ref)) or fsum(ref[1 : maximum + 1]) <= 0:
        raise ValueError("Missing reference band")
    return fsum(abs(x[i] - ref[i]) for i in range(1, maximum + 1)) / fsum(
        ref[1 : maximum + 1]
    )


def resolution(a, b, maximum):
    if maximum > min((r["n"] - 1) // 3 for r in (a, b)):
        raise ValueError("Incomplete Fourier shells")
    return {t: relative(a["shells"][t], b["shells"][t], maximum) for t in TARGETS}


def compare(report, reference):
    n = report["grid"]
    maximum = n // 2 - 1
    if n not in (128, 192, 256) or maximum > (reference["n"] - 1) // 3:
        raise ValueError("Incompatible reference resolution")
    archive.validate(report, n)
    result = {}
    for model, run in report["runs"].items():
        values = {}
        for time in TARGETS:
            frame = run["spectra"][str(time)]
            ref = reference["shells"][time]
            x = frame["shells"]
            error = relative(x, ref, maximum)
            bands = {}
            for lo, hi in ((1, 8), (9, 32), (33, 63), (64, maximum)):
                if lo > hi:
                    continue
                norm = fsum(ref[lo : hi + 1])
                if norm <= 0:
                    raise ValueError("Zero reference energy in band")
                bands[f"{lo}-{hi}"] = dict(
                    reference=norm,
                    ratio=fsum(x[lo : hi + 1]) / norm,
                    l1=fsum(abs(x[k] - ref[k]) for k in range(lo, hi + 1)) / norm,
                )
            values[time] = dict(
                lbm_time=frame["t"],
                last_shell=maximum,
                l1=error,
                below_suggested_limit=error <= 0.15,
                l1_through_63=relative(x, ref, 63),
                bands=bands,
            )
        result[model] = values
    return result


def evaluate(folder, table, fixtures):
    # T07 reads only t, energy and dissipation. The fourth column is
    # enstrophy, which we also compare at every integer time.
    if archive.dns.sha256(table) != archive.dns.DNS_SHA256:
        raise ValueError("Unexpected public DNS table")
    public = np.loadtxt(table)
    if public.ndim != 2 or public.shape[1] != 4 or not np.isfinite(public).all():
        raise ValueError("Expected four finite DNS columns")
    exact = {
        int(t): (float(energy), float(omega))
        for t, energy, _, omega in public
        if t == int(t)
    }
    if not set(range(11)).issubset(exact):
        raise ValueError("Missing integer DNS time")
    runs = {
        f"n{n}f{freq}": parse(folder / f"n{n}f{freq}.txt", n, freq)
        for n, freq in ((256, 100), (256, 200), (384, 200), (512, 200))
    }
    small = parse(folder / "small.txt", 32, 50, 1)
    oracle = full_cube(32, 50, 50)
    cross = fsum(abs(a - b) for a, b in zip(oracle, small["shells"][1]))
    fine = runs["n512f200"]
    scalar = {
        t: dict(
            energy=abs(row["energy"] / exact[t][0] - 1),
            enstrophy=abs(row["enstrophy"] / exact[t][1] - 1),
        )
        for t, row in fine["records"].items()
    }
    dt = resolution(runs["n256f100"], runs["n256f200"], 85)
    grid = resolution(runs["n384f200"], fine, 127)
    # Band-local sensitivity is not bounded by a global energy-weighted norm.
    high = {}
    for t in TARGETS:
        a, b = runs["n384f200"]["shells"][t], fine["shells"][t]
        high[t] = {
            f"{lo}-{hi}": fsum(abs(a[i] - b[i]) for i in range(lo, hi + 1))
            / fsum(b[lo : hi + 1])
            for lo, hi in ((33, 63), (64, 127))
        }

    checks = dict(
        oracle=cross <= 1.0e-12,
        temporal=max(dt.values()) <= 0.01,
        spatial=max(grid.values()) <= 0.03,
        energy=max(v["energy"] for v in scalar.values()) <= 0.005,
        enstrophy=max(v["enstrophy"] for v in scalar.values()) <= 0.02,
    )
    files = {n: (fixtures / f"tgv{n}.json").read_bytes() for n in (128, 256)}
    reports = {n: json.loads(data) for n, data in files.items()}
    archive.compare(reports[128], reports[256])
    return dict(
        local_source_sha256=sha256((HERE / "TgvFourier.cu").read_bytes()).hexdigest(),
        table_sha256=archive.dns.DNS_SHA256,
        fixtures={n: sha256(data).hexdigest() for n, data in files.items()},
        small=small,
        oracle_error=cross,
        temporal=dt,
        spatial=grid,
        spatial_high=high,
        scalar=scalar,
        checks=checks,
        reference_screen=all(checks.values()),
        runs={
            name: {k: v for k, v in value.items() if k != "shells"}
            for name, value in runs.items()
        },
        comparisons={n: compare(report, fine) for n, report in reports.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument(
        "--fixtures", type=Path, default=HERE.parent / "ChannelWMLES/v2_20261216"
    )
    args = parser.parse_args()
    result = evaluate(args.folder, args.table, args.fixtures)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["reference_screen"]:
        raise SystemExit("Diagnostic only: independent reference screen failed")
