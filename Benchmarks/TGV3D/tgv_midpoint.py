"""Evaluate the 192^3 TGV bridge case against pinned scalar and spectral data."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import (
        tgv_fourier as fourier,
        tgv_peak_phase as phase,
        tgv_spectrum as spectrum,
    )
else:
    import tgv_fourier as fourier
    import tgv_peak_phase as phase
    import tgv_spectrum as spectrum

dns = phase.dns
DATA = dns.HERE.parent / "ChannelWMLES"


def phase_check(dense, sparse, model, original, reference):
    rows = dns.parse_log(dense, 192)
    primary = dns.parse_log(sparse, 192)
    if dns.assess(sparse, 192, reference) != original:
        raise ValueError("T07 result mismatch")
    tags = [
        line
        for line in dense.read_text().splitlines()
        if line.startswith("TURBULENCE ")
    ]
    if model == "smagorinsky":
        if len(tags) != 1:
            raise ValueError("Missing or duplicate SGS header")
        params = dict(x.split("=", 1) for x in tags[0].split()[1:])
        if (
            params["model"] != model
            or float(params["cs"]) != 0.1
            or params["wall"] != "resolved"
        ):
            raise ValueError("Different SGS parameters")
    elif model != "laminar" or tags:
        raise ValueError("Unexpected turbulence configuration")
    if len(rows) != original["steps"] or any(
        r["step"] != i
        or not math.isclose(r["time"], i * 2 * math.pi / 192, rel_tol=1e-12)
        for i, r in enumerate(rows, 1)
    ):
        raise ValueError("Missing dense samples")
    if primary != [
        r for r in rows if r["step"] in (1, len(rows)) or r["step"] % 37 == 0
    ]:
        raise ValueError("T07 cadence mismatch")
    times = [r["time"] * dns.U0 for r in rows]
    energy = [r["mean_kinetic"] / dns.U0**2 for r in rows]
    offsets = {}
    for radius in (37, 38):
        trials = phase.peaks(times, energy, radius, radius)
        legacy = phase.peak_by_offset(rows, radius, radius)
        for trial, other in zip(trials, legacy):
            if (
                trial["time"] != other["dissipation_peak_time"]
                or trial["peak"] != other["dissipation_peak"]
            ):
                raise ValueError("Endpoint sensitivity")
        if radius == 37 and (
            trials[0]["time"] != original["dissipation_peak_time"]
            or trials[0]["peak"] != original["dissipation_peak"]
        ):
            raise ValueError("Nominal phase mismatch")
        shifts = [
            abs(t["time"] - original["dns_dissipation_peak_time"]) for t in trials
        ]
        offsets[radius] = dict(
            minimum=min(t["time"] for t in trials),
            maximum=max(t["time"] for t in trials),
            largest_error=max(shifts),
            outside=sum(x > dns.LIMITS["dissipation_peak_time_error"] for x in shifts),
            trials=trials,
        )
    return dict(
        dense_sha256=dns.sha256(dense),
        minimum_population=min(r["min_f"] for r in rows),
        mass_drift=max(abs(r["mean_rho"] - 1) for r in rows),
        offsets=offsets,
    )


def compare(report):
    fixture = DATA / "v2_20261216"
    base = DATA / "v2_fourier_20261216"
    old = json.loads((base / "comparison.json").read_text())
    ref = fourier.parse(base / "n512f200.txt", 512, 200)
    if (
        not old["reference_screen"]
        or ref["sha256"] != old["runs"]["n512f200"]["sha256"]
        or old["table_sha256"] != dns.DNS_SHA256
    ):
        raise ValueError("Unverified spectrum")
    if report["grid"] != 192:
        raise ValueError("Expected the intermediate grid")
    result = {}
    for n in (128, 192, 256):
        if n == 192:
            candidate = report
        else:
            path = fixture / f"tgv{n}.json"
            if dns.sha256(path) != old["fixtures"][str(n)]:
                raise ValueError("Changed neighboring run")
            candidate = json.loads(path.read_text())
        if any(candidate[name] != report[name] for name in ("solver", "preprocess")):
            raise ValueError("Different LBM builds")
        spectra = fourier.compare(candidate, ref)
        result[n] = {}
        for model, run in candidate["runs"].items():
            scalar = run["scalars"]
            checks = {k: scalar[k] <= v for k, v in dns.LIMITS.items()}
            if scalar["checks"] != checks or scalar["passed"] != all(checks.values()):
                raise ValueError("Inconsistent T07 verdict")
            result[n][model] = dict(
                scalars_passed=scalar["passed"],
                phase_error=scalar["dissipation_peak_time_error"],
                spectrum_passed=all(
                    r["below_suggested_limit"] for r in spectra[model].values()
                ),
                spectra=spectra[model],
            )
    return dict(reference_sha256=ref["sha256"], grids=result)


def evaluate(folder, table):
    reference = dns.dns_table(table)
    report = json.loads((folder / "report.json").read_text())
    result = compare(report)
    result["phases"] = {
        name: phase_check(
            folder / f"{name}.dense.log",
            folder / f"{name}.log",
            name,
            run["scalars"],
            reference,
        )
        for name, run in report["runs"].items()
    }
    return result


def short_check(folder, model, volume):
    import h5py
    import numpy as np

    if model not in ("laminar", "smagorinsky"):
        raise ValueError("Unknown model")

    def samples(name):
        return [
            line
            for line in (folder / name).read_text().splitlines()
            if line.startswith(("TURBULENCE ", "LBM_METRICS "))
        ]

    short = samples(f"{model}.short.log")
    if (
        len(short) != 2 + int(model == "smagorinsky")
        or short != samples(f"{model}.dense.log")[: len(short)]
    ):
        raise ValueError("Short run differs from the two initial steps")
    result = {}
    with h5py.File(volume, "r") as file:
        for frame in file.values():
            step = int(frame.attrs["coarse_step"])
            if step in result or not math.isclose(
                float(frame.attrs["time"]), step * 2 * math.pi / 192, abs_tol=1.0e-12
            ):
                raise ValueError("Incorrect short frame")
            u = spectrum.read_velocity(frame, 192)
            peak = float(np.sqrt(3 * np.max(np.einsum("...i,...i->...", u, u))))
            if not 0 < peak < 0.3:
                raise ValueError("Mach outside low-speed regime")
            result[step] = peak
            del u
    if sorted(result) != [0, 1, 2]:
        raise ValueError("Missing AA phase")
    return dict(
        model=model,
        peak_ma=result,
        temporary_bytes=volume.stat().st_size,
        log_sha256=dns.sha256(folder / f"{model}.short.log"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--short", nargs=2, metavar=("MODEL", "HDF5"))
    args = parser.parse_args()
    result = (
        short_check(args.folder, args.short[0], Path(args.short[1]))
        if args.short
        else evaluate(args.folder, args.table)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
