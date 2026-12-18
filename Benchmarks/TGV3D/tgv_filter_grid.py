"""Separate grid refinement and Smagorinsky length on periodic Re=1600 TGV."""

import argparse
import json
import math
from pathlib import Path
import tempfile

if __package__:
    from .tgv_release_spectrum import dns, phase, spectrum
else:
    from tgv_release_spectrum import dns, phase, spectrum

SIZES = (128, 192)


def effects(values):
    # First index is the mesh, second is the inverse physical filter width.
    a, b, c, d = values
    return dict(
        refine_at_wide=c - a,
        refine_at_narrow=d - b,
        narrow_on_coarse=b - a,
        narrow_on_fine=d - c,
        interaction=(d - b) - (c - a),
        combined=d - a,
    )


def analyze(folder, reference):
    table = dns.dns_table(reference)
    runs = {}
    builds = set()
    for n in SIZES:
        pre = (folder / f"pre{n}.log").read_text().splitlines()
        required = {
            "case.type = tgv",
            "initial.velocity_amplitude = 0.04",
            f"grid.cell_counts = {n} {n} {n}",
            "# completed package=package",
            *(
                f"boundary.{axis}_{side}.type = periodic"
                for axis in "xyz"
                for side in ("min", "max")
            ),
        }
        if not required.issubset(pre):
            raise ValueError("Expected periodic TGV at the requested resolution")
        for width in SIZES:
            log = folder / f"n{n}w{width}.log"
            lines = log.read_text().splitlines()
            (build,) = [
                s.split("manifest_sha256=")[1]
                for s in lines
                if s.startswith("# program=")
            ]
            builds.add(build)
            (level,) = [s for s in lines if s.startswith("# model_level ")]
            model = dict(x.split("=") for x in level.split()[2:])
            if (
                not math.isclose(float(model["h"]), 2 * math.pi / n)
                or not math.isclose(float(model["cs_delta_over_h"]), 0.1 * n / width)
                or f"CLOSURE v1 filter_width_ratio={n / width:.17g} (input) [h]"
                not in lines
                or f"TURBULENCE model=smagorinsky cs={0.1:.17g} wall=resolved"
                not in lines
                or "fluid.kinematic_viscosity = 0.000025" not in lines
            ):
                raise ValueError(f"Unexpected model for {log}")
            with tempfile.TemporaryDirectory() as tmp:
                sampled = Path(tmp) / "t07.log"
                spectrum.select_samples(log, sampled, n)
                scalar = dns.assess(sampled, n, table)
            rows = dns.parse_log(log, n)
            times = [r["time"] * dns.U0 for r in rows]
            energy = [r["mean_kinetic"] / dns.U0**2 for r in rows]
            # Equal physical half-spans on both grids, every possible center.
            dense = {
                str(r): phase.peaks(times, energy, r * n // 128, 1)[0]["time"]
                for r in (16, 24, 32, 64)
            }
            runs[f"{n}_{width}"] = dict(
                width_over_h=n / width,
                scalars=scalar,
                peaks=dense,
                mach=spectrum.mach_summary(lines, len(rows), 1),
                min_f=min(r["min_f"] for r in rows),
                max_drift=max(abs(r["mean_rho"] - 1) for r in rows),
            )
    if len(builds) != 1:
        raise ValueError("Different solvers")
    return dict(
        solver=builds.pop(),
        dns=dns.DNS_SHA256,
        runs=runs,
        peak_effects=effects(
            [r["scalars"]["dissipation_peak_time"] for r in runs.values()]
        ),
        dense_effects={
            key: effects([r["peaks"][key] for r in runs.values()])
            for key in runs["128_128"]["peaks"]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder, args.reference), indent=2, allow_nan=False))
