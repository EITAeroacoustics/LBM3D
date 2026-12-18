"""Quantify T07 phase sensitivity on one dense trajectory, preserving its verdict."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import T07_dns_re1600 as dns
    from .smagorinsky_decay import peak_by_offset
else:
    import T07_dns_re1600 as dns
    from smagorinsky_decay import peak_by_offset


def peaks(times, energy, radius, stride):
    # Step 1 is at index zero. Every phase uses exactly the same derivative
    # stencil. Omit clipped stencils at both ends, never wrap in time.
    if (
        len(times) != len(energy)
        or radius < 1
        or stride < 1
        or len(times) < 2 * radius + stride
    ):
        raise ValueError("Incomplete stencil coverage")
    best = [None] * stride
    for i in range(radius, len(times) - radius):
        change = energy[i - radius] - energy[i + radius]
        value = change / (times[i + radius] - times[i - radius])
        phase = (i + 1) % stride
        entry = (value, times[i], i + 1)
        if best[phase] is None or entry > best[phase]:
            best[phase] = entry
    return [dict(phase=p, peak=x, time=t, step=s) for p, (x, t, s) in enumerate(best)]


def compare(dense, original, reference):
    folder = dns.HERE.parent / "ChannelWMLES/v2_20261216"
    record = json.loads((folder / "tgv128.json").read_text())
    expected = record["runs"]["smagorinsky"]["scalars"]
    table = dns.dns_table(reference)
    if dns.assess(original, 128, table) != expected:
        raise ValueError("Original run does not match V2")
    rows = dns.parse_log(dense, 128)
    sparse = dns.parse_log(original, 128)
    model = [
        line
        for line in dense.read_text().splitlines()
        if line.startswith("TURBULENCE ")
    ]
    if (
        len(model) != 1
        or not model[0].startswith("TURBULENCE model=smagorinsky ")
        or "wall=resolved" not in model[0]
    ):
        raise ValueError("Unexpected turbulence model")
    if (
        float(dict(pair.split("=") for pair in model[0].split()[1:])["cs"])
        != record["cs"]
    ):
        raise ValueError("Unexpected Smagorinsky coefficient")
    if len(rows) != expected["steps"] or any(
        r["step"] != s
        or not math.isclose(r["time"], s * 2 * math.pi / 128, rel_tol=1e-12)
        for s, r in enumerate(rows, 1)
    ):
        raise ValueError("Need every physical step")
    if any(rows[int(r["step"]) - 1] != r for r in sparse):
        raise ValueError("Mismatch at original samples")
    times = [r["time"] * dns.U0 for r in rows]
    energy = [r["mean_kinetic"] / dns.U0**2 for r in rows]
    phases = peaks(times, energy, 25, 25)
    # Independently retain the T07 endpoints to detect a boundary peak.
    for phase, legacy in zip(phases, peak_by_offset(rows, 25, 25)):
        if (
            phase["time"] != legacy["dissipation_peak_time"]
            or phase["peak"] != legacy["dissipation_peak"]
        ):
            raise ValueError("Peak depends on endpoint handling")
    if (
        phases[0]["peak"] != expected["dissipation_peak"]
        or phases[0]["time"] != expected["dissipation_peak_time"]
    ):
        raise ValueError("Phase zero differs from T07")
    ref = expected["dns_dissipation_peak_time"]
    limit = dns.LIMITS["dissipation_peak_time_error"]
    for entry in phases:
        entry["time_error"] = abs(entry["time"] - ref)
    return dict(
        dense_sha256=dns.sha256(dense),
        original_sha256=dns.sha256(original),
        reference=dns.DNS_SHA256,
        common_samples=len(sparse),
        steps=len(rows),
        minimum_population=min(r["min_f"] for r in rows),
        mass_drift=max(abs(r["mean_rho"] - 1) for r in rows),
        reference_peak_time=ref,
        limit=limit,
        original_passed=expected["passed"],
        outside_limit=sum(p["time_error"] > limit for p in phases),
        phases=phases,
        all_centers={
            str(radius): peaks(times, energy, radius, 1)[0] for radius in (1, 5, 25)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dense", "original", "reference"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.dense, args.original, args.reference),
            indent=2,
            allow_nan=False,
        )
    )
