"""Reconcile the T07 peak with energy lost before and after the DNS peak."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path

if __package__:
    from . import T07_dns_re1600 as dns
else:
    import T07_dns_re1600 as dns


def budget(points, reference, peak_time):
    cuts = (0.0, 5.0, peak_time, dns.TARGET_TIME)
    if not 5 < peak_time < dns.TARGET_TIME:
        raise ValueError("DNS peak outside the comparison interval")
    series = []
    for data in (points, reference):
        times = [row[0] for row in data]
        if (
            not times
            or times[0] != 0
            or times[-1] < cuts[-1]
            or not all(isfinite(t) and isfinite(e) for t, e, *_ in data)
            or any(a >= b for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Incomplete or unordered energy samples")
        series.append([dns.interpolate(data, times, t, 1) for t in cuts])
    actual, expected = series
    if not isclose(actual[0], expected[0], rel_tol=1e-12):
        raise ValueError("Initial energy mismatch")
    losses = []
    for i in range(3):
        ref = expected[i] - expected[i + 1]
        loss = actual[i] - actual[i + 1]
        if ref <= 0:
            raise ValueError("Nonpositive reference loss")
        losses.append(
            dict(
                begin=cuts[i],
                end=cuts[i + 1],
                loss=loss,
                dns_loss=ref,
                excess=loss - ref,
                relative_excess=(loss - ref) / ref,
            )
        )
    return dict(intervals=losses, end_energy_error=actual[-1] - expected[-1])


def evaluate(folder, table):
    reference = dns.dns_table(table)
    result = {}
    base = dns.HERE.parent / "ChannelWMLES"
    for n in (128, 192, 256):
        archive = "v2_midpoint_20261216" if n == 192 else "v2_20261216"
        record = json.loads((base / archive / f"tgv{n}.json").read_text())
        paired = {}
        for model in ("laminar", "smagorinsky"):
            log = folder / f"v2_{n}" / f"{model}.log"
            metrics = dns.assess(log, n, reference)
            if metrics != record["runs"][model]["scalars"]:
                raise ValueError(f"T07 trajectory differs at {n} {model}")
            samples = dns.parse_log(log, n)
            # The first output is step 1. The periodic analytic TGV has K(0)=1/8.
            points = [(0.0, 0.125)] + [
                (r["time"] * dns.U0, r["mean_kinetic"] / dns.U0**2) for r in samples
            ]
            peak = metrics["dns_dissipation_peak_time"]
            paired[model] = dict(
                log_sha256=metrics["log_sha256"],
                peak_shift=metrics["dissipation_peak_time"] - peak,
                failed_checks=[k for k, v in metrics["checks"].items() if not v],
                **budget(points, reference, peak),
            )
        result[n] = paired
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("table", type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
