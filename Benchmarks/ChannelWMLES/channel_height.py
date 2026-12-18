"""Separate fixed-height grid changes from fixed-grid sampling changes."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

if __package__:
    from . import (
        channel_mean_work as work,
        channel_production as prod,
        channel_uncertainty as uncertainty,
        channel_stationarity as stationarity,
    )
else:
    import channel_mean_work as work
    import channel_production as prod
    import channel_uncertainty as uncertainty
    import channel_stationarity as stationarity

LOWER = 1.5 / 28
UPPER = 3.5 / 32
HEIGHT = 0.125
INTERVAL = 200
HERE = Path(__file__).resolve().parent


def observations(log, half, end, begin=0):
    metrics = []
    restarts = []
    digest = sha256()
    with log.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            if raw.startswith(b"LBM_RESTART "):
                restarts.append(int(prod.fields(raw.decode())["step"]))
            if not raw.startswith(b"LBM_METRICS "):
                continue
            r = prod.fields(raw.decode())
            ma, f, mean = prod.sampled_state(r, half)
            metrics.append((int(r["step"]), ma, f, abs(mean - 1)))
    expected = list(range(begin + INTERVAL, end + 1, INTERVAL))
    if not begin:
        expected.insert(0, 1)
    if restarts != ([begin] if begin else []):
        raise ValueError("Missing or unexpected restart")
    if not metrics or [m[0] for m in metrics] != expected:
        raise ValueError("Incomplete metric series")
    return dict(
        log_sha256=digest.hexdigest(),
        samples=len(metrics),
        sample_max_ma=max(m[1] for m in metrics),
        sample_min_f=min(m[2] for m in metrics),
        mass_drift=max(m[3] for m in metrics),
    )


def compare(profile, table, layer):
    half = len(profile) // 2
    output = {}
    # stress.reference stores molecular shear in column 3. The work
    # integral needs the wall-local Reynolds shear from column 7.
    shear = [(y, u, -uv) for y, u, _, _, _, _, uv, _, _ in table]
    ref, ends = work.clipped_work(shear, LOWER, UPPER)
    if not isfinite(ref) or ref <= 0:
        raise ValueError("Invalid reference shear work")
    ref_du = ends[1][1] - ends[0][1]
    for wall, sign in (("low", 1), ("high", -1)):
        side = prod.stress.side(profile[:, :12], table, layer, sign)
        rows = side["rows"]
        fields = [(r["y"], r["u_plus"], work.components(r)[1]) for r in rows]
        aligned = [(r["y"], r["mkm_u_plus"], -r["mkm_uv_uw_vw_plus"][0]) for r in rows]
        value, bounds = work.clipped_work(fields, LOWER, UPPER)
        coarse, ref_bounds = work.clipped_work(aligned, LOWER, UPPER)
        grid_errors = [a[1] - b[1] for a, b in zip(bounds, ref_bounds)]
        output[wall] = dict(
            work_error=value / ref - 1,
            reference_resampling=coarse / ref - 1,
            aligned_work_error=value / coarse - 1,
            aligned_lower=grid_errors[0],
            aligned_excess=grid_errors[1] - grid_errors[0],
            delta_lower=bounds[0][1] - ends[0][1],
            delta_upper=bounds[1][1] - ends[1][1],
            excess_increment=bounds[1][1] - bounds[0][1] - ref_du,
            sample_delta=rows[layer - 1]["delta_u_plus"],
            second_delta=rows[1]["delta_u_plus"],
            velocity_rms=side["velocity_rms"],
            stress_rms=side["mkm_stress_rms"],
        )
    return dict(
        sample_y=(layer - 0.5) / half,
        bulk_error=float(
            profile[:, 0].mean() / (prod.stats.FRICTION * prod.stats.BULK_PLUS) - 1
        ),
        **output,
    )


def summarize(blocks, aligned, table, layer):
    if (
        len(blocks) != 30
        or blocks.shape != aligned.shape
        or not np.isfinite(blocks).all()
        or not np.isfinite(aligned).all()
    ):
        raise ValueError("Expected thirty finite two-time windows")
    half = blocks.shape[1] // 2
    unit = 250 * half

    def report(start, stop):
        return dict(
            end=stop * 2 * unit,
            **compare(blocks[start:stop].mean(axis=0), table, layer),
        )

    # Average raw moments before subtracting the product of means.
    long = [report(i, i + 5) for i in range(0, 30, 5)]
    windows = [report(i, i + 1) for i in range(25, 30)]
    drift = prod.stress.drift(
        dict(half=half, layer=layer, blocks=long, windows=windows, tail=long[-1])
    )
    inner, outer = stationarity.fractions(
        blocks[25:, :, 0].mean(axis=0) - blocks[20:25, :, 0].mean(axis=0)
    )
    if abs(100 * (inner + outer) - drift["change_pp"]) > 1e-10:
        raise ValueError("Drift components do not reproduce flow change")
    drift.update(inner_change_pp=100 * inner, outer_change_pp=100 * outer)
    return dict(
        drift=drift,
        early=long[1],
        long_blocks=long[3:],
        windows=windows,
        common_times=compare(aligned[25:].mean(axis=0), table, layer),
    )


def production(folder, half, table):
    logs = [folder / "run.log", folder / "resume.log"]
    unit = 250 * half
    health = [
        observations(logs[0], half, 20 * unit),
        observations(logs[1], half, 60 * unit, 20 * unit),
    ]
    layer, profiles, walls, ends = prod.reduce_runs(logs, 0, 60 * unit, INTERVAL, 30)
    if profiles.shape[1] != 2 * half or (layer - 0.5) / half != HEIGHT:
        raise ValueError("Unexpected grid or height")
    # Same trajectory, sampled every 0.2 friction time on all four runs.
    _, aligned, _, _ = prod.reduce_runs(logs, 0, 60 * unit, 50 * half, 30)
    slope = half * np.diff(ends, axis=0) / (2 * unit)
    residual = (slope + walls.reshape(30, 2, 2).mean(axis=2)) / prod.stats.DRIVE
    residual[:, 0] -= 1
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 0.01:
        raise ValueError("Momentum balance outside gate")
    bulk = profiles[25:, :, 0].mean()
    tau = walls[25:, :2].mean()
    return dict(
        health=health,
        max_balance=float(np.abs(residual).max()),
        cf_error=float(2 * tau / bulk**2 / prod.stats.CF - 1),
        **summarize(profiles, aligned, table, layer),
    )


def evaluate(folder, archive):
    table = prod.stress.reference(archive)
    result = dict(lower=LOWER, upper=UPPER, begin=50, end=60)
    for half in (28, 36):
        result[f"h{half}"] = production(folder / f"h{half}", half, table)
    for layer, path, record in (
        (4, "l4/long.log", "v31_sampling_20261216/h32l4.json"),
        (5, "long.log", "v31_20261216/h32l5.json"),
    ):
        report = json.loads((HERE / record).read_text())
        if report["layer"] != layer or report["half"] != 32:
            raise ValueError("Wrong H32 archive")
        aligned = np.zeros((30, 64, 12))

        def observe(step, rows):
            if step % 1600 == 0:
                aligned[(step - 1) // 16000] += rows

        raw = uncertainty.collect(archive / path, report, observe_frame=observe)
        blocks = raw[:, :, :12].reshape(30, 2, 64, 12).mean(axis=1)
        result[f"h32l{layer}"] = summarize(blocks, aligned / 10, table, layer)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
