"""H35/L4 paired initial-condition sensitivity at fixed forcing and geometry."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import channel_high_re as high
    from .channel_high_re_drift import STEP, pooled_summary, window
else:
    import channel_high_re as high
    from channel_high_re_drift import STEP, pooled_summary, window

DNS = replace(high.DNS, domain=(12, 2, 3))
ROOT = Path(__file__).resolve().parent / "high_re_20261216"


def initial(folder):
    import h5py

    def read(name):
        return h5py.File(folder / name / "channel/InitialMacros/Blocks.h5", "r")

    count = 0
    extrema = 0.0
    totals = np.zeros((2, 2))
    with read("long") as a, read("reverse") as b:
        # Last two index words depend on the initial fields.
        for key, width in (("Boxes", 6), ("Index", 4)):
            if not np.array_equal(
                a[key][:].reshape(-1, 6)[:, :width], b[key][:].reshape(-1, 6)[:, :width]
            ):
                raise ValueError("Different package layouts")
        for box, entry in zip(
            a["Boxes"][:].reshape(-1, 6), a["Index"][:].reshape(-1, 6), strict=True
        ):
            lo = box[:3].astype(int)
            hi = box[3:].astype(int)
            nx, ny, nz = hi - lo + 1
            start, size = map(int, entry[2:4])
            first, second = [
                f["Values"][start // 8 : (start + size) // 8].reshape(4, nz, ny, nx)
                for f in (a, b)
            ]
            if not np.array_equal(first[[0, 2, 3]], second[[0, 2, 3]]):
                raise ValueError("Unexpected density or transverse velocity change")
            y = (np.arange(ny) + lo[1] + 0.5) / 35
            z = (np.arange(nz) + lo[2] + 0.5) / 35
            delta = 0.018 * np.sin(np.pi * y / 2) * np.cos(4 * np.pi * z[:, None])
            error = np.max(abs(first[1] - second[1] - delta[:, :, None]))
            if not error < 1e-14:
                raise ValueError("Unexpected streak perturbation")
            extrema = max(extrema, float(error))
            count += int(nx * ny * nz)
            for values, total in zip((first, second), totals):
                total += [values[1].sum(), 0.5 * np.square(values[1:]).sum()]
    totals /= count
    if count != 420 * 70 * 105 or not np.allclose(
        totals[0], totals[1], rtol=0, atol=1e-14
    ):
        raise ValueError("Different initial flow or energy")
    return dict(max_delta_error=extrema, bulk_and_energy=totals.tolist())


def outside(item, criteria):
    metrics = dict(
        abs_bulk_error=abs(item["bulk_error"]),
        abs_cf_error=abs(item["cf_error"]),
        max_abs_balance=item["max_abs_balance"],
        max_velocity_rms=max(item[s]["velocity_rms"] for s in ("low", "high")),
        max_lm_stress_rms=max(item[s]["stress_rms"] for s in ("low", "high")),
    )
    if set(metrics) != set(criteria) or not np.isfinite(list(metrics.values())).all():
        raise ValueError("Invalid window metrics")
    return [k for k, v in metrics.items() if v > criteria[k][1]]


def split_covariance(frames, expected):
    u, w, uw = frames.T
    spatial = float(np.mean(uw - u * w) / high.prod.stats.DRIVE)
    temporal = float(np.mean((u - u.mean()) * (w - w.mean())) / high.prod.stats.DRIVE)
    if not abs(spatial + temporal - expected) < 1e-10:
        raise ValueError("Inconsistent covariance")
    return dict(spatial=spatial, temporal=temporal)


def samples_at_layer(logs):
    rows = {3: [], 66: []}
    for path in logs:
        with path.open() as stream:
            for line in stream:
                if not line.startswith("PLANAR_PROFILE ") or not (
                    " j=3 " in line or " j=66 " in line
                ):
                    continue
                row = high.prod.fields(line)
                step = int(row["step"])
                plane = rows[int(row["j"])]
                # reduce_runs checks restart continuity. Count the common endpoint once.
                if step <= 80 * STEP or step == 80 * STEP + 125 * len(plane):
                    continue
                if step != 80 * STEP + 125 * (len(plane) + 1):
                    raise ValueError("Missing sample plane")
                plane.append([float(row[k]) for k in ("u", "w", "uw")])
    if any(len(x) != 4200 for x in rows.values()):
        raise ValueError("Incomplete sample planes")
    return {"low": np.array(rows[3]), "high": np.array(rows[66])}


def run(folder, name, mature=False):
    report = json.loads((ROOT / name / "report60.json").read_text())
    logs = [folder / name / key for key in report["log_sha256"]]
    stop = 140 if mature else 60
    expected = report["log_sha256"]
    if mature:
        if name == "long":
            expected = json.loads((ROOT / name / "extended.json").read_text())[
                "log_sha256"
            ]
            logs = [folder / name / key for key in expected]
        else:
            logs.append(folder / name / "t140.log")
    hashes, samples = high.check(logs, 35, stop * STEP, DNS.domain)
    if any(hashes[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected trajectory")
    layer, means, walls, ends = high.prod.reduce_runs(
        logs, 0, stop * STEP, 125, stop, reference=DNS
    )
    if layer != 4:
        raise ValueError("Expected L4")
    table = high.reference(folder)
    bulk = (
        means[:, :, 0].mean(axis=1) * 100 / (high.prod.stats.FRICTION * high.BULK_PLUS)
        - 100
    )
    results = []
    if mature:
        planes = samples_at_layer(logs)
    for end in range(40, stop + 1, 10):
        begin = end - 10

        def pairs(x):
            return x[begin:end].reshape(5, 2, *x.shape[1:]).mean(axis=1)

        data = high.prod.summarize(
            table,
            begin * STEP,
            end * STEP,
            125,
            layer,
            pairs(means),
            pairs(walls),
            ends[begin : end + 1 : 2],
            DNS,
        )
        full = data["full"]
        item = window(bulk, end)
        item.update(
            bulk_error=full["bulk_error"],
            cf_error=full["cf_error"],
            max_abs_balance=max(abs(w["balance"]) for w in data["windows"]),
        )
        for side in ("low", "high"):
            s = full[side]
            rows = s["rows"]
            item[side] = dict(
                velocity_rms=s["velocity_rms"],
                stress_rms=s["lm_stress_rms"],
                first=rows[0]["delta_u_plus"],
                sample_uw=rows[3]["uw_plus"],
                center=rows[-1]["delta_u_plus"],
            )
            if mature and end > 80:
                item[side]["covariance"] = split_covariance(
                    planes[side][(begin - 80) * 70 : (end - 80) * 70],
                    item[side]["sample_uw"],
                )
        item["outside_limits"] = outside(item, report["criteria"])
        if end == 60 and (
            item["outside_limits"] != report["outside_limits"]
            or abs(item["cf_error"] - report["full"]["cf_error"]) > 1e-10
            or item["investigate"] != report["drift"]["investigate"]
        ):
            raise ValueError("Inconsistent final window")
        results.append(item)
    if mature:
        archived = json.loads((ROOT / "repeat.json").read_text())[name]
        if results[:3] != archived:
            raise ValueError("Original comparison changed")
        full = pooled_summary(table, means, walls, ends, DNS.domain)
        split = {
            s: split_covariance(planes[s], full[s]["rows"][3]["uw_plus"])
            for s in planes
        }
        return dict(
            log_sha256=hashes,
            trajectory_samples=samples,
            windows=results[3:],
            pooled_80_140=full,
            covariance=split,
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mature", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    print(
        json.dumps(
            dict(
                initial=initial(folder),
                long=run(folder, "long", args.mature),
                reverse=run(folder, "reverse", args.mature),
            ),
            indent=2,
            allow_nan=False,
        )
    )
