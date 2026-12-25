"""Summarize the existing six production runs. Intervals are left-open and right-closed."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Checks must be enabled")

LAW = ("spalding", "pge")
GRIDS = (48, 72, 96)
SCALE = 0.005 * np.pi * 36
WEIGHTS = np.cos(np.radians(np.arange(0, 180, 10))) - np.cos(
    np.radians(np.arange(10, 190, 10))
)


def rms(x, w=WEIGHTS):
    return float(np.sqrt(np.average(x * x, weights=w)))


def table(name, rows):
    with Path(name + ".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def window(a, lo, hi, rate):
    def series(key, component=None):
        data = a[key]
        stride = int((a["end"] - a["start"]) // len(data))
        start = int((lo * rate - a["start"]) // stride)
        stop = int((hi * rate - a["start"]) // stride)
        assert 0 <= start < stop <= len(data)
        v = data[start:stop]
        return v if component is None else v[:, component]

    area = a["area"]
    vol = a["volume"]
    cd = series("loads", 0) / SCALE
    ma = series("max_ma")
    radial = np.sqrt(np.average(series("jr2"), axis=1, weights=vol))
    cp = series("cp").mean(0)
    wc = series("wallcp").mean(0)
    cn = series("wallcn").mean(0)
    out = {
        "begin": lo,
        "end": hi,
        "peak_ma": ma.max(),
        "mean_ma_peak": ma.mean(),
        "min_rho": series("min_rho").min(),
        "min_f": series("min_f").min(),
        "peak_cut_ma": series("peak_cut_ma").max(),
        "jr_rms": np.sqrt(np.mean(radial**2)),
        "jr_min": radial.min(),
        "jr_max": radial.max(),
        "signed_jr": np.average(series("jr").mean(0), weights=vol),
        "cd": cd.mean(),
        "cd_std": cd.std(),
        "cd_min": cd.min(),
        "cd_max": cd.max(),
        "cd_negative": (cd < 0).mean(),
        "cp_front": cp[0],
        "cp_base": cp[-1],
        "cp_min": cp.min(),
        "cp_min_angle": 10 * cp.argmin() + 5,
        "cp_gap": rms(wc - cn, area),
        "yplus": series("yp").mean(),
        "adverse": series("adverse").mean(),
    }
    for key in ("pressure", "static", "normal", "shear", "total"):
        out["cd_" + key] = series(key).sum(1).mean()
    out["cd_remainder"] = out["cd_total"] - out["cd_normal"] - out["cd_shear"]
    out["cd_static_minus_normal"] = out["cd_static"] - out["cd_normal"]
    phase = int(a["probe_stride"])
    out["cd_probe_times"] = cd[phase - 1 :: phase].mean()
    out["cd_wall_times"] = cd[int(a["wall_stride"]) - 1 :: int(a["wall_stride"])].mean()
    return out


def main():
    root = Path(sys.argv[1])
    sampling = []
    totals = []
    histories = []
    summary = []
    rings = []
    blocks = []
    meta = {}
    for d in GRIDS:
        rate = d * 5 // 4
        for law in LAW:
            label = f"{law}-{d}"
            segments = []
            for suffix in ("", "-more"):
                with np.load(root / (label + suffix + ".npz")) as data:
                    a = dict(data)
                segments.append(a)
                assert a["cuts"] == {48: 10736, 72: 24296, 96: 43256}[d]
                assert a["loads"].shape == (a["end"] - a["start"], 6)
                assert (
                    max(a["j_mass"], a["j_momentum"]) < 1e-11 and a["max_root"] < 1e-10
                )
                t0, t1 = (50, 75) if suffix else (0, 50)
                assert (a["start"], a["end"]) == (t0 * rate, t1 * rate)
                base = {"law": law, "grid": d}
                meta[label + suffix] = {
                    k: x.item() for k, x in a.items() if x.ndim == 0
                }
                meta[label + suffix]["max_mass_residual"] = np.abs(a["mass"]).max()
                if suffix:
                    assert all(
                        np.array_equal(segments[0][k], a[k])
                        for k in ("area", "volume", "Header", "Manifest")
                    )
                for t in range(t0, t1, 5):
                    blocks.append({**base, **window(a, t, t + 5, rate)})
                for t in range(t0, t1):
                    histories.append({**base, **window(a, t, t + 1, rate)})
                for t in range(t0, t1, 25):
                    row = {**base, **window(a, t, t + 25, rate)}
                    for stride in (1, 2):
                        cd = (
                            a["loads"][(t - t0) * rate : (t + 25 - t0) * rate, 0]
                            / SCALE
                        )
                        delta = rate // stride
                        row[f"cd_skip_{stride}"] = cd[delta - 1 :: delta].mean()
                    summary.append(row)

                    def means(field, a=a, t=t, t1=t1, t0=t0):
                        v = a[field]
                        n = len(v) // (t1 - t0)
                        return v[(t - t0) * n : (t + 25 - t0) * n].mean(0)

                    fields = {
                        key: means(key)
                        for key in (
                            "cp",
                            "wallcp",
                            "wallcn",
                            "jr",
                            "jr2",
                            "normal",
                            "static",
                            "pressure",
                            "total",
                            "shear",
                        )
                    }
                    for j in range(18):
                        rings.append(
                            {
                                **base,
                                "begin": t,
                                "end": t + 25,
                                "angle": 5 + j * 10,
                                "area": a["area"][j],
                                "volume_h3": a["volume"][j],
                                "jr_rms": np.sqrt(fields["jr2"][j]),
                                **{k: v[j] for k, v in fields.items()},
                            }
                        )
            load = np.concatenate([x["loads"] for x in segments])
            ma = np.concatenate([x["max_ma"] for x in segments])
            cd = load[:, 0] / SCALE
            stats = meta[label]
            stats.update(
                coarse_steps=len(ma),
                peak=float(ma.max()),
                peak_time=(int(ma.argmax()) + 1) / rate,
                steps_ge_limit=int((ma >= 0.3).sum()),
                min_rho=min(x["min_rho"].min() for x in segments),
                min_f=min(x["min_f"].min() for x in segments),
                cd_old_window=cd[rate * 25 // 2 : 25 * rate].mean(),
                cd_25_75=cd[25 * rate :].mean(),
                sigma_25_75=cd[25 * rate :].std(),
            )
            assert len(ma) == 75 * rate
            main = [
                q
                for q in summary
                if q["grid"] == d and q["law"] == law and q["begin"] >= 25
            ]
            stats["jr_25_75"] = np.sqrt(np.mean([q["jr_rms"] ** 2 for q in main]))
            stats["jr_old_window"] = np.sqrt(
                np.average(
                    segments[0]["jr2"][[29, 39, 49]].mean(0),
                    weights=segments[0]["volume"],
                )
            )
            dense = segments[-1]
            # Test the original sparse sampling on the dense interval itself.
            for name, arr, decimate in [
                ("cd", cd[-25 * rate :], rate // 2),
                ("jr", np.average(dense["jr2"], axis=1, weights=dense["volume"]), 5),
                ("probe_pressure", dense["pressure"].sum(1), 5),
                ("wall_static", dense["static"].sum(1), 6),
                ("wall_normal", dense["normal"].sum(1), 6),
                ("wall_shear", dense["shear"].sum(1), 6),
                ("wall_total", dense["total"].sum(1), 6),
            ]:
                phases = arr.reshape(-1, decimate).mean(0)
                avg = arr.mean()
                if name == "jr":
                    phases, avg = np.sqrt(phases), np.sqrt(avg)
                sampling.append(
                    {
                        **base,
                        "field": name,
                        "dense": avg,
                        "original_stride": phases[-1],
                        "min_phase": phases.min(),
                        "max_phase": phases.max(),
                        "max_abs_error": np.max(abs(phases - avg)),
                    }
                )
            cp_phases = dense["cp"].reshape(50, 5, 18).mean(0)
            stats["cp_sampling_rms"] = rms(cp_phases[-1] - cp_phases.mean(0))
            stats["cp_sampling_max"] = max(
                rms(profile - cp_phases.mean(0)) for profile in cp_phases
            )
            stats["cp_normal_gap_late"] = main[-1]["cp_gap"]
            stats["cp_normal_gap_dense_blocks"] = [
                q["cp_gap"]
                for q in blocks
                if q["grid"] == d and q["law"] == law and q["begin"] >= 50
            ]
            stats["cd_blocks_25_75"] = [
                q["cd"]
                for q in blocks
                if q["grid"] == d and q["law"] == law and q["begin"] >= 25
            ]
            stats["cd_drift"] = main[1]["cd"] - main[0]["cd"]
            stats["jr_drift"] = main[1]["jr_rms"] - main[0]["jr_rms"]
            totals.append(
                {
                    **base,
                    **{
                        k: stats[k]
                        for k in (
                            "peak",
                            "peak_time",
                            "steps_ge_limit",
                            "min_rho",
                            "min_f",
                            "jr_25_75",
                            "cd_25_75",
                            "sigma_25_75",
                            "cd_drift",
                            "jr_drift",
                            "cp_normal_gap_late",
                            "cp_sampling_rms",
                            "cp_sampling_max",
                        )
                    },
                }
            )
            print(
                label,
                *[
                    f"{v:.7g}"
                    for v in (
                        stats["peak"],
                        stats["jr_25_75"],
                        stats["cd_25_75"],
                        stats["sigma_25_75"],
                    )
                ],
            )
    table("summary", totals)
    table("sampling", sampling)
    differences = []
    for t in (0, 25, 50):

        def curve(law, d, field, t=t):
            return np.array(
                [
                    r[field]
                    for r in rings
                    if (r["begin"], r["law"], r["grid"]) == (t, law, d)
                ]
            )

        def diff(left, right, t=t, curve=curve):
            row = {
                "begin": t,
                "end": t + 25,
                "left": f"{left[0]}-D{left[1]}",
                "right": f"{right[0]}-D{right[1]}",
            }
            for field in ("cp", "wallcp", "wallcn", "jr_rms"):
                v = curve(*left, field) - curve(*right, field)
                row[field + "_rms"] = rms(v)
                row[field + "_max_abs"] = np.max(abs(v))
                row[field + "_at"] = np.argmax(abs(v)) * 10 + 5
            differences.append(row)

        for law in LAW:
            for d, e in ((48, 72), (72, 96), (48, 96)):
                diff((law, d), (law, e))
        for d in GRIDS:
            diff((LAW[0], d), (LAW[1], d))
    for name, data in (
        ("windows", summary),
        ("history", histories),
        ("blocks", blocks),
        ("rings", rings),
        ("changes", differences),
    ):
        table(name, data)
    Path("audit.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
