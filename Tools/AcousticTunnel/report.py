"""Independent numerical checks and SI exports for an isolated tunnel trial."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import h5py
import numpy as np

from plan import (
    archive_tools,
    job_config,
    receiver_points,
    BOX,
    require,
    save,
    near,
    sha,
)
from trial import MIB, REPLAY, TrialLog, budget, observer_text, verified


open_archive = archive_tools()["archive"]


def polygons(vertices, conn, values):
    points = list(map(tuple, vertices[:]))
    idx = conn[:].ravel()
    pos = 0
    for rho in values:
        tag, n = idx[pos : pos + 2]
        require(tag == 3 and n >= 3, "expected XDMF mixed polygon")
        pos += 2
        yield tuple(sorted(points[i] for i in idx[pos : pos + n])), rho
        pos += n
    require(pos == len(idx), "polygon count mismatch")


def compare_data(x, y, label):
    require(x.shape == y.shape and x.dtype == y.dtype, f"layout differs: {label}")
    # At least one complete row per read. Avoid loading entire time histories.
    rows_per_read = max(1, (4 * MIB) // max(1, x.nbytes // max(1, len(x))))
    for i in range(0, len(x), rows_per_read):
        block = slice(i, i + rows_per_read)
        require(x[block].tobytes() == y[block].tobytes(), f"data differs: {label}")


def datasets(h):
    names = []

    def visit(key, obj):
        if isinstance(obj, h5py.Dataset) and key != "Time/segment_start":
            names.append(key)

    h.visititems(visit)
    return names


def compare(root, other):
    require(
        (root / "Complete").exists() and (other / "Complete").exists(),
        "missing completion marker",
    )
    count = 0
    for level in range(4):
        path = f"AA_{level}/State.h5"
        with open_archive(root / path) as a, open_archive(other / path) as b:
            for key in ("Index", "AA"):
                require(a[key].size > 0, f"empty L{level} {key}")
                compare_data(a[key], b[key], f"{other} L{level} {key}")
            count += a["AA"].nbytes
    return count


def archive(root, sheet, compare_restart):
    p = sheet["inputs"]
    result = {}
    with (
        open_archive(root / "fwh.h5") as f,
        open_archive(root / "surface.h5") as native,
        (root / "wall.csv").open("w", newline="") as wall_out,
    ):
        meta = f["Metadata"].attrs
        require(
            meta["complete"] == 1
            and meta["units"] == "dimensionless"
            and meta["stress"] == "pressure_only"
            and near(meta["sound_speed"] * sheet["velocity_unit_m_s"], p["sound_m_s"]),
            "archive unit or completion",
        )
        steps = np.arange(sheet["stride"], sheet["steps"] + 1, sheet["stride"])
        for k in ("step", "time"):
            require(np.array_equal(f["Time/" + k][:], steps), "unexpected " + k)
        require(set(f["Surfaces"]) == {"solid", "box"}, "surfaces")
        if compare_restart:
            with open_archive(root / "resume/fwh.h5") as g:
                require(
                    g["Metadata"].attrs["complete"] == 1, "unfinished restart archive"
                )
                names = datasets(f)
                require(names == datasets(g), "different archive datasets")
                for k in names:
                    compare_data(f[k], g[k], k)
                result["matched_datasets"] = len(names)
                result["segments"] = g["Time/segment_start"][:].tolist()
        wall = csv.writer(wall_out)
        wall.writerow(["step", "time_s", "panel_row", "wall_fluctuation_Pa"])
        for name in ["box", "solid"]:
            group = f["Surfaces/" + name]
            geom = group["Geometry"]
            coords = geom["coordinates"][:]
            area = geom["area"][:].ravel()
            center = geom["centroid"][:]
            require(
                np.isfinite(coords).all()
                and np.isfinite(center).all()
                and np.isfinite(area).all()
                and np.all(area > 0),
                f"bad {name} geometry",
            )
            if name == "box":
                require(
                    np.array_equal([coords.min(axis=0), coords.max(axis=0)], BOX)
                    and len(area) == sheet["box_panels"],
                    "box bounds",
                )
            else:
                result["surface_area_center_m"] = (
                    np.average(center, weights=area, axis=0) * p["length_unit_m"]
                ).tolist()
                point = int(center[:, 0].argmin())
                result["wall_sample_m"] = (center[point] * p["length_unit_m"]).tolist()
            fields = group["Fields"]
            require(len(fields) == len(steps), "missing frames")
            residual = 0.0
            for i, step in enumerate(steps):
                frame = fields[f"{i:08d}"]
                rho = frame["density"][:]
                vel = frame["velocity"][:]
                pressure = frame["pressure_fluctuation"][:]
                require(
                    rho.shape == pressure.shape == area.shape
                    and vel.shape == (len(area), 3)
                    and np.isfinite(vel).all()
                    and np.isfinite(rho).all()
                    and np.isfinite(pressure).all()
                    and np.all(rho > 0),
                    f"invalid {name} samples at step {step}",
                )
                error = np.abs(pressure - (rho - 1) / 3)
                require(
                    np.all(
                        error <= 32 * np.finfo(float).eps * np.maximum(1, abs(pressure))
                    ),
                    "p-rho mismatch",
                )
                residual = max(residual, float(error.max()))
                if name == "solid":
                    wall.writerow(
                        [
                            step,
                            step * sheet["time_unit_s"],
                            point,
                            pressure[point] * sheet["pressure_unit_pa"],
                        ]
                    )
            if name == "solid":
                oracle = dict(
                    polygons(
                        native["points"],
                        native["connectivity"],
                        native["rho"][:].ravel(),
                    )
                )
                require(len(oracle) == len(area), "duplicate or missing surface")
                for face, value in polygons(
                    geom["coordinates"], geom["connectivity"], rho
                ):
                    require(oracle.pop(face) == value, "native face rho mismatch")
                require(not oracle, "unmatched native face")
            result[name] = dict(
                rows=len(area), frames=len(fields), pressure_residual=residual
            )
    return result


def diagnostics(root, s, full, log):
    n = s["steps"]
    result = {}
    levels = [(0, log.records["LBM_COMPOSITE_EXTREMA"])]
    obs = root / "observed/solve.log"
    if full and obs.exists():
        steps = TrialLog(obs, "TUNNEL_STEP").records["TUNNEL_STEP"]
        for level in range(1, 4):
            levels.append((level, [r for r in steps if int(r["level"]) == level]))
        result["diagnostic_aa_bytes"] = compare(
            root / f"state_{n}", root / f"observed/state_{n}"
        )
    for i, series in levels:
        require(
            [int(r["step"]) for r in series] == list(range(1, n * 2**i + 1)),
            f"missing level {i} samples",
        )
        peak, minimum, density = [
            np.array([float(r[k]) for r in series])
            for k in ("max_ma", "min_f", "min_rho")
        ]
        require(
            np.isfinite([peak, minimum, density]).all()
            and peak.max() < 0.3
            and minimum.min() > 0
            and density.min() > 0,
            "invalid populations or Mach",
        )
        result["composite" if not i else f"L{i}"] = dict(
            samples=len(series),
            peak_step=int(peak.argmax() + 1),
            max_ma=peak.max(),
            min_f=minimum.min(),
            min_rho=density.min(),
        )
    result["fine_coverage"] = len(levels) == 4
    balance = log.records["LBM_OPEN_MASS"]
    require(len(balance) == n, "incomplete mass budget")
    for j, r in enumerate(balance):
        a = {k: float(v) for k, v in r.items()}
        e = (
            a["final"]
            - a["initial"]
            - (a["incoming"] - a["outgoing"])
            - a["replacement"]
            - a["sponge"]
        )
        require(
            a["initial"] > 0
            and a["begin"] == j
            and a["end"] == j + 1
            and near(e / a["initial"], a["relative_residual"]),
            "mass ledger",
        )
    result["max_abs_relative_residual"] = max(
        abs(float(r["relative_residual"])) for r in balance
    )
    return result


def loads(root, s, series):
    p = s["inputs"]
    length = p["length_unit_m"]
    area = p["reference_area_m2"]
    ref = 0.5 * p["density_kg_m3"] * p["velocity_m_s"] ** 2 * area
    require(
        [int(r["step"]) for r in series] == list(range(1, s["steps"] + 1)), "load clock"
    )
    with (root / "loads.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "step time_s Fx_N Fy_N Fz_N Mx_Nm My_Nm Mz_Nm Cx Cy Cz CMx CMy CMz".split()
        )
        for j, r in enumerate(series, 1):
            raw = np.array(
                [float(v) for k in ("force", "torque") for v in r[k].split(",")]
            ).reshape(2, 3)
            dim = raw * s["pressure_unit_pa"] * length**2
            dim[1] *= length
            coeff = dim / ref
            coeff[1] /= p["diameter_m"]
            other = raw / (0.5 * s["u"] ** 2 * area / length**2)
            other[1] *= length / p["diameter_m"]
            require(
                np.isfinite(dim).all()
                and np.allclose(other, coeff, atol=1e-12, rtol=1e-12),
                "force scales",
            )
            w.writerow([j, j * s["time_unit_s"], *dim.ravel(), *coeff.ravel()])
    with open_archive(root / "wake.h5") as h:
        v = h["velocity"][:]
        require(np.isfinite(v).all() and len(v) > 0, "invalid wake")
        points = h["points"][:]
        require(np.all(points[:, 0] == points[0, 0]), "nonplanar wake")
        conn = h["connectivity"][:].ravel().astype(int)
        start = 0
        with (root / "wake.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("x_m y_m z_m ux_m_s uy_m_s uz_m_s".split())
            for velocity in v:
                tag, num = conn[start : start + 2]
                require(tag == 3 and num >= 3, "wake geometry")
                xyz = points[conn[start + 2 : start + 2 + num]]
                center = (xyz.min(axis=0) + xyz.max(axis=0)) / 2
                writer.writerow(
                    [*(center * length), *(velocity * s["velocity_unit_m_s"])]
                )
                start += 2 + num
            require(start == len(conn), "wake connectivity")
        weights = h["cell_width"][:].ravel() ** 2 * h["fluid_fraction"][:].ravel()
        return dict(
            area_mean_ux_m_s=float(
                np.average(v[:, 0], weights=weights) * s["velocity_unit_m_s"]
            ),
            cells=len(v),
            requested_x_m=17.5 * length,
            actual_x_m=float(h["points"][0, 0]) * length,
        )


def acoustic(root, s):
    info = json.loads((root / "pressure.csv.json").read_text())
    source = root.parent / "resume" if root.name == "compare" else root.parent
    archive = info["requested_paths"]["input.file"]
    require(
        info["requested_paths"]["observer.file"] == "observers.csv"
        and (root / "job.inputs").read_text() == job_config(s, archive)
        and info["config_sha256"] == sha(root / "job.inputs"),
        "replay job mismatch",
    )
    require(
        (root / "observers.csv").read_text() == observer_text(s, root.name)
        and info["observer_sha256"] == sha(root / "observers.csv"),
        "receiver mismatch",
    )
    # Old trials kept separate copies for all three integrations.
    require(archive in ("fwh.xdmf", REPLAY[root.name]), "unexpected source path")
    for suffix in (".xdmf", ".h5"):
        actual = (root / archive).with_suffix(suffix)
        original = source / actual.name
        require(
            actual.samefile(original) or sha(actual) == sha(original),
            "source copy mismatch",
        )
    require(
        np.allclose(info["reference_velocity"], [s["u"], 0, 0], rtol=1e-12, atol=1e-14),
        "background mismatch",
    )
    require(
        info["status"] == "complete"
        and info["frequency_bins"] == s["bins"]
        and info["csv_sha256"] == sha(root / "pressure.csv"),
        "frequency or CSV mismatch",
    )
    with (root / "pressure.csv").open() as f:
        series = list(csv.DictReader(f))
    windows = info["windows"]
    require(
        set(windows) == {"box", "solid"}
        and max(w["first"] for w in windows.values())
        < min(w["last"] for w in windows.values()),
        "no common window",
    )
    axes = defaultdict(list)
    for row in series:
        key = row["estimate"], row["id"], row["domain"]
        axes[key].append(float(row["time_or_frequency"]))
    points = receiver_points(s["receiver_radius"])
    for name, w in windows.items():
        require(
            type(w["samples"]) is int
            and 1 < w["samples"] <= s["frames"]
            and near(w["last"], w["first"] + (w["samples"] - 1) * s["stride"]),
            f"invalid {name} receiver clock",
        )
        for point in points:
            for kind, values in [
                ("time", w["first"] + np.arange(w["samples"]) * s["stride"]),
                ("frequency", np.array(s["bins"]) / s["steps"]),
            ]:
                x = axes.pop((name, point, kind), [])
                require(
                    len(x) == len(values) > 0
                    and np.allclose(x, values, atol=1e-12, rtol=1e-12),
                    "missing receiver records",
                )
    require(not axes, "extra result rows")
    with (root / "pressure_si.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("surface id domain seconds_or_Hz real_Pa imag_Pa".split())
        for r in series:
            scale = s["time_unit_s"] if r["domain"] == "time" else 1 / s["time_unit_s"]
            z = complex(float(r["real"]), float(r["imag"])) * s["pressure_unit_pa"]
            require(np.isfinite(z), "invalid pressure")
            w.writerow(
                [
                    r["estimate"],
                    r["id"],
                    r["domain"],
                    float(r["time_or_frequency"]) * scale,
                    z.real,
                    z.imag,
                ]
            )
    return dict(
        rows=len(series),
        windows=windows,
        sha256=info["csv_sha256"],
        integration_s=info["performance"]["integration_s"],
    )


def review(root, full):
    s = verified(root)
    n = s["steps"]
    preflight = budget(root, s)
    log = TrialLog(
        root / "solve.log",
        "# exaflow",
        "LBM_COMPOSITE_EXTREMA",
        "LBM_OPEN_MASS",
        "LBM_IBM_LOAD",
        "LBM_IBM_MOMENT_CENTER",
        "LBM_RESOURCE",
        "FWH_COST",
    )
    log.check_solver(preflight["solver_backend"], 1)
    report = dict(
        scope="workflow_only",
        plan=s,
        preflight=preflight,
        flow=diagnostics(root, s, full, log),
        wake=loads(root, s, log.records["LBM_IBM_LOAD"]),
        surfaces=archive(root, s, full),
        acoustics=acoustic(root / "listen", s),
    )
    if full:
        for stage, ranks in (("off", 1), ("bridge", 2), ("resume", 1)):
            segment = TrialLog(root / stage / "solve.log", "# exaflow")
            segment.check_solver(log.backend, ranks)
        report["off_AA_bytes"] = compare(
            root / f"state_{n - 3}", root / f"off/state_{n - 3}"
        )
        report["restored_AA_bytes"] = compare(
            root / f"state_{n}", root / f"resume/state_{n}"
        )
        report["restored"] = acoustic(root / "compare", s)
        report["moved"] = acoustic(root / "move", s)
        require(
            report["restored"]["sha256"] == report["acoustics"]["sha256"],
            "changed pressure CSV",
        )
    center = log.single("LBM_IBM_MOMENT_CENTER")
    report["moment_origin_m"] = [
        float(center[k]) * s["inputs"]["length_unit_m"] for k in "xyz"
    ]
    report["convective_times"] = (
        s["steps"] * s["u"] * s["inputs"]["length_unit_m"] / s["inputs"]["diameter_m"]
    )
    report["acoustic_label"] = "startup_only_no_SPL"
    records = log.records["LBM_RESOURCE"]
    gpu = log.backend == "cuda"
    require(
        records and all(("device_used_bytes" in r) == gpu for r in records),
        "resource log inconsistent with solver backend",
    )
    device = max(int(r["device_used_bytes"]) for r in records) if gpu else None
    host = max(int(r["peak_rss_kib"]) for r in records) * 1024
    require(
        (device is None or device < s["inputs"]["gpu_limit_mib"] * MIB)
        and host < s["inputs"]["ram_limit_mib"] * MIB,
        "memory budget",
    )
    report["resources"] = dict(
        solver_backend=log.backend,
        device_max_logged=device,
        rss_peak=host,
        run_s=float(next(r["seconds"] for r in records if r["phase"] == "run")),
        sampling=log.single("FWH_COST"),
    )
    save(root / "review.json", report)
    print(json.dumps(report["flow"]), report["acoustics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    review(args.root, args.full)
