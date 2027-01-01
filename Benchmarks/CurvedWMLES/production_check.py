"""D48 production regression. Use exactly two allocated GPUs or replay saved outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Benchmarks" / s) for s in ("RefinedSphere3D", "TGV3D")]
from block_archive import blocks, digest, open_archive  # noqa: E402
from mpi_log import check_mpi_exit  # noqa: E402
from rank_gpu import launch_prefix  # noqa: E402

if not __debug__:
    raise RuntimeError("Verification requires enabled assertions")


def records(log, tag):
    return [
        dict(x.split("=", 1) for x in row.split()[1:])
        for row in log.splitlines()
        if row.startswith(tag + " ")
    ]


def checked_peak(log, steps):
    rows = records(log, "LBM_COMPOSITE_EXTREMA")
    assert rows and [int(r["step"]) for r in rows] == list(steps)
    assert not records(log, "LBM_MACH_PEAK")
    peak = 0.0
    for row in rows:
        rho, f, ma = (float(row[k]) for k in ("min_rho", "min_f", "max_ma"))
        assert np.isfinite([rho, f, ma]).all(), row
        assert rho > 0 and f > 0 and 0 <= ma < 0.3, row
        peak = max(peak, ma)
    return peak


def check_publication(path, step):
    header = (path / "Header").read_bytes()
    magic = "LBM3D_RESTART_HDF5_3"
    assert (path / "Complete").read_bytes() == f"{magic} {digest(header, 0)}\n".encode()
    lines = header.splitlines()
    assert lines[0] == f"{magic} {step} 4 mpio storage=2".encode()
    assert lines[5:9] == [f"{lev} {step << lev}".encode() for lev in range(4)]
    assert lines[10:14] == [b"dt 0 2", b"dt 1 1", b"dt 2 0.5", b"dt 3 0.25"]


def aa(path):
    check_publication(path, int(path.name.removeprefix("state_")))
    # Compare bytes by global box number, independent of rank and file offsets.
    digest = hashlib.sha256()
    count = size = 0
    for lev in range(4):
        folder = path / f"AA_{lev}"
        rows = blocks(folder)
        assert rows
        with open_archive(folder / "State.h5") as file:
            a = file["AA"]
            width = a.dtype.itemsize
            for b in rows:
                i, j = b.offset // width, (b.offset + b.length) // width
                buf = a[i:j].tobytes()
                assert len(buf) == b.length
                digest.update(f"{lev}/{b.name}/{len(buf)}/".encode())
                digest.update(buf)
                size += len(buf)
                count += 1
    return dict(sha256=digest.hexdigest(), blocks=count, bytes=size)


def frames(folder, steps, pge, *, dt=2, sites=10736):
    xml = ET.parse(folder / "wall.xdmf")
    # Defaults describe D48. Restart retains the absolute coarse time.
    assert [float(t.attrib["Value"]) for t in xml.findall(".//Time")] == [
        dt * s for s in steps
    ]
    out = {}
    with open_archive(folder / "wall.h5") as file:
        assert set(file) == {f"Step_{s}" for s in steps}
        for s in steps:
            g = file[f"Step_{s}"]
            assert g.attrs["coarse_step"] == s and g.attrs["time"] == dt * s
            if s == steps[0]:
                key = g["ijk"][:]
                assert len(key) == len(np.unique(key, axis=0)) == sites
                index = np.lexsort(key.T)
                static = {
                    k: g[k][:][index]
                    for k in ("ijk", "area", "points", "distance_over_h", "normal")
                }
                assert (static["area"] > 0).all() and (
                    static["distance_over_h"] > 0
                ).all()
                cells = g["connectivity"][:].reshape(-1, 3)
                assert (cells[:, :2] == 1).all()
                assert np.array_equal(cells[:, 2], np.arange(len(index)))
            row = out[s] = dict(static)
            row.update(
                {
                    k: g[k][:][index]
                    for k in g
                    if k != "connectivity" and k not in static
                }
            )
            assert len(row) == 20 and all(np.isfinite(x).all() for x in row.values())
            assert (row["rho"] > 0).all() and (row["yplus"] >= 0).all()
            assert np.max(row["root_residual"]) < 1e-10
            assert np.max(abs(row["shear_force"] - row["target_shear_force"])) < 1e-11
            np.testing.assert_allclose(
                row["static_pressure_force"],
                ((row["rho"] - 1) * row["area"] / 3).reshape(-1, 1) * row["normal"],
                rtol=0,
                atol=1e-13,
            )
            if pge:
                assert (
                    row["dp_ds"].min() < 0 < row["dp_ds"].max()
                    and row["beta"].max() > 0
                )
                assert np.any(row["u_tau_ref"] != row["u_tau"])
            else:
                assert np.all(row["dp_ds"] == 0) and np.array_equal(
                    row["u_tau_ref"], row["u_tau"]
                )
    return out


def loads(log, tag="LBM_IBM_LOAD"):
    result = {}
    for row in records(log, tag):
        step = int(row["step"])
        force, torque = (row[k].split(",") for k in ("force", "torque"))
        assert step not in result and len(force) == len(torque) == 3, row
        result[step] = np.array(force + torque, dtype=float)
        assert np.isfinite(result[step]).all(), row
    return result


def compare(left, right):
    assert right and right.keys() <= left.keys()
    peak = 0.0
    for s, rows in right.items():
        assert rows.keys() == left[s].keys()
        for k, x in rows.items():
            peak = max(peak, float(np.max(abs(left[s][k] - x))))
    assert peak < 1e-12, peak
    return peak


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--solver", type=Path, help="Omit to replay the checks on existing results"
    )
    p.add_argument("--cpu-solver", type=Path, help="Also run the D48 reference on CPU")
    p.add_argument("--reference", type=Path, help="Original J fixed-law directories")
    a = p.parse_args()
    result = {}
    if a.cpu_solver and not a.solver:
        p.error("--cpu-solver requires --solver when generating new results")
    if a.cpu_solver:
        result["cpu_sha256"] = hashlib.sha256(a.cpu_solver.read_bytes()).hexdigest()
    with_cpu = bool(a.cpu_solver) or (
        not a.solver
        and any((a.output / f"{law}-cpu").exists() for law in ("pge", "spalding"))
    )
    if a.solver:
        a.output.mkdir()
        result["binary_sha256"] = hashlib.sha256(a.solver.read_bytes()).hexdigest()

    def run(name, n, opts, check=False, reject="", *, cpu=False):
        dest = a.output / name
        text = "".join(f"{k} = {v}\n" for k, v in opts.items())
        inputs = dest / "solve.inputs"
        log = dest / "run.log"
        if a.solver:
            dest.mkdir()
            inputs.write_text(text)
            prefix, env = launch_prefix(os.environ, n, gpu=not cpu, unbound=True)
            solver = a.cpu_solver if cpu else a.solver
            if cpu:
                env["CUDA_VISIBLE_DEVICES"] = ""
                env.pop("LBM_GPU_MAP", None)
            with log.open("xb") as out:
                proc = subprocess.run(
                    [
                        *prefix,
                        str(solver.resolve()),
                        "--check-config" if check else "--config",
                        inputs.name,
                    ],
                    env=env,
                    cwd=dest,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=240,
                )
            (dest / "exit").write_text(str(proc.returncode))
        assert inputs.read_text() == text
        txt = log.read_text()
        if bool(int((dest / "exit").read_text())) != bool(reject) or reject not in txt:
            raise RuntimeError(f"Unexpected outcome {log} (expected {reject!r})")
        if not reject:
            check_mpi_exit(txt)
        return txt

    common = {
        "package.directory": a.package.resolve(),
        "fluid.kinematic_viscosity": 0.000012,
        "turbulence.model": "smagorinsky",
        "turbulence.cs": 0.16,
        "wall.model": "eb_wmles",
        "run.max_steps": 12,
        "log.metrics_interval_steps": 1,
        "loads.interval_steps": 1,
        "log.wall_interval_steps": 2,
        "wall.output": "wall",
        "checkpoint.prefix": "state",
    }
    for law in ("pge", "spalding"):
        pge = law == "pge"
        auto = common.copy()
        if pge:
            auto["wall.law"] = law
        explicit = {
            **common,
            "wall.law": law,
            "wall.sample_height_over_h": 1,
            "wall.spalding.kappa": 0.4,
            "wall.spalding.intercept": 5.5,
        }
        if pge:
            explicit.update({"wall.pge.kappa": 0.41, "wall.pge.intercept": 5})
        pre = run(law + "-pre", 2, explicit, True)
        assert "WALL_SAMPLING " in pre and ("PGE_PLAN " in pre) == pge
        seq = [
            (1, "one", auto),
            (2, "two", explicit),
            (2, "start", {**auto, "run.max_steps": 5}),
            (
                1,
                "resume",
                {
                    **explicit,
                    "restart.path": (a.output / f"{law}-start/state_5").resolve(),
                    "log.wall_interval_steps": 4,
                },
            ),
        ]
        if with_cpu:
            seq.insert(1, (1, "cpu", auto))
        entry = result[law] = {}
        for n, key, params in seq:
            label = f"{law}-{key}"
            txt = run(label, n, params, cpu=key == "cpu")
            if with_cpu and key in ("one", "cpu"):
                backend = "cpu" if key == "cpu" else "cuda"
                assert f"# solver_backend={backend}" in txt.splitlines()
            where = a.output / label
            begin = 6 if key == "resume" else 1
            end = params["run.max_steps"]
            assert f"# completed step={end} " in txt
            data = loads(txt)
            assert list(data) == list(range(begin, end + 1))
            steps = [s for s in data if s % params["log.wall_interval_steps"] == 0]
            fields = frames(where, steps, pge)
            checks = records(txt, "INCIDENT_CHECK")
            assert [int(r["steps"]) for r in checks] == [
                8 * (s - begin + 1) for s in steps
            ]
            assert all(
                0 <= float(c[k]) < 1e-11 for c in checks for k in ("mass", "momentum")
            )
            sample = records(txt, "EB_WALL_SAMPLE")
            assert [int(r["step"]) for r in sample] == steps
            peak = checked_peak(txt, range(begin, end + 1))
            (sampling,) = records(txt, "WALL_SAMPLING")
            assert (int(sampling["remote"]) > 0) == (n == 2)
            row = entry[key] = dict(
                peak_ma=peak,
                max_j_mass=float(checks[-1]["mass"]),
                max_j_momentum=float(checks[-1]["momentum"]),
                velocity_remote=int(sampling["remote"]),
                max_traction_error=max(float(r["max_traction_error"]) for r in sample),
                max_root=max(float(r["max_root"]) for r in sample),
                frames=steps,
                log_sha256=hashlib.sha256(txt.encode()).hexdigest(),
            )
            if pge:
                (plan,) = records(txt, "PGE_PLAN")
                assert (int(plan["remote"]) > 0) == (n == 2) and float(
                    plan["stencil_error"]
                ) < 1e-11
                row["pressure_remote"] = int(plan["remote"])
            if key == "one":
                baseline = fields
                full = data
                if a.reference:
                    old = loads(
                        (a.reference / f"fixed-{law}-D48/trace.log").read_text(),
                        "REFINED_SURFEL_LOAD",
                    )
                    row["old_load_delta"] = max(
                        float(np.max(abs(old[s] - x))) for s, x in full.items()
                    )
                    assert row["old_load_delta"] < 1e-10
            else:
                row["max_wall_delta"] = compare(baseline, fields)
                row["max_load_delta"] = max(
                    float(np.max(abs(full[s] - x))) for s, x in data.items()
                )
                assert row["max_load_delta"] < 1e-10, row
            if end == 12:
                row["aa"] = aa(where / "state_12")
                assert row["aa"] == entry["one"]["aa"], row
            else:
                check_publication(where / "state_5", 5)
            print(label, row, file=sys.stderr, flush=True)
        quiet = {
            k: v
            for k, v in auto.items()
            if k
            not in (
                "loads.interval_steps",
                "log.metrics_interval_steps",
                "log.wall_interval_steps",
                "wall.output",
            )
        }
        for name in ("quiet", "custom"):
            settings = quiet.copy()
            if name == "custom":
                settings.update(
                    {
                        "wall.sample_height_over_h": 1.4,
                        "wall.spalding.kappa": 0.38,
                        "wall.spalding.intercept": 5.1,
                        "log.wall_interval_steps": 2,
                        "wall.output": "wall",
                    }
                )
                if pge:
                    settings.update({"wall.pge.kappa": 0.43, "wall.pge.intercept": 5.3})
            label = law + "-" + name
            log = run(label, 2, settings)
            # Without periodic metrics the driver still reports the final state.
            checked_peak(log, [settings["run.max_steps"]])
            assert not records(log, "LBM_IBM_LOAD")
            assert bool(records(log, "EB_WALL_SAMPLE")) == (name == "custom")
            where = a.output / label
            if name == "custom":
                frames(where, list(range(2, 13, 2)), pge)
            state = aa(where / "state_12")
            assert (state == entry["one"]["aa"]) == (name == "quiet")
            entry[name] = dict(
                aa=state,
                settings=next(r for r in log.splitlines() if r.startswith("EB_WMLES ")),
                log_sha256=hashlib.sha256(log.encode()).hexdigest(),
            )
    start = (a.output / "pge-start/state_5").resolve()
    for k, change, msg in [
        ("law", {"wall.law": "invalid"}, "wall.law"),
        ("height", {"wall.sample_height_over_h": 0}, "wall.sample_height_over_h"),
        ("inner", {"wall.spalding.kappa": 0}, "wall.spalding.kappa"),
        ("pge", {"wall.pge.kappa": 0.41}, "wall.pge"),
        ("interval", {"log.wall_interval_steps": 0}, "wall.output requires"),
        ("sgs", {"turbulence.cs": 0}, "positive turbulence.cs"),
        (
            "restart-law",
            {"restart.path": start},
            "Incompatible or incomplete checkpoint",
        ),
        (
            "restart-height",
            {
                "restart.path": start,
                "wall.law": "pge",
                "wall.sample_height_over_h": 1.2,
            },
            "Incompatible or incomplete checkpoint",
        ),
        (
            "restart-pge",
            {"restart.path": start, "wall.law": "pge", "wall.pge.intercept": 5.2},
            "Incompatible or incomplete checkpoint",
        ),
    ]:
        run("reject-" + k, 1, {**common, **change}, True, msg)
        result.setdefault("rejected", []).append(k)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
