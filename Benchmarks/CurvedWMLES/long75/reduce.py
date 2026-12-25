"""Reduce completed production cases under the run directory. Set PYTHONPATH to Benchmarks/RefinedSphere3D."""

import hashlib
import sys
from pathlib import Path

import numpy as np
from block_archive import open_archive

if not __debug__:
    raise RuntimeError("Checks must be enabled")


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def records(txt, tag):
    return [
        dict(s.split("=", 1) for s in line.split()[1:])
        for line in txt
        if line.startswith(tag + " ")
    ]


def reduce_case(folder, prior):
    name = folder.name.removesuffix("-more")
    extended = name != folder.name
    law, grid = name.split("-")
    d = int(grid)
    h = 12 / d
    rate = 5 * d // 4
    start, end = (50 * rate, 75 * rate) if extended else (0, 50 * rate)
    wi = rate // 6 if extended else rate
    pi = rate // 10 if extended else rate // 2
    nw = (end - start) // wi
    nc = (end - start) // pi
    log = (folder / "run.log").read_text().splitlines()
    assert f"# completed step={end} time={end * 120 // rate} stop=max_steps" in log
    assert (folder / f"state_{end}/Complete").is_file()
    assert any("reconstruction=j_v1" in s and f"law={law}(input)" in s for s in log)
    result = {"start": start, "end": end, "probe_stride": pi, "wall_stride": wi}
    if extended:
        assert any("state_" + str(start) in s for s in log)
    for tag in ("LBM_COMPOSITE_EXTREMA", "LBM_IBM_LOAD", "LBM_OPEN_MASS"):
        rows = records(log, tag)
        assert [int(r.get("step", r.get("end"))) for r in rows] == list(
            range(start + 1, end + 1)
        )
        if tag == "LBM_COMPOSITE_EXTREMA":
            for k in ("max_ma", "min_f", "min_rho"):
                result[k] = np.array([float(r[k]) for r in rows])
        elif tag == "LBM_IBM_LOAD":
            result["loads"] = np.array(
                [np.fromstring(r["force"] + "," + r["torque"], sep=",") for r in rows]
            )
        else:
            result["mass"] = np.array([float(r["relative_residual"]) for r in rows])
    audit = records(log, "INCIDENT_CHECK")
    details = records(log, "EB_WALL_SAMPLE")
    assert [int(r["steps"]) for r in audit] == list(
        range(wi * 8, (end - start) * 8 + 1, wi * 8)
    )
    assert [int(r["step"]) for r in details] == list(range(start + wi, end + 1, wi))
    for k in ("mass", "momentum"):
        result["j_" + k] = max(float(r[k]) for r in audit)
    for k in ("max_root", "max_traction_error"):
        result[k] = max(float(r[k]) for r in details)
    ref = prior / f"fixed-{law}-D{d}"
    if not extended and prior.is_dir():
        old = records(
            (ref / "trace.log").read_text().splitlines(), "REFINED_SURFEL_LOAD"
        )
        assert len(old) == 25 * rate
        forces = np.array(
            [np.fromstring(r["force"] + "," + r["torque"], sep=",") for r in old]
        )
        result["load_delta25"] = np.max(abs(result["loads"][: len(old)] - forces))
    geom = np.load(folder.parent / f"d{d}.npy")
    cells = geom[:, :3].astype(int)
    alpha = geom[:, 3] / h**3
    radial = geom[:, 4:] - 96.0
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    m = len(cells)
    result["cuts"] = m
    assert (alpha > 0).all() and (alpha <= 1 + 1e-12).all()

    def ring(x):
        return np.bincount(bins, weights=x, minlength=18)

    def put(k, v):
        result.setdefault(k, []).append(v)

    with open_archive(folder / "wall.h5") as f:
        assert set(f) == {f"Step_{start + i * wi}" for i in range(1, nw + 1)}
        for i in range(1, nw + 1):
            g = f[f"Step_{start + i * wi}"]
            if i == 1:
                order = np.lexsort(g["ijk"][:].T[::-1])
                assert np.array_equal(g["ijk"][:][order], cells)
                area = g["area"][:][order]
                normal = g["normal"][:][order]
                p = g["points"][:][order] - 96.0
                assert np.all(np.sum(normal * p, axis=1) < 0)
                angle = np.rad2deg(np.arccos(-p[:, 0] / np.linalg.norm(p, axis=1)))
                bins = np.minimum(17, (angle / 10).astype(int))
                result["area"] = ring(area)
                result["volume"] = ring(alpha)
                assert np.all(result["area"] > 0) and np.all(result["volume"] > 0)

            def field(k, g=g, order=order):
                return g[k][:][order]

            cp = (field("rho") - 1) / 0.015
            sf = field("static_pressure_force")
            np.testing.assert_allclose(
                sf, (cp * area * 0.005)[:, None] * normal, atol=1e-13, rtol=0
            )
            nf = field("normal_force")
            tf = field("shear_force")
            net = field("force")
            cdref = 0.005 * np.pi * 36
            put("wallcp", ring(cp * area) / result["area"])
            put("wallcn", ring((nf * normal).sum(1)) / (0.005 * result["area"]))
            for k, x in (("static", sf), ("normal", nf), ("shear", tf), ("total", net)):
                put(k, ring(x[:, 0]) / cdref)
                expected = np.fromstring(
                    details[i - 1][
                        {
                            "static": "static_pressure",
                            "normal": "normal",
                            "shear": "traction",
                            "total": "force",
                        }[k]
                    ],
                    sep=",",
                )
                np.testing.assert_allclose(x.sum(0), expected, atol=2e-10, rtol=0)
            put("yp", np.average(field("yplus"), weights=area))
            put("adverse", np.average(field("dp_ds") > 0, weights=area))
    if not extended and prior.is_dir():
        result["probe_delta25"] = 0.0
    with (folder / "cuts.csv").open("rb") as f:
        assert (
            f.readline().strip()
            == b"coarse_step,time,point,x,y,z,level,level_step,i,j,k,rho,ux,uy,uz"
        )
        for tick in range(1, nc + 1):
            a = np.loadtxt(
                f,
                delimiter=",",
                max_rows=m,
                usecols=(0, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14),
            )
            a = a[a[:, 1].argsort()]
            step = start + tick * pi
            assert len(a) == m and np.array_equal(a[:, 1], np.arange(m))
            assert (
                np.all(a[:, 0] == step)
                and np.all(a[:, 2] == 3)
                and np.all(a[:, 3] == 8 * step)
            )
            assert np.array_equal(a[:, 4:7], cells)
            if not extended and prior.is_dir() and tick <= 50 and tick % 10 == 0:
                b = np.loadtxt(ref / f"wall.{step}.0")
                b = b[np.lexsort(b[:, :3].T[::-1])]
                assert np.array_equal(b[:, :3], cells)
                result["probe_delta25"] = max(
                    result["probe_delta25"], np.max(abs(a[:, 7:] - b[:, 5:9]))
                )
            rho = a[:, 7]
            vel = a[:, 8:]
            j = rho * (vel * radial).sum(1) / 0.1
            cp = (rho - 1) / 0.015
            put("jr2", ring(alpha * j * j) / result["volume"])
            put("jr", ring(alpha * j) / result["volume"])
            put("cp", ring(area * cp) / result["area"])
            put("pressure", ring(area * cp * normal[:, 0]) / (np.pi * 36))
            put("peak_cut_ma", np.max(np.linalg.norm(vel, axis=1)) * np.sqrt(3))
        assert not f.read().strip()
    assert all(np.isfinite(x).all() for x in result.values())
    for name in ("run.log", "run.inputs", "cuts.csv", "wall.xdmf"):
        result[name] = digest(folder / name)
    for name in ("Header", "Manifest"):
        result[name] = digest(folder.resolve().parent.parent / f"d{d}/package" / name)
    dest = folder.parent / (folder.name + ".npz")
    np.savez_compressed(dest, **result)
    print(
        folder,
        "ma",
        max(result["max_ma"]),
        "probe",
        result.get("probe_delta25"),
        "load",
        result.get("load_delta25"),
        "jr",
        np.sqrt(
            np.average(
                np.mean(result["jr2"][(0 if extended else 50) :], axis=0),
                weights=result["volume"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        reduce_case(Path(arg), Path("../j-accept-19b69947/final"))
