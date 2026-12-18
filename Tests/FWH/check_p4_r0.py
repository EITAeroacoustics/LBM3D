"""Real EB2 plate, U-slot and assembly with manufactured GPU moment fields."""

from pathlib import Path
from itertools import product
import struct
import shutil
import subprocess
import os
import argparse
import tempfile
import json
import sys
import numpy as np
from check_p3 import CORE, ROOT, read_frames


def write_stl(path, xs, slot=False):
    # Exterior of a union of boxes with conforming shared edges.
    axes = [xs, [-5.875, -3.875, 5.875] if slot else [-5.875, 5.875], [-5.875, 5.875]]
    cells = set(product(*(range(len(a) - 1) for a in axes)))
    if slot:
        cells.remove((1, 1, 0))
    faces = []
    for cell in sorted(cells):
        for d, sign in product(range(3), (-1, 1)):
            other = list(cell)
            other[d] += sign
            if tuple(other) in cells:
                continue
            loop = []
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                i = list(cell)
                i[d] += int(sign > 0)
                i[(d + 1) % 3] += u
                i[(d + 2) % 3] += v
                loop.append([16 + a[j] / 8 for a, j in zip(axes, i)])
            a, b, c, e = loop[::sign]
            faces.extend([a + b + c, a + c + e])
    with path.open("wb") as f:
        f.write(bytes(80) + struct.pack("<I", len(faces)))
        for face in faces:
            f.write(struct.pack("<12fH", 0, 0, 0, *face, 0))


def prepare(w, pre, case):
    multiple = case.startswith("pair")
    example = ROOT / "Examples" / ("Assembly" if multiple else "FixedSTL")
    w.mkdir()
    config = (example / "preprocess.inputs").read_text().replace("0.02 0 0", "0 0 0")
    if multiple:
        config = config.replace("body.lower.translation = 0 -1.5 0", "")
        write_stl(w / "lower.stl", [-0.875, 0.125])
        write_stl(w / "upper.stl", [5.875 if case == "pair" else 1.875, 7.875])
    else:
        shutil.copy(example / "layout.txt", w)
        xs = {
            "thin": [-0.875, 0.125],
            "thick": [-4.875, 0.125],
            "gap": [-0.875, 0.125, 1.875, 5.875],
            "slot": [-0.875, 0.125, 3.875, 5.875],
        }
        write_stl(w / "body.stl", xs[case], case in ("gap", "slot"))
    (w / "prep.inputs").write_text(config)
    return subprocess.run(
        [pre, "--config", "prep.inputs"],
        cwd=w,
        env=dict(os.environ, OMP_NUM_THREADS="2"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def launch(w, solver, case, mode, *, check=False, ranks=1, reason=None):
    dest = w / f"m{mode}_p{ranks}_check{int(check)}"
    dest.mkdir()
    (dest / "package").symlink_to(w / "package")
    text = """package.directory = package
fluid.kinematic_viscosity = 0.02
run.max_steps = 1
surface_sampling.output = fwh
surface_sampling.interval_steps = 1
surface_sampling.wall.type = solid
"""
    if case == "pair":
        text += "surface_sampling.wall.body = lower\nsurface_sampling.other.type = solid\nsurface_sampling.other.body = upper\n"
    (dest / "run.inputs").write_text(text)
    cmd = [solver, "--check-config" if check else "--config", "run.inputs"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[:ranks]
    require(len(set(devices)) == ranks and all(devices), "distinct GPU ids required")
    if ranks > 1:
        cmd = [
            "mpirun",
            "--bind-to",
            "none",
            "-np",
            str(ranks),
            sys.executable,
            CORE["RANK_WRAPPER"],
            *cmd,
        ]
    visible = ",".join(devices)
    p = subprocess.run(
        cmd,
        cwd=dest,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES=visible,
            LBM_GPU_MAP=visible,
            FWH_R0_MODE=str(mode),
        ),
    )
    if p.returncode:
        if reason:
            for token in (
                reason,
                "wall body=fixed_body level=3 box=",
                "subcell=",
                "cell=(",
            ):
                require(token in p.stdout, p.stdout[-2500:])
        require(
            "Surfel centroid reconstruction failed" in p.stdout
            and not list(dest.glob("fwh.*")),
            p.stdout[-2500:],
        )
        return None
    if check:
        require(
            "CONFIG_OK solve" in p.stdout and not list(dest.glob("fwh.*")),
            p.stdout[-1800:],
        )
        return True
    [frame] = read_frames(dest / "fwh.xdmf")
    require(
        frame.integrity in ("P4_ROWS_1", "P4_ROWS_2") and frame.step == 1,
        "unexpected frame",
    )
    require(
        set(frame.fields) == ({"wall", "other"} if case == "pair" else {"wall"}),
        "surface set",
    )
    if case == "pair":
        for name, body in (("wall", "lower"), ("other", "upper")):
            require(frame.surfaces[name]["attributes"]["body_id"] == body, body)
        require(
            np.min(frame.surfaces["other"]["geometry"]["centroid"][:, 0]) > 16.6,
            "body association",
        )
    return frame


def leakage(frame, case, reverse=False):
    geo = frame.surfaces["wall"]["geometry"]
    c = (geo["centroid"] - 16) * 8
    d = frame.fields["wall"]
    face = -0.875 if reverse else 0.125
    sel = (np.abs(c[:, 0] - face) < 1e-9) & (np.abs(c[:, 1:]) < 1).all(axis=1)
    require(
        sel.sum() == 64,
        f"{case} expected 64 central facets got {sel.sum()}, x={np.unique(c[:, 0])[:12]}",
    )
    np.testing.assert_allclose(geo["normal"][sel, 0], -1 if reverse else 1, atol=1e-12)
    velocity = d["velocity"][sel, 0]
    pressure = d["pressure_fluctuation"][sel]
    np.testing.assert_allclose(velocity / 0.03, pressure / 0.001, rtol=0, atol=2e-12)
    np.testing.assert_array_equal(pressure, (d["density"][sel] - 1) / 3)
    # Independent QR/SVD fit of unit jumps on analytically complete cell columns.
    # Only central facets are used, away from every edge of the plate.
    columns = [-3, -2, 1] if reverse else ([1, 2] if case == "thick" else [-2, 1, 2])
    ref = []
    for pos in c[sel]:
        y, z = np.floor(pos[1:]).astype(int)
        points = (
            np.array(list(product(columns, range(y - 2, y + 3), range(z - 2, z + 3))))
            + 0.5
        )
        delta = points - pos
        scale = (1 + (delta**2).sum(axis=1)) ** -0.5
        mat = np.column_stack([np.ones(len(points)), delta])
        rhs = points[:, 0] > 0 if reverse else points[:, 0] < 0
        ref.append(np.linalg.lstsq(mat * scale[:, None], rhs * scale, rcond=None)[0][0])
    return velocity / 0.03, np.array(ref)


def check_slot_floor(frame):
    # A +y ray from the floor to x=-1.5 has positive normal projection,
    # but hits the left plate first. Half-space filtering alone would leak.
    geo = frame.surfaces["wall"]["geometry"]
    x, y, z = (8 * (geo["centroid"] - 16)).T
    sel = (abs(y + 3.875) < 1e-9) & (x > 0.2) & (x < 1) & (abs(z) < 1)
    require(sel.sum() == 24, "missing U-slot floor facets")
    np.testing.assert_allclose(geo["normal"][sel, 1], 1, atol=1e-12)
    data = frame.fields["wall"]
    return max(
        float(np.max(abs(data["velocity"][sel, 0] / 0.03))),
        float(np.max(abs(data["pressure_fluctuation"][sel] / 0.001))),
    )


def exercise(w, case, solver, dual, legacy):
    if case == "gap":
        reason = None if legacy else "insufficient visible affine support count="
        checked = launch(
            w,
            solver,
            case,
            0,
            check=True,
            reason=reason,
            ranks=2 if dual and not legacy else 1,
        )
        failed = launch(w, solver, case, 0, reason=reason) is None
        require(failed, "unresolved gap was published")
        return dict(preflight_accepted=bool(checked), runtime_rejected=failed)
    baseline = launch(w, solver, case, 1)
    require(baseline is not None, case)
    require(
        baseline.integrity == ("P4_ROWS_1" if legacy else "P4_ROWS_2"),
        "unexpected archive version",
    )
    measured, ref = leakage(baseline, case)
    result = dict(
        facets=len(baseline.fields["wall"]["density"]),
        affected=int(np.count_nonzero(abs(measured) > 1e-12)),
        peak=float(max(abs(measured))),
        predicted=float(max(abs(ref))),
        fit_delta=float(max(abs(ref - measured))),
    )
    if case == "slot" and not legacy:
        result["floor_peak"] = check_slot_floor(baseline)
        require(result["floor_peak"] < 1e-12, "U-slot floor occlusion")
        if dual:
            other = launch(w, solver, case, 1, ranks=2)
            require(
                check_slot_floor(other) == result["floor_peak"],
                "partition-dependent occlusion",
            )
            for k, v in baseline.fields["wall"].items():
                np.testing.assert_array_equal(v, other.fields["wall"][k])
    if case == "thick":
        require(result["peak"] < 1e-12, "thick control")
    if case == "thin":
        clean = launch(w, solver, case, 3)
        require(max(abs(leakage(clean, case)[0])) < 1e-12, "rest control")
        rev, ref_rev = leakage(launch(w, solver, case, 2), case, True)
        result.update(
            reverse_affected=int(np.count_nonzero(abs(rev) > 1e-12)),
            reverse_peak=float(max(abs(rev))),
            reverse_delta=float(max(abs(ref_rev - rev))),
        )
        nan = launch(
            w,
            solver,
            case,
            4,
            reason=None if legacy else "invalid fluid support (129,128,128) step=",
            ranks=2 if dual and not legacy else 1,
        )
        result["nan_published"] = nan is not None
        require(launch(w, solver, case, 5) is None, "rank deficient stencil accepted")
        result["coplanar_rejected"] = True
        if dual:
            second = launch(w, solver, case, 1, ranks=2)
            for group, other in [
                (baseline.fields, second.fields),
                (baseline.surfaces, second.surfaces),
            ]:
                a, b = group["wall"], other["wall"]
                if "geometry" in a:
                    a, b = a["geometry"], b["geometry"]
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k])
            result["two_rank_equal"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", type=Path, required=True)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--expect-known-defects", action="store_true")
    args = parser.parse_args()
    exe = args.solver.resolve(strict=True)
    require(exe.name == "exaflow_p4_r0_test", "use isolated fixture build")
    report = {}
    for case in ("thin", "thick", "slot", "gap", "pair", "pair_close"):
        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder) / case
            p = prepare(w, args.preprocess.resolve(strict=True), case)
            if case == "pair_close":
                require(
                    p.returncode
                    and "Overlapping finest-level transport supports" in p.stdout
                    and not (w / "package/Complete").exists(),
                    p.stdout[-1400:],
                )
                report[case] = {"overlap_rejected": True}
            else:
                require(p.returncode == 0, p.stdout[-1400:])
                report[case] = exercise(
                    w, case, exe, args.dual, args.expect_known_defects
                )
            print(case, json.dumps(report[case], sort_keys=True), flush=True)
    thin = report["thin"]
    if args.expect_known_defects:
        for k in ("thin", "slot", "pair"):
            require(
                report[k]["affected"] == 64
                and report[k]["peak"] > 0.01
                and report[k]["fit_delta"] < 1e-11,
                k,
            )
        require(
            thin["reverse_affected"] == 64
            and thin["reverse_peak"] > 0.01
            and thin["reverse_delta"] < 1e-11
            and thin["nan_published"]
            and report["gap"]["preflight_accepted"],
            "defect baseline changed",
        )
        print("REPRODUCED known P4-R0 defects (not release acceptance)")
    else:
        require(
            all(report[k]["peak"] < 1e-12 for k in ("thin", "slot", "pair"))
            and thin["reverse_peak"] < 1e-12
            and not thin["nan_published"]
            and not report["gap"]["preflight_accepted"],
            "P4 defects remain",
        )
        print("PASS isolation")


if __name__ == "__main__":
    main()
