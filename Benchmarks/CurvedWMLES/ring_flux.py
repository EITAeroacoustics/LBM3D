"""Audit time-integrated axial traction on the matched sphere grids."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from report import audit

# Same order as RingImpulseProbe::Metric. All inputs are impulses or
# area times fine dt. Rest is the discrete isotropic flux at unit density.
FIELDS = (
    "area raw rest isotropic isotropic_normal surface excess_normal "
    "shear target full_area full_error reversed_area return_normal normal static"
).split()
DYNAMIC = 0.5 * 0.1**2
REFERENCE = DYNAMIC * np.pi * 36


def records(path):
    def lines(prefix):
        return [
            dict(p.split("=", 1) for p in s.split()[1:])
            for s in text
            if s.startswith(prefix + " ")
        ]

    text = path.read_text().splitlines()
    checks = lines("RING_CHECK")
    rings = lines("RING_IMPULSE")
    if not checks or len(rings) != 18 * len(checks):
        raise ValueError("Incomplete angular coverage")
    for i, r in enumerate(rings):
        if r["step"] != checks[i // 18]["step"] or int(r["bin"]) != i % 18:
            raise ValueError("Unexpected ring or step")
    values = np.array([list(map(float, r["data"].split(","))) for r in rings])
    if values.shape != (len(rings), len(FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Invalid ring impulse output")
    values = values.reshape(len(checks), 18, len(FIELDS))
    area = float(lines("WALL_RETURN")[0]["eb_area"])
    dt = np.array([float(r["dt"]) for r in checks])
    impulses = np.array([float(r["impulse"]) for r in checks])
    if not np.allclose(values[:, :, 0].sum(axis=1) / dt, area, rtol=1.0e-9, atol=0):
        raise ValueError("Wall area counted incorrectly")
    if not np.allclose(
        values[:, :, 1].sum(axis=1) / dt, impulses / dt, atol=1.0e-10, rtol=0
    ):
        raise ValueError("Arrival impulse differs from source integral")
    return checks, values, dt


def summarize(values, dt, angles=False):
    a = dict(zip(FIELDS, values.sum(axis=0).T, strict=True))
    area = a["area"]
    if np.any(area <= 0):
        raise ValueError("Empty ring")
    axial = {}
    for key in (
        "raw",
        "rest",
        "isotropic",
        "isotropic_normal",
        "surface",
        "excess_normal",
        "shear",
        "target",
        "full_error",
        "return_normal",
    ):
        axial[key] = a[key] / (REFERENCE * dt)
    axial["normal"] = axial["isotropic_normal"] + axial["excess_normal"]
    axial["oblique"] = axial["isotropic"] - axial["isotropic_normal"]
    axial["tangent"] = axial["oblique"] + axial["shear"]
    error = axial["raw"] - axial["rest"] - axial["normal"] - axial["tangent"]
    if abs(error).max() > 1e-10:
        raise ValueError("Unaccounted portion of axial load")
    out = {
        "cd": {k: float(v.sum()) for k, v in axial.items()},
        "full_fraction": float(a["full_area"].sum() / area.sum()),
        "reversed_fraction": float(a["reversed_area"].sum() / area.sum()),
    }
    if angles:
        out["rings"] = {
            "area": (area / dt).tolist(),
            "cp_normal": (a["normal"] / (DYNAMIC * area)).tolist(),
            "cp_static": (a["static"] / (DYNAMIC * area)).tolist(),
            "full_fraction": (a["full_area"] / area).tolist(),
            "target_reversed_fraction": (a["reversed_area"] / area).tolist(),
            "shear_x_over_dynamic": (a["shear"] / (DYNAMIC * area)).tolist(),
            "target_x_over_dynamic": (a["target"] / (DYNAMIC * area)).tolist(),
            "cd": {k: v.tolist() for k, v in axial.items()},
        }
    return out


def trace(path):
    return [
        s
        for s in path.read_bytes().splitlines()
        if s.startswith(
            (b"WALL_STATE ", b"REFINED_SURFEL_LOAD ", b"REFINED_SURFEL_LEDGER ")
        )
    ]


def analyze(d, height):
    stride = d * 25 // 8
    suffix = f"-h{height}" if height != 1 else ""
    log = Path(f"flux-rings-d{d}{suffix}/trace.log")
    (sampling,) = [
        s for s in log.read_text().splitlines() if s.startswith("WALL_SAMPLING ")
    ]
    sampling = dict(p.split("=", 1) for p in sampling.split()[1:])
    if float(sampling["target"]) != height:
        raise ValueError("Unexpected sampling height")
    before = Path(f"restsolid-d{d}/trace.log")
    gate = audit(log, 0.1, 10 * stride)
    signature = trace(log)
    if height == 1 and signature != trace(before):
        raise ValueError("Observer changed load, state or ledger")
    checks, values, dt = records(log)
    if [int(c["step"]) for c in checks] != list(
        range(stride, 10 * stride + 1, stride)
    ) or not np.allclose(dt, 300.0, atol=1e-12, rtol=0):
        raise ValueError("Mismatched time windows")
    second = summarize(values[5:], dt[5:].sum(), True)
    if abs(second["cd"]["raw"] - gate["cd_second_half"]) > 1e-10:
        raise ValueError("Different averaging windows")
    return dict(
        diameter=d,
        audit=gate,
        sampling=sampling,
        compared_with_uninstrumented=height == 1,
        state_load_ledger_lines=len(signature),
        state_load_ledger_sha256=hashlib.sha256(b"\n".join(signature)).hexdigest(),
        max_force_delta=max(
            abs(float(c["delta"]) / t) for c, t in zip(checks, dt, strict=True)
        ),
        low_angle_deg=list(range(0, 180, 10)),
        second_half=second,
        windows=[
            dict(end=2.5 * (i + 1), **summarize(values[i : i + 1], t))
            for i, t in enumerate(dt)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diameter", type=int, choices=[48, 72, 96])
    parser.add_argument("--height", type=float, choices=[0.5, 1.0, 1.5], default=1.0)
    args = parser.parse_args()
    result = analyze(args.diameter, args.height)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["audit"]["state_and_ledger_pass"]:
        raise SystemExit(1)
