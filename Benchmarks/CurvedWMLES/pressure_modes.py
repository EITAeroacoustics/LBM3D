"""Check agreement of two traction estimates without using either as truth."""

import argparse
import json
from pathlib import Path
import numpy as np


def compare(window):
    rings = window["rings"]
    area = np.array(rings["area"])
    normal, static = (np.array(rings["cp_" + k]) for k in ("normal", "static"))
    if (
        area.shape != (18,)
        or (area <= 0).any()
        or not np.isfinite(area + normal + static).all()
    ):
        raise ValueError("Expected 18 finite rings")
    # Form even and odd parts of the pressure difference under reflection
    # about the equator. Give the two members the same mean of their areas.
    err = static - normal
    w = (area + area[::-1]) / 2

    def rms(v):
        return np.sqrt(np.average(v * v, weights=w))

    even = (err + err[::-1]) / 2
    odd = (err - err[::-1]) / 2
    np.testing.assert_allclose(
        rms(err) ** 2, rms(even) ** 2 + rms(odd) ** 2, rtol=1e-12, atol=1e-15
    )
    # For the actual axial force, use time-integrated EB2 area vectors
    # and projected momentum from the observer, never bin-center cosines.
    cd = rings["cd"]
    delta = np.array(cd["surface"]) - np.array(cd["normal"])
    np.testing.assert_allclose(
        delta.sum(),
        window["cd"]["surface"] - window["cd"]["normal"],
        rtol=0,
        atol=1e-12,
    )
    total = np.abs(delta).sum()
    return dict(
        cp_rms=rms(err),
        cp_even_rms=rms(even),
        cp_odd_rms=rms(odd),
        delta_cd=delta.sum(),
        front=delta[:9].sum(),
        back=delta[9:].sum(),
        absolute_sum=total,
        cancellation_fraction=1 - abs(delta.sum()) / total if total else 0,
        by_ring=delta.tolist(),
        cp_difference=err.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("diameter", type=int, choices=[48, 72, 96])
    args = parser.parse_args()
    d = args.diameter
    cases = {
        "matched": (f"flux-rings-d{d}", "second_half"),
        "project": (f"project-D{d}", "flux"),
        "normal": (f"normal-D{d}", "flux"),
    }
    output = {}
    for k, (case, window) in cases.items():
        data = json.loads((args.evidence / (case + ".json")).read_text())
        if (
            not data["audit"]["state_and_ledger_pass"]
            or data["audit"]["coarse_steps"] != d * 125 // 4
        ):
            raise ValueError("Failed or shortened observation window")
        output[k] = compare(data[window])
    print(json.dumps(output, indent=2, allow_nan=False))
