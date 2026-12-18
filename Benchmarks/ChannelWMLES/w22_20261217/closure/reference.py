"""Sensitivity to published reference uncertainty. Run from w22v."""

import json
from pathlib import Path
import numpy as np


def rms(a):
    return np.sqrt(np.mean(a**2))


def audit(group):
    high = group != "h48"
    if high:
        half, layer, bulk, label = 35, 4, 125000 / 5185.897, "lm"
        mean, stress, sigma, covariance_sigma = [
            np.loadtxt(path, comments="%")
            for path in (
                "../v32/mean_prof.dat",
                "../v32/vel_fluc.dat",
                "mean_stdev.dat",
                "vel_fluc_stdev.dat",
            )
        ]
        for data in (stress, sigma, covariance_sigma):
            np.testing.assert_allclose(mean[:, :2], data[:, :2], atol=1e-10, rtol=0)
            assert len(data) == 768 and np.isfinite(data).all()
        assert (sigma >= 0).all() and (covariance_sigma >= 0).all()
    else:
        half, layer, bulk, label = 48, 7, 18.65393, "mkm"
        mean = np.loadtxt("../v31/chan590.means")
    y = mean[:, 0]
    assert y[0] == 0 and np.all(np.diff(y) > 0)
    target = (np.arange(layer - 1, half // 2) + 0.5) / half

    def integral(values):
        return np.trapz(np.append(values, values[-1]), np.append(y, 1.0))

    def mapped(values):
        return np.interp(target, y, values)

    profile = json.loads(Path("../w22/profiles.json").read_text())[group]
    rows = profile["low"][layer - 1 : half // 2]
    np.testing.assert_allclose(
        mapped(mean[:, 2]), [r[label + "_u_plus"] for r in rows], rtol=0, atol=1e-10
    )
    stress_gap = rms(np.array([r[label + "_total_plus"] for r in rows]) - (1 - target))
    # Repeat interpolation with every second DNS point, retaining endpoints.
    alternate = np.unique(np.r_[np.arange(0, len(y), 2), len(y) - 1])
    interp_gap = (
        rms(mapped(mean[:, 2]) - np.interp(target, y[alternate], mean[alternate, 2]))
        / bulk
    )
    bulk_gap = abs(integral(mean[:, 2]) / bulk - 1)
    result = dict(
        bulk_check_pp=100 * bulk_gap,
        velocity_mapping_pp=100 * interp_gap,
        stress_identity_pp=100 * stress_gap,
    )
    if high:
        # Linear interpolation with nonnegative weights. Sum standard deviations
        # to avoid assuming independence across points or shear components.
        bulk_sd = integral(sigma[:, 2]) / bulk
        speed_sd = rms(mapped(sigma[:, 2])) / bulk
        shear_sd = rms(mapped(sigma[:, 3] + covariance_sigma[:, 5]))
        result["sd_pp"] = dict(
            bulk=100 * bulk_sd, speed=100 * speed_sd, shear=100 * shear_sd
        )

    def remaining(multiplier):
        b = bulk_gap
        u = interp_gap
        s = stress_gap
        if high:
            b += multiplier * bulk_sd
            u += multiplier * speed_sd
            s += multiplier * shear_sd
        assert b < 1
        margins = {}
        for key, margin in profile["margin_pp"].items():
            limit = 0.05 if key == "bulk" or key.endswith("_u") else 0.10
            current = limit - margin / 100
            if key == "bulk":
                bound = (current + b) / (1 - b)
            elif key.endswith("cf"):
                bound = (1 + current) * (1 + b) ** 2 - 1
            elif key.endswith("_u"):
                bound = (current + u) / (1 - b)
            else:
                bound = current + s
            margins[key] = 100 * (limit - bound)
        return margins

    result["internal_only_pp"] = remaining(0)
    if high:
        result["sensitivity_1_96_pp"] = remaining(1.96)
        result["sensitivity_sqrt20_pp"] = remaining(np.sqrt(20))
    return result


if __name__ == "__main__":
    output = {g: audit(g) for g in ("h48", "long", "reverse")}
    Path("reference.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
