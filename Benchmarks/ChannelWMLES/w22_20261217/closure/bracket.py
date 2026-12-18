"""Independent DNS sensitivity for MKM, not a confidence interval."""

from pathlib import Path
import json
import numpy as np


def read(tag, targets):
    mean, sigma = [
        np.loadtxt(f"{tag}-mean_{suffix}.dat", comments="%")
        for suffix in ("prof", "stdev")
    ]
    np.testing.assert_array_equal(mean[:, :2], sigma[:, :2])
    y = mean[:, 0]
    assert y[0] == 0 and np.all(np.diff(y) > 0) and np.all(sigma[:, 2] >= 0)
    return np.stack(
        [
            np.r_[
                np.trapz(np.append(u, u[-1]), np.append(y, 1.0)),
                np.interp(targets, y, u),
            ]
            for u in (mean[:, 2], sigma[:, 2])
        ]
    )


def compare():
    targets = (np.arange(6, 24) + 0.5) / 48
    a, b = [read(tag, targets) for tag in ("0550", "1000")]
    table = np.loadtxt("../v31/chan590.means")
    bulk = 18.65393
    base = np.r_[bulk, np.interp(targets, table[:, 0], table[:, 2])]
    data = json.loads(Path("reference.json").read_text())["h48"]
    results = {}
    for name, transform in (("linear", lambda x: x), ("log", np.log)):
        weight = (transform(587.19) - transform(543.496)) / (
            transform(1000.512) - transform(543.496)
        )
        estimate, sigma = (1 - weight) * a + weight * b
        delta = np.abs(estimate - base) / bulk
        uncertainty = delta + 1.96 * sigma / bulk
        change = uncertainty[0]
        rms = np.sqrt(np.mean(uncertainty[1:] ** 2))
        margins = {}
        for key, m in data["internal_only_pp"].items():
            if key == "bulk":
                margin = 5 - 100 * ((1 + (5 - m) / 100) / (1 - change) - 1)
            elif key.endswith("cf"):
                margin = 10 - 100 * (
                    (1 + (10 - m) / 100)
                    * (1 + change) ** 2
                    * (0.00574764 * bulk**2 / 2)
                    - 1
                )
            elif key.endswith("_u"):
                margin = 5 - (5 - m + 100 * rms) / (1 - change)
            else:
                margin = m
            margins[key] = margin
        results[name] = dict(
            weight=weight,
            bulk_gap_pp=100 * delta[0],
            speed_gap_pp=100 * np.sqrt(np.mean(delta[1:] ** 2)),
            bulk_with_sd_pp=100 * change,
            speed_with_sd_pp=100 * rms,
            margin_pp=margins,
        )
    return results


if __name__ == "__main__":
    Path("bracket.json").write_text(
        json.dumps(compare(), indent=2, allow_nan=False) + "\n"
    )
