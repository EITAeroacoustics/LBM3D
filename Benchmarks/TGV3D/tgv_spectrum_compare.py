"""Compare common full TGV shells across grids. Neither grid is a DNS reference."""

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import T07_dns_re1600 as dns
else:
    import T07_dns_re1600 as dns


def validate(report, n):
    template = (dns.HERE / "inputs_dns_re1600_128").read_bytes()
    inputs = template.replace(b"128 128 128", f"{n} {n} {n}".encode())
    dt = 2 * math.pi * dns.U0 / n
    if n not in (128, 192, 256):
        raise ValueError("Unexpected V2 resolution")
    expected_steps = math.ceil(10 / dt)
    stride = n * 25 // 128
    samples = 2 + (expected_steps - 1) // stride
    if (
        hashlib.sha256(template).hexdigest() != dns.INPUT_SHA256[128]
        or report["input"] != hashlib.sha256(inputs).hexdigest()
        or report["grid"] != n
        or report["cs"] != 0.1
        or report["reference"] != dns.DNS_SHA256
        or report["interval"] != round(1 / dt)
        or set(report["runs"]) != {"laminar", "smagorinsky"}
    ):
        raise ValueError("Incompatible fixture")
    for run in report["runs"].values():
        scalar = run["scalars"]
        if (
            scalar["grid"] != n
            or scalar["steps"] != expected_steps
            or scalar["samples"] != samples
            or scalar["nonfinite"]
            or not scalar["minimum_population"] > 0
            or set(run["spectra"]) != {"0", "5", "9", "10"}
        ):
            raise ValueError("Incomplete or invalid trajectory")
        for key, frame in run["spectra"].items():
            step = scalar["steps"] if key == "10" else int(key) * report["interval"]
            shells = frame["shells"]
            if (
                step != frame["step"]
                or not math.isclose(frame["t"], step * dt, abs_tol=1e-10)
                or abs(frame["t"] - int(key)) > 0.01
                or len(shells) != round(math.sqrt(3) * n / 2) + 1
                or not all(math.isfinite(x) and x >= 0 for x in shells)
                or not math.isclose(sum(shells), frame["physical"], rel_tol=1e-11)
                or not 0 <= frame["parseval"] <= 1e-11
                or (key == "0" and abs(shells[2] - 0.125) > 1e-7)
            ):
                raise ValueError("Invalid spectrum")


def compare(coarse, fine):
    for key in ("solver", "preprocess"):
        if coarse[key] != fine[key]:
            raise ValueError("Different builds")
    validate(coarse, 128)
    validate(fine, 256)
    result = {}
    for model, run in coarse["runs"].items():
        result[model] = {}
        for key in ("5", "9", "10"):
            a = run["spectra"][key]
            b = fine["runs"][model]["spectra"][key]
            x, y = a["shells"], b["shells"]
            if abs(a["t"] - b["t"]) > 0.01 or sum(y[1:64]) <= 0:
                raise ValueError("Incompatible samples")
            result[model][key] = dict(
                t128=a["t"],
                t256=b["t"],
                relative_l1=sum(abs(x[k] - y[k]) for k in range(1, 64)) / sum(y[1:64]),
                bands_128_256={
                    f"{lo}-{hi}": [sum(s[lo : hi + 1]) for s in (x, y)]
                    for lo, hi in ((1, 8), (9, 32), (33, 63))
                },
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    reports = [json.loads((directory / f"tgv{n}.json").read_text()) for n in (128, 256)]
    print(json.dumps(compare(*reports), indent=2, allow_nan=False))
