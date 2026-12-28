"""Compare single-rank backend_probe.cpp runs, with an independent BGK reference."""

import argparse
import json
import math
from pathlib import Path
import statistics
import struct
import sys


# Stencil order is part of the D3Q19 file and AA contract.
DIRECTIONS = [(0, 0, 0)]
for a, b in ((0, None), (1, None), (2, None), (0, 1), (0, 2), (1, 2)):
    for sign in [0] if b is None else [1, -1]:
        for polarity in (1, -1):
            vector = [0, 0, 0]
            vector[a] = polarity
            if b is not None:
                vector[b] = sign * polarity
            DIRECTIONS.append(tuple(vector))
WEIGHTS = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12
# Absolute roundoff allowance for 19-term sums, u, cubic equilibrium and BGK
# at rho near one. This bound applies only to the FP64 single-cell probe.
ROUND_OFF = 64 * sys.float_info.epsilon


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def moments(values):
    return (math.fsum(values), *(dot(values, axis) for axis in zip(*DIRECTIONS)))


def reference(forced, pattern):
    incoming = [
        w + (((7 * q + pattern * 3) % 23 - 11) * 2**-16 if pattern else 0)
        for q, w in enumerate(WEIGHTS)
    ]
    rho, *momentum = moments(incoming)
    force = (2**-16, -(2**-17), 2**-18) if forced else (0, 0, 0)
    u = [(m + f / 2) / rho for m, f in zip(momentum, force)]
    target = (rho, *(m + f for m, f in zip(momentum, force)))
    result = []
    for c, w, f in zip(DIRECTIONS, WEIGHTS, incoming):
        cu = dot(c, u)
        eq = rho * w * ((1 + 3 * cu) * (1 - 1.5 * dot(u, u)) + 4.5 * cu**2 * (1 + cu))
        source = w * (3 * (dot(c, force) - dot(u, force)) + 9 * cu * dot(c, force))
        result.append((4 * eq - f + source) / 3)
    return result, target


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path, backend):
    samples = {}
    timing = {(forced, fixed): [] for forced in range(2) for fixed in range(2)}
    tags = []
    for line in path.read_text().splitlines():
        if line.startswith("BACKEND "):
            tags.append(line)
        elif line.startswith("TIME "):
            _, forced, fixed, seconds = line.split()
            duration = float(seconds)
            require(math.isfinite(duration) and duration > 0, line)
            timing[int(forced), int(fixed)].append(duration)
        elif line.startswith("VALUE "):
            _, forced, pattern, q, value, bits = line.split()
            key = int(forced), int(pattern), int(q)
            x = float(value)
            require(key not in samples and math.isfinite(x) and x > 0, line)
            packed = struct.pack("!f", x - WEIGHTS[key[2]])
            require(int.from_bytes(packed, "big") == int(bits), line)
            samples[key] = x, int(bits)
    require(tags == [f"BACKEND {backend}"], (path, tags))
    require(len(samples) == 646 and all(len(t) == 2 for t in timing.values()), path)
    population_error = moment_error = 0.0
    for forced in range(2):
        for pattern in range(17):
            values = [samples[forced, pattern, q][0] for q in range(19)]
            expected, target = reference(forced, pattern)
            population_error = max(population_error, max_abs(values, expected))
            moment_error = max(moment_error, max_abs(moments(values), target))
    require(
        max(population_error, moment_error) <= ROUND_OFF,
        (path, population_error, moment_error),
    )
    metrics = {
        "max_population_error": population_error,
        "max_moment_error": moment_error,
        "median_us": {
            f"force{f}_{'fixed' if g else 'default'}": statistics.median(t) * 1e6
            for (f, g), t in timing.items()
        },
    }
    return samples, metrics


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def compare(cpu, gpu):
    a, cpu_metrics = read(cpu, "CPU")
    b, gpu_metrics = read(gpu, "CUDA")
    delta = max(abs(v[0] - b[k][0]) for k, v in a.items())
    encoded = sum(v[1] != b[k][1] for k, v in a.items())
    require(delta <= ROUND_OFF, delta)
    return {
        "cpu": cpu_metrics,
        "cuda": gpu_metrics,
        "max_fp64_difference": delta,
        "fp32_bit_differences": encoded,
        "samples": len(a),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_log", type=Path)
    parser.add_argument("gpu_log", type=Path)
    args = parser.parse_args()
    report = compare(args.cpu_log, args.gpu_log)
    print(json.dumps(report, indent=2))
    require(not report["fp32_bit_differences"], "CPU/CUDA FP32 encodings differ")
