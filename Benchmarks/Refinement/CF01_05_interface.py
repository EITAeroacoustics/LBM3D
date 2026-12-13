"""Run the fixed-interface diagnostics without changing the production solver."""

import argparse
import cmath
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

WRAPPER = Path(__file__).resolve().parents[1] / "TGV3D/rank_gpu.py"
TIMES = (0, 4, 8, 40)
MODES = {(96, 1): "coarse", (96, 2): "coupled", (192, 1): "fine"}
RATE = 0.0005
NU = 0.06


def records(path, prefix, size):
    for line in path.read_text().splitlines():
        if not line.startswith(prefix + " "):
            continue
        row = list(map(float, line.split()[1:]))
        if len(row) != size or not all(map(math.isfinite, row)):
            raise ValueError(f"Malformed diagnostic in {path}: {line}")
        yield row


def vortex(path):
    fields = {}
    for row in records(path, "CF_TGV", 14):
        base, depth, offset, time = row[:4]
        key = (base, depth, offset, time)
        if key in fields:
            raise ValueError(f"Duplicate vortex sample: {key}")
        fields[key] = dict(
            rms=row[4],
            mass_offset=row[5],
            bands=row[6:9],
            faces=row[9:12],
            shell_change=row[12],
            remote_change=row[13],
        )
    layouts = [(16, d, 0) for d in range(1, 5)]
    layouts += [(16, d, x) for x in (-8, 8) for d in (2, 4)]
    layouts += [(n, d, 0) for n in (32, 64) for d in (1, 2)]
    if set(fields) != {(*layout, t) for layout in layouts for t in TIMES}:
        raise ValueError("Incomplete CF01–03 matrix")
    results = []
    for n, d, shift in layouts:
        for t in TIMES:
            row = fields[n, d, shift, t]
            control = fields[n, 1, 0, t]
            if abs(row["mass_offset"] - fields[n, d, shift, 0]["mass_offset"]) > 1e-8:
                raise ValueError("Composite mass drift exceeded 1e-8")
            if n == 16 and t == 4 and row["remote_change"] != 0:
                raise ValueError("First-step change outside the one-cell shell")
            index = 1 + shift // 8
            results.append(
                dict(
                    base=n,
                    levels=d,
                    shift=shift,
                    time=t,
                    **row,
                    ratio=row["rms"] / control["rms"],
                    # One 4-unit-wide shell on the uniform 128³ comparison mesh.
                    band_squared_error_share=(72**3 - 56**3)
                    / 128**3
                    * (row["bands"][index] / row["rms"]) ** 2,
                    interface_ratio=row["bands"][index] / control["bands"][index],
                    face_ratios=[
                        value / ref
                        for value, ref in zip(row["faces"], control["faces"])
                    ],
                )
            )
    return results


def line_data(path):
    data = {}
    for row in records(path, "CF_LINE", 11):
        flow, direction, speed, n, depth, t, i = row[:7]
        key = (flow, direction, speed, MODES[n, depth], t, i)
        if key in data or row[7] <= 0:
            raise ValueError(f"Invalid probe record {key}")
        data[key] = tuple(row[7:])
    flows = [(1, 0, 0), (1, 0, 0.04), (3, 0, 0.04), (2, 1, 0), (2, -1, 0)]
    if set(data) != {
        (*flow, mode, t, i)
        for flow in flows
        for mode in MODES.values()
        for t in range(35)
        for i in range(32, 48)
    }:
        raise ValueError(f"Incomplete CF04–05 matrix in {path}")
    return data


def shear(data):
    uniform_error = max(
        max(abs(rho - 1), abs(ux - 0.04), abs(uy), abs(stress))
        for (flow, *_), (rho, ux, uy, stress) in data.items()
        if flow == 3
    )
    if uniform_error > 1e-7:
        raise ValueError(f"Uniform control drift: {uniform_error}")
    result = {"uniform_error": uniform_error, "runs": []}
    for speed in (0, 0.04):
        for mode in MODES.values():

            def sample(t, i):
                return data[1, 0, speed, mode, t, i]

            rows = []
            for t in range(20, 35):
                left, right = sample(t, 39), sample(t, 40)
                rows.append(
                    (
                        (right[2] - left[2]) / RATE - 1,
                        left[3] / (NU * RATE),
                        right[3] / (NU * RATE),
                        (right[3] - left[3]) / (NU * RATE),
                    )
                )
            mean = [statistics.mean(col) for col in zip(*rows)]
            result["runs"].append(
                dict(
                    speed=speed,
                    mode=mode,
                    gradient_bias=mean[0],
                    stress_left=mean[1],
                    stress_right=mean[2],
                    stress_jump=mean[3],
                    stress_profile_x36_5_to_43_5=[
                        statistics.mean(
                            sample(t, i)[3] / (NU * RATE) for t in range(20, 35)
                        )
                        for i in range(36, 44)
                    ],
                    max_abs_stress_jump=max(abs(r[3]) for r in rows),
                    max_velocity_error=max(
                        abs(sample(t, i)[2] - RATE * (i + 0.5 - 40 - speed * t))
                        for i in range(36, 44)
                        for t in range(20, 35)
                    ),
                    max_density_error=max(
                        abs(sample(t, i)[0] - 1)
                        for i in range(36, 44)
                        for t in range(20, 35)
                    ),
                )
            )
    return result


def acoustic(data, direction):
    source, dest = ("coarse", "fine") if direction == 1 else ("fine", "coarse")
    upstream, downstream = (35, 44) if direction == 1 else (44, 35)
    window = range(12, 35)

    def characteristic(mode, i, t, sign):
        rho, ux, _, _ = data[2, direction, 0, mode, t, i]
        return (rho - 1 + sign * direction * math.sqrt(3) * ux) / 2

    def signal(mode):
        return [characteristic(mode, downstream, t, 1) for t in window]

    def spectrum(values):
        return sum(
            value * cmath.exp(-2j * math.pi * t / 24)
            for t, value in zip(window, values)
        )

    def center(values):
        return sum(t * v * v for t, v in zip(window, values)) / sum(
            v * v for v in values
        )

    incoming = max(characteristic(source, upstream, t, 1) for t in range(13))
    reflected = [
        characteristic("coupled", upstream, t, -1)
        - characteristic(source, upstream, t, -1)
        for t in window
    ]
    transmitted = signal("coupled")
    if incoming <= 0 or max(transmitted) <= 0:
        raise ValueError("Missing transmitted or incident pulse")
    result = dict(
        direction=direction,
        incident=incoming,
        reflection_peak=max(map(abs, reflected)) / incoming,
        transmission_peak=max(transmitted) / incoming,
        peak_time=window[transmitted.index(max(transmitted))],
        tail_fraction=abs(transmitted[-1]) / max(transmitted),
    )
    for mode in (source, dest):
        ref = signal(mode)
        result[mode] = dict(
            peak_ratio=max(transmitted) / max(ref),
            centroid_delay=center(transmitted) - center(ref),
            phase_degrees=math.degrees(
                cmath.phase(spectrum(transmitted) / spectrum(ref))
            ),
        )
    return result


def gpu_map_for_ranks(mapping, count):
    # rank_gpu.py uses the first count entries, irrespective of extra devices.
    devices = [item.strip() for item in mapping.split(",")[:count]]
    if not all(devices) or len(set(devices)) != count:
        raise ValueError("LBM_GPU_MAP needs one distinct GPU per active rank.")
    return ",".join(devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--binary",
        type=Path,
        help="Run fresh simulations. Omit to analyze existing logs.",
    )
    parser.add_argument(
        "--ranks", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4]
    )
    args = parser.parse_args()
    root = args.output.resolve()
    ranks = sorted(set(args.ranks))
    if 1 not in ranks:
        parser.error("Include rank count 1 for the reference.")
    if args.binary:
        env = os.environ.copy()
        try:
            devices = gpu_map_for_ranks(env.get("LBM_GPU_MAP", "0,1,2,3"), max(ranks))
        except ValueError as error:
            parser.error(str(error))
        env["LBM_GPU_MAP"] = devices
        binary = args.binary.resolve(strict=True)
        root.mkdir(parents=True, exist_ok=False)
        metadata = dict(
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            gpu_map=devices,
            ranks=ranks,
        )
        (root / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for study, count in [("vortex", 1)] + [("line", n) for n in ranks]:
            command = [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(count),
                sys.executable,
                "-B",
                str(WRAPPER),
                str(binary),
                f"test.study={study}",
                "amrex.the_arena_init_size=0",
            ]
            with (root / f"{study}{count}.log").open("w") as log:
                subprocess.run(
                    command,
                    env=env,
                    cwd=root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
    tgv = vortex(root / "vortex1.log")
    data = line_data(root / "line1.log")
    for count in ranks[1:]:
        if line_data(root / f"line{count}.log") != data:
            raise ValueError(f"Probe mismatch for {count} ranks")
    report = dict(
        line_ranks=ranks,
        probes_per_run=len(data),
        cf01_03=tgv,
        cf04=shear(data),
        cf05=[acoustic(data, direction) for direction in (1, -1)],
    )
    (root / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(root / "result.json")


if __name__ == "__main__":
    main()
