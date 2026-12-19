"""Paired EQ3 TGV decay diagnostics. Report historical T07 criteria without retuning."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import T07_dns_re1600 as dns
    from .rank_gpu import single_gpu_env
else:
    import T07_dns_re1600 as dns
    from rank_gpu import single_gpu_env


def peak_by_offset(rows, interval, divisor):
    """Replay shifted nominal cadences without changing the T07 assessment."""
    stride = interval // divisor
    end = int(rows[-1]["step"])
    expected = sorted({1, end, *range(stride, end, stride)})
    if [row["step"] for row in rows] != expected:
        raise ValueError("missing or off-cadence TGV metric")
    offsets = []
    for offset in range(0, interval, stride):
        # Keep the mandatory first and last samples exactly once. Use T07's
        # central secant even next to a shorter first or last interval.
        points = [
            (row["time"] * dns.U0, row["mean_kinetic"] / dns.U0**2)
            for row in rows
            if row["step"] in (1, end) or row["step"] % interval == offset
        ]
        peak, time = max(
            ((a[1] - c[1]) / (c[0] - a[0]), b[0])
            for a, b, c in zip(points, points[1:], points[2:])
        )
        offsets.append(
            dict(
                step_offset=offset,
                samples=len(points),
                dissipation_peak=peak,
                dissipation_peak_time=time,
            )
        )
    return offsets


def run(args):
    env = single_gpu_env(os.environ, args.gpu)
    reference = dns.dns_table(args.dns)
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    report = {
        "solver": dns.sha256(args.solver),
        "preprocess": dns.sha256(args.preprocess),
        "reference": dns.DNS_SHA256,
        "cs": args.cs,
        "cadence_divisor": args.cadence_divisor,
        "historical_limits": dns.LIMITS,
        "runs": {},
    }
    source = dns.HERE / "inputs_dns_re1600_128"
    if dns.sha256(source) != dns.INPUT_SHA256[128]:
        raise ValueError("T07 source input changed")
    for grid in args.grids:
        interval = grid * 25 // 128
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            package = Path(tmp) / "package"
            inputs = folder / f"inputs_{grid}"
            inputs.write_text(
                source.read_text().replace("128 128 128", f"{grid} {grid} {grid}")
            )
            with (folder / f"pre_{grid}.log").open("w") as log:
                subprocess.run(
                    [
                        args.preprocess,
                        inputs,
                        "case.kind=tgv",
                        f"package.path={package}",
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            for model in ("laminar", "smagorinsky"):
                name = f"{model}_{grid}"
                path = folder / f"{name}.log"
                cmd = [
                    args.solver,
                    f"package.path={package}",
                    "physics.nu=0.000025",
                    "max_step=100000",
                    "stop_time=250",
                    f"lbm3d.metrics_interval={interval // args.cadence_divisor}",
                    "amrex.the_arena_init_size=0",
                    f"turbulence.model={model}",
                ]
                if model == "smagorinsky":
                    cmd.append(f"turbulence.cs={args.cs}")
                with path.open("w") as log:
                    result = subprocess.run(
                        cmd, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                try:
                    if result.returncode:
                        raise ValueError(f"solver exit {result.returncode}")
                    if (
                        model == "smagorinsky"
                        and "TURBULENCE model=smagorinsky" not in path.read_text()
                    ):
                        raise ValueError("missing model confirmation")
                    row = dns.assess(path, grid, reference)
                    if args.cadence_divisor > 1:
                        row["nominal_interval"] = interval
                        row["peak_by_offset"] = peak_by_offset(
                            dns.parse_log(path, grid), interval, args.cadence_divisor
                        )
                except ValueError as error:
                    row = {"error": str(error), "log_sha256": dns.sha256(path)}
                row["input_sha256"] = dns.sha256(inputs)
                report["runs"][name] = row
                print(name, row, flush=True)
                (folder / "result.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
    if any("error" in row for row in report["runs"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preprocess", "solver", "dns", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--cs", type=float, default=0.1)
    parser.add_argument(
        "--cadence-divisor",
        type=int,
        default=1,
        help="subdivide the nominal diagnostic interval without moving its samples",
    )
    parser.add_argument(
        "--grids", nargs="+", type=int, choices=(64, 128, 256), default=[64, 128, 256]
    )
    args = parser.parse_args()
    if not (math.isfinite(args.cs) and args.cs > 0):
        parser.error("expected positive finite Cs")
    if args.cadence_divisor < 1 or any(
        (grid * 25 // 128) % args.cadence_divisor for grid in args.grids
    ):
        parser.error("cadence divisor must divide every selected diagnostic interval")
    run(args)
