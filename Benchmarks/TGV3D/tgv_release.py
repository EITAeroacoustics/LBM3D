"""Compare installed public-input V2 runs with the original fixed trajectories."""

import argparse
import json
from math import isfinite
from pathlib import Path

if __package__:
    from . import T07_dns_re1600 as dns
else:
    import T07_dns_re1600 as dns

DATA = Path(__file__).resolve().parents[1] / "ChannelWMLES"


def compare_series(previous, current, grid):
    baseline = dns.parse_log(previous, grid)
    observed = dns.parse_log(current, grid)
    if baseline != observed:
        raise ValueError(f"Changed TGV scalar series: {current}")
    peaks = [
        float(dict(word.split("=", 1) for word in line.split()[1:])["max_ma"])
        for line in current.read_text().splitlines()
        if line.startswith("LBM_METRICS ")
    ]
    if len(peaks) != len(baseline) or not all(
        isfinite(x) and 0 <= x < 0.3 for x in peaks
    ):
        raise ValueError("Invalid sampled Mach numbers")
    return max(peaks)


def assess(folder, original, grid, reference, solver, preprocess):
    pre = (folder / "pre.log").read_text().splitlines()
    (pre_program,) = [row for row in pre if row.startswith("# program=")]
    if (
        not pre_program.endswith(" manifest_sha256=" + preprocess)
        or "case.type = tgv" not in pre
        or "initial.velocity_amplitude = 0.04" not in pre
    ):
        raise ValueError("Unexpected TGV preprocessing")
    history = "v2_midpoint_20261216" if grid == 192 else "v2_20261216"
    record = json.loads((DATA / history / f"tgv{grid}.json").read_text())
    results = {}
    for model in ("laminar", "smagorinsky"):
        log = folder / f"{model}.log"
        baseline = original / log.name
        expected = record["runs"][model]["scalars"]
        if dns.sha256(baseline) != expected["log_sha256"]:
            raise ValueError("Unexpected reference trajectory")
        lines = log.read_text().splitlines()
        (program,) = [line for line in lines if line.startswith("# program=")]
        (physics,) = [line for line in lines if line.startswith("# model_identity ")]
        params = dict(word.split("=", 1) for word in physics.split()[2:])
        if (
            not program.endswith(" manifest_sha256=" + solver)
            or float(params["nu"]) != 0.000025
            or params["wall"] != "resolved"
        ):
            raise ValueError("Wrong binary, viscosity or wall model")
        if model == "laminar":
            if params.get("turbulence") != "laminar" or "cs" in params:
                raise ValueError("Expected molecular path")
        elif (
            params.get("smagorinsky") != "v1"
            or float(params["cs"]) != record["cs"]
            or float(params.get("filter_width_ratio", 1)) != 1
        ):
            raise ValueError("Expected fixed SGS configuration")
        maximum = compare_series(baseline, log, grid)
        measured = dns.assess(log, grid, reference)
        if dict(measured, log_sha256=expected["log_sha256"]) != expected:
            raise ValueError("Changed scalar metrics or verdict")
        (run,) = [line for line in lines if line.startswith("LBM_RESOURCE phase=run ")]
        timing = dict(word.split("=", 1) for word in run.split()[1:])
        if int(timing["step"]) != measured["steps"] or not any(
            line.startswith(f"# completed step={measured['steps']} ") for line in lines
        ):
            raise ValueError("Incomplete production run")
        results[model] = dict(
            original_sha256=expected["log_sha256"],
            max_sampled_ma=maximum,
            run_seconds=float(timing["seconds"]),
            input_sha256=dns.sha256(folder / f"{model}.inputs"),
            scalars=measured,
        )
    return dict(pre_input_sha256=dns.sha256(folder / "pre.inputs"), runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "original", "install", "dns_table"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--grid", type=int, action="append", choices=(128, 192, 256))
    args = parser.parse_args()
    table = dns.dns_table(args.dns_table)
    solver = dns.sha256(args.install / "bin/exaflow")
    preprocess = dns.sha256(args.install / "bin/exaflow_preprocess")
    output = dict(
        solver=solver,
        preprocess=preprocess,
        dns=dns.DNS_SHA256,
        grids={
            n: assess(
                args.candidate / str(n),
                args.original / f"v2_{n}",
                n,
                table,
                solver,
                preprocess,
            )
            for n in args.grid or (128, 192, 256)
        },
    )
    print(json.dumps(output, indent=2, allow_nan=False))
