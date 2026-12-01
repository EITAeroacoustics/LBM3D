"""Report 2/4-GPU strong and weak scaling against the 1-GPU baseline."""

import argparse
import json
import math
from pathlib import Path


def median_time(report: dict, ranks: int) -> float:
    return report["summary"][str(ranks)]["median_sec_per_step"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strong_report", type=Path)
    parser.add_argument("weak_report", type=Path)
    parser.add_argument("--min-repeats", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()

    strong = json.loads(args.strong_report.read_text())
    weak = json.loads(args.weak_report.read_text())
    if strong["binary_sha256"] != weak["binary_sha256"]:
        raise SystemExit("strong and weak reports must use the same binary")
    if strong.get("grid_size") != weak.get("grid_size"):
        raise SystemExit("strong and weak reports must use the same grid size")
    for name, report in (("strong", strong), ("weak", weak)):
        if report.get("progress_interval") != 60 or report.get("timing_scope") != (
            "AdvanceOneStep steps 11-60; no I/O or initialization"
        ):
            raise SystemExit(
                f"{name} report must exclude diagnostics and initialization"
            )
        if report["warmup_steps"] != 10 or report["timed_steps"] != 50:
            raise SystemExit(f"{name} report must time 50 steps after 10 warmup steps")
        for ranks in (1, 2, 4):
            runs = [run for run in report["runs"] if run["gpus"] == ranks]
            if len({run["repeat"] for run in runs}) < args.min_repeats:
                raise SystemExit(
                    f"{name} {ranks}-GPU report has fewer than {args.min_repeats} repeats"
                )
            if any(run["full_field_outputs"] for run in runs):
                raise SystemExit(f"{name} {ranks}-GPU report wrote full-field output")
            time = median_time(report, ranks)
            if not math.isfinite(time) or time <= 0:
                raise SystemExit(f"{name} {ranks}-GPU time must be positive and finite")
    result = {
        "grid_size": strong.get("grid_size"),
        "strong": {},
        "weak": {},
        "strong_ms_per_step": {},
        "weak_ms_per_step": {},
    }
    for ranks in (2, 4):
        strong_eff = median_time(strong, 1) / (ranks * median_time(strong, ranks))
        weak_eff = median_time(weak, 1) / median_time(weak, ranks)
        result["strong"][str(ranks)] = strong_eff
        result["weak"][str(ranks)] = weak_eff
        result["strong_ms_per_step"][str(ranks)] = 1000 * median_time(strong, ranks)
        result["weak_ms_per_step"][str(ranks)] = 1000 * median_time(weak, ranks)
    result["passed"] = True
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
