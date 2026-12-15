"""Add WMLES coverage to a regression inventory without launching any jobs."""

import argparse
import json
from pathlib import Path


# Keep the job names used in joint verification. Entries for shared sources
# only add model coverage. They cannot clear an unmapped core dependency.
RECEIVER = "wall-receiver wall-energy"
WALL_AUDIT = f"wall71 wall-window wall-sensitivity wall-d48 {RECEIVER}"
SCRIPTS = {
    "Tests/Preprocess/WallReceiverPlan.H": RECEIVER,
    "Tests/Preprocess/wall_receiver_plan.py": f"receiver-unit energy-unit {RECEIVER}",
    "Tests/Preprocess/test_wall_receiver.py": "receiver-unit",
    "Tests/Preprocess/wall_receiver.py": RECEIVER,
    "Tests/Preprocess/test_wall_energy.py": "energy-unit",
    "Tests/Preprocess/wall_energy.py": "energy-unit wall-energy",
    "Tests/IBM/WallReceiverTrace.H": RECEIVER,
    "Tests/IBM/WallEnergy.H": "energy-unit wall-energy",
    "Benchmarks/ChannelWMLES/channel.cpp": "channel window-unit",
    "Benchmarks/ChannelWMLES/statistics_window.py": "window-unit flat-replay",
    "Benchmarks/ChannelWMLES/compare_mkm.py": "window-unit flat-replay",
    "Benchmarks/TGV3D/smagorinsky_decay.py": "a5-decay",
    "Tests/Preprocess/WallSamplingAudit.H": "wallsampling window-unit",
    "Tests/Preprocess/wall_events.cpp": "wallsampling wall-events",
    "Tests/IBM/WallLiveAudit.H": WALL_AUDIT,
    "Tests/IBM/WallLimitBands.H": f"wall-d48 window-unit {RECEIVER}",
    "Tests/Preprocess/wall_d48.py": f"wall-d48 window-unit {RECEIVER}",
    "Tests/Reviews/test_wall_d48.py": "window-unit",
    "Tests/IBM/WallReadback.H": WALL_AUDIT,
    "Tests/IBM/WallShearAudit.H": WALL_AUDIT,
    "Tests/IBM/WallSensitivity.H": "wall-sensitivity window-unit",
    "Tests/Preprocess/wall_sensitivity.py": "wall-sensitivity window-unit",
    "Tests/Preprocess/wall_feedback_window.py": "window-unit window-replay",
    "Tests/Preprocess/wall_guard_timing.py": "wall-window",
    "Tests/Preprocess/wall_window_contract.py": "window-unit wall-window",
    "Tests/Reviews/test_wall_windows.py": "window-unit",
    "Tests/Reviews/test_wmles_targets.py": "window-unit",
    "Tools/wmles_regression.py": "window-unit",
}
# Some archived results are inputs to later checks. Keep the exact inputs
# separate from the companion figures and logs, and flag new files for review.
ARCHIVE = "Benchmarks/ChannelWMLES"
for folder, files, checks in (
    ("small_facets_20261215", "results.json", f"wall-d48 {RECEIVER}"),
    ("d48_window_20261215", "base/fine.csv far/fine.csv results.json", RECEIVER),
    ("receiver_20261215", "cells.txt readback.csv", RECEIVER),
    ("energy_20261215", "base.csv far.csv hotspots.csv results.json", "energy-unit"),
):
    for name in files.split():
        SCRIPTS[f"{ARCHIVE}/{folder}/{name}"] = checks
REPORTS = {
    f"{ARCHIVE}/{folder}/{name}"
    for folder, files in (
        (
            "control_20261215",
            "channel.json comparison.png decay.json drift.json validation.txt",
        ),
        (
            "d48_window_20261215",
            "base/bands.csv far/bands.csv comparison.png profiles.csv validation.txt",
        ),
        ("energy_20261215", "far_r2.csv partition.json validation.txt"),
        ("receiver_20261215", "base.csv far.csv results.json validation.txt"),
        (
            "sensitivity_20261215",
            "comparison.png d48_rejected.json results.json validation.txt",
        ),
        ("small_facets_20261215", "validation.txt"),
    )
    for name in files.split()
} | {f"{ARCHIVE}/shear_20261215.txt"}
CONTACT_TESTS = f"wallsampling-package {WALL_AUDIT}"
EXTRA = {
    "Source/Preprocess/EbTransport.H": CONTACT_TESTS,
    "Source/Preprocess/EbTransport.cpp": CONTACT_TESTS,
    "Source/Preprocess/EbWallGuardBuilder.H": CONTACT_TESTS,
    "Tests/Preprocess/eb_transport.cpp": "wall-sensitivity",
    "Tests/Preprocess/EbGuardAudit.H": "wallsampling-package wall-sensitivity",
    "Tests/Preprocess/eb_package.cpp": f"wallsampling-package wall-sensitivity {RECEIVER}",
    "Source/Preprocess/EbWallSampling.H": "wallsampling wall-sensitivity wallsampling-package wall71",
    "Source/Application/RunPlan.cpp": "wall-window",
    "Source/Application/SurfelRunAdapter.cpp": "wall-window",
    "Source/Application/SurfelRunAdapter.H": "wall-window",
    "Source/IBM/ReflectedTransportCorrection.cpp": WALL_AUDIT,
    "Source/IBM/CurvedWallSampler.H": WALL_AUDIT,
    "Source/IBM/CurvedWallSampler.cpp": WALL_AUDIT,
    "Source/IBM/WallStepView.H": WALL_AUDIT,
    "Source/IBM/ReflectedTransportCorrection.H": "wall-window",
    "Source/IBM/WallFeedback.H": WALL_AUDIT,
    "Tests/IBM/WallSampleAudit.H": WALL_AUDIT,
    "Tests/IBM/refined_surfel_contract.cpp": WALL_AUDIT,
    "Tests/Preprocess/T71_eb_gpu.py": "window-unit",
    "Tests/Preprocess/wall_guard_package.py": "wall-window",
}
SAMPLED = ("wallsampling-package", "wallgroup", "walluniform")


def supplement(paths, plan):
    if plan.get("core_only"):
        raise ValueError("Select a model-enabled plan for WMLES")
    jobs = plan["jobs"]
    arguments = plan["arguments"]
    selected = plan.get("additional", {}).pop("wmles", [])
    for path in sorted(set(paths) | set(plan["unmapped"]) | set(selected)):
        if (path in SCRIPTS or path in REPORTS) and path in plan["unmapped"]:
            plan["unmapped"].remove(path)
        for job in SCRIPTS.get(path, EXTRA.get(path, "")).split():
            reasons = jobs.setdefault(job, [])
            if path not in reasons:
                reasons.append(path)
    # Specific flags or shape restrictions must never be lost by combining runs.
    if all(k in jobs and k not in arguments for k in SAMPLED):
        reasons = set()
        for job in SAMPLED:
            reasons.update(jobs.pop(job))
            plan["covered"][job] = "wall-sampled-suite"
        jobs["wall-sampled-suite"] = sorted(reasons)
        arguments["wall-sampled-suite"] = ["--sampled-suite"]
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, help="JSON inventory for the same changed paths"
    )
    parser.add_argument(
        "--paths", nargs="+", required=True, help="repository-relative paths"
    )
    args = parser.parse_args()
    base = (
        json.loads(args.plan.read_text())
        if args.plan
        else dict(
            jobs={},
            arguments={},
            covered={},
            unmapped=sorted(set(args.paths) - SCRIPTS.keys()),
        )
    )
    result = supplement(args.paths, base)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(2 if result["unmapped"] else 0)
