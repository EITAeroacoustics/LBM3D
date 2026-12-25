"""Add WMLES coverage to a regression inventory without launching any jobs."""

import argparse
import json
from pathlib import Path


# Keep the job names used in joint verification. Entries for shared sources
# only add model coverage. They cannot clear an unmapped core dependency.
SCRIPTS = {
    "Benchmarks/ChannelWMLES/channel.cpp": "channel window-unit",
    "Benchmarks/ChannelWMLES/statistics_window.py": "window-unit flat-replay",
    "Benchmarks/ChannelWMLES/compare_mkm.py": "window-unit flat-replay",
    "Benchmarks/TGV3D/T07_dns_re1600.py": "a5-decay",
    "Benchmarks/TGV3D/smagorinsky_decay.py": "a5-decay",
    "Tests/Reviews/les_main_20261219/windows.py": "m3-windows",
    "Tests/Reviews/les_main_20261219/m4/measure.py": "m4-cost",
    "Tests/Reviews/les_main_20261219/m4/probe.cpp": "m4-cost",
    "Tests/Reviews/les_main_20261219/m4/relink.py": "m4-cost",
    "Tests/Reviews/les_main_20261219/m4/summarize.py": "m4-cost",
    "Tests/Reviews/les_main_20261219/m4/rollback.py": "m4-rollback",
    "Tests/Reviews/les_main_20261219/m4/results.txt": "m4-cost",
    "Tests/Reviews/test_wmles_targets.py": "window-unit",
    "Tools/wmles_regression.py": "window-unit",
}

REPORTS = {
    f"Benchmarks/ChannelWMLES/control_20261215/{name}"
    for name in "channel.json comparison.png decay.json drift.json validation.txt".split()
}

EXTRA = {
    "Benchmarks/TGV3D/inputs_dns_re1600_128": "a5-decay",
    "Source/LBM3D/ChannelWall.cpp": "channel window-unit",
    "Source/LBM3D/WallLaw.H": "channel window-unit",
    "Source/LBM3D/WallEdge.H": "channel window-unit",
    "Source/Application/RunPlan.cpp": "channel window-unit",
    "Source/Application/PlanarProfile.cpp": "channel window-unit",
}


def jobs_for(path):
    return SCRIPTS.get(path, EXTRA.get(path, "")).split()


def exit_status(plan):
    """Preserve unresolved obligations across both CLI entry points."""
    pending = plan.get("selection", {}).get("pending", {})
    batch = plan.get("batch", {})
    if plan["unmapped"] or set(pending).difference(plan.get("excluded", ())):
        return 2
    return 2 if batch.get("isolate") or batch.get("recheck") else 0


def supplement(paths, plan):
    if plan.get("core_only"):
        raise ValueError("Select a model-enabled plan for WMLES")
    jobs = plan["jobs"]
    additional = plan.get("additional", {})
    selected = additional.get("wmles", [])
    expanded = set()
    for path in sorted(set(paths) | set(plan["unmapped"]) | set(selected)):
        if (path in SCRIPTS or path in REPORTS) and path in plan["unmapped"]:
            plan["unmapped"].remove(path)
        for job in jobs_for(path):
            expanded.add(job)
            reasons = jobs.setdefault(job, [])
            if path not in reasons:
                reasons.append(path)

    # Review obligations such as an unresolved failure need not name a file.
    # Only replace the placeholder when all its reasons were expanded.
    resolved = bool(selected) and all(jobs_for(reason) for reason in selected)
    if resolved:
        del additional["wmles"]
    if decision := plan.get("selection"):
        required, pending = decision["required"], decision["pending"]
        if resolved:
            required.pop("wmles", None)
        for job in sorted(expanded):
            decision["omitted"].pop(job, None)
            decision["reuse"].pop(job, None)
            if "wmles" in pending:
                pending.setdefault(job, pending["wmles"])
            if job in pending:
                required.pop(job, None)
            else:
                required[job] = jobs[job]
    if batch := plan.get("build_batch"):
        # The native channel job was selected before generating targets.
        # Keep other model tasks outside an explicitly requested build.
        for key in ("remaining", "manual"):
            if "wmles" in batch[key]:
                remaining = set(batch[key]) | expanded.difference(batch["jobs"])
                if resolved:
                    remaining.remove("wmles")
                batch[key] = sorted(remaining)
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
    raise SystemExit(exit_status(result))
