"""Compare FP32 population storage with the FP64 TGV build at P1 checkpoints.

Both binaries run the same 64^3 and 128^3 inputs at t=0, 32, 64. The report
records runtime checks, physical metrics, and deviation from frozen P1 FP64
field tolerances. A completed experiment may fail the strict P1 criteria.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import tgv_precision as precision


STORAGE = re.compile(
    r"^LBM_STORAGE .*\bf_bytes=(\d+) "
    r"f_representation=(\S+)\b", re.M)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp64_binary", type=Path)
    parser.add_argument("mixed_binary", type=Path)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    if args.gpu_index < 0:
        parser.error("gpu-index must be nonnegative")
    fp64 = args.fp64_binary.resolve(strict=True)
    mixed = args.mixed_binary.resolve(strict=True)
    case_dir = args.case_dir.resolve(strict=True)
    for binary in (fp64, mixed):
        if not binary.is_file() or binary.name != "lbm3d_tgv3d_summary":
            parser.error("both binaries must be lbm3d_tgv3d_summary executables")
    args.run_root.mkdir(parents=True)
    report_path = args.run_root / "comparison.json"
    report = {
        "status": "running", "gpu_index": args.gpu_index,
        "fp64_binary": str(fp64), "fp64_sha256": precision.sha256(fp64),
        "mixed_binary": str(mixed), "mixed_sha256": precision.sha256(mixed),
        "runs": {"fp64": {}, "mixed": {}}, "comparisons": {},
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    for name, binary, storage in (("fp64", fp64, ("8", "physical")),
                                  ("mixed", mixed,
                                   ("4", "rest_deviation"))):
        for n in (64, 128):
            inputs = case_dir / f"inputs_physics_{n}"
            report["runs"][name][str(n)] = {}
            for physical_time, step in ((0, 0), (32, n // 2), (64, n)):
                directory = args.run_root / name / f"n{n}_t{physical_time}"
                result = precision.run_case(binary, inputs, n, step, 8,
                                            directory, [], args.gpu_index)
                log = Path(result["log"]).read_text(errors="replace")
                stored = STORAGE.findall(log)
                if result["status"] != "passed" or stored != [storage]:
                    report["status"] = "failed"
                    report["reason"] = (f"{name} n={n} t={physical_time}: "
                                        f"{result.get('reason', 'storage width mismatch')}")
                    report_path.write_text(json.dumps(report, indent=2) + "\n")
                    raise SystemExit(report["reason"])
                report["runs"][name][str(n)][str(physical_time)] = result
                report_path.write_text(json.dumps(report, indent=2) + "\n")
                print(f"{name} {n}^3 t={physical_time}: passed", flush=True)

    for n in (64, 128):
        for physical_time in (0, 32, 64):
            old = report["runs"]["fp64"][str(n)][str(physical_time)]
            new = report["runs"]["mixed"][str(n)][str(physical_time)]
            report["comparisons"][f"{n}:{physical_time}"] = {
                "mean_rho_abs_error": abs(new["metric"]["mean_rho"] -
                                          old["metric"]["mean_rho"]),
                "mean_kinetic_rel_error": abs(
                    new["metric"]["mean_kinetic"] -
                    old["metric"]["mean_kinetic"]) /
                    old["metric"]["mean_kinetic"],
            }
    report["fp64_p1_fields"] = precision.field_reference_checks(
        report["runs"]["fp64"])
    report["mixed_p1_fields"] = precision.field_reference_checks(
        report["runs"]["mixed"])
    report["fp64_physics"] = precision.physics_checks(
        report["runs"]["fp64"], precision.LIMITS["fp64"])
    report["mixed_physics"] = precision.physics_checks(
        report["runs"]["mixed"], precision.LIMITS["fp64"])
    report["fp64_reference"] = precision.reference_checks(
        report["runs"]["fp64"])
    report["mixed_reference"] = precision.reference_checks(
        report["runs"]["mixed"])
    report["acceptance"] = {
        "fp64_p1": (report["fp64_p1_fields"]["passed"] and
                     all(report["fp64_physics"].values()) and
                     all(row["passed"] for row in
                         report["fp64_reference"].values())),
        "mixed_p1": (report["mixed_p1_fields"]["passed"] and
                      all(report["mixed_physics"].values()) and
                      all(row["passed"] for row in
                          report["mixed_reference"].values())),
    }
    report["status"] = "completed"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"completed: {report_path}", flush=True)


if __name__ == "__main__":
    main()
