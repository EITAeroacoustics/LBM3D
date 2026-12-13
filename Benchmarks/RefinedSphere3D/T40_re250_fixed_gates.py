"""Evaluate the fixed Re=250 scalar and attached-wall gates from T35/T36.

The result covers only checks available in these two summaries. It never
declares the full P2-IBM physical acceptance complete.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path


REFERENCE_CD = 0.701
REFERENCE_CL = 0.059
CD_STEADY_RELATIVE_LIMIT = 0.005
CL_STEADY_VECTOR_LIMIT = 0.002
CD_REFERENCE_RELATIVE_LIMIT = 0.05
CL_REFERENCE_RELATIVE_LIMIT = 0.10
ATTACHED_NEGATIVE_VOLUME_LIMIT = 0.01
PROTOCOL_WINDOWS = ((100.0, 150.0), (150.0, 200.0))
PROTOCOL = Path(__file__).with_name("ACCEPTANCE.md")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def check_link(t35: dict, near_wall: dict, t35_sha256: str) -> list[str]:
    if t35.get("status") != "trial_complete":
        raise ValueError("T35 trial is incomplete")
    if near_wall.get("status") != "diagnostic_only":
        raise ValueError("T36 near-wall summary is incomplete")
    evidence = t35.get("evidence", {})
    expected = {
        "t35_result_sha256": t35_sha256,
        "package_header_sha256": evidence.get("package_header_sha256"),
        "input_sha256": evidence.get("input_sha256"),
        "layout_sha256": evidence.get("layout_sha256"),
    }
    matched = []
    for name, digest in expected.items():
        if not digest or near_wall.get(name) != digest:
            raise ValueError(f"T35/T36 {name} mismatch")
        matched.append(name)
    return matched


def criterion(value: float | None, limit: float, passed: bool | None) -> dict:
    return {"value": value, "limit": limit, "passed": passed}


def matches_protocol_final_window(summary: dict) -> bool:
    window = summary.get("window", {})
    selected = (window.get("start_tstar"), window.get("end_tstar"))
    return (
        selected in PROTOCOL_WINDOWS
        and math.isclose(
            finite_number(summary["completed_tstar"], "completed tstar"),
            selected[1],
            rel_tol=1.0e-12,
            abs_tol=1.0e-10,
        )
        and window.get("sample_count", 0) >= 2
    )


def load_fluctuations(trial: dict, path: Path) -> dict:
    """Check the unfiltered series, independently of the five scalar gates."""
    summary = trial["summary"]
    if (
        not matches_protocol_final_window(summary)
        or trial["runtime"]["load_interval"] != 1
    ):
        raise ValueError(
            "Load screening needs every coarse step through a protocol window"
        )
    steps = summary["completed_coarse_steps"]
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError("Invalid step count")
    end = int(summary["window"]["end_tstar"])
    # Use [a,b) for adjacent equal-duration blocks. T35 includes the final
    # endpoint in its original whole-window statistics and mean checks.
    first = end - 100
    blocks = [[] for _ in range(4)]
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:

        def lines():
            for line in stream:
                digest.update(line)
                yield line.decode("ascii")

        count = 0
        for count, row in enumerate(csv.DictReader(lines()), 1):
            tstar = finite_number(float(row["tstar"]), "tstar")
            if int(row["coarse_step"]) != count or not math.isclose(
                tstar, count * end / steps, rel_tol=1e-12
            ):
                raise ValueError("Loads are missing or out of time order")
            load = tuple(
                finite_number(float(row[k]), k) for k in ("cd", "cl_y", "cl_z")
            )
            # Assign by exact step ratio to avoid moving a boundary sample
            # across a bin due to floating point error in the CSV timestamp.
            index = (count * end - first * steps) // (25 * steps)
            if 0 <= index < 4:
                blocks[index].append(load)
    if count != steps or min(map(len, blocks)) < 2:
        raise ValueError("Incomplete load history")
    if digest.hexdigest() != trial["evidence"]["loads_csv_sha256"]:
        raise ValueError("Load history does not match T35 SHA-256")
    result = []
    for i, rows in enumerate(blocks):
        cd, cy, cz = zip(*rows)
        mean = statistics.mean(cd)
        if mean <= 0:
            raise ValueError("Nonpositive block-mean drag")
        cd_std = statistics.pstdev(cd)
        cy_std, cz_std = statistics.pstdev(cy), statistics.pstdev(cz)
        result.append(
            dict(
                start_tstar=first + i * 25,
                end_tstar=first + (i + 1) * 25,
                samples=len(rows),
                cd_std=cd_std,
                cd_relative_std=cd_std / mean,
                cl_y_std=cy_std,
                cl_z_std=cz_std,
                cl_vector_std=math.hypot(cy_std, cz_std),
            )
        )
    # This regression alert uses the existing mean-drift scales to flag
    # large fluctuations even when opposite signs cancel in both means.
    alert = any(
        block["cd_relative_std"] > CD_STEADY_RELATIVE_LIMIT
        or block["cl_vector_std"] > CL_STEADY_VECTOR_LIMIT
        for block in result[-2:]
    )
    return dict(
        blocks=result,
        loads_csv_sha256=digest.hexdigest(),
        cd_relative_std_alert=CD_STEADY_RELATIVE_LIMIT,
        cl_vector_std_alert=CL_STEADY_VECTOR_LIMIT,
        large_fluctuations=alert,
    )


def assess(
    t35: dict, near_wall: dict, t35_sha256: str, loads: Path | None = None
) -> dict:
    matched_hashes = check_link(t35, near_wall, t35_sha256)
    if finite_number(t35["case"]["reynolds"], "Re") != 250.0:
        raise ValueError("T40 requires a Re=250 case")

    summary = t35["summary"]
    window = summary.get("window", {})
    fixed_window = matches_protocol_final_window(summary)
    checks = {}
    if fixed_window:
        cd = finite_number(window["cd_mean"], "mean Cd")
        cl_y = finite_number(window["cl_y_mean"], "mean Cl_y")
        cl_z = finite_number(window["cl_z_mean"], "mean Cl_z")
        cl = math.hypot(cl_y, cl_z)
        if cd <= 0.0:
            raise ValueError("Mean Cd must be positive")
        cd_half_difference = finite_number(
            window["cd_half_window_difference"], "Cd half-window difference"
        )
        cl_y_half_difference = finite_number(
            window["cl_y_half_window_difference"], "Cl_y half-window difference"
        )
        cl_z_half_difference = finite_number(
            window["cl_z_half_window_difference"], "Cl_z half-window difference"
        )
        cd_steady = abs(cd_half_difference) / cd
        cl_steady = math.hypot(cl_y_half_difference, cl_z_half_difference)
        cd_error = abs(cd - REFERENCE_CD) / REFERENCE_CD
        cl_error = abs(cl - REFERENCE_CL) / REFERENCE_CL
        checks["cd_half_window_relative_difference"] = criterion(
            cd_steady, CD_STEADY_RELATIVE_LIMIT, cd_steady <= CD_STEADY_RELATIVE_LIMIT
        )
        checks["cl_half_window_vector_difference"] = criterion(
            cl_steady, CL_STEADY_VECTOR_LIMIT, cl_steady <= CL_STEADY_VECTOR_LIMIT
        )
        checks["cd_reference_relative_error"] = criterion(
            cd_error,
            CD_REFERENCE_RELATIVE_LIMIT,
            cd_error <= CD_REFERENCE_RELATIVE_LIMIT,
        )
        checks["cl_reference_relative_error"] = criterion(
            cl_error,
            CL_REFERENCE_RELATIVE_LIMIT,
            cl_error <= CL_REFERENCE_RELATIVE_LIMIT,
        )
    else:
        for name, limit in (
            ("cd_half_window_relative_difference", CD_STEADY_RELATIVE_LIMIT),
            ("cl_half_window_vector_difference", CL_STEADY_VECTOR_LIMIT),
            ("cd_reference_relative_error", CD_REFERENCE_RELATIVE_LIMIT),
            ("cl_reference_relative_error", CL_REFERENCE_RELATIVE_LIMIT),
        ):
            checks[name] = criterion(None, limit, None)

    attached = near_wall.get("alpha_ge_001")
    full_attached_region = near_wall.get("normal_x_max") == -0.2
    if attached is not None and full_attached_region:
        volume = finite_number(attached["fluid_volume"], "attached fluid volume")
        negative = finite_number(
            attached["negative_fluid_volume"], "attached negative fluid volume"
        )
        if (
            attached["cut_cell_count"] <= 0
            or volume <= 0.0
            or negative < 0.0
            or negative > volume
        ):
            raise ValueError("Invalid attached-region fluid-volume summary")
        negative_fraction = negative / volume
        checks["attached_negative_fluid_volume_fraction"] = criterion(
            negative_fraction,
            ATTACHED_NEGATIVE_VOLUME_LIMIT,
            negative_fraction < ATTACHED_NEGATIVE_VOLUME_LIMIT,
        )
    else:
        checks["attached_negative_fluid_volume_fraction"] = criterion(
            None, ATTACHED_NEGATIVE_VOLUME_LIMIT, None
        )

    outcomes = [item["passed"] for item in checks.values()]
    if False in outcomes:
        status = "automatic_subset_failed"
    elif None in outcomes:
        status = "automatic_subset_incomplete"
    else:
        status = "automatic_subset_passed"
    report = {
        "status": status,
        "scope": "Fixed Re=250 T35/T36 automatic subset; not full P2-IBM acceptance",
        "full_p2_ibm_acceptance": "not_assessed",
        "evidence": {
            "t35_result_sha256": t35_sha256,
            "matched_hashes": matched_hashes,
            "protocol_sha256": sha256_file(PROTOCOL),
        },
        "window": {
            "start_tstar": window.get("start_tstar"),
            "end_tstar": window.get("end_tstar"),
            "matches_fixed_window": fixed_window,
        },
        "checks": checks,
        "not_assessed": [
            "persistent load oscillation and steadiness beyond half-window means",
            "contiguous attached-side reverse-flow patches across resolutions",
            "alpha<0.01 positivity and minimum-speed interpretation",
            "three-grid and sphere-tessellation sensitivity",
            "coarse-fine interface and external-boundary sensitivity",
            "independent 0/1/2/10-step rank-bitwise and conservation records",
        ],
    }
    if loads is not None:
        screen = load_fluctuations(t35, loads)
        report["load_fluctuations"] = screen
        if screen["large_fluctuations"]:
            report["scalar_status"] = report["status"]
            report["status"] = "load_fluctuation_alert"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t35_result", type=Path)
    parser.add_argument("near_wall_summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--check-loads",
        type=Path,
        metavar="CSV",
        help="Screen stepwise loads.csv or loads.csv.gz for large oscillations",
    )
    args = parser.parse_args()
    t35_path = args.t35_result.resolve(strict=True)
    near_wall_path = args.near_wall_summary.resolve(strict=True)
    trial = json.loads(t35_path.read_text())
    report = assess(
        trial,
        json.loads(near_wall_path.read_text()),
        sha256_file(t35_path),
        args.check_loads,
    )
    report["evidence"]["near_wall_summary_sha256"] = sha256_file(near_wall_path)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T40 {report['status']}: {output}")
    raise SystemExit(report["status"] != "automatic_subset_passed")


if __name__ == "__main__":
    main()
