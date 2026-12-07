"""Compare equal-width V13/V14 packages and completed T34 bitwise matrices."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sphere_test_common import REFINED_LOAD as LOAD
from T34_sparse_sphere_bits import LEDGER, RANKS, STEPS, sha256_file


VERSIONS = ("LBM3D_CASE_V13", "LBM3D_CASE_V14")


def package_files(package: Path) -> dict[str, str]:
    return {
        str(path.relative_to(package)): sha256_file(path)
        for path in sorted(package.rglob("*"))
        if path.is_file()
        and str(path.relative_to(package)) not in ("Header", "Complete")
    }


def header_body(package: Path, version: str) -> tuple[str, int]:
    lines = (package / "Header").read_text().splitlines()
    if (
        len(lines) < 7
        or lines[0] != version
        or (package / "Complete").read_text().strip() != version
    ):
        raise ValueError(f"Incomplete or mismatched {version} package: {package}")
    widths = tuple(map(int, lines[5].split()))
    expected_count = 1 if version == VERSIONS[0] else 2
    if len(widths) != expected_count or any(width < 0 for width in widths):
        raise ValueError(f"Invalid {version} sponge widths: {package}")
    inlet, outlet = (widths[0], widths[-1])
    if inlet != outlet:
        raise ValueError(f"V13/V14 comparison requires equal sponge widths: {package}")
    lines[0] = "LBM3D_CASE_V13"
    lines[5] = str(inlet)
    return "\n".join(lines), inlet


def run_matrix(report: dict) -> dict[tuple[int, int], dict]:
    expected = {(steps, ranks) for steps in STEPS for ranks in RANKS}
    if (
        report["status"] != "passed"
        or report["requested_steps"] != list(STEPS)
        or report["collect_loads"] is not True
        or len(report["runs"]) != len(expected)
    ):
        raise ValueError("T34 must pass the complete 0/1/2/10 x 1/2/4 load matrix")
    runs = {(run["steps"], run["ranks"]): run for run in report["runs"]}
    if runs.keys() != expected:
        raise ValueError("T34 has missing or duplicate step/rank runs")
    return runs


def compare(v13_path: Path, v14_path: Path) -> dict:
    reports = [json.loads(path.read_text()) for path in (v13_path, v14_path)]
    for report, version in zip(reports, VERSIONS):
        if report["package_version"] != version:
            raise ValueError(f"Expected {version} T34 result")
    matrices = [run_matrix(report) for report in reports]
    for key in ("contract_sha256", "layout_sha256", "level_cells", "field_bytes"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"T34 {key} differs between packages")

    packages = [Path(report["package"]) for report in reports]
    for report, package in zip(reports, packages):
        if sha256_file(package / "Header") != report["package_header_sha256"]:
            raise ValueError(f"T34 package Header changed: {package}")
    bodies, widths = zip(
        *(header_body(package, version) for package, version in zip(packages, VERSIONS))
    )
    if bodies[0] != bodies[1] or widths[0] != widths[1]:
        raise ValueError(
            "V13/V14 package Headers differ beyond version and width encoding"
        )
    contents = [package_files(package) for package in packages]
    if contents[0] != contents[1]:
        changed = sorted(contents[0].keys() ^ contents[1].keys())
        changed.extend(
            name
            for name in contents[0].keys() & contents[1].keys()
            if contents[0][name] != contents[1][name]
        )
        raise ValueError(f"V13/V14 package contents differ: {changed[:5]}")
    content_digest = hashlib.sha256()
    for name, digest in sorted(contents[0].items()):
        content_digest.update(f"{name}\t{digest}\n".encode())

    load_digest = hashlib.sha256()
    for steps in STEPS:
        rank_reference_loads = None
        for ranks in RANKS:
            v13_run, v14_run = (matrix[steps, ranks] for matrix in matrices)
            for key in (
                "level_steps",
                "fluid_volume",
                "fluid_mass",
                "field_sha256",
                "level_sha256",
                "last_load",
                "ledger",
            ):
                if v13_run[key] != v14_run[key]:
                    raise ValueError(
                        f"T34 {key} differs at step={steps}, ranks={ranks}"
                    )
            logs = [Path(run["log"]).read_text() for run in (v13_run, v14_run)]
            loads = [LOAD.findall(log) for log in logs]
            if loads[0] != loads[1] or len(loads[0]) != steps:
                raise ValueError(f"Surfel loads differ at step={steps}, ranks={ranks}")
            if rank_reference_loads is None:
                rank_reference_loads = loads[0]
            elif loads[0] != rank_reference_loads:
                raise ValueError(f"Surfel loads differ across ranks at step={steps}")
            if LEDGER.findall(logs[0]) != LEDGER.findall(logs[1]):
                raise ValueError(
                    f"Momentum ledger differs at step={steps}, ranks={ranks}"
                )
            load_digest.update(repr((steps, ranks, loads[0])).encode())
    return {
        "status": "passed",
        "package_versions": list(VERSIONS),
        "sponge_width_cells": widths[0],
        "package_files_compared": len(contents[0]),
        "package_content_sha256": content_digest.hexdigest(),
        "runs_compared": len(matrices[0]),
        "field_bytes_per_run": reports[0]["field_bytes"],
        "load_text_sha256": load_digest.hexdigest(),
        "t34_results": [str(v13_path), str(v14_path)],
        "t34_result_sha256": [sha256_file(path) for path in (v13_path, v14_path)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v13_result", type=Path)
    parser.add_argument("v14_result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = compare(
        args.v13_result.resolve(strict=True), args.v14_result.resolve(strict=True)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("V13/V14 equal-width package, 19-component field and loads match")


if __name__ == "__main__":
    main()
