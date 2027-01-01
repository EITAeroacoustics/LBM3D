"""Compare AA storage by physical cell across two six-level sphere box layouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Refinement"))
from T27_fixed_refinement import (  # noqa: E402
    RANK_WRAPPER,
    gpu_maps,
    run_stream,
    sha256_file,
)
from T34_sparse_sphere_bits import input_path  # noqa: E402
from sphere_layout_reference import read_layout  # noqa: E402

NCOMP = 19
VALUE_BYTES = 4
FIELD = re.compile(
    r"^HIERARCHY_FIELD_BITS levels=(\d+) cells=([\d,]+) bytes=(\d+)$", re.M
)


open_archive = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "Postprocess/FWH/mpio.py")
)["archive"]


def package_box_order(
    case: Path, layout: list[list[tuple[int, ...]]]
) -> list[list[tuple[int, ...]]]:
    inputs = case / "inputs"
    package = input_path(inputs.read_text(), "package.path", inputs)
    levels = []
    for level, layout_boxes in enumerate(layout):
        suffix = "" if level == 0 else f"_{level}"

        with open_archive(package / f"InitialMacros{suffix}" / "Blocks.h5") as archive:
            rows = archive["Boxes"][:].reshape((-1, 6))
        boxes = []
        for row in rows:
            values = tuple(map(int, row))
            boxes.append((*values[:3], *(value + 1 for value in values[3:6])))
        if sorted(boxes) != sorted(layout_boxes):
            raise ValueError(f"L{level} package BoxArray differs from reviewed layout")
        levels.append(boxes)
    return levels


def canonical_hashes(
    field: bytes, levels: list[list[tuple[int, ...]]]
) -> dict[str, list[str]]:
    field_view = memoryview(field)
    position = 0
    values = []
    coverage = []
    for boxes in levels:
        rows: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
        for x0, y0, z0, x1, y1, z1 in boxes:
            nx, ny, nz = x1 - x0, y1 - y0, z1 - z0
            cells = nx * ny * nz
            for k in range(z0, z1):
                for j in range(y0, y1):
                    row_offset = ((k - z0) * ny + j - y0) * nx * VALUE_BYTES
                    rows.setdefault((k, j), []).append(
                        (x0, x1, position, row_offset, cells)
                    )
            position += cells * NCOMP * VALUE_BYTES
        value_digest = hashlib.sha256()
        coverage_digest = hashlib.sha256()
        ordered_rows = [
            (key, sorted(segments, key=lambda segment: segment[0]))
            for key, segments in sorted(rows.items())
        ]
        for (k, j), segments in ordered_rows:
            for x0, x1, _, _, _ in segments:
                for i in range(x0, x1):
                    coverage_digest.update(struct.pack("<iii", i, j, k))
        for q in range(NCOMP):
            for _, segments in ordered_rows:
                for x0, x1, base, row_offset, cells in segments:
                    offset = base + q * cells * VALUE_BYTES + row_offset
                    value_digest.update(
                        field_view[offset : offset + (x1 - x0) * VALUE_BYTES]
                    )
        values.append(value_digest.hexdigest())
        coverage.append(coverage_digest.hexdigest())
    if position != len(field):
        raise ValueError("Stream bytes do not match the package BoxArrays")
    return {"field_sha256_by_level": values, "coverage_sha256_by_level": coverage}


def run_case(
    contract: Path,
    case: Path,
    label: str,
    output: Path,
    steps: int,
    viscosity: float,
    timeout: float,
    device: str,
) -> dict:
    layout_path = case / "refinement_layout.txt"
    inputs = case / "inputs"
    package = input_path(inputs.read_text(), "package.path", inputs)
    layout = read_layout(layout_path, expected_levels=6)
    levels = package_box_order(case, layout)
    level_cells = [
        sum((x1 - x0) * (y1 - y0) * (z1 - z0) for x0, y0, z0, x1, y1, z1 in boxes)
        for boxes in levels
    ]
    field_bytes = sum(
        (x1 - x0) * (y1 - y0) * (z1 - z0) * NCOMP * VALUE_BYTES
        for boxes in levels
        for x0, y0, z0, x1, y1, z1 in boxes
    )
    command = [
        "mpirun",
        "-np",
        "1",
        "python3",
        str(RANK_WRAPPER),
        str(contract),
        str(inputs),
        f"physics.nu={viscosity:.17g}",
        "amrex.the_arena_init_size=0",
        f"test.steps={steps}",
        "test.collect_loads=1",
    ]
    exit_code, log, field = run_stream(
        command,
        device,
        field_bytes,
        output / f"{label}.log",
        timeout,
        "LBM_REFINEMENT_FIELD_FIFO",
    )
    marker = FIELD.search(log)
    if (
        exit_code != 0
        or "REFINED_SURFEL_PASS" not in log
        or marker is None
        or int(marker.group(1)) != len(levels)
        or [int(value) for value in marker.group(2).split(",")] != level_cells
        or int(marker.group(3)) != field_bytes
    ):
        raise RuntimeError(f"AA field stream failed for {case}")
    return {
        "case": str(case),
        "package": str(package),
        "input_sha256": sha256_file(inputs),
        "layout_sha256": sha256_file(layout_path),
        "package_header_sha256": sha256_file(package / "Header"),
        "box_order_source": "package InitialMacros*/Blocks.h5 Boxes",
        "raw_stream_sha256": hashlib.sha256(field).hexdigest(),
        **canonical_hashes(field, levels),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("case_a", type=Path)
    parser.add_argument("case_b", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, choices=(0, 1, 2, 10), default=0)
    parser.add_argument("--viscosity", type=float, default=0.0048)
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    if (
        not math.isfinite(args.viscosity)
        or args.viscosity <= 0
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("Viscosity and timeout must be positive")
    contract = args.contract.resolve(strict=True)
    cases = [args.case_a.resolve(strict=True), args.case_b.resolve(strict=True)]
    device = gpu_maps(1)["rank1"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "gpu_map": device,
        "steps": args.steps,
        "viscosity": args.viscosity,
        "contract_sha256": sha256_file(contract),
        "script_sha256": sha256_file(Path(__file__)),
        "cases": [],
    }
    result_path = output / "result.json"
    result_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        for label, case in zip(("case_a", "case_b"), cases):
            report["cases"].append(
                run_case(
                    contract,
                    case,
                    label,
                    output,
                    args.steps,
                    args.viscosity,
                    args.timeout,
                    device,
                )
            )
            result_path.write_text(json.dumps(report, indent=2) + "\n")
        first, second = report["cases"]
        report["coverage_equal"] = (
            first["coverage_sha256_by_level"] == second["coverage_sha256_by_level"]
        )
        report["field_equal"] = (
            first["field_sha256_by_level"] == second["field_sha256_by_level"]
        )
        report["status"] = (
            "passed" if report["coverage_equal"] and report["field_equal"] else "failed"
        )
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = str(error)
        result_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    result_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"T52 {report['status']}: {result_path}")
    raise SystemExit(report["status"] != "passed")


if __name__ == "__main__":
    main()
