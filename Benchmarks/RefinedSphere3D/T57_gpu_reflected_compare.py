#!/usr/bin/env python3
"""Compare a GPU V13 package with its CPU geometry reference."""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path


FLOAT_FIELDS = {
    "S": set(range(5, 19)),
    "T": set(range(5, 9)),
    "G": set(),
    "N": set(),
}


def compare_transport(cpu_file: Path, gpu_file: Path) -> tuple[int, float, float]:
    records = 0
    max_relative = 0.0
    max_cell_scaled = 0.0
    with cpu_file.open() as cpu_stream, gpu_file.open() as gpu_stream:
        cpu_header = cpu_stream.readline().split()
        gpu_header = gpu_stream.readline().split()
        if cpu_header != gpu_header:
            raise ValueError(f"Different transport headers: {cpu_file.name}")
        cell_widths = [float(width) for width in cpu_header[10:13]]
        cell_volume = math.prod(cell_widths)
        for line_number, (cpu_line, gpu_line) in enumerate(
            zip_longest(cpu_stream, gpu_stream), start=2
        ):
            if cpu_line is None or gpu_line is None:
                raise ValueError(f"Different record counts: {cpu_file}")
            cpu_tokens = cpu_line.split()
            gpu_tokens = gpu_line.split()
            if len(cpu_tokens) != len(gpu_tokens):
                raise ValueError(f"Different record widths: {cpu_file}:{line_number}")
            kind = cpu_tokens[0]
            if kind != gpu_tokens[0] or kind not in FLOAT_FIELDS:
                raise ValueError(f"Different record kinds: {cpu_file}:{line_number}")
            for field, (cpu_text, gpu_text) in enumerate(zip(cpu_tokens, gpu_tokens)):
                if field not in FLOAT_FIELDS[kind]:
                    if cpu_text != gpu_text:
                        raise ValueError(
                            f"Different record identity: {cpu_file}:{line_number}:{field}"
                        )
                    continue
                cpu_value = float(cpu_text)
                gpu_value = float(gpu_text)
                if not math.isfinite(cpu_value) or not math.isfinite(gpu_value):
                    raise ValueError(f"Nonfinite moment: {cpu_file}:{line_number}")
                difference = abs(cpu_value - gpu_value)
                scale = cell_volume
                if kind in {"S", "T"}:
                    if kind == "S" and field in range(13, 19):
                        scale *= max(cell_widths) ** 2
                    elif (
                        (kind == "S" and field in range(6, 9))
                        or (kind == "S" and field in range(10, 13))
                        or (kind == "T" and field in range(6, 9))
                    ):
                        scale *= max(cell_widths)
                max_relative = max(
                    max_relative,
                    difference / max(abs(cpu_value), abs(gpu_value), 1e-300),
                )
                max_cell_scaled = max(max_cell_scaled, difference / scale)
                tolerance = max(
                    1e-10 * max(abs(cpu_value), abs(gpu_value)),
                    2048.0 * math.ulp(1.0) * scale,
                )
                if difference > tolerance:
                    raise ValueError(
                        f"Moment difference {difference:.3e} exceeds {tolerance:.3e}: "
                        f"{cpu_file}:{line_number}:{field}"
                    )
            records += 1
    return records, max_relative, max_cell_scaled


def compare_packages(cpu_package: Path, gpu_package: Path) -> None:
    cpu_files = {
        path.relative_to(cpu_package)
        for path in cpu_package.rglob("*")
        if path.is_file()
    }
    gpu_files = {
        path.relative_to(gpu_package)
        for path in gpu_package.rglob("*")
        if path.is_file()
    }
    if cpu_files != gpu_files:
        raise ValueError(
            f"Different file sets: CPU={len(cpu_files)} GPU={len(gpu_files)}"
        )
    total_records = 0
    max_relative = 0.0
    max_cell_scaled = 0.0
    transport_files = 0
    transport_paths = []
    for relative in sorted(cpu_files):
        cpu_file = cpu_package / relative
        gpu_file = gpu_package / relative
        if relative.parts[0] != "ReflectedTransport":
            if cpu_file.read_bytes() != gpu_file.read_bytes():
                raise ValueError(f"Different nontransport file: {relative}")
            continue
        transport_paths.append((cpu_file, gpu_file))
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as workers:
        comparisons = workers.map(
            compare_transport,
            (pair[0] for pair in transport_paths),
            (pair[1] for pair in transport_paths),
        )
        for records, relative_error, cell_scaled_error in comparisons:
            transport_files += 1
            total_records += records
            max_relative = max(max_relative, relative_error)
            max_cell_scaled = max(max_cell_scaled, cell_scaled_error)
    print(
        f"transport_files={transport_files} records={total_records} "
        f"max_relative={max_relative:.3e} max_cell_scaled={max_cell_scaled:.3e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_package", type=Path)
    parser.add_argument("gpu_package", type=Path)
    args = parser.parse_args()
    compare_packages(args.cpu_package, args.gpu_package)


if __name__ == "__main__":
    main()
