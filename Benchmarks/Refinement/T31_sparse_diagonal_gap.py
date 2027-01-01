"""Check a one-cell sparse fine gap across 1/2/4 GPU MPI ranks."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from T27_fixed_refinement import RANK_WRAPPER, gpu_maps, run_stream


CHECK = re.compile(
    r"^SPARSE_GAP_CHECK ranks=(\d+) half_difference=([\d.eE+-]+) "
    r"full_difference=([\d.eE+-]+) mass_initial=([\d.eE+-]+) "
    r"mass_final=([\d.eE+-]+) mass_drift=([\d.eE+-]+)$",
    re.M,
)
FIELD = re.compile(
    r"^REFINEMENT_FIELD_BITS coarse_cells=4096 fine_cells=16 bytes=(\d+)$",
    re.M,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--population-bytes", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()

    mappings = gpu_maps(1, 2, 4)
    args.run_root.mkdir(parents=True, exist_ok=True)
    expected_bytes = (4096 + 16) * 19 * args.population_bytes
    reference: bytes | None = None
    for ranks in (1, 2, 4):
        devices = mappings[f"rank{ranks}"]
        command = [
            args.mpirun,
            "-np",
            str(ranks),
            "python3",
            str(RANK_WRAPPER),
            str(args.contract.resolve()),
            "amrex.the_arena_init_size=0",
        ]
        log_path = args.run_root / f"sparse-gap-rank{ranks}.log"
        exit_code, log, field = run_stream(
            command,
            devices,
            expected_bytes,
            log_path,
            args.timeout,
            "LBM_REFINEMENT_FIELD_FIFO",
        )
        matches = CHECK.findall(log)
        field_matches = FIELD.findall(log)
        if (
            exit_code != 0
            or "SPARSE_GAP_PASS" not in log
            or len(matches) != 1
            or len(field_matches) != 1
            or int(matches[0][0]) != ranks
            or int(field_matches[0]) != expected_bytes
            or len(field) != expected_bytes
        ):
            raise RuntimeError(
                f"Sparse gap contract failed on {ranks} ranks: {log_path}"
            )
        if reference is None:
            reference = field
        elif field != reference:
            raise RuntimeError(
                f"The 19-component valid state differs on {ranks} ranks: {log_path}"
            )
        print(
            f"ranks={ranks} field_sha256={hashlib.sha256(field).hexdigest()} "
            f"half_difference={matches[0][1]} full_difference={matches[0][2]} "
            f"mass_drift={matches[0][5]} gpu_map={devices}"
        )


if __name__ == "__main__":
    main()
